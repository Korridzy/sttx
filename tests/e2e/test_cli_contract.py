from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final, TypedDict

import pytest

from .cli_contract_support import (
    TEXT,
    DecodeContext,
    FormatCase,
    GuardCounters,
    RunContext,
    bundle_from_tmp,
    expected_payload,
    expected_paths,
    install_runtime_guards,
    run_decode_failure,
    run_error,
    run_success,
    staging_files,
)
from sttx.diarization import DiarizationError
from sttx.model import DiarizationAssets, ModelBundle, ModelEnvironmentError, SpeakerModel

FFMPEG_TIMEOUT: Final = 10.0


class TranscriptPayload(TypedDict):
    task: str
    language: str
    duration: float
    text: str
    segments: list[dict[str, int | float | str]]


@pytest.fixture(autouse=True)
def guarded_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[GuardCounters]:
    counters = GuardCounters()
    with monkeypatch.context() as guards:
        install_runtime_guards(guards, counters)
        yield counters
    assert counters.socket_attempts == 0
    assert counters.real_recognizers == 0
    assert counters.real_vads == 0
    assert counters.real_diarizers == 0


@pytest.fixture
def bundle(tmp_path: Path) -> ModelBundle:
    return bundle_from_tmp(tmp_path)


@pytest.fixture
def speaker_context(tmp_path: Path, bundle: ModelBundle, guarded_runtime: GuardCounters) -> RunContext:
    case = FormatCase(".wav", None, None, Path("transcriptions/clip.json"), Path("transcriptions/clip.txt"))
    return RunContext(
        generate_media(tmp_path, case), case, tmp_path, bundle, guarded_runtime, False,
        extra_args=("--diarize", "--diarization-model-dir", str(tmp_path / "speakers")),
    )


@pytest.mark.parametrize(
    ("options", "model"),
    [((), "titanet-small"), (("--speaker-model", "eres2net-base"), "eres2net-base")],
)
def test_diarize_selects_speaker_model_and_timestamps_only_change_txt(
    speaker_context: RunContext,
    capsys: pytest.CaptureFixture[str],
    options: tuple[str, ...],
    model: SpeakerModel,
) -> None:
    # Given: the default or explicitly selected model in a separate local directory.
    root = speaker_context.cwd / "speakers"
    assets = DiarizationAssets(root / "model.onnx", root / f"{model}.onnx", model)
    args = (*speaker_context.extra_args, *options)
    plain_json = None
    for timestamps, expected_txt in (
        (False, b"SPEAKER_00: offline media\nSPEAKER_01: contract"),
        (True, b"[00:00:00.000 --> 00:00:00.500] SPEAKER_00: offline media\n"
               + b"[00:00:00.500 --> 00:00:01.000] SPEAKER_01: contract"),
    ):
        # When: separate destinations prevent a stale JSON file from passing the comparison.
        folder = Path("timed" if timestamps else "plain")
        case = FormatCase(".wav", folder, None, folder / "clip.json", folder / "clip.txt")
        paths = expected_paths(speaker_context.cwd, case)
        result = run_success(replace(speaker_context, case=case, timestamps=timestamps, extra_args=args))
        captured = capsys.readouterr()

        # Then: the selected assets and normalized WAV reach inference, and turns reach output.
        assert result.exit_code == 0
        assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
        assert captured.err == ""
        assert result.prepared_path is not None and not result.prepared_path.exists()
        assert result.resolutions == ((model, root),)
        assert result.inferences == ((result.prepared_path, assets, None, None),)
        assert read_payload(paths.json_path) == {
            **expected_payload(TEXT),
            "segments": [
                {"id": 0, "start": 0.0, "end": 0.5, "text": "offline media", "speaker": "SPEAKER_00"},
                {"id": 1, "start": 0.5, "end": 1.0, "text": "contract", "speaker": "SPEAKER_01"},
            ],
        }
        assert paths.txt_path.read_bytes() == expected_txt
        assert staging_files(paths.json_path.parent) == []
        if timestamps:
            assert paths.json_path.read_bytes() == plain_json
        else:
            plain_json = paths.json_path.read_bytes()


def test_without_diarize_preserves_bytes_and_skips_speaker_work(
    speaker_context: RunContext, capsys: pytest.CaptureFixture[str],
) -> None:
    paths = expected_paths(speaker_context.cwd, speaker_context.case)
    result = run_success(replace(speaker_context, extra_args=()))
    captured = capsys.readouterr()
    assert result.exit_code == 0
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert captured.err == ""
    assert result.resolutions == result.inferences == ()
    assert paths.json_path.read_bytes() == (json.dumps(expected_payload(TEXT), indent=2) + "\n").encode()
    assert paths.txt_path.read_bytes() == b"offline media contract"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--diarize", "--speaker-model", "bad"), "argument --speaker-model: invalid choice"),
        (("--speaker-model", "eres2net-base"), "--speaker-model requires --diarize"),
        (("--num-speakers", "2"), "--num-speakers requires --diarize"),
        (("--diarization-model-dir", "."), "--diarization-model-dir requires --diarize"),
        (("--diarize", "--num-speakers", "0"), "--num-speakers must be at least 1"),
        (("--diarize",), "--model-dir with --diarize requires --diarization-model-dir"),
    ],
)
def test_invalid_diarization_usage_stops_before_normalization(
    speaker_context: RunContext, capsys: pytest.CaptureFixture[str],
    args: tuple[str, ...], message: str,
) -> None:
    result = run_success(replace(speaker_context, extra_args=args))
    captured = capsys.readouterr()
    assert result.exit_code == 2
    assert captured.out == ""
    assert captured.err.startswith("usage: sttx ")
    assert message in captured.err and "error:" in captured.err
    assert "Traceback" not in captured.err
    assert result.prepared_path is None
    assert speaker_context.counters.bundle_resolutions == 0
    assert result.resolutions == result.inferences == ()
    assert not (speaker_context.cwd / "transcriptions").exists()


@pytest.mark.parametrize(
    ("resolution", "inference", "code"),
    [
        (ModelEnvironmentError(Path("model.onnx"), "missing"), None, 1),
        (None, DiarizationError("corrupt embedding"), 2),
    ],
)
def test_diarization_failure_removes_wav_without_writing_outputs(
    speaker_context: RunContext, capsys: pytest.CaptureFixture[str],
    resolution: ModelEnvironmentError | None, inference: DiarizationError | None, code: int,
) -> None:
    result = run_success(replace(speaker_context, resolution_error=resolution, inference_error=inference))
    captured = capsys.readouterr()
    assert result.exit_code == code
    assert captured.out == ""
    assert captured.err == f"error: {resolution or inference}\n"
    assert result.prepared_path is not None and not result.prepared_path.exists()
    assert list((speaker_context.cwd / "transcriptions").iterdir()) == []


def test_diarize_silence_writes_empty_outputs_with_only_no_speech_warning(
    speaker_context: RunContext, capsys: pytest.CaptureFixture[str],
) -> None:
    paths = expected_paths(speaker_context.cwd, speaker_context.case)
    result = run_success(replace(speaker_context, silence=True))
    captured = capsys.readouterr()
    assert result.exit_code == 0
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert captured.err == "warning: no speech detected\n"
    assert len(result.inferences) == 1
    assert read_payload(paths.json_path) == expected_payload("")
    assert paths.txt_path.read_bytes() == b""


def test_formats_names_overwrite_schema_streams_and_cleanup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    guarded_runtime: GuardCounters,
    bundle: ModelBundle,
) -> None:
    cases = (
        FormatCase(".wav", None, None, Path("transcriptions/clip.json"), Path("transcriptions/clip.txt")),
        FormatCase(".mp3", Path("nested/results"), None, Path("nested/results/clip.json"), Path("nested/results/clip.txt")),
        FormatCase(".ogg", tmp_path / "absolute-results", None, Path("absolute-results/archive.tar.json"), Path("absolute-results/archive.tar.txt")),
        FormatCase(".mp4", None, "episode.one", Path("transcriptions/episode.one.json"), Path("transcriptions/episode.one.txt")),
    )
    for case in cases:
        media = generate_media(tmp_path, case)
        paths = expected_paths(tmp_path, case)
        paths.json_path.parent.mkdir(parents=True, exist_ok=True)
        paths.json_path.write_text("stale json", encoding="utf-8")
        paths.txt_path.write_text("stale txt", encoding="utf-8")

        result = run_success(
            RunContext(
                media=media,
                case=case,
                cwd=tmp_path,
                bundle=bundle,
                counters=guarded_runtime,
                silence=False,
            )
        )

        captured = capsys.readouterr()
        assert result.exit_code == 0
        assert result.json_path == paths.json_path
        assert result.txt_path == paths.txt_path
        assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
        assert captured.err == ""
        assert result.prepared_header is not None
        assert result.prepared_header[:3] == (16_000, 1, 2)
        assert result.prepared_header[3] > 0
        assert result.prepared_path is not None
        assert not result.prepared_path.exists()
        payload = read_payload(paths.json_path)
        assert payload == expected_payload(TEXT)
        assert paths.txt_path.read_text(encoding="utf-8") == "offline media contract"
        assert "stale" not in paths.json_path.read_text(encoding="utf-8")
        assert "stale" not in paths.txt_path.read_text(encoding="utf-8")
        assert staging_files(paths.json_path.parent) == []

    assert guarded_runtime.injected_recognizers == len(cases)
    assert guarded_runtime.injected_vads == len(cases)


def test_timestamp_mode_writes_timestamped_txt_through_offline_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    guarded_runtime: GuardCounters,
    bundle: ModelBundle,
) -> None:
    # Given: an offline media fixture and timestamp output mode.
    case = FormatCase(
        ".wav",
        Path("timestamp"),
        "episode",
        Path("timestamp/episode.json"),
        Path("timestamp/episode.txt"),
    )
    media = generate_media(tmp_path, case)

    # When: the real CLI path normalizes, transcribes, and writes the fixture.
    result = run_success(
        RunContext(media, case, tmp_path, bundle, guarded_runtime, False, True)
    )

    # Then: only TXT rendering changes and every offline/cleanup guard holds.
    paths = expected_paths(tmp_path, case)
    captured = capsys.readouterr()
    assert result.exit_code == 0
    assert result.json_path == paths.json_path
    assert result.txt_path == paths.txt_path
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert captured.err == ""
    assert read_payload(paths.json_path) == expected_payload(TEXT)
    assert paths.txt_path.read_bytes() == (
        b"[00:00:00.000 --> 00:00:01.000] offline media contract"
    )
    assert result.prepared_path is not None
    assert not result.prepared_path.exists()
    assert staging_files(paths.json_path.parent) == []
    assert guarded_runtime.socket_attempts == 0
    assert guarded_runtime.real_recognizers == 0
    assert guarded_runtime.real_vads == 0
    assert guarded_runtime.injected_recognizers == 1
    assert guarded_runtime.injected_vads == 1


def test_timestamp_mode_silence_preserves_empty_output_contract(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    guarded_runtime: GuardCounters,
    bundle: ModelBundle,
) -> None:
    # Given: an offline media fixture whose injected transcription is silent.
    case = FormatCase(
        ".wav",
        Path("timestamp-silence"),
        "quiet",
        Path("timestamp-silence/quiet.json"),
        Path("timestamp-silence/quiet.txt"),
    )
    media = generate_media(tmp_path, case)

    # When: the real CLI path runs silence with timestamp output enabled.
    result = run_success(
        RunContext(media, case, tmp_path, bundle, guarded_runtime, True, True)
    )

    # Then: silence remains a successful empty transcript with its warning.
    paths = expected_paths(tmp_path, case)
    captured = capsys.readouterr()
    assert result.exit_code == 0
    assert result.json_path == paths.json_path
    assert result.txt_path == paths.txt_path
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert captured.err == "warning: no speech detected\n"
    assert read_payload(paths.json_path) == expected_payload("")
    assert paths.txt_path.read_bytes() == b""
    assert result.prepared_path is not None
    assert not result.prepared_path.exists()
    assert staging_files(paths.json_path.parent) == []
    assert guarded_runtime.socket_attempts == 0
    assert guarded_runtime.real_recognizers == 0
    assert guarded_runtime.real_vads == 0
    assert guarded_runtime.injected_recognizers == 1
    assert guarded_runtime.injected_vads == 1


def test_error_and_silence_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    guarded_runtime: GuardCounters,
    bundle: ModelBundle,
) -> None:
    media = generate_media(
        tmp_path,
        FormatCase(".wav", None, None, Path("transcriptions/clip.json"), Path("transcriptions/clip.txt")),
    )

    error_args = ["--model-dir", str(tmp_path), "--outdir", str(tmp_path / "errors")]
    missing_path = tmp_path / "missing.wav"
    missing = run_error([str(missing_path), *error_args], capsys, bundle)
    assert missing.exit_code == 1
    assert missing.stderr == f"error: cannot prepare audio from {missing_path}: input is not a readable file\n"

    unreadable = tmp_path / "unreadable.wav"
    unreadable.write_bytes(b"not readable")
    unreadable.chmod(0o000)
    with monkeypatch.context() as unreadable_patch:
        unreadable_patch.setattr("sttx.cli.os.access", lambda _path, _mode: False)
        unreadable_result = run_error([str(unreadable), *error_args], capsys, bundle)
    unreadable.chmod(0o600)
    assert unreadable_result.exit_code == 1
    assert unreadable_result.stderr == f"error: cannot prepare audio from {unreadable}: input is not a readable file\n"

    invalid_name = run_error([str(media), "--output-name", "bad.json", *error_args], capsys, bundle)
    assert invalid_name.exit_code == 1
    assert invalid_name.stderr == "error: invalid output path bad.json: name must be one stem without suffix\n"

    monkeypatch.setattr("shutil.which", lambda _command: None)
    missing_ffmpeg = run_error([str(media), *error_args], capsys, bundle)
    assert missing_ffmpeg.exit_code == 1
    assert missing_ffmpeg.stderr == (
        f"error: cannot prepare audio from {media}: ffmpeg is not available\n"
        "sttx uses ffmpeg to prepare media for transcription. Install ffmpeg "
        "and make it available on PATH: https://ffmpeg.org/download.html\n"
    )
    monkeypatch.undo()

    no_audio = generate_no_audio_mp4(tmp_path)
    no_audio_result = run_error([str(no_audio), *error_args], capsys, bundle)
    assert no_audio_result.exit_code == 1
    assert no_audio_result.stderr.startswith(f"error: cannot prepare audio from {no_audio}: ffmpeg did not produce audio")

    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    blocked_result = run_error(
        [str(media), "--outdir", str(blocked), "--model-dir", str(tmp_path)],
        capsys,
        bundle,
    )
    assert blocked_result.exit_code == 1
    assert blocked_result.stderr == f"error: invalid output path {blocked}: [Errno 17] File exists: '{blocked}'\n"

    unwritable = tmp_path / "unwritable"
    unwritable.mkdir()
    with monkeypatch.context() as output_patch:
        output_patch.setattr(
            "sttx.output.tempfile.NamedTemporaryFile",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError(13, "Permission denied")),
        )
        output_result = run_error([str(media), "--outdir", str(unwritable), "--model-dir", str(tmp_path)], capsys, bundle)
    assert output_result.exit_code == 1
    assert output_result.stderr.startswith(f"error: failed to write output {unwritable / 'clip.json'}: [Errno 13] Permission denied")
    assert staging_files(unwritable) == []

    decode_context = DecodeContext(media, tmp_path, bundle, guarded_runtime)
    assert run_decode_failure(decode_context) == 2
    decode_captured = capsys.readouterr()
    assert decode_captured.out == ""
    assert "transcription decode failed" in decode_captured.err
    assert "Traceback" not in decode_captured.err

    silence_case = FormatCase(
        ".wav",
        Path("silence"),
        "quiet",
        Path("silence/quiet.json"),
        Path("silence/quiet.txt"),
    )
    silence = run_success(
        RunContext(media, silence_case, tmp_path, bundle, guarded_runtime, True)
    )
    silence_captured = capsys.readouterr()
    assert silence.exit_code == 0
    assert silence.json_path is not None
    assert silence.txt_path is not None
    assert silence_captured.out == f"{silence.json_path}\n{silence.txt_path}\n"
    assert "warning: no speech detected" in silence_captured.err
    assert read_payload(silence.json_path) == expected_payload("")
    assert silence.txt_path.read_text(encoding="utf-8") == ""
    assert staging_files(silence.json_path.parent) == []


def generate_media(tmp_path: Path, case: FormatCase) -> Path:
    stem = "archive.tar" if case.suffix == ".ogg" else "clip"
    path = tmp_path / f"{stem}{case.suffix}"
    run_ffmpeg(media_command(case.suffix, path))
    return path


def media_command(suffix: str, path: Path) -> list[str]:
    ffmpeg = ffmpeg_path()
    common = [ffmpeg, "-f", "lavfi", "-i", "sine=frequency=440:duration=0.1"]
    match suffix:
        case ".wav":
            return [*common, "-ac", "1", "-ar", "16000", "-y", str(path)]
        case ".mp3":
            return [*common, "-codec:a", "libmp3lame", "-y", str(path)]
        case ".ogg":
            return [*common, "-codec:a", "libvorbis", "-y", str(path)]
        case ".mp4":
            return [
                *common,
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=16x16:d=0.1",
                "-shortest",
                "-c:a",
                "aac",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-y",
                str(path),
            ]
        case unmatched:
            raise AssertionError(f"unsupported fixture suffix {unmatched}")


def generate_no_audio_mp4(tmp_path: Path) -> Path:
    path = tmp_path / "video-only.mp4"
    run_ffmpeg(
        [
            ffmpeg_path(),
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=16x16:d=0.1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(path),
        ]
    )
    return path


def ffmpeg_path() -> str:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    return ffmpeg


def run_ffmpeg(command: Sequence[str]) -> None:
    completed = subprocess.run(
        [*command[:1], "-nostdin", "-hide_banner", "-loglevel", "error", *command[1:]],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=FFMPEG_TIMEOUT,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")


def read_payload(path: Path) -> TranscriptPayload:
    return json.loads(path.read_text(encoding="utf-8"))
