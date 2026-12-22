from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Never

import pytest

from sttx.audio import AudioEnvironmentError
from sttx.asr_events import (
    ActivityCallback,
    DecodeFinished,
    DecodeStarted,
    LanguageReported,
    ScanAdvanced,
    ScanFinished,
    ScanStarted,
    TranscriptionSummary,
    VadSegmentReady,
    WordCountUpdated,
)
from sttx.asr import SpeakerTurn
from sttx.backend_contract import SpeakerModel
from sttx.diarization import DiarizationError, DiarizationProgress
from sttx.model import DiarizationAssets, ModelBundle, ModelEnvironmentError
from sttx.output import OutputPathError, OutputPaths, Segment, Transcript, write_outputs
from sttx.cli import RunnerDependencies


@dataclass(frozen=True, slots=True)
class FakeRecognizer:
    bundle: ModelBundle


@dataclass(frozen=True, slots=True)
class FakeVad:
    bundle: ModelBundle


@dataclass(slots=True)  # noqa: MUTABLE_OK
class FakePreparedAudio:
    path: Path
    sample_count: int
    cleaned: bool = False
    cleanup_seen_after_transcription: bool = False

    @property
    def duration(self) -> float:
        return self.sample_count / 16_000

    def __enter__(self) -> FakePreparedAudio:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        del exc_type, exc_value, traceback
        self.cleaned = True
        return False


def _bundle(tmp_path: Path) -> ModelBundle:
    return ModelBundle(
        encoder=tmp_path / "encoder.int8.onnx",
        decoder=tmp_path / "decoder.int8.onnx",
        joiner=tmp_path / "joiner.int8.onnx",
        tokens=tmp_path / "tokens.txt",
        silero=tmp_path / "silero_vad.onnx",
    )


def _transcript(text: str = "Привет мир") -> Transcript:
    return Transcript(
        language="ru",
        duration=1.25,
        segments=(Segment(id=0, start=0.0, end=1.25, text=text),) if text else (),
    )


def _unexpected_dependency(
    *_args: SpeakerModel | Path | None | FakePreparedAudio | ModelBundle | DiarizationAssets,
    **_kwargs: int | None | DiarizationProgress | FakeRecognizer | FakeVad
    | ActivityCallback | Sequence[SpeakerTurn],
) -> Never:
    raise AssertionError("unexpected pipeline dependency")


def _fake_transcribe(
    _audio: FakePreparedAudio,
    *,
    recognizer: FakeRecognizer,
    vad: FakeVad,
    progress: Callable[[int, int], None] | None = None,
    activity: ActivityCallback | None = None,
    speaker_turns: Sequence[SpeakerTurn] | None = None,
) -> Transcript:
    del recognizer, vad, progress, activity
    assert speaker_turns is None
    return _transcript()


def _fake_dependencies(
    tmp_path: Path,
) -> RunnerDependencies[FakePreparedAudio, FakeRecognizer, FakeVad]:
    return RunnerDependencies(
        normalize_media=lambda _path: FakePreparedAudio(
            path=tmp_path / "prepared.wav",
            sample_count=16_000,
        ),
        resolve_bundle=lambda _model_dir: _bundle(tmp_path),
        make_recognizer=FakeRecognizer,
        make_vad=FakeVad,
        transcribe=_fake_transcribe,
        resolve_diarization=_unexpected_dependency,
        diarize=_unexpected_dependency,
    )


def _discard_outputs(
    transcript: Transcript,
    paths: OutputPaths,
    *,
    timestamps: bool = False,
) -> None:
    del transcript, paths, timestamps


@pytest.mark.parametrize(("args", "error"), [
    (["--diarize", "--speaker-model", "bogus"], "invalid choice"),
    (["--speaker-model", "titanet-small"], "--speaker-model requires --diarize"),
    (["--num-speakers", "2"], "--num-speakers requires --diarize"),
    (["--diarization-model-dir", "D"], "--diarization-model-dir requires --diarize"),
    (["--diarize", "--num-speakers", "0"], "--num-speakers must be at least 1"),
    (["--diarize", "--num-speakers", "x"], "invalid int value"),
    (["--diarize", "--model-dir", "X"], "--model-dir with --diarize requires --diarization-model-dir"),
])
def test_invalid_diarization_options_call_no_dependencies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], args: list[str], error: str,
) -> None:
    from sttx.cli import run

    media = tmp_path / "clip.wav"
    media.touch()
    deps: RunnerDependencies[FakePreparedAudio, FakeRecognizer, FakeVad] = RunnerDependencies(
        normalize_media=_unexpected_dependency,
        resolve_bundle=_unexpected_dependency,
        make_recognizer=_unexpected_dependency,
        make_vad=_unexpected_dependency,
        transcribe=_unexpected_dependency,
        resolve_diarization=_unexpected_dependency,
        diarize=_unexpected_dependency,
    )
    assert run([str(media), *args], _dependencies=deps, _cwd=tmp_path) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("usage: sttx")
    assert error in captured.err.splitlines()[-1]


_TURNS = (SpeakerTurn(0, .4, 7), SpeakerTurn(.4, .8, 5), SpeakerTurn(.8, 1, 7))
_SPEECH = Transcript("en", 1, (
    Segment(0, 0, .4, "Keep this private", 0),
    Segment(1, .4, 1, "And this too", 1),
))


def _diarization_dependencies(
    root: Path,
    events: list[str],
    *,
    turns: tuple[SpeakerTurn, ...] = _TURNS,
    transcript: Transcript = _SPEECH,
    failure: ModelEnvironmentError | DiarizationError | None = None,
) -> RunnerDependencies[FakePreparedAudio, FakeRecognizer, FakeVad]:
    prepared = FakePreparedAudio(root / "normalized.wav", 16_000)
    bundle = _bundle(root)

    def normalize(_path: Path) -> FakePreparedAudio:
        events.append("normalize")
        return prepared

    def resolve_bundle(_directory: Path | None) -> ModelBundle:
        events.append("resolve_bundle")
        return bundle

    def resolve(model: SpeakerModel, directory: Path | None) -> DiarizationAssets:
        events.append(f"resolve_diarization:{model}:{directory}")
        if isinstance(failure, ModelEnvironmentError):
            raise failure
        return DiarizationAssets(root / "seg", root / model, model, "cache")

    def make_recognizer(bundle: ModelBundle) -> FakeRecognizer:
        events.append("make_recognizer")
        return FakeRecognizer(bundle)

    def make_vad(bundle: ModelBundle) -> FakeVad:
        events.append("make_vad")
        return FakeVad(bundle)

    def diarize(
        audio: FakePreparedAudio, assets: DiarizationAssets, *,
        num_speakers: int | None, progress: DiarizationProgress | None = None,
    ) -> tuple[SpeakerTurn, ...]:
        assert audio is prepared and not prepared.cleaned
        events.append(f"diarize:{assets.speaker_model}:{num_speakers}")
        if isinstance(failure, DiarizationError):
            raise failure
        if progress is not None:
            for done in range(1, 77):
                progress(done, 76)
        return turns

    def transcribe(
        audio: FakePreparedAudio, *, recognizer: FakeRecognizer, vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        assert audio is prepared and not prepared.cleaned
        del progress, activity
        assert recognizer.bundle is bundle and vad.bundle is bundle
        assert speaker_turns is turns
        events.append("transcribe")
        return transcript

    return RunnerDependencies(
        normalize_media=normalize, resolve_bundle=resolve_bundle,
        make_recognizer=make_recognizer, make_vad=make_vad, transcribe=transcribe,
        resolve_diarization=resolve, diarize=diarize,
    )


@pytest.mark.parametrize(("options", "model", "directory", "count"), [
    ([], "titanet-small", None, None),
    (["--speaker-model", "eres2net-base", "--diarization-model-dir", "D",
      "--num-speakers", "3", "--model-dir", "X"], "eres2net-base", Path("D"), 3),
])
def test_diarization_order_and_turn_handoff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str],
    model: SpeakerModel, directory: Path | None, count: int | None,
) -> None:
    from sttx.cli import run

    events: list[str] = []
    media = tmp_path / "clip.wav"
    media.touch()

    def write(transcript: Transcript, paths: OutputPaths, *, timestamps: bool = False) -> None:
        assert capsys.readouterr().err == ""
        events.append("write")
        write_outputs(transcript, paths, timestamps=timestamps)

    assert run([str(media), "--diarize", "-d", str(tmp_path), *options],
               _dependencies=_diarization_dependencies(tmp_path, events),
               _write_outputs=write) == 0
    assert events == [
        "normalize", "resolve_bundle", f"resolve_diarization:{model}:{directory}",
        "make_recognizer", "make_vad", f"diarize:{model}:{count}", "transcribe", "write",
    ]
    assert capsys.readouterr().out == f"{tmp_path}/clip.json\n{tmp_path}/clip.txt\n"


@pytest.mark.parametrize(("failure", "code"), [
    (ModelEnvironmentError(Path("seg"), "missing"), 1),
    (DiarizationError("worker failed"), 2),
])
def test_diarization_failures_map_to_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
    failure: ModelEnvironmentError | DiarizationError, code: int,
) -> None:
    from sttx.cli import run

    media = tmp_path / "clip.wav"
    media.touch()
    deps = _diarization_dependencies(tmp_path, [], failure=failure)
    assert run([str(media), "--diarize"], _dependencies=deps, _cwd=tmp_path) == code
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {failure}\n"


@pytest.mark.parametrize("mode", ["-v", "--debug"])
def test_diarization_progress_and_private_diagnostics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: str,
) -> None:
    from sttx.cli import run

    media = tmp_path / "clip.wav"
    media.touch()
    args = [str(media), "--diarize", "--num-speakers", "2", mode, "--log-format", "json"]
    assert run(args, _dependencies=_diarization_dependencies(tmp_path, []), _cwd=tmp_path) == 0
    stderr = capsys.readouterr().err
    assert _SPEECH.text not in stderr
    assert all(segment.text not in stderr for segment in _SPEECH.segments)
    records: list[dict[str, str | int | float | None]] = [
        json.loads(line) for line in stderr.splitlines()
    ]
    stage = [r for r in records if r.get("stage") == "diarize" or r["event"] == "diarize_progress"]
    if mode == "--debug":
        config, = [r for r in records if r["event"] == "configuration"]
        assert config["diarize"] is True
        assert config["speaker_model"] == "titanet-small"
        assert config["num_speakers"] == 2
        assert config["diarization_model_dir_path"] is None
        assert [r["source"] for r in records if r["event"] == "diarization_model_source"] == ["cache"]
        assets = {r["asset_name"]: r["asset_path"] for r in records if r["event"] == "model_asset"}
        assert assets["segmentation"] == str(tmp_path / "seg")
        assert assets["speaker_embedding"] == str(tmp_path / "titanet-small")
        assert stage.pop()["event"] == "stage_duration"
    assert [r["event"] for r in stage] == [
        "stage_started", *(["diarize_progress"] * 10), "diarization_completed",
    ]
    assert stage[0]["speaker_model"] == "titanet-small"
    assert stage[0]["num_speakers"] == 2
    assert [r["processed_chunks"] for r in stage[1:-1]] == [8, 16, 23, 31, 38, 46, 54, 61, 69, 76]
    assert all(r["total_chunks"] == 76 for r in stage[1:-1])
    assert [r["percent"] for r in stage[1:-1]] == [10, 21, 30, 40, 50, 60, 71, 80, 90, 100]
    assert stage[-1]["turn_count"] == 3
    assert stage[-1]["speaker_count"] == 2


_NO_TURNS = "no speaker turns detected; attributing all speech to SPEAKER_00"


@pytest.mark.parametrize("format_name", ["text", "json"])
@pytest.mark.parametrize(("turns", "requested", "speech", "message", "fields"), [
    ((), None, True, _NO_TURNS, {"warning": "no_speaker_turns", "found_speakers": 0}),
    ((), 2, True, _NO_TURNS + "; requested 2 speakers but diarization found 0",
     {"warning": "no_speaker_turns", "requested_speakers": 2, "found_speakers": 0}),
    (_TURNS, 3, True, "requested 3 speakers but diarization found 2",
     {"warning": "speaker_count_mismatch", "requested_speakers": 3, "found_speakers": 2}),
    (_TURNS, 2, True, "", {}),
    (_TURNS, None, True, "", {}),
    ((), 2, False, "no speech detected", {}),
])
def test_diarization_single_warning_after_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], format_name: str,
    turns: tuple[SpeakerTurn, ...], requested: int | None, speech: bool,
    message: str, fields: dict[str, str | int],
) -> None:
    from sttx.cli import run

    media = tmp_path / "clip.wav"
    media.touch()
    args = [str(media), "--diarize", "--log-format", format_name]
    if requested is not None:
        args.extend(["--num-speakers", str(requested)])
    deps = _diarization_dependencies(
        tmp_path, [], turns=turns, transcript=_SPEECH if speech else _transcript(""),
    )
    assert run(args, _dependencies=deps, _cwd=tmp_path) == 0
    stderr = capsys.readouterr().err
    if not message:
        assert stderr == ""
    elif format_name == "text":
        assert stderr == f"warning: {message}\n"
    else:
        line, = stderr.splitlines()
        record: dict[str, str | int | float] = json.loads(line)
        assert isinstance(record.pop("elapsed_seconds"), float)
        assert record == {"event": "warning", **fields, **({"message": message} if fields else {})}


def test_parser_contract() -> None:
    # Given: the public parser builder.
    from sttx.cli import CliRuntimeError, build_parser

    # When: supported arguments are parsed.
    parser = build_parser()
    namespace = parser.parse_args(
        [
            "media.mp4",
            "--output-name",
            "episode",
            "--outdir",
            "results",
            "--model-dir",
            "models",
            "--verbose",
        ]
    )

    # Then: the namespace carries only the public transcription controls.
    assert namespace.media == Path("media.mp4")
    assert namespace.output == "episode"
    assert namespace.outdir == Path("results")
    assert namespace.model_dir == Path("models")
    assert namespace.verbose == 1
    assert parser.parse_args(["media.mp4"]).ts is False
    assert parser.parse_args(["media.mp4", "-ts"]).ts is True
    assert parser.parse_args(["media.mp4", "--timestamp"]).ts is True
    try:
        _ = parser.parse_args(["media.mp4", "--ts"])
    except CliRuntimeError:
        pass
    else:
        pytest.fail("the retired --ts spelling must be rejected")
    assert parser.parse_args(["media.mp4"]).debug is False
    assert parser.parse_args(["media.mp4", "--debug"]).debug is True
    assert parser.parse_args(["media.mp4"]).log_format == "text"
    assert parser.parse_args(["media.mp4", "--log-format", "json"]).log_format == "json"
    with pytest.raises(CliRuntimeError):
        _ = parser.parse_args(["media.mp4", "--output", "episode"])


@pytest.mark.parametrize("arguments", (["-vv"], ["--verbose", "--verbose"]))
def test_rejects_repeated_verbose_flag(
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    # Given: the public CLI entry point.
    from sttx.cli import run

    # When: verbose syntax is repeated.
    exit_code = run(["media.mp4", *arguments])

    # Then: the duplicate option is rejected before touching the pipeline.
    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert "usage: sttx" in captured.err
    assert captured.err.splitlines()[-1] == "error: --verbose may be specified once"


def test_output_precedence_and_exact_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: readable media, explicit output controls, and a path seam that records inputs.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    calls: list[tuple[Path, Path | None, str | None, Path]] = []
    paths = OutputPaths(json_path=tmp_path / "exact.json", txt_path=tmp_path / "exact.txt")

    def capture_paths(
        input_path: Path,
        outdir: Path | None,
        name: str | None,
        cwd: Path,
    ) -> OutputPaths:
        calls.append((input_path, outdir, name, cwd))
        return paths

    # When: the runner resolves output paths before acquiring models.
    exit_code = run(
        [str(media), "-o", "episode", "-d", "relative", "--model-dir", str(tmp_path)],
        _dependencies=_fake_dependencies(tmp_path),
        _output_paths=capture_paths,
        _write_outputs=_discard_outputs,
        _cwd=tmp_path,
    )

    # Then: CLI options reach the Todo 2 naming/outdir boundary exactly.
    captured = capsys.readouterr()
    assert exit_code == 0
    assert calls == [(media, Path("relative"), "episode", tmp_path)]
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"


def test_stdout_contains_only_final_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: injected seams that record the CLI boundary order and resource lifetime.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    bundle = _bundle(tmp_path)
    prepared = FakePreparedAudio(path=tmp_path / "prepared.wav", sample_count=20_000)
    events: list[str] = []
    paths = OutputPaths(json_path=tmp_path / "episode.json", txt_path=tmp_path / "episode.txt")

    def normalize(path: Path) -> FakePreparedAudio:
        events.append(f"normalize:{path.name}")
        return prepared

    def resolve(model_dir: Path | None) -> ModelBundle:
        events.append(f"resolve:{model_dir}")
        return bundle

    def make_recognizer(model_bundle: ModelBundle) -> FakeRecognizer:
        events.append("recognizer")
        return FakeRecognizer(model_bundle)

    def make_vad(model_bundle: ModelBundle) -> FakeVad:
        events.append("vad")
        return FakeVad(model_bundle)

    def transcribe(
        audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, progress, activity
        assert speaker_turns is None
        assert audio is prepared
        prepared.cleanup_seen_after_transcription = prepared.cleaned
        events.append("transcribe")
        return _transcript()

    def output_paths(
        input_path: Path,
        outdir: Path | None,
        name: str | None,
        cwd: Path,
    ) -> OutputPaths:
        events.append(f"paths:{input_path.name}:{outdir}:{name}:{cwd}")
        return paths

    def write_outputs(
        transcript: Transcript,
        paths: OutputPaths,
        *,
        timestamps: bool = False,
    ) -> None:
        assert timestamps is False
        events.append(f"write:{transcript.text}")
        assert paths == expected_paths

    dependencies = RunnerDependencies(
        normalize_media=normalize,
        resolve_bundle=resolve,
        make_recognizer=make_recognizer,
        make_vad=make_vad,
        transcribe=transcribe,
        resolve_diarization=_unexpected_dependency,
        diarize=_unexpected_dependency,
    )

    # When: the dependency-injectable runner completes.
    expected_paths = paths
    exit_code = run(
        [str(media), "-o", "episode", "-d", str(tmp_path), "--model-dir", str(tmp_path)],
        _dependencies=dependencies,
        _output_paths=output_paths,
        _write_outputs=write_outputs,
        _cwd=tmp_path,
    )

    # Then: stdout contains exactly the final artifact paths and stderr stays quiet.
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert captured.err == ""
    assert events == [
        f"paths:{media.name}:{tmp_path}:episode:{tmp_path}",
        f"normalize:{media.name}",
        f"resolve:{tmp_path}",
        "recognizer",
        "vad",
        "transcribe",
        "write:Привет мир",
    ]
    assert prepared.cleanup_seen_after_transcription is False
    assert prepared.cleaned is True


def test_timestamp_option_reaches_output_writer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a keyword-aware writer that records the selected timestamp mode.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    paths = OutputPaths(json_path=tmp_path / "episode.json", txt_path=tmp_path / "episode.txt")
    timestamp_calls: list[bool] = []

    def capture_timestamps(
        transcript: Transcript,
        paths: OutputPaths,
        *,
        timestamps: bool = False,
    ) -> None:
        del transcript
        assert paths == expected_paths
        timestamp_calls.append(timestamps)

    # When: default and timestamp modes complete through the same writer seam.
    expected_paths = paths
    for arguments in ([], ["--timestamp"]):
        exit_code = run(
            [str(media), "--model-dir", str(tmp_path), *arguments],
            _dependencies=_fake_dependencies(tmp_path),
            _output_paths=lambda _input_path, _outdir, _name, _cwd: paths,
            _write_outputs=capture_timestamps,
            _cwd=tmp_path,
        )

        # Then: streams retain the success contract for each mode.
        captured = capsys.readouterr()
        assert exit_code == 0
        assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
        assert captured.err == ""

    assert timestamp_calls == [False, True]


def test_verbose_prints_progress_to_stderr(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a successful injected run with verbose output requested.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    paths = OutputPaths(json_path=tmp_path / "episode.json", txt_path=tmp_path / "episode.txt")
    long_prepared_audio = FakePreparedAudio(
        path=tmp_path / "prepared.wav",
        sample_count=58_579_744,
    )

    def normalize(_path: Path) -> FakePreparedAudio:
        return long_prepared_audio

    # When: verbose mode is enabled.
    exit_code = run(
        [str(media), "--verbose", "--model-dir", str(tmp_path)],
        _dependencies=replace(
            _fake_dependencies(tmp_path),
            normalize_media=normalize,
        ),
        _output_paths=lambda _input_path, _outdir, _name, _cwd: paths,
        _write_outputs=_discard_outputs,
        _cwd=tmp_path,
    )

    # Then: final paths remain on stdout while progress uses stderr.
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert f"input path={media}" in captured.err
    assert f"output json={paths.json_path} txt={paths.txt_path}" in captured.err
    assert "normalize start" in captured.err
    assert "normalize complete duration=01:01:01.234" in captured.err
    assert "models resolve start" in captured.err
    assert "models resolve complete" in captured.err
    assert "recognizer initialize start" in captured.err
    assert "recognizer initialize complete" in captured.err
    assert "VAD initialize start" in captured.err
    assert "VAD initialize complete" in captured.err
    assert "transcribe start" in captured.err
    assert "transcribe complete language=ru segments=1" in captured.err
    assert "write outputs start" in captured.err
    assert "write outputs complete" in captured.err
    assert "transcribe progress=" not in captured.err
    assert "complete duration=00:00:01.250 rtf=" in captured.err


def test_verbose_prints_transcription_progress_to_stderr(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    paths = OutputPaths(json_path=tmp_path / "episode.json", txt_path=tmp_path / "episode.txt")

    def transcribe(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, speaker_turns
        assert progress is not None
        assert activity is None
        progress(8_000, 16_000)
        progress(16_000, 16_000)
        return _transcript()

    exit_code = run(
        [str(media), "-v", "--model-dir", str(tmp_path)],
        _dependencies=replace(_fake_dependencies(tmp_path), transcribe=transcribe),
        _output_paths=lambda _input_path, _outdir, _name, _cwd: paths,
        _write_outputs=_discard_outputs,
        _cwd=tmp_path,
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert "transcribe [##########----------] progress=50%" in captured.err
    assert "transcribe [####################] progress=100%" in captured.err
    assert "\n  audio=00:00:00.500/00:00:01.000" in captured.err
    assert "\n  audio=00:00:01.000/00:00:01.000" in captured.err
    assert "eta=00:00:00.000" in captured.err


def test_verbose_redraws_transcription_progress_in_terminal(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an interactive stderr and a transcriber that emits two progress updates.
    from sttx.cli import run

    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    paths = OutputPaths(json_path=tmp_path / "episode.json", txt_path=tmp_path / "episode.txt")

    def transcribe(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, activity, speaker_turns
        assert progress is not None
        progress(8_000, 16_000)
        progress(16_000, 16_000)
        return _transcript()

    # When: verbose transcription runs in the terminal.
    exit_code = run(
        [str(media), "-v", "--model-dir", str(tmp_path)],
        _dependencies=replace(_fake_dependencies(tmp_path), transcribe=transcribe),
        _output_paths=lambda _input_path, _outdir, _name, _cwd: paths,
        _write_outputs=_discard_outputs,
        _cwd=tmp_path,
    )

    # Then: progress redraws in place and completes before the next diagnostic line.
    captured = capfd.readouterr()
    assert exit_code == 0
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert "\r[+" in captured.err
    assert "[##########----------] 50% 00:00:00.500/00:00:01.000" in captured.err
    assert "[####################] 100% 00:00:01.000/00:00:01.000" in captured.err
    assert "\r| " not in captured.err
    assert "\n  audio=" not in captured.err
    assert "00:00:01.000/00:00:01.000 rtf=" in captured.err
    assert " eta=00:00:00.000\r\n[+" in captured.err
    assert "transcribe complete language=ru segments=1" in captured.err


def test_verbose_elapsed_time_ticks_ten_times_per_second_in_terminal(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a terminal renderer with a deterministic tenth-second ticker, thread, and clock.
    from sttx.cli import run

    waits: list[float] = []

    class Clock:
        value: float = 0.0

        def __call__(self) -> float:
            return self.value

    clock = Clock()

    class TimerStop:
        def wait(self, timeout: float) -> bool:
            waits.append(timeout)
            clock.value += timeout
            return len(waits) > 1

        def set(self) -> None:
            return None

    class TimerThread:
        target: Callable[[], None]
        ident: int | None

        def __init__(self, *, target: Callable[[], None], daemon: bool) -> None:
            del daemon
            self.target = target
            self.ident = 1
            threads.append(self)

        def start(self) -> None:
            return None

        def join(self) -> None:
            return None

    threads: list[TimerThread] = []
    terminal_checks = 0

    def stderr_isatty() -> bool:
        nonlocal terminal_checks
        terminal_checks += 1
        return terminal_checks == 1

    monkeypatch.setattr(sys.stderr, "isatty", stderr_isatty)
    monkeypatch.setattr("sttx.cli.LIVE_PROGRESS_STOP_FACTORY", TimerStop)
    monkeypatch.setattr("sttx.cli.threading.Thread", TimerThread)
    monkeypatch.setattr("sttx.cli.time.perf_counter", clock)
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")

    # When: one progress update is followed by the ticker's first wake-up.
    def transcribe(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, activity, speaker_turns
        assert progress is not None
        progress(8_000, 16_000)
        threads[0].target()
        progress(16_000, 16_000)
        return _transcript()

    exit_code = run(
        [str(media), "-v", "--model-dir", str(tmp_path)],
        _dependencies=replace(_fake_dependencies(tmp_path), transcribe=transcribe),
        _cwd=tmp_path,
    )

    # Then: the same progress body redraws with elapsed time after 0.1 seconds.
    captured = capfd.readouterr()
    assert exit_code == 0
    assert terminal_checks == 1
    assert waits == [0.1, 0.1]
    assert "\r[+00:00:00.000] [##########----------] 50%" in captured.err
    assert "\r[+00:00:00.100] [##########----------] 50%" in captured.err


def test_verbose_ticker_keeps_tenth_second_cadence_while_relay_writes_native_stderr(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: native stderr forwarding is blocked while the real ticker thread runs.
    from sttx.cli import _NativeStderrRelay, run

    waits: list[float] = []
    ticks_enabled = threading.Event()
    second_tick_due = threading.Event()
    native_write_started = threading.Event()
    release_native_write = threading.Event()

    class Clock:
        value: float = 0.0

        def __call__(self) -> float:
            return self.value

    clock = Clock()

    class TimerStop:
        def __init__(self) -> None:
            self.stopped = threading.Event()

        def wait(self, timeout: float) -> bool:
            assert ticks_enabled.wait(timeout=1.0)
            if len(waits) >= 2:
                return self.stopped.wait()
            waits.append(timeout)
            clock.value += timeout
            if len(waits) == 2:
                second_tick_due.set()
            return False

        def set(self) -> None:
            self.stopped.set()
            ticks_enabled.set()

    relay_write = _NativeStderrRelay._write

    def block_native_write(relay: _NativeStderrRelay, payload: bytes) -> None:
        if b"native warning" in payload:
            native_write_started.set()
            assert release_native_write.wait(timeout=1.0)
        relay_write(relay, payload)

    second_tick_observed: list[bool] = []
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr("sttx.cli.LIVE_PROGRESS_STOP_FACTORY", TimerStop)
    monkeypatch.setattr("sttx.cli.time.perf_counter", clock)
    monkeypatch.setattr(_NativeStderrRelay, "_write", block_native_write)
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")

    def transcribe(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, activity, speaker_turns
        assert progress is not None
        progress(8_000, 16_000)
        os.write(2, b"native warning\n")
        assert native_write_started.wait(timeout=1.0)
        ticks_enabled.set()
        second_tick_observed.append(second_tick_due.wait(timeout=0.5))
        release_native_write.set()
        return _transcript()

    # When: verbose terminal progress runs through two timer wake-ups.
    exit_code = run(
        [str(media), "-v", "--model-dir", str(tmp_path)],
        _dependencies=replace(_fake_dependencies(tmp_path), transcribe=transcribe),
        _cwd=tmp_path,
    )

    # Then: relay backpressure does not delay either tenth-second progress frame.
    captured = capfd.readouterr()
    assert exit_code == 0
    assert second_tick_observed == [True]
    assert waits[:2] == [0.1, 0.1]
    assert "\r[+00:00:00.100] [##########----------] 50%" in captured.err
    assert "\r[+00:00:00.200] [##########----------] 50%" in captured.err


def test_verbose_finishes_terminal_progress_before_cancellation(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an interactive transcription interrupted after its first progress update.
    from sttx.cli import ShutdownRequested, run

    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")

    def transcribe(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> None:
        del recognizer, vad, activity, speaker_turns
        assert progress is not None
        progress(8_000, 16_000)
        raise ShutdownRequested(signal.SIGINT)

    # When: the CLI receives cancellation during verbose terminal progress.
    exit_code = run(
        [str(media), "-v", "--model-dir", str(tmp_path)],
        _dependencies=replace(_fake_dependencies(tmp_path), transcribe=transcribe),
        _cwd=tmp_path,
    )

    # Then: cancellation starts on a fresh stderr line.
    captured = capfd.readouterr()
    assert exit_code == 130
    assert "\r[+" in captured.err
    assert "[##########----------] 50%" in captured.err
    assert "\nerror: cancelled by SIGINT\n" in captured.err


def test_verbose_places_native_stderr_on_fresh_line_without_stopping_progress(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an interactive transcription whose native dependency writes to fd 2.
    from sttx.cli import run

    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")

    def transcribe(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, activity, speaker_turns
        assert progress is not None
        progress(8_000, 16_000)
        os.write(
            2,
            b"/project/sherpa-onnx/csrc/circular-buffer.cc:Push:107 Overflow!\n",
        )
        progress(16_000, 16_000)
        return _transcript()

    # When: verbose terminal progress is interleaved with the native write.
    exit_code = run(
        [str(media), "-v", "--model-dir", str(tmp_path)],
        _dependencies=replace(_fake_dependencies(tmp_path), transcribe=transcribe),
        _cwd=tmp_path,
    )

    # Then: the bar remains visible before the native line and continues afterward.
    captured = capfd.readouterr()
    assert exit_code == 0
    half_bar = "[##########----------] 50%"
    native_warning = "/project/sherpa-onnx/csrc/circular-buffer.cc:Push:107 Overflow!"
    full_bar = "[####################] 100%"
    half_bar_index = captured.err.index(half_bar)
    native_warning_index = captured.err.index(native_warning)
    full_bar_index = captured.err.index(full_bar)
    assert half_bar_index < native_warning_index < full_bar_index
    assert captured.err[native_warning_index - 2 : native_warning_index] == "\r\n"


def test_json_log_format_emits_structured_progress_and_preserves_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a transcriber that reports deterministic live progress.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    paths = OutputPaths(json_path=tmp_path / "episode.json", txt_path=tmp_path / "episode.txt")

    def transcribe(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, activity, speaker_turns
        assert progress is not None
        progress(8_000, 16_000)
        progress(16_000, 16_000)
        return _transcript()

    # When: JSON Lines logging is requested with live transcription progress.
    exit_code = run(
        [str(media), "-v", "--log-format", "json", "--model-dir", str(tmp_path)],
        _dependencies=replace(_fake_dependencies(tmp_path), transcribe=transcribe),
        _output_paths=lambda _input_path, _outdir, _name, _cwd: paths,
        _write_outputs=_discard_outputs,
        _cwd=tmp_path,
    )

    # Then: stderr is machine-readable telemetry and stdout remains the artifact contract.
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    records = [json.loads(line) for line in captured.err.splitlines()]
    assert all(isinstance(record["event"], str) for record in records)
    assert all(isinstance(record["elapsed_seconds"], float) for record in records)
    progress_records = [
        record for record in records if record["event"] == "transcribe_progress"
    ]
    assert [record["percent"] for record in progress_records] == [50, 100]
    assert progress_records[0]["audio_seconds"] == 0.5
    assert progress_records[0]["audio_total_seconds"] == 1.0
    assert progress_records[0]["eta_seconds"] >= 0.0
    assert "Привет мир" not in captured.err


def test_json_log_format_emits_structured_validation_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a missing media path and JSON log formatting.
    from sttx.cli import run

    media = tmp_path / "missing.mp4"

    # When: validation fails before the transcription pipeline starts.
    exit_code = run([str(media), "--log-format", "json"])

    # Then: the failure remains a single actionable JSON record on stderr.
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    records = [json.loads(line) for line in captured.err.splitlines()]
    assert len(records) == 1
    assert records[0]["event"] == "error"
    assert records[0]["stage"] == "validate"
    assert records[0]["exception_type"] == "AudioEnvironmentError"
    assert "input is not a readable file" in records[0]["message"]


def test_debug_prints_internal_diagnostics_to_stderr(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a successful injected run with deep diagnostics requested.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    prepared_path = tmp_path / "prepared.wav"
    paths = OutputPaths(json_path=tmp_path / "episode.json", txt_path=tmp_path / "episode.txt")
    activity_calls: list[bool] = []

    def transcribe_with_activity(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, progress, speaker_turns
        assert activity is not None
        activity(ScanStarted(total_samples=16_000))
        activity(ScanAdvanced(processed_samples=8_000, total_samples=16_000))
        activity(VadSegmentReady(index=1, start_sample=0, sample_count=8_000))
        activity(DecodeStarted(index=1, start_sample=0, sample_count=8_000))
        activity(DecodeFinished(index=1, start_sample=0, sample_count=8_000))
        activity(LanguageReported(language="ru"))
        activity(WordCountUpdated(word_count=2))
        activity(ScanFinished(total_samples=16_000))
        activity(
            TranscriptionSummary(
                total_samples=16_000,
                voiced_samples=8_000,
                vad_segments=1,
                decoded_samples=8_000,
                decode_chunks=1,
                word_count=2,
                language="ru",
                transcript_segments=1,
            )
        )
        activity_calls.append(True)
        return _transcript()

    # When: debug mode is enabled.
    exit_code = run(
        [str(media), "--debug", "--model-dir", str(tmp_path)],
        _dependencies=replace(
            _fake_dependencies(tmp_path),
            normalize_media=lambda _path: FakePreparedAudio(
                path=prepared_path,
                sample_count=16_000,
            ),
            transcribe=transcribe_with_activity,
        ),
        _output_paths=lambda _input_path, _outdir, _name, _cwd: paths,
        _write_outputs=_discard_outputs,
        _cwd=tmp_path,
    )

    # Then: diagnostics are complete enough for reproduction but stdout is unchanged.
    captured = capsys.readouterr()
    assert exit_code == 0
    assert activity_calls == [True]
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert "debug configuration" in captured.err
    assert "debug ffmpeg argv=ffmpeg -nostdin" in captured.err
    assert f"debug normalized_wav={prepared_path}" in captured.err
    assert "debug model source=explicit" in captured.err
    assert "debug model asset=encoder path=" in captured.err
    assert "debug stage=normalize duration=" in captured.err
    assert "debug asr scan progress=50% audio=00:00:00.500/00:00:01.000" in captured.err
    assert "debug asr vad segment=1 audio=00:00:00.000+00:00:00.500" in captured.err
    assert "debug asr decode start chunk=1" in captured.err
    assert "debug asr decode done chunk=1" in captured.err
    assert "debug asr language reported=ru" in captured.err
    assert "debug asr words=2" in captured.err
    assert "debug asr summary vad_segments=1 decode_chunks=1 words=2" in captured.err


def test_debug_prints_traceback_for_unexpected_write_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a completed transcription whose output seam raises an unexpected exception.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    paths = OutputPaths(json_path=tmp_path / "episode.json", txt_path=tmp_path / "episode.txt")

    def broken_write(
        transcript: Transcript,
        paths: OutputPaths,
        *,
        timestamps: bool = False,
    ) -> None:
        del transcript, paths, timestamps
        raise KeyError("staging metadata missing")

    # When: debug mode handles the failure boundary.
    exit_code = run(
        [str(media), "--debug", "--model-dir", str(tmp_path)],
        _dependencies=_fake_dependencies(tmp_path),
        _output_paths=lambda _input_path, _outdir, _name, _cwd: paths,
        _write_outputs=broken_write,
        _cwd=tmp_path,
    )

    # Then: callers receive the normal runtime exit code plus debug context and traceback.
    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert "debug failure stage=write exception=KeyError" in captured.err
    assert "Traceback" in captured.err
    assert "KeyError: 'staging metadata missing'" in captured.err


def test_run_validates_input_and_output_before_bundle_acquisition(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: an unreadable media path and output/model seams that must not run.
    from sttx.cli import run

    media = tmp_path / "missing.mp4"

    def forbidden_paths(
        input_path: Path,
        outdir: Path | None,
        name: str | None,
        cwd: Path,
    ) -> OutputPaths:
        del input_path, outdir, name, cwd
        raise AssertionError("output paths must not be resolved for unreadable input")

    def forbidden_resolve(model_dir: Path | None) -> ModelBundle:
        del model_dir
        raise AssertionError("bundle acquisition must not run before input validation")

    # When: the runner sees the missing input.
    exit_code = run(
        [str(media), "--output-name", "episode"],
        _dependencies=replace(
            _fake_dependencies(tmp_path),
            resolve_bundle=forbidden_resolve,
        ),
        _output_paths=forbidden_paths,
        _cwd=tmp_path,
    )

    # Then: it exits as an environment failure without raw traceback output.
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "input is not a readable file" in captured.err
    assert "Traceback" not in captured.err


def test_invalid_output_names_exit_one_before_model_load(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: readable media and an invalid output stem.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")

    def forbidden_resolve(model_dir: Path | None) -> ModelBundle:
        del model_dir
        raise AssertionError("bundle acquisition must not run before output validation")

    # When: output validation fails.
    exit_code = run(
        [str(media), "--output-name", "bad.json"],
        _dependencies=replace(
            _fake_dependencies(tmp_path),
            resolve_bundle=forbidden_resolve,
        ),
        _cwd=tmp_path,
    )

    # Then: invalid output maps to the environment/configuration failure class.
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "invalid output path" in captured.err


def test_silence_warns_and_exits_zero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: transcription completes with no segments.
    from sttx.cli import run

    media = tmp_path / "silent.wav"
    media.write_bytes(b"media")
    paths = OutputPaths(json_path=tmp_path / "silent.json", txt_path=tmp_path / "silent.txt")
    writes: list[Transcript] = []

    def capture_write(
        transcript: Transcript,
        paths: OutputPaths,
        *,
        timestamps: bool = False,
    ) -> None:
        del paths
        assert timestamps is False
        writes.append(transcript)

    def transcribe_silence(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, progress, activity, speaker_turns
        return _transcript(text="")

    # When: the runner transcribes silence.
    exit_code = run(
        [str(media), "--model-dir", str(tmp_path)],
        _dependencies=replace(
            _fake_dependencies(tmp_path),
            transcribe=transcribe_silence,
        ),
        _output_paths=lambda _input_path, _outdir, _name, _cwd: paths,
        _write_outputs=capture_write,
        _cwd=tmp_path,
    )

    # Then: silence is a successful empty transcript with a warning on stderr.
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == f"{paths.json_path}\n{paths.txt_path}\n"
    assert "warning: no speech detected" in captured.err
    assert writes == [_transcript(text="")]


@pytest.mark.parametrize(
    "exception",
    [
        AudioEnvironmentError(Path("input.wav"), "ffmpeg is not available"),
        ModelEnvironmentError(Path("models"), "required file is missing"),
        OutputPathError(Path("bad"), "name must be one stem without suffix"),
    ],
)
def test_environment_error_table_exits_one(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exception: BaseException,
) -> None:
    # Given: a readable input and a seam raising a classified domain error.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")

    def raise_error(model_dir: Path | None) -> ModelBundle:
        del model_dir
        raise exception

    # When: the error reaches the CLI boundary.
    exit_code = run(
        [str(media), "--model-dir", str(tmp_path)],
        _dependencies=replace(_fake_dependencies(tmp_path), resolve_bundle=raise_error),
        _cwd=tmp_path,
    )

    # Then: it is rendered without a raw trace and with the documented code.
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert str(exception) in captured.err
    assert "Traceback" not in captured.err


def test_argparse_and_transcription_errors_exit_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: the production runner.
    from sttx.cli import run
    from sttx.asr import TranscriptionError

    # When: syntax is invalid.
    invalid_code = run([])

    # Then: argparse syntax maps to code 2.
    invalid = capsys.readouterr()
    assert invalid_code == 2
    assert invalid.out == ""
    assert "usage:" in invalid.err

    # Given: readable media and injected runtime failures.
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")

    def raise_transcription(
        _audio: FakePreparedAudio,
        *,
        recognizer: FakeRecognizer,
        vad: FakeVad,
        progress: Callable[[int, int], None] | None = None,
        activity: ActivityCallback | None = None,
        speaker_turns: Sequence[SpeakerTurn] | None = None,
    ) -> Transcript:
        del recognizer, vad, progress, activity, speaker_turns
        raise TranscriptionError("decode failed")

    def raise_recognizer(model_bundle: ModelBundle) -> FakeRecognizer:
        del model_bundle
        raise argparse.ArgumentTypeError("recognizer construction failed")

    def raise_vad(model_bundle: ModelBundle) -> FakeVad:
        del model_bundle
        raise argparse.ArgumentTypeError("VAD construction failed")

    # When: recognizer construction, VAD construction, and decoding fail.
    recognizer_code = run(
        [str(media), "--model-dir", str(tmp_path)],
        _dependencies=replace(
            _fake_dependencies(tmp_path),
            make_recognizer=raise_recognizer,
        ),
        _cwd=tmp_path,
    )
    vad_code = run(
        [str(media), "--model-dir", str(tmp_path)],
        _dependencies=replace(_fake_dependencies(tmp_path), make_vad=raise_vad),
        _cwd=tmp_path,
    )
    transcription_code = run(
        [str(media), "--model-dir", str(tmp_path)],
        _dependencies=replace(
            _fake_dependencies(tmp_path),
            transcribe=raise_transcription,
        ),
        _cwd=tmp_path,
    )

    # Then: each runtime user-facing failure maps to code 2 without stdout.
    runtime = capsys.readouterr()
    assert recognizer_code == 2
    assert vad_code == 2
    assert transcription_code == 2
    assert runtime.out == ""
    assert "Traceback" not in runtime.err


def test_output_failure_cleans_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a write failure on the second atomic replace through the CLI.
    from sttx.cli import run

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    outdir = tmp_path / "out"
    real_replace = os.replace
    calls: list[tuple[str, str]] = []

    def fail_second_replace(source: str, destination: str) -> None:
        calls.append((source, destination))
        if len(calls) == 2:
            raise OSError("injected replace failure")
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_second_replace)

    # When: real output writing fails after staging files are created.
    exit_code = run(
        [str(media), "--output-name", "episode", "--outdir", str(outdir), "--model-dir", str(tmp_path)],
        _dependencies=_fake_dependencies(tmp_path),
        _write_outputs=write_outputs,
        _cwd=tmp_path,
    )

    # Then: the CLI maps output filesystem failure to 1 and leaves no staging files.
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "failed to write output" in captured.err
    assert not list(outdir.glob(".episode.*.tmp"))


def test_main_delegates_to_system_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: a patched runner return code.
    import sttx.cli as cli

    monkeypatch.setattr(cli, "run", lambda argv=None: 17)

    # When/Then: main raises SystemExit with the runner result.
    with pytest.raises(SystemExit) as captured:
        cli.main()
    assert captured.value.code == 17
