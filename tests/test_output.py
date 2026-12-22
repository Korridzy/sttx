import json
import math
import os
from pathlib import Path

import pytest

from sttx.output import (
    OutputPathError,
    OutputPaths,
    OutputWriteError,
    Segment,
    Transcript,
    output_paths,
    speaker_label,
    write_outputs,
)


def russian_transcript() -> Transcript:
    return Transcript(
        language="ru",
        duration=12.345,
        segments=(
            Segment(id=0, start=0.004, end=1.234, text="  Привет\t\nмир  "),
            Segment(id=1, start=2.345, end=12.345, text="Финальная   фраза без точки"),
        ),
    )


def diarized_transcript() -> Transcript:
    return Transcript(
        language="en",
        duration=3.2,
        segments=(
            Segment(id=0, start=0.0, end=1.2, text="We can", speaker=0),
            Segment(id=1, start=1.3, end=1.5, text="да", speaker=1),
            Segment(id=2, start=1.6, end=3.2, text="continue.", speaker=0),
        ),
    )


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_json_keeps_joined_text_while_plain_txt_preserves_segment_blocks(
    tmp_path: Path,
) -> None:
    # Given: a transcript with whitespace noise and a trailing unpunctuated segment.
    paths = output_paths(
        Path("source.mp4"),
        outdir=tmp_path,
        name="joined",
        cwd=tmp_path / "cwd",
    )
    transcript = Transcript(
        language="ru",
        duration=3.0,
        segments=(
            Segment(id=0, start=0.0, end=1.0, text=" первая\tфраза "),
            Segment(id=1, start=1.0, end=2.0, text="   "),
            Segment(id=2, start=2.0, end=3.0, text="\nфинал без точки"),
        ),
    )

    # When: outputs are written.
    write_outputs(transcript, paths)

    # Then: JSON remains joined while TXT preserves normalized nonempty segments.
    assert read_json(paths.json_path)["text"] == "первая фраза финал без точки"
    assert paths.txt_path.read_text(encoding="utf-8") == "первая фраза\nфинал без точки"


def test_utf8_indented_schema(tmp_path: Path) -> None:
    # Given: a Cyrillic transcript and a hand-authored golden schema fixture.
    paths = output_paths(Path("voice.mp4"), outdir=tmp_path, name="schema", cwd=tmp_path)
    expected = json.loads(
        Path("tests/fixtures/output_transcript.json").read_text(encoding="utf-8")
    )

    # When: the transcript is serialized.
    write_outputs(russian_transcript(), paths)

    # Then: the JSON shape, UTF-8 text, indentation, and newline are deterministic.
    json_bytes = paths.json_path.read_bytes()
    assert json_bytes.endswith(b"\n")
    assert b"\\u041f" not in json_bytes
    assert b'  "task": "transcribe"' in json_bytes
    assert read_json(paths.json_path) == expected
    assert paths.txt_path.read_bytes().decode("utf-8") == (
        "Привет мир\nФинальная фраза без точки"
    )


@pytest.mark.parametrize("timestamps", [None, False])
def test_json_and_plain_txt_bytes_preserve_their_distinct_layouts(
    tmp_path: Path,
    timestamps: bool | None,
) -> None:
    # Given: the canonical transcript and stable JSON/TXT layouts.
    paths = output_paths(
        Path("voice.mp4"),
        outdir=tmp_path,
        name=f"compatible-{timestamps}",
        cwd=tmp_path,
    )
    expected_json = Path("tests/fixtures/output_transcript.json").read_bytes()
    expected_txt = "Привет мир\nФинальная фраза без точки".encode()

    # When: outputs are written through the default or explicit false mode.
    if timestamps is None:
        write_outputs(russian_transcript(), paths)
    else:
        write_outputs(russian_transcript(), paths, timestamps=timestamps)

    # Then: both files retain their exact public bytes.
    assert paths.json_path.read_bytes() == expected_json
    assert paths.txt_path.read_bytes() == expected_txt


def test_timestamped_txt_uses_normalized_nonempty_segments(tmp_path: Path) -> None:
    # Given: raw Cyrillic segment timings and a normalized-empty middle segment.
    transcript = Transcript(
        language="ru",
        duration=12.345,
        segments=(
            Segment(id=0, start=0.004, end=1.234, text="  Привет\t\nмир  "),
            Segment(id=1, start=1.234, end=2.345, text=" \t\n "),
            Segment(id=2, start=2.345, end=12.345, text="Финальная   фраза без точки"),
        ),
    )
    plain_paths = output_paths(Path("voice.mp4"), tmp_path, "plain", tmp_path)
    timestamp_paths = output_paths(Path("voice.mp4"), tmp_path, "timestamp", tmp_path)
    write_outputs(transcript, plain_paths)

    # When: the same transcript is written in timestamp mode.
    write_outputs(transcript, timestamp_paths, timestamps=True)

    # Then: TXT is exact UTF-8 without a trailing newline, while JSON is mode-independent.
    assert timestamp_paths.txt_path.read_bytes() == (
        "[00:00:00.004 --> 00:00:01.234] Привет мир\n"
        "[00:00:02.345 --> 00:00:12.345] Финальная фраза без точки"
    ).encode()
    assert plain_paths.txt_path.read_bytes() == (
        "Привет мир\nФинальная фраза без точки"
    ).encode()
    assert timestamp_paths.json_path.read_bytes() == plain_paths.json_path.read_bytes()
    assert read_json(timestamp_paths.json_path)["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.23, "text": "Привет мир"},
        {"id": 1, "start": 1.23, "end": 2.35, "text": ""},
        {"id": 2, "start": 2.35, "end": 12.35, "text": "Финальная фраза без точки"},
    ]


def test_timestamp_rounding_uses_raw_seconds(tmp_path: Path) -> None:
    # Given: carry, long-clock, nearest-even tie, and sub-millisecond raw timings.
    transcript = Transcript(
        language="auto",
        duration=4523.0067,
        segments=(
            Segment(id=0, start=0.0005, end=0.0015, text="ties"),
            Segment(
                id=1,
                start=math.nextafter(3599.9995, math.inf),
                end=4523.0067,
                text="long clock",
            ),
            Segment(id=2, start=1.2341, end=1.2344, text="equal clocks"),
        ),
    )
    paths = output_paths(Path("voice.mp4"), tmp_path, "rounding", tmp_path)

    # When: timestamped output is serialized from the raw segment floats.
    write_outputs(transcript, paths, timestamps=True)

    # Then: millisecond clocks follow round(seconds * 1000), independent of JSON precision.
    assert paths.txt_path.read_bytes() == (
        b"[00:00:00.000 --> 00:00:00.002] ties\n"
        b"[01:00:00.000 --> 01:15:23.007] long clock\n"
        b"[00:00:01.234 --> 00:00:01.234] equal clocks"
    )
    assert read_json(paths.json_path)["segments"] == [
        {"id": 0, "start": 0.0, "end": 0.0, "text": "ties"},
        {"id": 1, "start": 3600.0, "end": 4523.01, "text": "long clock"},
        {"id": 2, "start": 1.23, "end": 1.23, "text": "equal clocks"},
    ]


@pytest.mark.parametrize(
    "transcript",
    [
        Transcript(language="auto", duration=0.0, segments=()),
        Transcript(
            language="auto",
            duration=2.0,
            segments=(Segment(id=0, start=0.0, end=2.0, text=" \t\n "),),
        ),
    ],
)
def test_timestamped_silence_or_all_empty_writes_zero_txt_bytes(
    tmp_path: Path,
    transcript: Transcript,
) -> None:
    # Given: a silent or normalized-empty transcript.
    paths = output_paths(Path("voice.mp4"), tmp_path, "empty", tmp_path)

    # When: timestamped output is written.
    write_outputs(transcript, paths, timestamps=True)

    # Then: TXT is empty while JSON retains every source segment.
    assert paths.txt_path.read_bytes() == b""
    assert read_json(paths.json_path)["segments"] == [
        segment.to_dict() for segment in transcript.segments
    ]


@pytest.mark.parametrize(
    ("input_path", "outdir", "name", "cwd", "expected_json", "expected_txt"),
    [
        (
            Path("clip.mp4"),
            None,
            None,
            Path("/work"),
            Path("/work/transcriptions/clip.json"),
            Path("/work/transcriptions/clip.txt"),
        ),
        (
            Path("clip.mp4"),
            Path("nested/results"),
            None,
            Path("/work"),
            Path("/work/nested/results/clip.json"),
            Path("/work/nested/results/clip.txt"),
        ),
        (
            Path("archive.tar.mp4"),
            Path("/abs/results"),
            None,
            Path("/work"),
            Path("/abs/results/archive.tar.json"),
            Path("/abs/results/archive.tar.txt"),
        ),
        (
            Path("voice.mp4"),
            None,
            "episode.one",
            Path("/work"),
            Path("/work/transcriptions/episode.one.json"),
            Path("/work/transcriptions/episode.one.txt"),
        ),
    ],
)
def test_output_path_precedence_table(
    tmp_path: Path,
    input_path: Path,
    outdir: Path | None,
    name: str | None,
    cwd: Path,
    expected_json: Path,
    expected_txt: Path,
) -> None:
    # Given: absolute and relative path options rooted in the pytest temp tree.
    actual_cwd = tmp_path / cwd.relative_to("/")
    actual_outdir = tmp_path / outdir.relative_to("/") if outdir and outdir.is_absolute() else outdir
    actual_json = tmp_path / expected_json.relative_to("/")
    actual_txt = tmp_path / expected_txt.relative_to("/")

    # When: output paths are resolved.
    paths = output_paths(input_path, outdir=actual_outdir, name=name, cwd=actual_cwd)

    # Then: outdir/name precedence and suffix appending are exact.
    assert paths == OutputPaths(json_path=actual_json, txt_path=actual_txt)
    assert actual_json.parent.is_dir()


@pytest.mark.parametrize(
    "name",
    ["", ".", "..", "/absolute", "nested/name", "nested\\name", "ready.json", "ready.txt"],
)
def test_invalid_output_names(tmp_path: Path, name: str) -> None:
    # Given: a forbidden output stem class.
    # When/Then: path resolution rejects it as an output path error.
    with pytest.raises(OutputPathError):
        output_paths(Path("input.mp4"), outdir=tmp_path, name=name, cwd=tmp_path)

    # Given: an existing non-directory output component.
    blocker = tmp_path / "blocked"
    blocker.write_text("file", encoding="utf-8")

    # When/Then: recursive output directory creation rejects the component.
    with pytest.raises(OutputPathError):
        output_paths(Path("input.mp4"), outdir=blocker / "child", name=None, cwd=tmp_path)


def test_output_paths_and_overwrite(tmp_path: Path) -> None:
    # Given: nested output paths and stale final artifacts.
    paths = output_paths(Path("clip.mp4"), outdir=Path("a/b"), name=None, cwd=tmp_path)
    paths.json_path.write_text("stale json", encoding="utf-8")
    paths.txt_path.write_text("stale txt", encoding="utf-8")

    # When: outputs are written again.
    write_outputs(russian_transcript(), paths)

    # Then: both stale finals are overwritten and recursive parents exist.
    assert paths.json_path.parent == tmp_path / "a/b"
    assert paths.json_path.parent.is_dir()
    assert read_json(paths.json_path)["text"] == "Привет мир Финальная фраза без точки"
    assert paths.txt_path.read_text(encoding="utf-8") == "Привет мир\nФинальная фраза без точки"


@pytest.mark.parametrize("timestamps", [False, True])
def test_timestamp_staging_files_are_cleaned_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timestamps: bool,
) -> None:
    # Given: stale finals and an injected failure on the second atomic replace.
    paths = output_paths(Path("clip.mp4"), outdir=tmp_path, name="atomic", cwd=tmp_path)
    paths.json_path.write_text("stale json", encoding="utf-8")
    paths.txt_path.write_text("stale txt", encoding="utf-8")
    real_replace = os.replace
    calls: list[tuple[str, str]] = []

    def fail_second_replace(source: str, destination: str) -> None:
        calls.append((source, destination))
        if len(calls) == 2:
            raise OSError("injected replace failure")
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_second_replace)

    # When: the second final replacement fails.
    with pytest.raises(OutputWriteError):
        write_outputs(russian_transcript(), paths, timestamps=timestamps)

    # Then: staging siblings are removed and per-file atomicity is preserved.
    assert paths.json_path.read_text(encoding="utf-8") != "stale json"
    assert paths.txt_path.read_text(encoding="utf-8") == "stale txt"
    assert not list(tmp_path.glob(".atomic.*.tmp"))


def test_diarized_json_bytes_match_golden_fixture(tmp_path: Path) -> None:
    # Given: a diarized transcript and its golden bytes with a raw UTF-8 Cyrillic word.
    paths = output_paths(Path("talk.mp4"), outdir=tmp_path, name="diarized", cwd=tmp_path)
    expected_json = Path("tests/fixtures/output_transcript_diarized.json").read_bytes()
    assert "да".encode() in expected_json

    # When: the transcript is written.
    write_outputs(diarized_transcript(), paths)

    # Then: each segment object ends with its speaker label and the bytes match exactly.
    assert paths.json_path.read_bytes() == expected_json


def test_diarized_json_is_identical_with_and_without_timestamps(tmp_path: Path) -> None:
    # Given: one diarized transcript written in both TXT modes.
    plain_paths = output_paths(Path("talk.mp4"), tmp_path, "plain", tmp_path)
    timestamp_paths = output_paths(Path("talk.mp4"), tmp_path, "timestamp", tmp_path)

    # When: the plain and timestamp modes write their outputs.
    write_outputs(diarized_transcript(), plain_paths, timestamps=False)
    write_outputs(diarized_transcript(), timestamp_paths, timestamps=True)

    # Then: the timestamp flag cannot change the JSON bytes.
    assert timestamp_paths.json_path.read_bytes() == plain_paths.json_path.read_bytes()


@pytest.mark.parametrize(
    ("timestamps", "expected_txt"),
    [
        (False, "SPEAKER_00: We can\nSPEAKER_01: да\nSPEAKER_00: continue."),
        (
            True,
            (
                "[00:00:00.000 --> 00:00:01.200] SPEAKER_00: We can\n"
                "[00:00:01.300 --> 00:00:01.500] SPEAKER_01: да\n"
                "[00:00:01.600 --> 00:00:03.200] SPEAKER_00: continue."
            ),
        ),
    ],
)
def test_diarized_txt_prefixes_each_line_with_its_speaker_label(
    tmp_path: Path,
    timestamps: bool,
    expected_txt: str,
) -> None:
    # Given: a diarized transcript whose first speaker returns after the second.
    paths = output_paths(Path("talk.mp4"), tmp_path, f"txt-{timestamps}", tmp_path)

    # When: it is written in plain or timestamp mode.
    write_outputs(diarized_transcript(), paths, timestamps=timestamps)

    # Then: the label follows any timestamp and TXT has no trailing newline.
    assert paths.txt_path.read_bytes() == expected_txt.encode()


@pytest.mark.parametrize(
    ("timestamps", "expected_txt"),
    [
        (False, "SPEAKER_00: first\nSPEAKER_00: last"),
        (
            True,
            (
                "[00:00:00.000 --> 00:00:01.000] SPEAKER_00: first\n"
                "[00:00:02.000 --> 00:00:03.000] SPEAKER_00: last"
            ),
        ),
    ],
)
def test_diarized_segment_with_empty_normalized_text_yields_no_txt_line(
    tmp_path: Path,
    timestamps: bool,
    expected_txt: str,
) -> None:
    # Given: a labelled middle segment whose text normalizes to empty.
    transcript = Transcript(
        language="en",
        duration=3.0,
        segments=(
            Segment(id=0, start=0.0, end=1.0, text="first", speaker=0),
            Segment(id=1, start=1.0, end=2.0, text=" \t\n ", speaker=1),
            Segment(id=2, start=2.0, end=3.0, text="last", speaker=0),
        ),
    )
    paths = output_paths(Path("talk.mp4"), tmp_path, f"empty-{timestamps}", tmp_path)

    # When: the transcript is written.
    write_outputs(transcript, paths, timestamps=timestamps)

    # Then: TXT skips it without a bare label, while JSON keeps the labelled segment.
    assert paths.txt_path.read_bytes() == expected_txt.encode()
    assert read_json(paths.json_path)["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.0, "text": "first", "speaker": "SPEAKER_00"},
        {"id": 1, "start": 1.0, "end": 2.0, "text": "", "speaker": "SPEAKER_01"},
        {"id": 2, "start": 2.0, "end": 3.0, "text": "last", "speaker": "SPEAKER_00"},
    ]


@pytest.mark.parametrize(
    ("speaker", "expected"),
    [(0, "SPEAKER_00"), (7, "SPEAKER_07"), (99, "SPEAKER_99"), (100, "SPEAKER_100")],
)
def test_speaker_label_pads_to_two_digits_and_widens_past_ninety_nine(
    speaker: int,
    expected: str,
) -> None:
    # Given: raw speaker indexes around the padding boundary.
    # When/Then: the label is zero-padded to two digits and never truncated.
    assert speaker_label(speaker) == expected


def test_segment_json_gains_a_speaker_key_only_when_a_speaker_is_set() -> None:
    # Given: segments with no speaker and with the falsy speaker index zero.
    unlabelled = Segment(0, 0.0, 1.0, "x")
    first_speaker = Segment(0, 0.0, 1.0, "x", 0)

    # When/Then: the disabled path keeps the four keys and zero still adds the fifth.
    assert list(unlabelled.to_dict()) == ["id", "start", "end", "text"]
    assert list(first_speaker.to_dict()) == ["id", "start", "end", "text", "speaker"]
