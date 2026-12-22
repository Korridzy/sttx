from __future__ import annotations

import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from sttx.asr import (
    SpeakerTurn,
    TranscriptionError,
    WordEvent,
    _sentence_segments,
    assign_speakers,
    transcribe,
)
from sttx.audio import PreparedAudio
from sttx.output import Segment, Transcript, TranscriptJson

SAMPLE_RATE = 16_000
MAX_CHUNK_SAMPLES = 480_000
FloatSamples: TypeAlias = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class FakeResult:
    text: str
    tokens: tuple[str, ...]
    timestamps: tuple[float, ...]
    durations: tuple[float, ...] = ()
    lang: str = ""


@dataclass(frozen=True, slots=True)
class FakeVadSegment:
    start: int
    samples: FloatSamples


@dataclass(slots=True)  # noqa: MUTABLE_OK
class FakeVad:
    pending: list[FakeVadSegment]
    fed_sizes: list[int] = field(default_factory=list)
    flushed: bool = False
    ready: list[FakeVadSegment] = field(default_factory=list)

    def accept_waveform(self, samples: FloatSamples) -> None:
        self.fed_sizes.append(len(samples))

    def flush(self) -> None:
        self.flushed = True
        self.ready.extend(self.pending)

    def empty(self) -> bool:
        return not self.ready

    @property
    def front(self) -> FakeVadSegment:
        return self.ready[0]

    def pop(self) -> None:
        self.ready.pop(0)


@dataclass(slots=True)  # noqa: MUTABLE_OK
class FakeStream:
    samples: FloatSamples | None = None
    _result: FakeResult | None = None

    def accept_waveform(self, sample_rate: int, samples: FloatSamples) -> None:
        assert sample_rate == SAMPLE_RATE
        self.samples = samples

    @property
    def result(self) -> FakeResult:
        assert self._result is not None
        return self._result

    @result.setter
    def result(self, value: FakeResult) -> None:
        self._result = value


@dataclass(slots=True)  # noqa: MUTABLE_OK
class FakeRecognizer:
    results: list[FakeResult]
    chunk_lengths: list[int] = field(default_factory=list)

    def create_stream(self) -> FakeStream:
        return FakeStream()

    def decode_stream(self, stream: FakeStream) -> None:
        assert stream.samples is not None
        self.chunk_lengths.append(len(stream.samples))
        stream.result = self.results.pop(0)


def _prepared_wav(tmp_path: Path, sample_count: int) -> PreparedAudio:
    path = tmp_path / "prepared.wav"
    samples = np.zeros(sample_count, dtype=np.int16)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(samples.tobytes())
    return PreparedAudio(path=path, sample_count=sample_count)


def _segment(start: int, sample_count: int) -> FakeVadSegment:
    return FakeVadSegment(
        start=start,
        samples=np.zeros(sample_count, dtype=np.float32),
    )


def _run(
    tmp_path: Path,
    *,
    sample_count: int,
    segments: Sequence[FakeVadSegment],
    results: Sequence[FakeResult],
) -> tuple[FakeVad, FakeRecognizer, TranscriptJson]:
    vad = FakeVad(pending=list(segments))
    recognizer = FakeRecognizer(results=list(results))
    transcript = transcribe(
        _prepared_wav(tmp_path, sample_count),
        recognizer=recognizer,
        vad=vad,
    )
    return vad, recognizer, transcript.to_dict()


def test_leading_and_sentencepiece_tokens_become_timed_words(tmp_path: Path) -> None:
    result = FakeResult(
        text="piece world.",
        tokens=("p", "iece", "▁wor", "ld", "."),
        timestamps=(0.0, 0.1, 0.5, 0.7, 0.9),
        durations=(0.1, 0.4, 0.2, 0.2, 0.1),
    )

    _, _, payload = _run(
        tmp_path,
        sample_count=16_000,
        segments=(_segment(0, 16_000),),
        results=(result,),
    )

    assert payload["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.0, "text": "piece world."}
    ]


def test_sentence_boundaries_trailing_words_orphan_punctuation_and_empty_marker(tmp_path: Path) -> None:
    first = FakeResult(
        text="One.",
        tokens=(" One", "."),
        timestamps=(0.0, 0.2),
        durations=(0.2, 0.3),
    )
    punctuation = FakeResult(".", (".",), (0.0,), durations=(0.1,))
    trailing = FakeResult(
        text="Two trailing",
        tokens=(" Two", "▁", "trailing"),
        timestamps=(0.0, 0.3, 0.4),
        durations=(0.3, 0.1, 0.1),
    )

    _, _, payload = _run(
        tmp_path,
        sample_count=24_000,
        segments=(
            _segment(0, 8_000),
            _segment(8_000, 8_000),
            _segment(16_000, 8_000),
        ),
        results=(first, punctuation, trailing),
    )

    assert payload["segments"] == [
        {"id": 0, "start": 0.0, "end": 0.6, "text": "One.."},
        {"id": 1, "start": 1.0, "end": 1.5, "text": "Two trailing"},
    ]


def test_vad_flush_emits_final_speech(tmp_path: Path) -> None:
    vad, recognizer, payload = _run(
        tmp_path,
        sample_count=800,
        segments=(_segment(0, 800),),
        results=(
            FakeResult(
                text="Final",
                tokens=(" Final",),
                timestamps=(0.0,),
            ),
        ),
    )

    assert vad.flushed is True
    assert recognizer.chunk_lengths == [800]
    assert payload["text"] == "Final"


def test_transcribe_reports_processed_audio_position(tmp_path: Path) -> None:
    progress: list[tuple[int, int]] = []

    transcribe(
        _prepared_wav(tmp_path, 1_024),
        recognizer=FakeRecognizer(results=[]),
        vad=FakeVad(pending=[]),
        progress=lambda processed, total: progress.append((processed, total)),
    )

    assert progress == [(512, 1_024), (1_024, 1_024)]


def test_transcribe_reports_activity_events(tmp_path: Path) -> None:
    # Given: one voiced VAD segment with a reported language and word.
    from sttx.asr_events import (
        AsrActivity,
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

    events: list[AsrActivity] = []

    # When: the decoder receives an activity callback.
    transcribe(
        _prepared_wav(tmp_path, 1_024),
        recognizer=FakeRecognizer(
            results=[FakeResult("Hello", (" Hello",), (0.0,), lang="en")]
        ),
        vad=FakeVad(pending=[_segment(0, 512)]),
        activity=events.append,
    )

    # Then: all ASR lifecycle boundaries are surfaced in source order.
    assert [type(event) for event in events] == [
        ScanStarted,
        ScanAdvanced,
        ScanAdvanced,
        VadSegmentReady,
        DecodeStarted,
        DecodeFinished,
        LanguageReported,
        WordCountUpdated,
        ScanFinished,
        TranscriptionSummary,
    ]
    summary = events[-1]
    assert isinstance(summary, TranscriptionSummary)
    assert summary.word_count == 1
    assert summary.language == "en"


def test_vad_windows_never_exceed_30_seconds(tmp_path: Path) -> None:
    vad, recognizer, _ = _run(
        tmp_path,
        sample_count=MAX_CHUNK_SAMPLES + 17,
        segments=(_segment(0, MAX_CHUNK_SAMPLES + 17),),
        results=(
            FakeResult("First", (" First",), (0.0,)),
            FakeResult("Second", (" Second",), (0.0,)),
        ),
    )

    assert max(vad.fed_sizes) <= 512
    assert recognizer.chunk_lengths == [MAX_CHUNK_SAMPLES, 17]


def test_hard_split_offsets_include_subchunk_start(tmp_path: Path) -> None:
    vad_start = 8_000
    _, _, payload = _run(
        tmp_path,
        sample_count=vad_start + MAX_CHUNK_SAMPLES + 16_000,
        segments=(_segment(vad_start, MAX_CHUNK_SAMPLES + 16_000),),
        results=(
            FakeResult("First.", (" First", "."), (0.0, 29.0)),
            FakeResult("Second.", (" Second", "."), (0.0, 0.5)),
        ),
    )

    assert payload["segments"][1]["start"] == 30.5


def test_global_offsets_are_monotonic(tmp_path: Path) -> None:
    _, _, payload = _run(
        tmp_path,
        sample_count=48_000,
        segments=(_segment(0, 16_000), _segment(32_000, 16_000)),
        results=(
            FakeResult("Early.", (" Early", "."), (0.0, 0.8)),
            FakeResult("Late.", (" Late", "."), (0.0, 0.8)),
        ),
    )

    segments = payload["segments"]
    assert segments[0]["end"] <= segments[1]["start"]
    assert segments[1]["end"] <= payload["duration"]


def test_silence_is_empty_success(tmp_path: Path) -> None:
    _, recognizer, payload = _run(
        tmp_path,
        sample_count=16_000,
        segments=(),
        results=(),
    )

    assert recognizer.chunk_lengths == []
    assert payload == {
        "task": "transcribe",
        "language": "auto",
        "duration": 1.0,
        "text": "",
        "segments": [],
    }


def test_language_falls_back_to_auto(tmp_path: Path) -> None:
    _, _, payload = _run(
        tmp_path,
        sample_count=16_000,
        segments=(_segment(0, 8_000),),
        results=(FakeResult("Text", (" Text",), (0.0,), lang=""),),
    )

    assert payload["language"] == "auto"


def test_first_reported_language_is_used(tmp_path: Path) -> None:
    _, _, payload = _run(
        tmp_path,
        sample_count=16_000,
        segments=(_segment(0, 8_000),),
        results=(FakeResult("Text", (" Text",), (0.0,), lang=" en "),),
    )

    assert payload["language"] == "en"


def test_control_only_result_is_empty(tmp_path: Path) -> None:
    _, _, payload = _run(
        tmp_path,
        sample_count=16_000,
        segments=(_segment(0, 8_000),),
        results=(
            FakeResult("", ("", "<blk>", "</s>"), (0.0, 0.1, 0.2)),
        ),
    )

    assert payload["segments"] == []


@pytest.mark.parametrize(
    "result",
    [
        FakeResult("Bad", (" Bad",), (-0.1,)),
        FakeResult("Bad timing", (" Bad", " timing"), (0.4, 0.2)),
        FakeResult("Bad", (" Bad",), (0.0,), durations=(-0.1,)),
        FakeResult("Bad", (" Bad",), (1.081,), durations=(0.1,)),
        FakeResult("Bad", (" Bad",), (0.0,), durations=(5.0,)),
        FakeResult("Mismatch", (" Mis", "match"), (0.0,)),
        FakeResult("Mismatch", (" Mismatch",), (0.0,), durations=(0.1, 0.2)),
    ],
)
def test_invalid_timing_is_transcription_error(
    tmp_path: Path,
    result: FakeResult,
) -> None:
    with pytest.raises(TranscriptionError):
        _run(
            tmp_path,
            sample_count=16_000,
            segments=(_segment(0, 16_000),),
            results=(result,),
        )


def test_frame_overhang_is_clamped_to_the_chunk(tmp_path: Path) -> None:
    """Parakeet TDT times tokens on a 0.08 s frame grid, so the frame covering a
    chunk's final samples ends past the chunk. Observed on a real recording at
    audio position 02:20:22.054: a 27 232-sample chunk (1.702 s) whose last token
    started at 1.68 s and ran one frame to 1.76 s.
    """
    overhanging = FakeResult(
        text="s",
        tokens=(" s",),
        timestamps=(1.68,),
        durations=(0.08,),
    )

    _, _, payload = _run(
        tmp_path,
        sample_count=27_232,
        segments=(_segment(0, 27_232),),
        results=(overhanging,),
    )

    assert payload["segments"] == [
        {"id": 0, "start": 1.68, "end": 1.7, "text": "s"}
    ]


def test_start_past_the_chunk_is_clamped_not_inverted(tmp_path: Path) -> None:
    """Defensive, not observed: the bundled model cannot produce this.

    Frame-grid starts satisfy floor(chunk_duration / frame) * frame <=
    chunk_duration for any subsampling factor, so a start beyond the chunk end
    needs a padded encoder or a different model. This pins the clamp for that
    case -- it is why _valid_starts carries one frame of headroom -- and must
    not be read as evidence about how Parakeet behaves.
    """
    starts_past_the_chunk = FakeResult(
        text="tail",
        tokens=(" tail",),
        timestamps=(1.04,),
        durations=(0.08,),
    )

    _, _, payload = _run(
        tmp_path,
        sample_count=16_000,
        segments=(_segment(0, 16_000),),
        results=(starts_past_the_chunk,),
    )

    assert payload["segments"] == [
        {"id": 0, "start": 1.0, "end": 1.0, "text": "tail"}
    ]


def test_zero_duration_token_keeps_its_text(tmp_path: Path) -> None:
    """A zero-length span is correct output, not a defect to tidy away.

    The model emits 0.00 durations natively, so dropping such a word to avoid
    an empty span would delete transcript text -- a worse fault than the span.
    """
    zero_duration = FakeResult(
        text="hi",
        tokens=(" hi",),
        timestamps=(0.5,),
        durations=(0.0,),
    )

    _, _, payload = _run(
        tmp_path,
        sample_count=16_000,
        segments=(_segment(0, 16_000),),
        results=(zero_duration,),
    )

    assert payload["segments"] == [
        {"id": 0, "start": 0.5, "end": 0.5, "text": "hi"}
    ]


def test_overhang_between_one_frame_and_the_overhang_bound_is_clamped(
    tmp_path: Path,
) -> None:
    """The band between ENCODER_FRAME and MAX_TOKEN_OVERHANG must clamp, not
    raise. This is what stops the two constants being collapsed into one.
    """
    overlong = FakeResult("wide", (" wide",), (0.0,), durations=(1.5,))

    _, _, payload = _run(
        tmp_path,
        sample_count=16_000,
        segments=(_segment(0, 16_000),),
        results=(overlong,),
    )

    assert payload["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.0, "text": "wide"}
    ]


def test_overhang_without_durations_is_clamped(tmp_path: Path) -> None:
    """With no durations the last end is chunk_duration, which sits BELOW a
    final timestamp that reaches into the closing frame. Clamping both sides is
    what keeps that from inverting.
    """
    no_durations = FakeResult("a b", (" a", " b"), (0.5, 1.05))

    _, _, payload = _run(
        tmp_path,
        sample_count=16_000,
        segments=(_segment(0, 16_000),),
        results=(no_durations,),
    )

    assert payload["segments"] == [
        {"id": 0, "start": 0.5, "end": 1.0, "text": "a b"}
    ]


def test_overhanging_chunk_stays_ordered_against_the_next_chunk(tmp_path: Path) -> None:
    """The case that would move the failure from _word_events to
    _append_monotonic: chunk one's last token runs a frame past its chunk, and
    chunk two then starts at its own first frame.
    """
    overhanging = FakeResult("a", (" a",), (1.68,), durations=(0.08,))
    follows = FakeResult("b", (" b",), (0.0,), durations=(0.08,))

    _, _, payload = _run(
        tmp_path,
        sample_count=27_232 + 16_000,
        segments=(_segment(0, 27_232), _segment(27_232, 16_000)),
        results=(overhanging, follows),
    )

    assert payload["segments"] == [
        {"id": 0, "start": 1.68, "end": 1.78, "text": "a b"}
    ]


def test_longest_overhang_at_the_end_of_the_wav(tmp_path: Path) -> None:
    """A full four-frame duration on the file's last token must not trip the
    wav_duration cap in _append_monotonic.
    """
    overhanging = FakeResult("z", (" z",), (1.68,), durations=(0.32,))

    _, _, payload = _run(
        tmp_path,
        sample_count=27_232,
        segments=(_segment(0, 27_232),),
        results=(overhanging,),
    )

    assert payload["segments"] == [
        {"id": 0, "start": 1.68, "end": 1.7, "text": "z"}
    ]


SpeakerCase: TypeAlias = tuple[
    tuple[SpeakerTurn, ...],
    tuple[WordEvent, ...],
    tuple[tuple[int, str], ...],
]


def _turn(speaker: int, start: float, end: float) -> SpeakerTurn:
    return SpeakerTurn(start=start, end=end, speaker=speaker)


def _word(text: str, start: float, end: float) -> WordEvent:
    return WordEvent(text, start, end)


SPEAKER_CASES: dict[str, SpeakerCase] = {
    "T2": (
        (_turn(9, 0, 0.5), _turn(2, 0.5, 1), _turn(9, 1, 2)),
        (
            _word("I", 0, 0.25),
            _word("uh", 0.625, 0.75),
            _word("see.", 1.125, 1.5),
            _word("Now?", 1.5, 1.875),
        ),
        ((0, "I"), (1, "uh"), (0, "see."), (0, "Now?")),
    ),
    # Equal coverage on "tie"; only raw 2's turn holds the midpoint 1.0.
    "T3": (
        (_turn(9, 0, 1), _turn(2, 1, 2), _turn(9, 2, 3)),
        (_word("tie", 0.75, 1.25), _word("more", 1.875, 2.5)),
        ((0, "tie"), (1, "more")),
    ),
    # Equal coverage and midpoint on "both", equal earliest starts: smaller raw id.
    "T4": (
        (_turn(9, 0, 2), _turn(2, 0, 3)),
        (_word("both", 1.25, 1.5), _word("right", 1.75, 2.25)),
        ((0, "both right"),),
    ),
    # Union coverage: raw 2 wins x with .875 over .75, raw 9 wins y with .75
    # over .5. Summing raw intervals would give raw 9 1.125 on x instead.
    "T5": (
        (
            _turn(9, 0, 0.5),
            _turn(9, 0.125, 0.5),
            _turn(9, 0.75, 1.375),
            _turn(9, 1.625, 2),
            _turn(2, 0.125, 1),
            _turn(2, 1.25, 1.75),
        ),
        (_word("x", 0, 1), _word("y", 1, 2)),
        ((0, "x"), (1, "y")),
    ),
    # Uncovered words take the nearest turn; "gap" ties and the earlier turn wins.
    "T6": (
        (_turn(9, 1, 2), _turn(2, 3, 4)),
        (
            _word("pre", 0, 1),
            _word("first", 1.25, 1.5),
            _word("gap", 2, 3),
            _word("second", 3.25, 3.5),
            _word("post", 4, 4.25),
        ),
        ((0, "pre first gap"), (1, "second post")),
    ),
    "T7": (
        (_turn(9, 0, 1), _turn(2, 1, 2)),
        (
            _word("a", 0.5, 1),
            _word("go", 1, 1),
            _word("go", 1, 1),
            _word("now", 1, 2),
            _word("end", 2, 2),
        ),
        ((0, "a"), (1, "go go now end")),
    ),
    "T8": (
        (),
        (_word("a", 0, 0.25), _word("b?", 0.25, 0.5), _word("c", 0.5, 0.75)),
        ((0, "a b?"), (0, "c")),
    ),
    "T9": (
        (_turn(9, 0, 2),),
        (
            _word("One..", 0, 0.6),
            _word("Two", 1, 1.3),
            _word("trailing", 1.4, 1.5),
        ),
        ((0, "One.."), (0, "Two trailing")),
    ),
}

T1_TURNS = (_turn(9, 35, 36), _turn(2, 33, 34), _turn(9, 1, 32))
T1_WORDS = (
    _word("We", 30.5, 30.75),
    _word("can", 31.125, 31.375),
    _word("yes", 33.25, 33.375),
    _word("go.", 35.25, 35.5),
)


def _labelled(segments: Sequence[Segment]) -> tuple[tuple[int | None, str], ...]:
    return tuple((segment.speaker, segment.text) for segment in segments)


def _assert_partition(
    words: Sequence[WordEvent],
    labels: Sequence[int | None],
    segments: Sequence[Segment],
) -> None:
    assert len(labels) == len(words)
    assert [segment.id for segment in segments] == list(range(len(segments)))
    first_seen = list(dict.fromkeys(label for label in labels if label is not None))
    assert first_seen == list(range(len(first_seen)))
    position = 0
    for segment in segments:
        count = len(segment.text.split(" "))
        members = words[position : position + count]
        assert segment.text == " ".join(word.text for word in members)
        assert (segment.start, segment.end) == (members[0].start, members[-1].end)
        assert set(labels[position : position + count]) == {segment.speaker}
        position += count
    assert position == len(words)


def _diarized_segments(
    turns: Sequence[SpeakerTurn],
    words: Sequence[WordEvent],
) -> tuple[Segment, ...]:
    labels = assign_speakers(words, turns)
    segments = _sentence_segments(list(words), labels)
    _assert_partition(words, labels, segments)
    return segments


def _t1_transcribe(
    prepared: PreparedAudio,
    speaker_turns: Sequence[SpeakerTurn] | None,
) -> tuple[FakeRecognizer, Transcript]:
    recognizer = FakeRecognizer(
        results=[
            FakeResult("We", (" We",), (29.5,), durations=(0.25,)),
            FakeResult("can", (" can",), (0.125,), durations=(0.25,)),
            FakeResult("yes", (" yes",), (0.25,), durations=(0.125,)),
            FakeResult("go.", (" go", "."), (0.25, 0.375), durations=(0.125, 0.125)),
        ]
    )
    vad = FakeVad(
        pending=[
            _segment(16_000, 496_000),
            _segment(528_000, 16_000),
            _segment(560_000, 16_000),
        ]
    )
    transcript = transcribe(
        prepared,
        recognizer=recognizer,
        vad=vad,
        speaker_turns=speaker_turns,
    )
    return recognizer, transcript


def test_speakers_follow_words_across_vad_segments_and_decode_chunks(
    tmp_path: Path,
) -> None:
    # T1 through transcribe; every order of its turns (T11) gives the same result.
    prepared = _prepared_wav(tmp_path, 592_000)

    for order in permutations(T1_TURNS):
        recognizer, transcript = _t1_transcribe(prepared, order)

        assert recognizer.chunk_lengths == [480_000, 16_000, 16_000, 16_000]
        assert _labelled(transcript.segments) == ((0, "We can"), (1, "yes"), (0, "go."))
        _assert_partition(T1_WORDS, assign_speakers(T1_WORDS, order), transcript.segments)


@pytest.mark.parametrize("case", sorted(SPEAKER_CASES))
def test_speaker_cases_label_words_and_split_segments(case: str) -> None:
    turns, words, expected = SPEAKER_CASES[case]

    assert _labelled(_diarized_segments(turns, words)) == expected


@pytest.mark.parametrize("case", ["T2", "T3", "T4", "T5", "T6", "T7"])
def test_turn_order_never_changes_the_attribution(case: str) -> None:
    turns, words, expected = SPEAKER_CASES[case]

    for order in permutations(turns):
        assert _labelled(_diarized_segments(order, words)) == expected


def test_no_words_get_no_labels_and_silence_with_turns_stays_empty(
    tmp_path: Path,
) -> None:
    # T10
    turns = (_turn(9, 0, 1), _turn(2, 1, 2))

    transcript = transcribe(
        _prepared_wav(tmp_path, 32_000),
        recognizer=FakeRecognizer(results=[]),
        vad=FakeVad(pending=[]),
        speaker_turns=turns,
    )

    assert assign_speakers((), turns) == ()
    assert transcript.segments == ()


def test_without_speaker_turns_segments_stay_unlabelled(tmp_path: Path) -> None:
    # T12
    _, transcript = _t1_transcribe(_prepared_wav(tmp_path, 592_000), None)
    words = SPEAKER_CASES["T2"][1]

    assert transcript.segments == (Segment(0, 30.5, 35.5, "We can yes go."),)
    assert all(segment.speaker is None for segment in transcript.segments)
    assert "speaker" not in transcript.to_dict()["segments"][0]
    assert _sentence_segments(list(words)) == (
        Segment(0, 0.0, 1.5, "I uh see."),
        Segment(1, 1.5, 1.875, "Now?"),
    )


def test_labels_one_short_of_the_words_raise_value_error() -> None:
    words = SPEAKER_CASES["T2"][1]

    with pytest.raises(ValueError):
        _ = _sentence_segments(list(words), (0, 1, 0))
