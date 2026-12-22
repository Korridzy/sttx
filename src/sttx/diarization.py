from __future__ import annotations

import math
import multiprocessing
import os
import queue
import signal
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing.context import SpawnContext
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Literal, TypeAlias, assert_never

from sttx import asr, backend_contract
from sttx.asr import SpeakerTurn
from sttx.audio import SAMPLE_RATE, PreparedAudio
from sttx.backend_contract import SpeakerModel
from sttx.model import DiarizationAssets

DiarizationProgress: TypeAlias = Callable[[int, int], None]
Request: TypeAlias = tuple[str, int, str, str, SpeakerModel, int]
RawTurn: TypeAlias = tuple[float, float, int]
Message: TypeAlias = (
    tuple[Literal["progress"], int, int]
    | tuple[Literal["ok"], list[RawTurn]]
    | tuple[Literal["error"], str]
)
Worker: TypeAlias = Callable[["Queue[Message]", Request], None]


@dataclass(frozen=True, slots=True)
class DiarizationError(Exception):
    reason: str

    def __str__(self) -> str:
        return f"diarization failed: {self.reason}"


def _spawn_context() -> SpawnContext:
    return multiprocessing.get_context("spawn")


def validate_turns(raw: Sequence[RawTurn], duration: float) -> tuple[SpeakerTurn, ...]:
    turns: list[SpeakerTurn] = []
    for start, end, speaker in raw:
        if not math.isfinite(start) or not math.isfinite(end) or speaker < 0 or start >= end:
            raise DiarizationError("invalid speaker turn")
        left, right = max(0.0, start), min(duration, end)
        if left < right:
            turns.append(SpeakerTurn(left, right, speaker))
    return tuple(sorted(turns, key=lambda turn: (turn.start, turn.end, turn.speaker)))


class _ConfigValues(backend_contract.DiarizationSettings):
    threshold: float
    num_clusters: int


def _config_values(speaker_model: SpeakerModel, num_clusters: int) -> _ConfigValues:
    return {
        **backend_contract.DIARIZATION_SETTINGS,
        "threshold": backend_contract.DIARIZATION_CLUSTER_THRESHOLDS[speaker_model],
        "num_clusters": num_clusters,
    }


def _diarize_worker(messages: Queue[Message], request: Request) -> None:
    try:
        _ = signal.signal(signal.SIGINT, signal.SIG_DFL)
        _ = signal.signal(signal.SIGTERM, signal.SIG_DFL)
        with open(os.devnull, "wb") as sink:
            _ = os.dup2(sink.fileno(), 2)

        path, sample_count, segmentation, embedding, model, clusters = request
        samples = asr.read_samples(PreparedAudio(Path(path), sample_count))
        values = _config_values(model, clusters)

        import sherpa_onnx

        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=segmentation, window_shift_ratio=values["window_shift_ratio"],
                ),
                num_threads=values["num_threads"],
                debug=values["debug"],
                provider=values["provider"],
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=embedding,
                num_threads=values["num_threads"],
                debug=values["debug"],
                provider=values["provider"],
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=values["num_clusters"], threshold=values["threshold"],
            ),
            min_duration_on=values["min_duration_on"],
            min_duration_off=values["min_duration_off"],
        )
        if not config.validate():
            messages.put(("error", "invalid diarization configuration"))
            return
        diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
        if diarizer.sample_rate != SAMPLE_RATE:
            messages.put(("error", f"unexpected diarization sample rate: {diarizer.sample_rate}"))
            return

        def report(done: int, total: int) -> int:
            messages.put(("progress", done, total))
            return 0

        result = diarizer.process(samples, report)
        turns: list[RawTurn] = [
            (s.start, s.end, int(s.speaker)) for s in result.sort_by_start_time()
        ]
        messages.put(("ok", turns))
    except Exception as error:  # noqa: BROAD_EXCEPT_OK
        messages.put(("error", f"{type(error).__name__}: {error}"))


def diarize(
    audio: PreparedAudio,
    assets: DiarizationAssets,
    *,
    num_speakers: int | None = None,
    progress: DiarizationProgress | None = None,
    _worker: Worker = _diarize_worker,
) -> tuple[SpeakerTurn, ...]:
    request: Request = (
        str(audio.path), audio.sample_count, str(assets.segmentation),
        str(assets.embedding), assets.speaker_model,
        num_speakers if num_speakers is not None else -1,
    )
    context = _spawn_context()
    messages: Queue[Message] = context.Queue()
    process = context.Process(target=_worker, args=(messages, request))
    try:
        process.start()
        while True:
            alive = process.is_alive()
            try:
                message = messages.get(timeout=0.1) if alive else messages.get_nowait()
            except queue.Empty as error:
                if alive:
                    continue
                raise DiarizationError(
                    f"worker exited {process.exitcode}; "
                    "the diarization model files may be the wrong kind or corrupt"
                ) from error
            match message:
                case ("progress", done, total):
                    if progress is not None:
                        progress(done, total)
                case ("ok", turns):
                    process.join(timeout=5)
                    return validate_turns(turns, audio.duration)
                case ("error", reason):
                    raise DiarizationError(reason)
                case _ as unreachable:
                    assert_never(unreachable)
    finally:
        try:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            if process.is_alive():
                raise DiarizationError("worker did not stop")
        finally:
            messages.close()
