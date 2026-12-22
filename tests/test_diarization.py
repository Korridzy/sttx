from __future__ import annotations

import multiprocessing
import os
import signal
import wave
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Final

import pytest

from sttx import diarization as d
from sttx.asr import SpeakerTurn
from sttx.audio import PreparedAudio
from sttx.model import DiarizationAssets

ASSETS: Final = DiarizationAssets(Path("seg"), Path("emb"), "titanet-small")


def _burst(messages: Queue[d.Message], request: d.Request) -> None:
    _ = Path(request[0]).write_text(str(os.getpid()))
    for done in range(1, 4):
        messages.put(("progress", done, 3))
    messages.put(("ok", [(1, 3, 0), (-1, 1, 7)]))


def _clusters(messages: Queue[d.Message], request: d.Request) -> None:
    messages.put(("progress", request[-1], 1))
    messages.put(("ok", []))


def _error(messages: Queue[d.Message], request: d.Request) -> None:
    messages.put(("error", "bad segmentation"))


def _crash(messages: Queue[d.Message], request: d.Request) -> None:
    _ = Path(request[0]).write_text(str(os.getpid()))
    os._exit(255)


def _block(messages: Queue[d.Message], request: d.Request) -> None:
    _ = Path(request[0]).write_text(str(os.getpid()))
    messages.put(("progress", 1, 2))
    _ = signal.alarm(30)
    signal.pause()


def _key_error(messages: Queue[d.Message], request: d.Request) -> None:
    def fail(audio: PreparedAudio) -> None:
        raise KeyError("x")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("sttx.asr.read_samples", fail)
        d._diarize_worker(messages, request)


def test_drains_progress_and_validated_turns_after_exit(tmp_path: Path) -> None:
    audio = PreparedAudio(tmp_path / "pid", 32000)
    events: list[tuple[int, int]] = []

    def record(done: int, total: int) -> None:
        events.append((done, total))
        if done == 1:
            pid = int(audio.path.read_text())
            for child in multiprocessing.active_children():
                if child.pid == pid:
                    child.join(timeout=10)
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)

    turns = d.diarize(audio, ASSETS, progress=record, _worker=_burst)

    assert events == [(1, 3), (2, 3), (3, 3)]
    assert turns == (SpeakerTurn(0, 1, 7), SpeakerTurn(1, 2, 0))


@pytest.mark.parametrize("count, expected", [(None, -1), (3, 3)])
def test_cluster_request(count: int | None, expected: int) -> None:
    seen: list[int] = []
    turns = d.diarize(
        PreparedAudio(Path("audio"), 16000), ASSETS, num_speakers=count,
        progress=lambda done, total: seen.append(done), _worker=_clusters,
    )
    assert seen == [expected]
    assert turns == ()


@pytest.mark.parametrize(
    "worker, reason", [(_error, "bad segmentation"), (_key_error, "KeyError: 'x'")],
)
def test_reports_worker_errors(worker: d.Worker, reason: str) -> None:
    with pytest.raises(d.DiarizationError) as exc:
        _ = d.diarize(PreparedAudio(Path("audio"), 1), ASSETS, _worker=worker)
    assert str(exc.value) == f"diarization failed: {reason}"


def test_rejects_changed_sample_count_before_inference(tmp_path: Path) -> None:
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0")
    with pytest.raises(d.DiarizationError, match="sample count changed: 1 != 2"):
        _ = d.diarize(PreparedAudio(path, 2), ASSETS)


def test_native_exit_is_reported_and_reaped(tmp_path: Path) -> None:
    audio = PreparedAudio(tmp_path / "pid", 1)
    with pytest.raises(d.DiarizationError, match="255.*wrong kind or corrupt"):
        _ = d.diarize(audio, ASSETS, _worker=_crash)
    with pytest.raises(ProcessLookupError):
        os.kill(int(audio.path.read_text()), 0)


def test_callback_cancellation_reaps_worker(tmp_path: Path) -> None:
    audio = PreparedAudio(tmp_path / "pid", 1)

    def cancel(done: int, total: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _ = d.diarize(audio, ASSETS, progress=cancel, _worker=_block)
    with pytest.raises(ProcessLookupError):
        os.kill(int(audio.path.read_text()), 0)


def test_unstoppable_worker_reports_cleanup_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    actions: list[str | float] = []

    class StuckWorker:
        def start(self) -> None:
            pass

        def is_alive(self) -> bool:
            return True

        def terminate(self) -> None:
            actions.append("terminate")

        def kill(self) -> None:
            actions.append("kill")

        def join(self, timeout: float) -> None:
            actions.append(timeout)

    class Messages:
        def get(self, timeout: float) -> d.Message:
            return ("error", "failed")

        def close(self) -> None:
            actions.append("close")

    class Context:
        def Queue(self) -> Messages:
            return Messages()

        def Process(self, *, target: d.Worker, args: tuple[Messages, d.Request]) -> StuckWorker:
            return StuckWorker()

    monkeypatch.setattr(d, "_spawn_context", Context)

    with pytest.raises(d.DiarizationError, match="worker did not stop"):
        _ = d.diarize(PreparedAudio(Path("audio"), 1), ASSETS)

    assert actions == ["terminate", 5, "kill", 5, "close"]


@pytest.mark.parametrize("turn", [
    (float("nan"), 1, 0), (0, float("nan"), 0), (float("-inf"), 1, 0),
    (0, float("inf"), 0), (0, 1, -1), (1, 1, 0), (2, 1, 0),
])
def test_invalid_turns_fail_before_clipping(turn: tuple[float, float, int]) -> None:
    with pytest.raises(d.DiarizationError, match="invalid speaker turn"):
        _ = d.validate_turns([turn], 1)


def test_clipping_drops_empty_turns_and_sorts_ties() -> None:
    raw = [(-1, 0, 1), (0, 3, 2), (-2, 1, 4), (0, 1, 3), (2, 4, 5)]
    assert d.validate_turns(raw, 2) == (
        SpeakerTurn(0, 1, 3), SpeakerTurn(0, 1, 4), SpeakerTurn(0, 2, 2),
    )


def test_model_specific_clustering() -> None:
    assert d._config_values("titanet-small", -1)["threshold"] == 0.8
    values = d._config_values("eres2net-base", 4)
    assert values["threshold"] == 0.7
    assert values["num_clusters"] == 4
