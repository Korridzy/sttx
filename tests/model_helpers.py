from __future__ import annotations

import hashlib
import importlib
import os
import signal
from collections.abc import Callable, Sequence
from multiprocessing.queues import Queue
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from sttx.backend_contract import (
    DIARIZATION_EMBEDDINGS,
    DIARIZATION_SEGMENTATION,
    PinnedAsset,
    SpeakerModel,
)

if TYPE_CHECKING:
    import pytest

    from sttx.model import BundleMessage, DiarizationMessage

    _DiarizationQueue = Queue[DiarizationMessage]
else:
    # multiprocessing.queues.Queue is not subscriptable at runtime.
    _DiarizationQueue = Queue

PARAKEET_NAMES = (
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)
ALL_NAMES = (*PARAKEET_NAMES, "silero_vad.onnx")
REPO_ID = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
SILERO_RELEASE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "silero_vad.onnx"
)
SnapshotCall = dict[str, str | tuple[str, ...] | bool | Path | None]


def dying_staging_worker(messages: Queue[BundleMessage], token: str) -> None:
    del messages
    cache_dir = Path.home() / ".cache" / "sttx"
    cache_dir.mkdir(parents=True, exist_ok=True)
    _ = (cache_dir / f".{ALL_NAMES[-1]}.{token}.abc.tmp").write_bytes(b"partial")
    os._exit(1)


def model_module():
    return importlib.import_module("sttx.model")


def write_files(root: Path, names: Sequence[str], prefix: bytes = b"asset-") -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        (root / name).write_bytes(prefix + name.encode())


def bundle_paths(bundle) -> tuple[Path, ...]:
    return (
        bundle.encoder,
        bundle.decoder,
        bundle.joiner,
        bundle.tokens,
        bundle.silero,
    )


def snapshot_fake(
    local_snapshot: Path,
    online_snapshot: Path | None = None,
) -> tuple[Callable[..., str], list[SnapshotCall]]:
    calls: list[SnapshotCall] = []

    def download(
        *,
        repo_id: str,
        revision: str,
        allow_patterns: list[str],
        local_files_only: bool,
        cache_dir: Path | None = None,
    ) -> str:
        calls.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "allow_patterns": tuple(allow_patterns),
                "local_files_only": local_files_only,
                "cache_dir": cache_dir,
            }
        )
        if local_files_only:
            return str(local_snapshot)
        assert online_snapshot is not None
        return str(online_snapshot)

    return download, calls


def silero_writer(payload: bytes, calls: list[Path]) -> Callable[[Path], None]:
    def download(destination: Path) -> None:
        calls.append(destination)
        destination.write_bytes(payload)

    return download


DIARIZATION_NAMES = (
    DIARIZATION_SEGMENTATION["filename"],
    *(asset["filename"] for asset in DIARIZATION_EMBEDDINGS.values()),
)


def diarization_names(speaker_model: SpeakerModel) -> tuple[str, str]:
    return (
        DIARIZATION_SEGMENTATION["filename"],
        DIARIZATION_EMBEDDINGS[speaker_model]["filename"],
    )


def diarization_urls(speaker_model: SpeakerModel) -> list[str]:
    return [
        DIARIZATION_SEGMENTATION["url"],
        DIARIZATION_EMBEDDINGS[speaker_model]["url"],
    ]


def diarization_digests(prefix: bytes = b"asset-") -> dict[str, str]:
    """Digests of the bytes write_files and url_writer produce per diarization file."""
    return {
        name: hashlib.sha256(prefix + name.encode()).hexdigest()
        for name in DIARIZATION_NAMES
    }


def url_writer(
    calls: list[str], prefix: bytes = b"asset-",
) -> Callable[[str, Path], None]:
    def download(url: str, destination: Path) -> None:
        calls.append(url)
        _ = destination.write_bytes(prefix + url.rsplit("/", 1)[1].encode())

    return download


def pin_fake_diarization_digests(
    monkeypatch: pytest.MonkeyPatch, model: ModuleType,
) -> None:
    """Point the model module's pins at the digests of the fake asset bytes."""
    digests = diarization_digests()

    def faked(asset: PinnedAsset) -> PinnedAsset:
        return {**asset, "sha256": digests[asset["filename"]]}

    monkeypatch.setattr(model, "DIARIZATION_SEGMENTATION", faked(DIARIZATION_SEGMENTATION))
    monkeypatch.setattr(
        model,
        "DIARIZATION_EMBEDDINGS",
        {name: faked(asset) for name, asset in DIARIZATION_EMBEDDINGS.items()},
    )


def _stage_diarization_files(
    token: str, speaker_model: SpeakerModel, cache_dir: Path,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    staged = [
        cache_dir / f".{name}.{token}.abc.tmp"
        for name in diarization_names(speaker_model)
    ]
    for path in staged:
        _ = path.write_bytes(b"partial")
    # Recorded outside the cache so tests can prove the files existed.
    _ = (cache_dir.parent / "staged.txt").write_text(
        "\n".join(path.name for path in staged)
    )


def dying_diarization_worker(
    messages: Queue[DiarizationMessage],
    token: str,
    speaker_model: SpeakerModel,
    cache_dir: Path,
) -> None:
    del messages
    _stage_diarization_files(token, speaker_model, cache_dir)
    os._exit(1)


def blocking_diarization_worker(
    messages: Queue[DiarizationMessage],
    token: str,
    speaker_model: SpeakerModel,
    cache_dir: Path,
) -> None:
    # Default SIGTERM handling: the worker dies without its own cleanup.
    _ = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _stage_diarization_files(token, speaker_model, cache_dir)
    messages.put(("error", "staged"))
    while True:
        signal.pause()


class InterruptingQueue(_DiarizationQueue):
    """Raises KeyboardInterrupt in the parent once a worker message arrives."""

    def get(
        self, block: bool = True, timeout: float | None = None,
    ) -> DiarizationMessage:
        _ = super().get(block, timeout)
        raise KeyboardInterrupt
