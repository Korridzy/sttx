from __future__ import annotations

import hashlib
import multiprocessing
import os
import queue
import secrets
import shutil
import signal
import tempfile
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from multiprocessing.queues import Queue
from pathlib import Path
from types import FrameType
from typing import Final, Literal, Protocol, TypeAlias, assert_never

from huggingface_hub import snapshot_download
from huggingface_hub.errors import (
    HfHubHTTPError,
    IncompleteSnapshotError,
    LocalEntryNotFoundError,
)

# Changing this model can change the encoder frame quantum that
# sttx.asr.ENCODER_FRAME assumes. The check against the real binding lives in
# tests/integration/test_binding_contract.py, which is integration-marked and
# therefore skipped by CI, so verify it locally when swapping models.
from .backend_contract import (
    PARAKEET_REPO_ID as PARAKEET_REPO_ID,
    PARAKEET_REVISION as PARAKEET_REVISION,
    PARAKEET_FILENAMES as PARAKEET_FILENAMES,
    SILERO_FILENAME as SILERO_FILENAME,
    SILERO_SHA256 as SILERO_SHA256,
    SILERO_URL as SILERO_URL,
    DIARIZATION_EMBEDDINGS as DIARIZATION_EMBEDDINGS,
    DIARIZATION_SEGMENTATION as DIARIZATION_SEGMENTATION,
    PinnedAsset as PinnedAsset,
    SpeakerModel as SpeakerModel,
)
DOWNLOAD_TIMEOUT_SECONDS: Final = 60.0


class SnapshotDownloader(Protocol):
    def __call__(
        self,
        *,
        repo_id: str,
        revision: str,
        allow_patterns: list[str],
        local_files_only: bool,
        cache_dir: Path | None,
    ) -> str: ...


SileroDownloader = Callable[[Path], None]
UrlDownloader = Callable[[str, Path], None]
ModelSource: TypeAlias = Literal[
    "explicit",
    "cache",
    "download",
    "cache+download",
    "unknown",
]
BundleWire: TypeAlias = tuple[str, str, str, str, str, ModelSource]
BundleMessage: TypeAlias = (
    tuple[Literal["ok"], BundleWire] | tuple[Literal["error"], str]
)
DiarizationWire: TypeAlias = tuple[str, str, ModelSource]
DiarizationMessage: TypeAlias = (
    tuple[Literal["ok"], DiarizationWire] | tuple[Literal["error"], str]
)


@dataclass(frozen=True, slots=True)
class ModelEnvironmentError(Exception):
    path: Path
    reason: str

    def __str__(self) -> str:
        return f"cannot resolve model asset {self.path}: {self.reason}"


@dataclass(frozen=True, slots=True)
class ModelBundle:
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path
    silero: Path
    source: ModelSource = "unknown"


@dataclass(frozen=True, slots=True)
class DiarizationAssets:
    segmentation: Path
    embedding: Path
    speaker_model: SpeakerModel
    source: ModelSource = "unknown"


def _default_silero_path() -> Path:
    return Path.home() / ".cache" / "sttx" / SILERO_FILENAME


def _default_diarization_dir() -> Path:
    return Path.home() / ".cache" / "sttx" / "diarization"


def resolve_bundle(
    model_dir: Path | None = None,
    *,
    _snapshot_download: SnapshotDownloader | None = None,
    _silero_cache_path: Path | None = None,
    _silero_downloader: SileroDownloader | None = None,
    _silero_expected_sha256: str = SILERO_SHA256,
    _staging_token: str | None = None,
) -> ModelBundle:
    if model_dir is not None:
        return replace(
            _bundle_from_directory(model_dir, include_silero=True),
            source="explicit",
        )

    download_snapshot = _snapshot_download or _download_snapshot
    cache_dir = _hf_cache_dir()
    try:
        local_snapshot = Path(
            download_snapshot(
                repo_id=PARAKEET_REPO_ID,
                revision=PARAKEET_REVISION,
                allow_patterns=list(PARAKEET_FILENAMES),
                local_files_only=True,
                cache_dir=cache_dir,
            )
        )
        parakeet = _bundle_from_directory(local_snapshot, include_silero=False)
        parakeet_source: ModelSource = "cache"
    except (
        IncompleteSnapshotError,
        LocalEntryNotFoundError,
        ModelEnvironmentError,
    ):
        try:
            online_snapshot = Path(
                download_snapshot(
                    repo_id=PARAKEET_REPO_ID,
                    revision=PARAKEET_REVISION,
                    allow_patterns=list(PARAKEET_FILENAMES),
                    local_files_only=False,
                    cache_dir=cache_dir,
                )
            )
        except (HfHubHTTPError, OSError) as error:
            raise ModelEnvironmentError(
                path=Path(PARAKEET_REPO_ID),
                reason=f"Hugging Face acquisition failed: {error}",
            ) from error
        parakeet = _bundle_from_directory(online_snapshot, include_silero=False)
        parakeet_source = "download"

    silero_path = _silero_cache_path or _default_silero_path()
    silero, silero_source = _resolve_pinned_file(
        silero_path,
        _silero_downloader or _download_silero,
        _silero_expected_sha256,
        label="Silero",
        staging_token=_staging_token,
    )
    source: ModelSource = (
        parakeet_source
        if parakeet_source == silero_source
        else "cache+download"
    )
    return replace(parakeet, silero=silero, source=source)


def _make_worker_signal_handler() -> Callable[[int, FrameType | None], None]:
    latched = False

    def exit_on_signal(signum: int, frame: FrameType | None) -> None:
        nonlocal latched
        del frame
        if latched:
            return
        latched = True
        raise SystemExit(128 + signum)

    return exit_on_signal


def _resolve_bundle_worker(messages: Queue[BundleMessage], token: str) -> None:
    handler = _make_worker_signal_handler()
    _ = signal.signal(signal.SIGTERM, handler)
    _ = signal.signal(signal.SIGINT, handler)
    try:
        bundle = resolve_bundle(_staging_token=token)
    except ModelEnvironmentError as error:
        messages.put(("error", str(error)))
        return
    paths: BundleWire = (
        str(bundle.encoder),
        str(bundle.decoder),
        str(bundle.joiner),
        str(bundle.tokens),
        str(bundle.silero),
        bundle.source,
    )
    messages.put(("ok", paths))


def resolve_bundle_cancellable(
    model_dir: Path | None = None,
    *,
    _worker: Callable[[Queue[BundleMessage], str], None] = _resolve_bundle_worker,
) -> ModelBundle:
    if model_dir is not None:
        return resolve_bundle(model_dir)
    context = multiprocessing.get_context("spawn")
    messages: Queue[BundleMessage] = context.Queue()
    token = secrets.token_hex(8)
    process = context.Process(target=_worker, args=(messages, token))
    try:
        process.start()
        while process.is_alive():
            try:
                message = messages.get(timeout=0.1)
            except queue.Empty:
                continue
            # The result can arrive before the worker finishes interpreter shutdown.
            process.join(timeout=5)
            return _bundle_from_message(message)
        try:
            return _bundle_from_message(messages.get_nowait())
        except queue.Empty as error:
            raise ModelEnvironmentError(
                path=Path(PARAKEET_REPO_ID),
                reason=f"model acquisition process exited {process.exitcode}",
            ) from error
    finally:
        try:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            silero_path = _default_silero_path()
            # A cleanup failure replaces active cancellation, so the CLI reports
            # ENVIRONMENT_ERROR instead of 128 + signum. Incomplete cleanup must
            # be visible rather than reported as a clean cancellation.
            if process.is_alive():
                raise ModelEnvironmentError(
                    path=silero_path,
                    reason="Silero staging cleanup is incomplete after SIGKILL",
                )
            try:
                for staging in silero_path.parent.glob(f".{SILERO_FILENAME}.{token}.*.tmp"):
                    _ = staging.unlink()
            except OSError as error:
                raise ModelEnvironmentError(
                    path=silero_path,
                    reason=f"cannot complete Silero staging cleanup: {error}",
                ) from error
        finally:
            messages.close()


def _bundle_from_message(message: BundleMessage) -> ModelBundle:
    match message:
        case ("ok", (encoder, decoder, joiner, tokens, silero, source)):
            return ModelBundle(
                Path(encoder),
                Path(decoder),
                Path(joiner),
                Path(tokens),
                Path(silero),
                source,
            )
        case ("error", reason):
            raise ModelEnvironmentError(path=Path(PARAKEET_REPO_ID), reason=reason)
        case _ as unreachable:
            assert_never(unreachable)


def resolve_diarization_assets(
    speaker_model: SpeakerModel,
    model_dir: Path | None = None,
    *,
    _cache_dir: Path | None = None,
    _downloader: UrlDownloader | None = None,
    _expected_sha256: Mapping[str, str] | None = None,
    _staging_token: str | None = None,
) -> DiarizationAssets:
    segmentation, embedding = _diarization_pins(speaker_model)
    if model_dir is not None:
        # The selected embedding is checked first, so a directory that holds only
        # the other configuration's file is reported as missing the one asked for.
        embedding_path = _require_asset(model_dir / embedding["filename"])
        return DiarizationAssets(
            segmentation=_require_asset(model_dir / segmentation["filename"]),
            embedding=embedding_path,
            speaker_model=speaker_model,
            source="explicit",
        )

    cache_dir = _cache_dir or _default_diarization_dir()
    download = _downloader or _download_url
    expected = _expected_sha256 or {}

    def resolve(asset: PinnedAsset) -> tuple[Path, Literal["cache", "download"]]:
        filename = asset["filename"]
        return _resolve_pinned_file(
            cache_dir / filename,
            lambda staging: download(asset["url"], staging),
            expected.get(filename, asset["sha256"]),
            label="diarization asset",
            staging_token=_staging_token,
        )

    segmentation_path, segmentation_source = resolve(segmentation)
    embedding_path, embedding_source = resolve(embedding)
    return DiarizationAssets(
        segmentation=segmentation_path,
        embedding=embedding_path,
        speaker_model=speaker_model,
        source=(
            segmentation_source
            if segmentation_source == embedding_source
            else "cache+download"
        ),
    )


def diarization_assets_cached(
    speaker_model: SpeakerModel,
    *,
    _cache_dir: Path | None = None,
    _expected_sha256: Mapping[str, str] | None = None,
) -> bool:
    cache_dir = _cache_dir or _default_diarization_dir()
    expected = _expected_sha256 or {}
    return all(
        _sha256_matches(
            cache_dir / asset["filename"],
            expected.get(asset["filename"], asset["sha256"]),
        )
        for asset in _diarization_pins(speaker_model)
    )


def _diarization_pins(speaker_model: SpeakerModel) -> tuple[PinnedAsset, PinnedAsset]:
    # Only the selected embedding pin is read; the other configuration's
    # url and file are never touched.
    return DIARIZATION_SEGMENTATION, DIARIZATION_EMBEDDINGS[speaker_model]


def _resolve_diarization_worker(
    messages: Queue[DiarizationMessage],
    token: str,
    speaker_model: SpeakerModel,
    cache_dir: Path,
) -> None:
    handler = _make_worker_signal_handler()
    _ = signal.signal(signal.SIGTERM, handler)
    _ = signal.signal(signal.SIGINT, handler)
    try:
        assets = resolve_diarization_assets(
            speaker_model,
            _cache_dir=cache_dir,
            _staging_token=token,
        )
    except ModelEnvironmentError as error:
        messages.put(("error", str(error)))
        return
    paths: DiarizationWire = (
        str(assets.segmentation),
        str(assets.embedding),
        assets.source,
    )
    messages.put(("ok", paths))


def resolve_diarization_assets_cancellable(
    speaker_model: SpeakerModel,
    model_dir: Path | None = None,
    *,
    _worker: Callable[
        [Queue[DiarizationMessage], str, SpeakerModel, Path], None
    ] = _resolve_diarization_worker,
    _cache_dir: Path | None = None,
) -> DiarizationAssets:
    if model_dir is not None:
        return resolve_diarization_assets(speaker_model, model_dir)
    cache_dir = _cache_dir or _default_diarization_dir()
    if diarization_assets_cached(speaker_model, _cache_dir=cache_dir):
        segmentation, embedding = _diarization_pins(speaker_model)
        return DiarizationAssets(
            segmentation=cache_dir / segmentation["filename"],
            embedding=cache_dir / embedding["filename"],
            speaker_model=speaker_model,
            source="cache",
        )
    context = multiprocessing.get_context("spawn")
    messages: Queue[DiarizationMessage] = context.Queue()
    token = secrets.token_hex(8)
    process = context.Process(
        target=_worker,
        args=(messages, token, speaker_model, cache_dir),
    )
    try:
        process.start()
        while process.is_alive():
            try:
                message = messages.get(timeout=0.1)
            except queue.Empty:
                continue
            # The result can arrive before the worker finishes interpreter shutdown.
            process.join(timeout=5)
            return _diarization_assets_from_message(message, speaker_model, cache_dir)
        try:
            return _diarization_assets_from_message(
                messages.get_nowait(), speaker_model, cache_dir,
            )
        except queue.Empty as error:
            raise ModelEnvironmentError(
                path=cache_dir,
                reason=f"diarization asset acquisition process exited {process.exitcode}",
            ) from error
    finally:
        try:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            # As in resolve_bundle_cancellable, a cleanup failure replaces active
            # cancellation so incomplete cleanup is never reported as clean.
            if process.is_alive():
                raise ModelEnvironmentError(
                    path=cache_dir,
                    reason="diarization asset staging cleanup is incomplete after SIGKILL",
                )
            try:
                for asset in _diarization_pins(speaker_model):
                    pattern = f".{asset['filename']}.{token}.*.tmp"
                    for staging in cache_dir.glob(pattern):
                        _ = staging.unlink()
            except OSError as error:
                raise ModelEnvironmentError(
                    path=cache_dir,
                    reason=f"cannot complete diarization asset staging cleanup: {error}",
                ) from error
        finally:
            messages.close()


def _diarization_assets_from_message(
    message: DiarizationMessage,
    speaker_model: SpeakerModel,
    cache_dir: Path,
) -> DiarizationAssets:
    match message:
        case ("ok", (segmentation, embedding, source)):
            return DiarizationAssets(
                Path(segmentation),
                Path(embedding),
                speaker_model,
                source,
            )
        case ("error", reason):
            raise ModelEnvironmentError(path=cache_dir, reason=reason)
        case _ as unreachable:
            assert_never(unreachable)


def _download_snapshot(
    *,
    repo_id: str,
    revision: str,
    allow_patterns: list[str],
    local_files_only: bool,
    cache_dir: Path | None,
) -> str:
    result = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=allow_patterns,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    )
    if isinstance(result, str):
        return result
    raise ModelEnvironmentError(
        path=Path(repo_id),
        reason="Hugging Face returned download metadata instead of a snapshot",
    )


def _hf_cache_dir() -> Path | None:
    return Path(raw_cache) if (raw_cache := os.environ.get("HF_HUB_CACHE")) else None


def _bundle_from_directory(directory: Path, *, include_silero: bool) -> ModelBundle:
    filenames = [
        *PARAKEET_FILENAMES,
        *([SILERO_FILENAME] if include_silero else []),
    ]
    paths = {name: _require_asset(directory / name) for name in filenames}
    silero = paths.get(SILERO_FILENAME, directory / SILERO_FILENAME)
    return ModelBundle(
        encoder=paths[PARAKEET_FILENAMES[0]],
        decoder=paths[PARAKEET_FILENAMES[1]],
        joiner=paths[PARAKEET_FILENAMES[2]],
        tokens=paths[PARAKEET_FILENAMES[3]],
        silero=silero,
    )


def _require_asset(path: Path) -> Path:
    if not _is_readable_asset(path):
        raise ModelEnvironmentError(
            path=path,
            reason="required file is missing, unreadable, or empty",
        )
    return path


def _is_readable_asset(path: Path) -> bool:
    try:
        return (
            path.is_file()
            and os.access(path, os.R_OK)
            and path.stat().st_size > 0
        )
    except OSError:
        return False


def _sha256_matches(path: Path, expected_sha256: str) -> bool:
    if not _is_readable_asset(path):
        return False
    try:
        with path.open("rb") as asset:
            return hashlib.file_digest(asset, "sha256").hexdigest() == expected_sha256
    except OSError:
        return False


def _resolve_pinned_file(
    final_path: Path,
    downloader: Callable[[Path], None],
    expected_sha256: str,
    *,
    label: str,
    staging_token: str | None = None,
) -> tuple[Path, Literal["cache", "download"]]:
    if _sha256_matches(final_path, expected_sha256):
        return final_path, "cache"

    try:
        final_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, raw_staging = tempfile.mkstemp(
            prefix=(
                f".{final_path.name}.{staging_token}."
                if staging_token is not None
                else f".{final_path.name}."
            ),
            suffix=".tmp",
            dir=final_path.parent,
        )
        os.close(descriptor)
    except OSError as error:
        raise ModelEnvironmentError(
            path=final_path,
            reason=f"cannot allocate {label} staging file: {error}",
        ) from error

    staging = Path(raw_staging)
    try:
        downloader(staging)
        with staging.open("rb+") as staged_file:
            staged_file.flush()
            os.fsync(staged_file.fileno())
        _require_asset(staging)
        if not _sha256_matches(staging, expected_sha256):
            raise ModelEnvironmentError(
                path=staging,
                reason=f"{label} SHA-256 mismatch: expected {expected_sha256}",
            )
        os.replace(staging, final_path)
        return final_path, "download"
    except OSError as error:
        raise ModelEnvironmentError(
            path=final_path,
            reason=f"{label} acquisition failed: {error}",
        ) from error
    finally:
        try:
            staging.unlink(missing_ok=True)
        except OSError as error:
            raise ModelEnvironmentError(
                path=staging,
                reason=f"cannot clean {label} staging file: {error}",
            ) from error


def _download_silero(destination: Path) -> None:
    _download_url(SILERO_URL, destination)


def _download_url(url: str, destination: Path) -> None:
    with urllib.request.urlopen(  # noqa: S310
        url,
        timeout=DOWNLOAD_TIMEOUT_SECONDS,
    ) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output)
