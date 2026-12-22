from __future__ import annotations

import hashlib
import io
import multiprocessing
import signal
import urllib.request
from collections.abc import Callable
from dataclasses import replace
from multiprocessing.context import SpawnProcess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from sttx.backend_contract import (
    DIARIZATION_EMBEDDINGS,
    DIARIZATION_SEGMENTATION,
    SPEAKER_MODELS,
    SpeakerModel,
)

from .model_helpers import (
    DIARIZATION_NAMES,
    PARAKEET_NAMES,
    InterruptingQueue,
    blocking_diarization_worker,
    bundle_paths,
    diarization_digests,
    diarization_names,
    diarization_urls,
    dying_diarization_worker,
    dying_staging_worker,
    model_module,
    pin_fake_diarization_digests,
    silero_writer,
    snapshot_fake,
    url_writer,
    write_files,
)

if TYPE_CHECKING:
    from multiprocessing.queues import Queue

    from sttx.model import DiarizationMessage


def test_warm_hf_and_silero_caches_never_call_network(tmp_path: Path) -> None:
    # Given: a complete local HF snapshot and complete Silero final.
    model = model_module()
    snapshot = tmp_path / "snapshot"
    write_files(snapshot, PARAKEET_NAMES)
    silero = tmp_path / "cache" / "silero_vad.onnx"
    silero.parent.mkdir()
    silero.write_bytes(b"warm-silero")
    snapshot_download, calls = snapshot_fake(snapshot)
    silero_calls: list[Path] = []

    # When: default resolution is repeated.
    first = model.resolve_bundle(
        _snapshot_download=snapshot_download,
        _silero_cache_path=silero,
        _silero_downloader=silero_writer(b"new", silero_calls),
        _silero_expected_sha256=hashlib.sha256(b"warm-silero").hexdigest(),
    )
    second = model.resolve_bundle(
        _snapshot_download=snapshot_download,
        _silero_cache_path=silero,
        _silero_downloader=silero_writer(b"new", silero_calls),
        _silero_expected_sha256=hashlib.sha256(b"warm-silero").hexdigest(),
    )

    # Then: each HF lookup is local-only and Silero is never downloaded.
    assert [call["local_files_only"] for call in calls] == [True, True]
    assert [call["revision"] for call in calls] == [
        "2bda32ec70b097a55adaa07d9a7173915b43cc78",
        "2bda32ec70b097a55adaa07d9a7173915b43cc78",
    ]
    assert silero_calls == []
    assert bundle_paths(first) == bundle_paths(second)
    assert first.source == "cache"
    assert second.source == "cache"
    assert silero.read_bytes() == b"warm-silero"


def test_hf_cache_env_is_passed_to_snapshot_downloader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = model_module()
    snapshot = tmp_path / "snapshot"
    write_files(snapshot, PARAKEET_NAMES)
    cache = tmp_path / "isolated-hf" / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    snapshot_download, calls = snapshot_fake(snapshot)

    model.resolve_bundle(
        _snapshot_download=snapshot_download,
        _silero_cache_path=tmp_path / "silero_vad.onnx",
        _silero_downloader=silero_writer(b"silero", []),
        _silero_expected_sha256=hashlib.sha256(b"silero").hexdigest(),
    )

    assert [call["cache_dir"] for call in calls] == [cache]


@pytest.mark.parametrize("warm", [False, True])
def test_hub_adapter_receives_pin_when_resolving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warm: bool,
) -> None:
    from sttx import model

    snapshot = tmp_path / "snapshot"
    write_files(snapshot, PARAKEET_NAMES)
    downloader, calls = snapshot_fake(snapshot if warm else tmp_path / "absent", snapshot)
    monkeypatch.setattr(model, "snapshot_download", downloader)

    model.resolve_bundle(
        _silero_cache_path=tmp_path / "silero_vad.onnx",
        _silero_downloader=silero_writer(b"vad", []),
        _silero_expected_sha256=hashlib.sha256(b"vad").hexdigest(),
    )

    assert [call["local_files_only"] for call in calls] == ([True] if warm else [True, False])
    assert all(call["revision"] == "2bda32ec70b097a55adaa07d9a7173915b43cc78" for call in calls)


def test_absent_components_are_acquired_once(tmp_path: Path) -> None:
    # Given: no valid HF snapshot or Silero final.
    model = model_module()
    missing = tmp_path / "missing"
    acquired = tmp_path / "snapshot"
    write_files(acquired, PARAKEET_NAMES)
    silero = tmp_path / "cache" / "silero_vad.onnx"
    snapshot_download, calls = snapshot_fake(missing, acquired)
    silero_calls: list[Path] = []
    download_silero = silero_writer(b"downloaded-silero", silero_calls)

    # When: cold resolution is followed by a warm resolution.
    first = model.resolve_bundle(
        _snapshot_download=snapshot_download,
        _silero_cache_path=silero,
        _silero_downloader=download_silero,
        _silero_expected_sha256=hashlib.sha256(b"downloaded-silero").hexdigest(),
    )
    warm_download, warm_calls = snapshot_fake(acquired)
    second = model.resolve_bundle(
        _snapshot_download=warm_download,
        _silero_cache_path=silero,
        _silero_downloader=download_silero,
        _silero_expected_sha256=hashlib.sha256(b"downloaded-silero").hexdigest(),
    )

    # Then: cold components acquire once and warm components stay local.
    assert [call["local_files_only"] for call in calls] == [True, False]
    assert [call["local_files_only"] for call in warm_calls] == [True]
    assert all(call["revision"] == "2bda32ec70b097a55adaa07d9a7173915b43cc78" for call in calls + warm_calls)
    assert len(silero_calls) == 1
    assert first.silero.read_bytes() == b"downloaded-silero"
    assert bundle_paths(first) == bundle_paths(second)
    assert first.source == "download"
    assert second.source == "cache"


@pytest.mark.parametrize("cached", [b"", b"corrupt-silero"])
@pytest.mark.parametrize("warm_parakeet", [False, True])
def test_invalid_silero_is_reacquired(
    tmp_path: Path, cached: bytes, warm_parakeet: bool,
) -> None:
    # Given: an invalid Silero final and a local or acquired Parakeet snapshot.
    model = model_module()
    snapshot = tmp_path / "snapshot"
    write_files(snapshot, PARAKEET_NAMES)
    silero = tmp_path / "cache" / "silero_vad.onnx"
    silero.parent.mkdir()
    silero.write_bytes(cached)
    snapshot_download, _calls = snapshot_fake(
        snapshot if warm_parakeet else tmp_path / "missing", snapshot,
    )
    silero_calls: list[Path] = []

    # When: the bundle is resolved.
    bundle = model.resolve_bundle(
        _snapshot_download=snapshot_download,
        _silero_cache_path=silero,
        _silero_downloader=silero_writer(b"recovered", silero_calls),
        _silero_expected_sha256=hashlib.sha256(b"recovered").hexdigest(),
    )

    # Then: the invalid final is atomically replaced by non-empty content.
    assert len(silero_calls) == 1
    assert bundle.silero == silero
    assert silero.read_bytes() == b"recovered"
    assert bundle.source == ("cache+download" if warm_parakeet else "download")


def test_silero_staging_is_unique_cache_sibling(tmp_path: Path) -> None:
    # Given: two cold caches resolved independently.
    model = model_module()
    snapshot = tmp_path / "snapshot"
    write_files(snapshot, PARAKEET_NAMES)
    snapshot_download, _calls = snapshot_fake(snapshot)
    seen: list[Path] = []

    # When: each Silero asset is acquired.
    for cache_name in ("cache-a", "cache-b"):
        final = tmp_path / cache_name / "silero_vad.onnx"
        model.resolve_bundle(
            _snapshot_download=snapshot_download,
            _silero_cache_path=final,
            _silero_downloader=silero_writer(b"vad", seen),
            _silero_expected_sha256=hashlib.sha256(b"vad").hexdigest(),
        )

    # Then: exclusive staging names differ, share their final parent, and disappear.
    assert len({path.name for path in seen}) == 2
    assert all(path.parent.name in {"cache-a", "cache-b"} for path in seen)
    assert all(not path.exists() for path in seen)


def test_cancellable_worker_death_removes_owned_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a cancellable acquisition rooted in an isolated home directory.
    model = model_module()
    monkeypatch.setenv("HOME", str(tmp_path))
    cache_dir = tmp_path / ".cache" / "sttx"

    # When: the spawned worker dies after creating its owned staging file.
    with pytest.raises(model.ModelEnvironmentError):
        model.resolve_bundle_cancellable(_worker=dying_staging_worker)

    # Then: the parent removes the abandoned staging file.
    assert list(cache_dir.glob("*.tmp")) == []


def test_cancellable_worker_death_preserves_foreign_staging_and_final(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a foreign staging file and valid final in the isolated cache.
    model = model_module()
    monkeypatch.setenv("HOME", str(tmp_path))
    cache_dir = tmp_path / ".cache" / "sttx"
    cache_dir.mkdir(parents=True)
    foreign = cache_dir / f".{model.SILERO_FILENAME}.deadbeefdeadbeef.x.tmp"
    final = cache_dir / model.SILERO_FILENAME
    foreign.write_bytes(b"foreign")
    final.write_bytes(b"final")

    # When: another invocation's worker dies with its own staging file.
    with pytest.raises(model.ModelEnvironmentError):
        model.resolve_bundle_cancellable(_worker=dying_staging_worker)

    # Then: the foreign staging file and final asset survive.
    assert foreign.exists()
    assert final.exists()


def test_worker_signal_handler_latches_after_first_signal() -> None:
    # Given: a fresh worker signal handler.
    model = model_module()
    handler = model._make_worker_signal_handler()

    # When: the first signal requests worker shutdown.
    with pytest.raises(SystemExit) as captured:
        handler(signal.SIGTERM, None)

    # Then: its exit code names the signal and a second signal is ignored.
    assert captured.value.code == 128 + signal.SIGTERM
    handler(signal.SIGTERM, None)


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_silero_staging_cleans_on_signal(
    tmp_path: Path,
    interruption: type[BaseException],
) -> None:
    # Given: a pre-existing final and a downloader interrupted after staging bytes.
    model = model_module()
    snapshot = tmp_path / "snapshot"
    write_files(snapshot, PARAKEET_NAMES)
    snapshot_download, _calls = snapshot_fake(snapshot)
    final = tmp_path / "cache" / "silero_vad.onnx"
    final.parent.mkdir()
    final.write_bytes(b"old-corrupt-final")
    seen: list[Path] = []

    def interrupted(destination: Path) -> None:
        seen.append(destination)
        destination.write_bytes(b"partial")
        raise interruption()

    # When/Then: the signal propagates, the final is unchanged, and staging is gone.
    for _attempt in range(2):
        with pytest.raises(interruption):
            model.resolve_bundle(
                _snapshot_download=snapshot_download,
                _silero_cache_path=final,
                _silero_downloader=interrupted,
            )
        assert final.read_bytes() == b"old-corrupt-final"
        assert all(not path.exists() for path in seen)
    assert len(set(seen)) == 2


def test_incomplete_hf_snapshot_retries_online_then_validates(tmp_path: Path) -> None:
    # Given: a partial local snapshot and an online result that is also incomplete.
    model = model_module()
    partial = tmp_path / "partial"
    write_files(partial, PARAKEET_NAMES[:-1])
    online = tmp_path / "online"
    write_files(online, PARAKEET_NAMES[:-1])
    snapshot_download, calls = snapshot_fake(partial, online)

    # When/Then: online is attempted once but incomplete runtime files are rejected.
    with pytest.raises(model.ModelEnvironmentError) as captured:
        model.resolve_bundle(_snapshot_download=snapshot_download)
    assert [call["local_files_only"] for call in calls] == [True, False]
    assert captured.value.path == online / PARAKEET_NAMES[-1]


def test_silero_download_exception_preserves_final_and_cleans_staging(
    tmp_path: Path,
) -> None:
    # Given: an invalid final and a downloader that fails after writing partial data.
    model = model_module()
    snapshot = tmp_path / "snapshot"
    write_files(snapshot, PARAKEET_NAMES)
    snapshot_download, _calls = snapshot_fake(snapshot)
    final = tmp_path / "cache" / "silero_vad.onnx"
    final.parent.mkdir()
    final.write_bytes(b"")
    staged: list[Path] = []

    def broken(destination: Path) -> None:
        staged.append(destination)
        destination.write_bytes(b"partial")
        raise OSError("download failed")

    # When/Then: the typed boundary error leaves no promoted or staged partial.
    with pytest.raises(model.ModelEnvironmentError):
        model.resolve_bundle(
            _snapshot_download=snapshot_download,
            _silero_cache_path=final,
            _silero_downloader=broken,
        )
    assert final.read_bytes() == b""
    assert len(staged) == 1
    assert not staged[0].exists()


@pytest.mark.parametrize("payload", [b"", b"wrong-download"])
def test_invalid_staging_preserves_final_when_expected_hash_is_injected(
    tmp_path: Path, payload: bytes,
) -> None:
    model = model_module()
    snapshot = tmp_path / "snapshot"
    write_files(snapshot, PARAKEET_NAMES)
    downloader, _calls = snapshot_fake(snapshot)
    final = tmp_path / "silero_vad.onnx"
    final.write_bytes(b"old-final")
    staged: list[Path] = []

    with pytest.raises(model.ModelEnvironmentError):
        model.resolve_bundle(
            _snapshot_download=downloader,
            _silero_cache_path=final,
            _silero_downloader=silero_writer(payload, staged),
            _silero_expected_sha256=hashlib.sha256(b"expected").hexdigest(),
        )

    assert final.read_bytes() == b"old-final"
    assert len(staged) == 1
    assert not staged[0].exists()


def _fake_urlopen(
    requests: list[tuple[str, float]],
) -> Callable[[str, float], io.BytesIO]:
    def urlopen(url: str, timeout: float) -> io.BytesIO:
        requests.append((url, timeout))
        return io.BytesIO(b"asset-" + url.rsplit("/", 1)[1].encode())

    return urlopen


def test_default_silero_downloader_fetches_pinned_url_with_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = model_module()
    requests: list[tuple[str, float]] = []
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen(requests))
    destination = tmp_path / "silero_vad.onnx"

    model._download_silero(destination)

    assert requests == [(model.SILERO_URL, model.DOWNLOAD_TIMEOUT_SECONDS)]
    assert destination.read_bytes() == b"asset-silero_vad.onnx"


@pytest.mark.parametrize("speaker_model", SPEAKER_MODELS)
def test_default_diarization_downloader_fetches_pinned_urls_with_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speaker_model: SpeakerModel,
) -> None:
    # Given: urllib serves bytes whose digests are injected for every diarization file.
    model = model_module()
    requests: list[tuple[str, float]] = []
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen(requests))

    # When: a cold cache is resolved with the production downloader.
    assets = model.resolve_diarization_assets(
        speaker_model,
        _cache_dir=tmp_path / "diarization",
        _expected_sha256=diarization_digests(),
    )

    # Then: exactly the selected pinned urls are requested with the shared timeout.
    assert requests == [
        (url, model.DOWNLOAD_TIMEOUT_SECONDS) for url in diarization_urls(speaker_model)
    ]
    assert assets.source == "download"


@pytest.mark.parametrize("speaker_model", SPEAKER_MODELS)
def test_cold_diarization_cache_downloads_selected_pair_once(
    tmp_path: Path, speaker_model: SpeakerModel,
) -> None:
    # Given: an empty diarization cache.
    model = model_module()
    cache = tmp_path / "diarization"
    segmentation, embedding = diarization_names(speaker_model)
    calls: list[str] = []

    # When: the selected configuration is resolved cold and then warm.
    cold = model.resolve_diarization_assets(
        speaker_model,
        _cache_dir=cache,
        _downloader=url_writer(calls),
        _expected_sha256=diarization_digests(),
    )
    warm = model.resolve_diarization_assets(
        speaker_model,
        _cache_dir=cache,
        _downloader=url_writer(calls),
        _expected_sha256=diarization_digests(),
    )

    # Then: each selected file is fetched once and nothing else lands in the cache.
    assert calls == diarization_urls(speaker_model)
    assert cold == model.DiarizationAssets(
        segmentation=cache / segmentation,
        embedding=cache / embedding,
        speaker_model=speaker_model,
        source="download",
    )
    assert warm == replace(cold, source="cache")
    assert sorted(path.name for path in cache.iterdir()) == sorted((segmentation, embedding))


def test_warm_diarization_cache_never_downloads(tmp_path: Path) -> None:
    # Given: a cache holding every pinned diarization file.
    model = model_module()
    cache = tmp_path / "diarization"
    write_files(cache, DIARIZATION_NAMES)
    calls: list[str] = []

    # When: each configuration is resolved.
    sources = [
        model.resolve_diarization_assets(
            speaker_model,
            _cache_dir=cache,
            _downloader=url_writer(calls),
            _expected_sha256=diarization_digests(),
        ).source
        for speaker_model in SPEAKER_MODELS
    ]

    # Then: both resolve from the cache with zero downloader calls.
    assert sources == ["cache", "cache"]
    assert calls == []


def test_switching_speaker_model_downloads_only_the_new_embedding(tmp_path: Path) -> None:
    # Given: a cache populated for titanet-small.
    model = model_module()
    cache = tmp_path / "diarization"
    calls: list[str] = []
    first = model.resolve_diarization_assets(
        "titanet-small",
        _cache_dir=cache,
        _downloader=url_writer(calls),
        _expected_sha256=diarization_digests(),
    )

    def identity(path: Path) -> tuple[int, int, bytes]:
        return path.stat().st_ino, path.stat().st_mtime_ns, path.read_bytes()

    kept = {path: identity(path) for path in (first.segmentation, first.embedding)}
    calls.clear()

    # When: eres2net-base is selected against the same cache.
    second = model.resolve_diarization_assets(
        "eres2net-base",
        _cache_dir=cache,
        _downloader=url_writer(calls),
        _expected_sha256=diarization_digests(),
    )

    # Then: only the new embedding is fetched; shared and earlier files are untouched.
    assert calls == [DIARIZATION_EMBEDDINGS["eres2net-base"]["url"]]
    assert second.source == "cache+download"
    assert second.segmentation == first.segmentation
    assert {path: identity(path) for path in kept} == kept


@pytest.mark.parametrize("payload", [b"", b"wrong-download"])
def test_rejected_diarization_download_leaves_no_final_or_staging(
    tmp_path: Path, payload: bytes,
) -> None:
    # Given: an empty cache and a download whose bytes miss the pinned digest.
    model = model_module()
    cache = tmp_path / "diarization"
    staged: list[Path] = []

    def download(url: str, destination: Path) -> None:
        del url
        staged.append(destination)
        _ = destination.write_bytes(payload)

    # When/Then: the staged bytes are rejected before promotion and removed.
    with pytest.raises(model.ModelEnvironmentError) as captured:
        model.resolve_diarization_assets(
            "titanet-small", _cache_dir=cache, _downloader=download,
        )
    assert len(staged) == 1
    assert captured.value.path == staged[0]
    assert list(cache.iterdir()) == []


@pytest.mark.parametrize("speaker_model", SPEAKER_MODELS)
def test_diarization_downloads_are_checked_against_contract_pins(
    tmp_path: Path, speaker_model: SpeakerModel,
) -> None:
    # Given: only the segmentation digest is overridden for the fake bytes.
    model = model_module()
    cache = tmp_path / "diarization"
    segmentation, _embedding = diarization_names(speaker_model)
    calls: list[str] = []

    # When/Then: the fake embedding bytes fail the selected configuration's real pin.
    with pytest.raises(model.ModelEnvironmentError, match="SHA-256") as captured:
        model.resolve_diarization_assets(
            speaker_model,
            _cache_dir=cache,
            _downloader=url_writer(calls),
            _expected_sha256={segmentation: diarization_digests()[segmentation]},
        )
    assert calls == diarization_urls(speaker_model)
    assert DIARIZATION_EMBEDDINGS[speaker_model]["sha256"] in captured.value.reason
    assert [path.name for path in cache.iterdir()] == [segmentation]


def test_segmentation_download_is_checked_against_contract_pin(tmp_path: Path) -> None:
    model = model_module()
    calls: list[str] = []

    with pytest.raises(model.ModelEnvironmentError, match="SHA-256") as captured:
        model.resolve_diarization_assets(
            "titanet-small",
            _cache_dir=tmp_path / "diarization",
            _downloader=url_writer(calls),
        )
    assert calls == [DIARIZATION_SEGMENTATION["url"]]
    assert DIARIZATION_SEGMENTATION["sha256"] in captured.value.reason


@pytest.mark.parametrize("stale_index", [0, 1])
@pytest.mark.parametrize("cached", [b"", b"corrupt-asset"])
def test_invalid_cached_diarization_asset_is_downloaded_again(
    tmp_path: Path, cached: bytes, stale_index: int,
) -> None:
    # Given: one selected cached file holds wrong bytes and the other is valid.
    model = model_module()
    cache = tmp_path / "diarization"
    names = diarization_names("titanet-small")
    write_files(cache, names)
    stale = cache / names[stale_index]
    _ = stale.write_bytes(cached)
    calls: list[str] = []

    # When: the configuration is resolved.
    assets = model.resolve_diarization_assets(
        "titanet-small",
        _cache_dir=cache,
        _downloader=url_writer(calls),
        _expected_sha256=diarization_digests(),
    )

    # Then: only the stale file is fetched again and atomically replaced.
    assert calls == [diarization_urls("titanet-small")[stale_index]]
    assert assets.source == "cache+download"
    assert stale.read_bytes() == b"asset-" + names[stale_index].encode()
    assert sorted(path.name for path in cache.iterdir()) == sorted(names)


def test_diarization_assets_cached_requires_both_selected_digests(tmp_path: Path) -> None:
    model = model_module()
    cache = tmp_path / "diarization"
    segmentation, embedding = diarization_names("eres2net-base")
    other_embedding = diarization_names("titanet-small")[1]

    def cached() -> bool:
        return model.diarization_assets_cached(
            "eres2net-base", _cache_dir=cache, _expected_sha256=diarization_digests(),
        )

    states = [cached()]
    write_files(cache, (segmentation, other_embedding))
    states.append(cached())
    write_files(cache, (embedding,))
    states.append(cached())
    _ = (cache / segmentation).write_bytes(b"corrupt")
    states.append(cached())

    assert states == [False, False, True, False]


def _forbidden_diarization_worker(
    messages: Queue[DiarizationMessage],
    token: str,
    speaker_model: SpeakerModel,
    cache_dir: Path,
) -> None:
    del messages, token, speaker_model, cache_dir
    raise AssertionError("diarization worker was started")


def test_cancellable_diarization_with_local_assets_starts_no_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an explicit directory, a warm cache, and process seams that fail if reached.
    model = model_module()
    names = diarization_names("titanet-small")
    explicit = tmp_path / "explicit"
    cache = tmp_path / "cache"
    write_files(explicit, names)
    write_files(cache, names)
    pin_fake_diarization_digests(monkeypatch, model)

    def no_process(method: str) -> None:
        raise AssertionError(f"a {method} child process was requested")

    monkeypatch.setattr(multiprocessing, "get_context", no_process)

    # When: both are resolved through the cancellable entry point.
    from_directory = model.resolve_diarization_assets_cancellable(
        "titanet-small", explicit, _worker=_forbidden_diarization_worker,
    )
    from_cache = model.resolve_diarization_assets_cancellable(
        "titanet-small", _worker=_forbidden_diarization_worker, _cache_dir=cache,
    )

    # Then: both resolve in-process without a worker.
    assert from_directory.source == "explicit"
    assert from_cache == model.DiarizationAssets(
        segmentation=cache / names[0],
        embedding=cache / names[1],
        speaker_model="titanet-small",
        source="cache",
    )


def test_cancellable_diarization_worker_death_removes_only_owned_staging(
    tmp_path: Path,
) -> None:
    # Given: a foreign staging file and a final asset in the diarization cache.
    model = model_module()
    cache = tmp_path / "diarization"
    segmentation, embedding = diarization_names("eres2net-base")
    write_files(cache, (embedding,))
    foreign = cache / f".{segmentation}.deadbeefdeadbeef.x.tmp"
    _ = foreign.write_bytes(b"foreign")

    # When: the spawned worker exits without a message after staging both files.
    with pytest.raises(model.ModelEnvironmentError) as captured:
        model.resolve_diarization_assets_cancellable(
            "eres2net-base", _worker=dying_diarization_worker, _cache_dir=cache,
        )

    # Then: its own staging files are gone; the foreign file and the final survive.
    assert len((tmp_path / "staged.txt").read_text().splitlines()) == 2
    assert captured.value.path == cache
    assert sorted(path.name for path in cache.iterdir()) == sorted((foreign.name, embedding))


def test_interrupted_cancellable_diarization_terminates_worker_and_removes_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real spawned worker that stages both files, reports, then blocks.
    model = model_module()
    cache = tmp_path / "diarization"
    spawn = multiprocessing.get_context("spawn")
    processes: list[SpawnProcess] = []

    class InterruptingContext:
        def Queue(self) -> InterruptingQueue:
            return InterruptingQueue(ctx=spawn)

        def Process(
            self, *, target: Callable[..., None], args: tuple[object, ...],
        ) -> SpawnProcess:
            process = spawn.Process(target=target, args=args)
            processes.append(process)
            return process

    def context(method: str) -> InterruptingContext:
        assert method == "spawn"
        return InterruptingContext()

    monkeypatch.setattr(multiprocessing, "get_context", context)

    # When: the parent is interrupted as soon as the worker's message arrives.
    with pytest.raises(KeyboardInterrupt):
        model.resolve_diarization_assets_cancellable(
            "titanet-small", _worker=blocking_diarization_worker, _cache_dir=cache,
        )

    # Then: the worker was terminated and its token-scoped staging files are gone.
    [process] = processes
    assert process.exitcode == -signal.SIGTERM
    assert len((tmp_path / "staged.txt").read_text().splitlines()) == 2
    assert list(cache.iterdir()) == []
