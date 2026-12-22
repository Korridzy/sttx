# noqa: SIZE_OK because both real gates share this fingerprint-bound fixture and worker module
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
from itertools import groupby
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Final, final

from numpy.typing import NDArray
import numpy as np
from sttx import backend_contract as pins
from sttx import diarization, model as models
from sttx.model import DOWNLOAD_TIMEOUT_SECONDS, DiarizationAssets

from .real_pipeline_artifacts import JsonValue, asset_identity, json_mapping, sha256 as file_sha256
from .real_pipeline_checks import stdout_paths, traced_sttx
from .real_pipeline_media import run_ffmpeg, write_silence_wav
from .real_pipeline_runner import (
    CacheEnv, CommandResult, Resources, invalid_asset_run, measure_sttx, poisoned_env,
    run_sttx, seeded_env,
)

EXPECTED_FIXTURE_PATTERN: Final = (
    "SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00",
)


def stamping_worker(messages: Queue[diarization.Message], request: diarization.Request) -> None:
    import sherpa_onnx

    native = sherpa_onnx.OfflineSpeakerDiarization
    root = Path(os.environ["STTX_PROBE_ROOT"])

    @final
    class Proxy:
        def __init__(self, config: sherpa_onnx.OfflineSpeakerDiarizationConfig) -> None:
            self.raw = native(config)
            self.sample_rate = self.raw.sample_rate

        def process(
            self, samples: NDArray[np.float32], callback: Callable[[int, int], int],
        ) -> sherpa_onnx.OfflineSpeakerDiarizationResult:
            with (root / "ready.fifo").open("w") as fifo:
                entry = time.monotonic_ns() // 1000
                _ = fifo.write(f"{os.getpid()}\t{entry}\n")
            try:
                return self.raw.process(samples, callback)
            finally:
                returned = time.monotonic_ns() // 1000
                _ = (root / "returned").write_text(f"{entry}\t{returned}")

    setattr(sherpa_onnx, "OfflineSpeakerDiarization", Proxy)
    diarization._diarize_worker(messages, request)


def staging_worker(
    messages: Queue[models.DiarizationMessage], token: str,
    speaker: pins.SpeakerModel, cache: Path,
) -> None:
    del messages
    ready = Path(os.environ["STTX_PROBE_ROOT"]) / "ready.fifo"

    def hold(url: str, path: Path) -> None:
        assert url == pins.DIARIZATION_SEGMENTATION["url"]
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            with path.open("wb") as output:
                _ = output.write(response.read(4096))
                output.flush()
                os.fsync(output.fileno())
            with ready.open("w") as fifo:
                _ = fifo.write(f"{os.getpid()}\t{path}\n")
            signal.pause()

    _ = models.resolve_diarization_assets(
        speaker, _cache_dir=cache, _staging_token=token, _downloader=hold,
    )


def fetch_pinned(url: str, sha256: str, destination: Path) -> None:
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        path = Path(staging) / destination.name
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            with path.open("wb") as output:
                shutil.copyfileobj(response, output)
                output.flush()
                os.fsync(output.fileno())
        digest = file_sha256(path)
        if digest != sha256:
            raise AssertionError(f"{url} SHA-256 mismatch: {digest} != {sha256}")
        os.replace(path, destination)


def speaker_pattern(labels: Iterable[str]) -> tuple[str, ...]:
    return tuple(label for label, _ in groupby(labels))


def diarization_asset_identity(
    assets: DiarizationAssets,
) -> Mapping[str, Mapping[str, JsonValue]]:
    return {
        "segmentation": asset_identity(assets.segmentation),
        "embedding": asset_identity(assets.embedding),
    }


def _segments(document: Mapping[str, JsonValue]) -> list[Mapping[str, JsonValue]]:
    segments = document["segments"]
    assert isinstance(segments, list)
    return [json_mapping(item, "segment") for item in segments]


def _document(result: CommandResult) -> Mapping[str, JsonValue]:
    assert result.returncode == 0, result.to_json()
    return json_mapping(json.loads(stdout_paths(result.stdout)[0].read_bytes()), "transcript")


def _labels(result: CommandResult) -> list[str]:
    labels: list[str] = []
    for segment in _segments(_document(result)):
        label = segment["speaker"]
        assert isinstance(label, str) and re.fullmatch(r"SPEAKER_\d{2,}", label)
        labels.append(label)
    return labels


def _assets(env: CacheEnv, model: pins.SpeakerModel) -> DiarizationAssets:
    cache = Path(env.values["HOME"]) / ".cache" / "sttx" / "diarization"
    return DiarizationAssets(
        cache / pins.DIARIZATION_SEGMENTATION["filename"],
        cache / pins.DIARIZATION_EMBEDDINGS[model]["filename"], model,
    )


def _configuration(
    media: Path, bundle: Path, model: pins.SpeakerModel,
    plain: Mapping[str, JsonValue], baseline: Resources,
) -> dict[str, JsonValue]:
    root = media.parent / model
    env = seeded_env(root, bundle)
    assert not {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}.intersection(env.subprocess_env())
    args = ("--diarize", "--speaker-model", model)
    assets = _assets(env, model)
    cache = assets.segmentation.parent
    assert not cache.exists()
    cold = run_sttx(media, root / "cold", env=env, extra_args=args)
    labels = _labels(cold)
    assert set(cache.iterdir()) == {assets.segmentation, assets.embedding}
    identity = diarization_asset_identity(assets)
    assert identity["segmentation"]["sha256"] == pins.DIARIZATION_SEGMENTATION["sha256"]
    assert identity["embedding"]["sha256"] == pins.DIARIZATION_EMBEDDINGS[model]["sha256"]
    pattern = speaker_pattern(labels)
    assert len(set(labels)) == 2 and pattern == EXPECTED_FIXTURE_PATTERN
    segments = _segments(_document(cold))
    assert " ".join(str(segment["text"]) for segment in segments) == plain["text"]
    transcript, txt = stdout_paths(cold.stdout)
    lines = txt.read_text().splitlines()
    assert len(lines) == len(labels)
    assert all(line.startswith(label + ": ") for line, label in zip(lines, labels, strict=True))
    expected = transcript.read_bytes()
    stamped = run_sttx(media, root / "ts", env=env, extra_args=(*args, "-ts"), offline=True)
    assert stamped.returncode == 0, stamped.to_json()
    assert stdout_paths(stamped.stdout)[0].read_bytes() == expected
    warm = traced_sttx(media, root / "warm", env, prefix=root / "warm.trace", extra_args=args)
    assert stdout_paths(warm.stdout)[0].read_bytes() == expected
    flat = root / "flat"
    _ = shutil.copytree(cache, flat)
    explicit = traced_sttx(
        media, root / "explicit", poisoned_env(root / "poison"), poisoned=True,
        prefix=root / "explicit.trace",
        extra_args=(*args, "--model-dir", str(bundle), "--diarization-model-dir", str(flat)),
    )
    assert stdout_paths(explicit.stdout)[0].read_bytes() == expected
    usage = measure_sttx((str(media), "-d", str(root / "cost"), *args), env, baseline.audio_seconds)
    other: pins.SpeakerModel = "eres2net-base" if model == "titanet-small" else "titanet-small"
    before = assets.segmentation.stat()
    switched = run_sttx(
        media, root / "switch", env=env, extra_args=("--diarize", "--speaker-model", other),
    )
    assert switched.returncode == 0, switched.to_json()
    after = assets.segmentation.stat()
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
    assert assets.embedding.is_file()
    assert file_sha256(_assets(env, other).embedding) == pins.DIARIZATION_EMBEDDINGS[other]["sha256"]
    return {
        "env": env.json(), "assets": identity, "speaker_pattern": list(pattern),
        "word_conservation": True, "txt_labels": True, "timestamp_json_identical": True,
        "cold_anonymous": True, "segmentation_reused": True, "first_embedding_retained": True,
        "switched_to": other, "warm_offline_identical": True, "explicit_offline_identical": True,
        "resources": {
            **asdict(usage), "wall_delta_seconds": usage.wall_seconds - baseline.wall_seconds,
            "cpu_delta_seconds": usage.cpu_seconds - baseline.cpu_seconds,
        },
    }


def _failure_cases(media: Path, bundle: Path, flat: Path) -> dict[str, JsonValue]:
    root = media.parent
    missing = root / "missing"
    missing.mkdir()
    other = pins.DIARIZATION_EMBEDDINGS["eres2net-base"]["filename"]
    _ = shutil.copy2(root / "eres2net-base" / "flat" / other, missing)
    args = ("--diarize", "--model-dir", str(bundle))
    results: dict[str, JsonValue] = {}
    for name, extra, code in (
        ("missing_embedding", ("--diarization-model-dir", str(missing)), 1),
        ("missing_directory", (), 2),
    ):
        out = root / name
        result = traced_sttx(
            media, out, poisoned_env(root / f"poison-{name}"), prefix=root / f"{name}.trace",
            extra_args=(*args, *extra), poisoned=True, expected=code,
        )
        assert "error:" in result.stderr and not result.stdout and not list(out.glob("*"))
        assert (pins.DIARIZATION_EMBEDDINGS["titanet-small"]["filename"] if code == 1
                else "--diarization-model-dir") in result.stderr
        results[name] = result.returncode
    for case in ("text_embedding", "wrong_segmentation"):
        invalid = root / case
        _ = shutil.copytree(flat, invalid)
        embedding = invalid / pins.DIARIZATION_EMBEDDINGS["titanet-small"]["filename"]
        if case == "text_embedding":
            _ = embedding.write_text("not a model")
        else:
            _ = shutil.copy2(embedding, invalid / pins.DIARIZATION_SEGMENTATION["filename"])
        env = poisoned_env(root / f"poison-{case}")
        tmp = root / f"tmp-{case}"
        tmp.mkdir()
        env.values["TMPDIR"] = str(tmp)
        out = root / f"out-{case}"
        result = invalid_asset_run(
            (str(media), "-d", str(out), *args, "--diarization-model-dir", str(invalid)), env,
        )
        assert result.returncode == 2 and "error: diarization failed:" in result.stderr, result
        assert not result.stdout and not list(out.glob("*")) and not list(tmp.iterdir())
        results[case] = result.returncode
    return results


def checked_warning_request(warning: Mapping[str, JsonValue], n: int, found: int) -> int:
    assert warning["warning"] == "speaker_count_mismatch"
    requested = warning["requested_speakers"]
    reported = warning["found_speakers"]
    assert type(requested) is int and requested == n
    assert type(reported) is int and reported == found
    return requested


def _speaker_counts(media: Path, bundle: Path, flat: Path) -> dict[str, JsonValue]:
    root = media.parent
    env = poisoned_env(root / "count-poison")
    args = ("--diarize", "--diarization-model-dir", str(flat))

    def run(source: Path, n: int, *flags: str) -> CommandResult:
        count = ("--num-speakers", str(n)) if n else ()
        return run_sttx(
            source, root / f"{source.stem}-{n}-{len(flags)}", env=env, offline=True,
            model_dir=bundle, extra_args=(*args, *count, *flags),
        )

    silence = write_silence_wav(root / "silence.wav")
    for n in (0, 2):
        result = run(silence, n)
        assert _document(result)["segments"] == []
        warnings = [line for line in result.stderr.splitlines() if line.startswith("warning:")]
        assert warnings == ["warning: no speech detected"]
        assert "offline-speaker-diarization" not in result.stderr
    full: list[int] = []
    for n in (1, 2):
        result = run(media, n)
        full.append(len(set(_labels(result))))
        assert full[-1] == n and "warning:" not in result.stderr
    clip = root / "clip.wav"
    run_ffmpeg(["-ss", "7", "-t", "9", "-i", str(media), str(clip)])
    counts: list[int] = []
    mismatches: list[int] = []
    for n in (1, 3):
        result = run(clip, n, "-v", "--log-format", "json")
        assert _document(result)["segments"]
        records = [json_mapping(json.loads(line), "event") for line in result.stderr.splitlines()]
        completed, = [item for item in records if item["event"] == "diarization_completed"]
        found = completed["speaker_count"]
        assert type(found) is int and found > 0
        counts.append(found)
        events = [item for item in records if item["event"] == "warning"]
        if n != found:
            warning, = events
            mismatches.append(checked_warning_request(warning, n, found))
        else:
            assert not events
    assert counts[0] == counts[1] and mismatches
    request = mismatches[0]
    text = run(clip, request, "-v")
    assert text.returncode == 0, text
    line = f"warning: requested {request} speakers but diarization found {counts[0]}"
    assert text.stderr.splitlines().count(line) == 1
    return {
        "silence_auto_and_requested": True, "full_counts": full, "clip_counts": counts,
        "clip_warning_requests": mismatches, "text_warning": line,
    }


def prove_diarization(root: Path, bundle: Path) -> dict[str, JsonValue]:
    media = root / "fixture.wav"
    fetch_pinned(pins.DIARIZATION_FIXTURE_URL, pins.DIARIZATION_FIXTURE_SHA256, media)
    env = seeded_env(root / "plain", bundle)
    plain = _document(run_sttx(media, env.root / "out", env=env))
    assert plain["text"] and all("speaker" not in item for item in _segments(plain))
    assert not _assets(env, pins.DEFAULT_SPEAKER_MODEL).segmentation.parent.exists()
    duration = plain["duration"]
    assert isinstance(duration, (float, int)) and duration > 10
    baseline = measure_sttx((str(media), "-d", str(env.root / "cost")), env, duration)
    flat = root / "titanet-small" / "flat"
    return {
        "fixture": {**asset_identity(media), "url": pins.DIARIZATION_FIXTURE_URL},
        "plain_resources": asdict(baseline), "rss_scope": "largest process, not a sum",
        "plain_cache_absent": True, "plain_speaker_absent": True,
        "configurations": {
            model: _configuration(media, bundle, model, plain, baseline)
            for model in pins.SPEAKER_MODELS
        },
        "failure_exits": _failure_cases(media, bundle, flat),
        "invalid_assets_clean": True,
        **_speaker_counts(media, bundle, flat),
    }
