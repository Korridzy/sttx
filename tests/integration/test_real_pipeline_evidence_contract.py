# noqa: SIZE_OK because evidence scenarios share one canonical valid payload
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from collections.abc import Mapping

import pytest
from sttx import backend_contract as pins

from .real_pipeline_artifacts import JsonValue, copy_bundle, json_mapping
from .real_pipeline_diarization import EXPECTED_FIXTURE_PATTERN, checked_warning_request, fetch_pinned
from .real_pipeline_evidence_contract import (
    EvidenceContractError,
    assert_todo10_contract,
)
from .real_pipeline_signal_process import FifoBarrier


def test_flat_bundle_replaces_read_only_files_on_rerun(tmp_path: Path) -> None:
    from sttx.model import resolve_bundle
    from ..model_helpers import ALL_NAMES, write_files

    source = tmp_path / "source"
    destination = tmp_path / "flat"
    write_files(source, ALL_NAMES)
    write_files(destination, ALL_NAMES, prefix=b"old-")
    encoder = destination / "encoder.int8.onnx"
    encoder.chmod(0o444)
    with encoder.open("rb") as previous:
        _ = copy_bundle(resolve_bundle(source), destination)
        assert previous.read() == b"old-encoder.int8.onnx"
    assert encoder.read_bytes() == b"asset-encoder.int8.onnx"
    assert set(destination.iterdir()) == {destination / name for name in ALL_NAMES}


def test_fetch_pinned_rejects_wrong_digest_without_publishing(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    _ = source.write_bytes(b"unexpected content")
    destination = tmp_path / "fixture.wav"

    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        fetch_pinned(source.as_uri(), "0" * 64, destination)

    assert not destination.exists()
    assert list(tmp_path.iterdir()) == [source]


def test_fifo_barrier_waits_for_child_record(tmp_path: Path) -> None:
    fifo = tmp_path / "announced"
    with FifoBarrier.open(fifo, "delivered") as barrier:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import os\n"
                    f"fd = os.open({str(fifo)!r}, os.O_WRONLY)\n"
                    "os.write(fd, b'decode_entered\\n')\n"
                    "os.close(fd)\n"
                ),
            ],
            text=True,
        )
        assert barrier.wait(process, timeout=1.0) == "decode_entered"
    assert process.wait(timeout=1.0) == 0


def test_fifo_barrier_kills_silent_child_on_bounded_timeout(tmp_path: Path) -> None:
    fifo = tmp_path / "silent"
    with FifoBarrier.open(fifo, "silent barrier") as barrier:
        process = subprocess.Popen(
            [sys.executable, "-c", "import signal; signal.pause()"],
            text=True,
        )
        with pytest.raises(AssertionError, match="silent barrier.*timed out"):
            _ = barrier.wait(process, timeout=0.1)
    assert process.wait(timeout=1.0) != 0


def test_fifo_barrier_names_child_that_exits_before_record(tmp_path: Path) -> None:
    fifo = tmp_path / "exited"
    with FifoBarrier.open(fifo, "exit barrier") as barrier:
        process = subprocess.Popen(
            [sys.executable, "-c", "raise SystemExit(3)"],
            text=True,
        )
        with pytest.raises(AssertionError, match="exit barrier.*child exited first"):
            _ = barrier.wait(process, timeout=0.5)
    assert process.wait(timeout=1.0) == 3


@pytest.mark.parametrize("after_audio", [False, True])
@pytest.mark.parametrize("exception_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_failed_pipeline_lifecycle_preserves_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    after_audio: bool,
    exception_type: type[BaseException],
) -> None:
    from sttx import model
    from sttx.backend_contract import PARAKEET_REVISION
    from ..model_helpers import ALL_NAMES, write_files
    from . import test_real_pipeline as pipeline

    failure = exception_type("injected lifecycle failure")
    identity = tmp_path / "evidence" / "pipeline.json"
    identity.parent.mkdir()
    _ = identity.write_text('{"gate":{"verdict":"pass","assertion":"stale"}}')
    _ = (identity.parent / "task-10-sttx-python-transcriber.log").write_text("FAILED: stale\n")
    _ = (identity.parent / "task-10-done-claim.json").write_text('{"status":"stale pass"}')
    audio = tmp_path / "qa-wav-cache" / "en.wav"
    snapshot = tmp_path / "snapshots" / PARAKEET_REVISION
    write_files(snapshot, ALL_NAMES)
    bundle = model.resolve_bundle(snapshot)

    def acquire() -> model.ModelBundle:
        started = _read_evidence(identity)
        assert started["gate"] == {"verdict": "started", "assertion": None}
        if not after_audio:
            raise failure
        return bundle

    def acquire_audio(**_kwargs: JsonValue) -> str:
        audio.parent.mkdir()
        _ = audio.write_bytes(b"owned audio")
        return str(audio)

    def fail_sample_rate(_path: Path) -> int:
        raise failure

    monkeypatch.setattr(model, "resolve_bundle", acquire)
    monkeypatch.setattr(pipeline, "hf_hub_download", acquire_audio)
    monkeypatch.setattr(pipeline, "environment_identity", lambda: {"probe": "offline"})
    monkeypatch.setattr(pipeline, "_sample_rate", fail_sample_rate)

    with pytest.raises(exception_type) as captured:
        pipeline.test_real_pinned_pipeline_gate(tmp_path, monkeypatch, identity)

    assert captured.value is failure
    evidence = _read_evidence(identity)
    assert evidence["gate"] == {
        "verdict": "fail",
        "assertion": f"{exception_type.__name__}: injected lifecycle failure",
    }
    assert evidence["failure"] == {
        "type": exception_type.__name__, "message": "injected lifecycle failure",
    }
    assert evidence["environment"] == {"probe": "offline"}
    from scripts.compute_backend_fingerprint import fingerprint

    assert evidence["venv"] == sys.prefix
    assert evidence["executable"] == sys.executable
    assert evidence["fingerprint"] == fingerprint(require_sources=True)
    assert evidence["commands"] == {}
    if after_audio:
        assert json_mapping(evidence["model"], "model")["commit"] == PARAKEET_REVISION
    cleanup = _read_evidence(identity.parent / "task-10-cleanup-receipt.json")
    assert cleanup == evidence["cleanup"]
    assert cleanup["qa_wav_cache_removed"] is True
    assert cleanup["qa_en_wav_deleted"] is True
    assert not audio.exists()
    assert not audio.parent.exists()
    lines = (identity.parent / "task-10-sttx-python-transcriber.log").read_text().splitlines()
    assert sum("FAILED:" in line for line in lines) == 1
    assert not list(identity.parent.glob("*.tmp"))
    assert not (identity.parent / "task-10-done-claim.json").exists()


@pytest.mark.parametrize("target", ["pipeline.json", "task-10-cleanup-receipt.json"])
@pytest.mark.parametrize("secondary_type", [OSError, KeyboardInterrupt])
def test_pipeline_writer_failure_preserves_original_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    secondary_type: type[BaseException],
) -> None:
    from sttx import model
    from . import test_real_pipeline as pipeline

    failure = RuntimeError("original acquisition error")
    identity = tmp_path / "evidence" / "pipeline.json"
    replace = os.replace

    def broken_replace(source: Path, destination: Path) -> None:
        if destination.name == target:
            raise secondary_type("secondary writer error")
        replace(source, destination)

    def acquire() -> model.ModelBundle:
        monkeypatch.setattr(os, "replace", broken_replace)
        raise failure

    monkeypatch.setattr(model, "resolve_bundle", acquire)
    monkeypatch.setattr(pipeline, "environment_identity", lambda: {"probe": "offline"})
    with pytest.raises(RuntimeError) as captured:
        pipeline.test_real_pinned_pipeline_gate(tmp_path, monkeypatch, identity)

    assert captured.value is failure
    assert any("secondary writer error" in note for note in failure.__notes__)
    assert not list(identity.parent.glob("*.tmp"))
    evidence = _read_evidence(identity)
    if target == "pipeline.json":
        assert json_mapping(evidence["gate"], "gate")["verdict"] == "started"
        receipt = _read_evidence(identity.parent / "task-10-cleanup-receipt.json")
        assert receipt["qa_wav_cache_removed"] is True
    else:
        assert json_mapping(evidence["gate"], "gate")["verdict"] == "fail"
        assert json_mapping(evidence["failure"], "failure")["message"] == "original acquisition error"


def _read_evidence(path: Path) -> Mapping[str, JsonValue]:
    payload: JsonValue = json.loads(path.read_text())
    return json_mapping(payload, "evidence")

def test_current_false_positive_evidence_is_rejected_when_present(tmp_path: Path) -> None:
    payload = _valid_evidence(tmp_path)
    model = payload["model"]
    assert isinstance(model, dict)
    assets = model["assets"]
    assert isinstance(assets, dict)
    encoder = assets["encoder"]
    assert isinstance(encoder, dict)
    encoder["path"] = str(tmp_path / "outside-cache" / "encoder.int8.onnx")
    with pytest.raises(
        EvidenceContractError,
        match="outside isolated HF cache",
    ):
        assert_todo10_contract(payload)


def test_warm_identity_and_metadata_are_required(tmp_path: Path) -> None:
    evidence = _valid_evidence(tmp_path)
    evidence.pop("warm_identity")
    with pytest.raises(EvidenceContractError, match="warm_identity"):
        assert_todo10_contract(evidence)

    evidence = _valid_evidence(tmp_path)
    warm = evidence["warm_identity"]
    assert isinstance(warm, dict)
    warm["commit"] = "different"
    with pytest.raises(EvidenceContractError, match="warm commit"):
        assert_todo10_contract(evidence)

    for field in ("path", "resolved_path", "size", "sha256"):
        evidence = _valid_evidence(tmp_path)
        warm = evidence["warm_identity"]
        assert isinstance(warm, dict)
        assets = warm["assets"]
        assert isinstance(assets, dict)
        encoder = assets["encoder"]
        assert isinstance(encoder, dict)
        encoder[field] = "different" if field != "size" else 1
        with pytest.raises(EvidenceContractError, match=rf"warm encoder\.{field}"):
            assert_todo10_contract(evidence)

    evidence = _valid_evidence(tmp_path)
    evidence["cold_warm_identity_match"] = False
    with pytest.raises(EvidenceContractError, match="comparison"):
        assert_todo10_contract(evidence)

    evidence = _valid_evidence(tmp_path)
    model = evidence["model"]
    assert isinstance(model, dict)
    model.pop("repo_id")
    with pytest.raises(EvidenceContractError, match="repo_id"):
        assert_todo10_contract(evidence)

    evidence = _valid_evidence(tmp_path)
    qa_wav = evidence["qa_wav"]
    assert isinstance(qa_wav, dict)
    qa_wav.pop("sample_rate")
    with pytest.raises(EvidenceContractError, match="sample_rate"):
        assert_todo10_contract(evidence)


def test_qa_wav_source_sample_rate_accepts_observed_upstream_rate(tmp_path: Path) -> None:
    evidence = _valid_evidence(tmp_path)
    qa_wav = evidence["qa_wav"]
    assert isinstance(qa_wav, dict)
    qa_wav["sample_rate"] = 24000
    assert_todo10_contract(evidence)

    for invalid_rate in (0, -24000, "24000"):
        evidence = _valid_evidence(tmp_path)
        qa_wav = evidence["qa_wav"]
        assert isinstance(qa_wav, dict)
        qa_wav["sample_rate"] = invalid_rate
        with pytest.raises(EvidenceContractError, match="sample_rate|positive integer"):
            assert_todo10_contract(evidence)


def test_signal_barriers_reject_bookkeeping_and_incomplete_decode_proofs(
    tmp_path: Path,
) -> None:
    evidence = _valid_evidence(tmp_path)
    hf_probe = _first_probe(evidence, "hf", "SIGINT")
    for partial in (
        tmp_path / "cold" / "hf" / "xet" / "logs" / "xet.log",
        tmp_path / "cold" / "hf" / "xet" / "CACHEDIR.TAG",
        tmp_path / "cold" / "hf" / "xet" / "metadata" / "tree.json",
        tmp_path / "cold" / "hf" / "hub" / "refs" / "main",
    ):
        hf_probe["barrier"] = {
            "partial_asset_candidates": [str(partial)],
            "partial_asset_kinds": {str(partial): "xet_data_partial"},
            "partial_asset_sizes": {str(partial): 40},
            "process_live_at_barrier": True,
            "runtime_complete_count": 0,
            "missing_runtime_finals": ["encoder.int8.onnx"],
        }
        with pytest.raises(EvidenceContractError, match="bookkeeping"):
            assert_todo10_contract(evidence)

    evidence = _valid_evidence(tmp_path)
    hf_probe = _first_probe(evidence, "hf", "SIGINT")
    partial = tmp_path / "cold" / "hf" / "xet" / "chunk-cache" / "runtime.chunk"
    hf_probe["barrier"] = {
        "partial_asset_candidates": [str(partial)],
        "partial_asset_kinds": {str(partial): "xet_data_partial"},
        "partial_asset_sizes": {str(partial): 40},
        "process_live_at_barrier": True,
        "runtime_complete_count": 0,
        "missing_runtime_finals": ["encoder.int8.onnx"],
    }
    assert_todo10_contract(evidence)

    evidence = _valid_evidence(tmp_path)
    silero_probe = _first_probe(evidence, "silero", "SIGINT")
    silero_probe["barrier"] = {
        "ready": str(tmp_path / ".silero_vad.onnx.tmp"),
        "staged_path": str(tmp_path / ".silero_vad.onnx.tmp"),
        "official_url": "https://example.invalid/silero_vad.onnx",
    }
    with pytest.raises(EvidenceContractError, match="staged_size"):
        assert_todo10_contract(evidence)

    evidence = _valid_evidence(tmp_path)
    decode_probe = _first_probe(evidence, "native_decode", "SIGTERM")
    decode_probe["barrier"] = {
        "native_entry_us": 1_000_000,
        "signal_sent_us": 1_500_000,
        "native_return_us": 6_000_000,
        "control_native_us": 5_000_000,
        "output_finals_exist": False,
    }
    with pytest.raises(EvidenceContractError, match="real decode marker"):
        assert_todo10_contract(evidence)

    # A signal that landed before the native call began leaves a near-empty
    # interval, which the control comparison must reject.
    for entered, sent, returned in ((1_000_000, 1_000_050, 1_000_100), (1_000_000, 1_500_000, 3_400_000)):
        evidence = _valid_evidence(tmp_path)
        decode_probe = _first_probe(evidence, "native_decode", "SIGINT")
        barrier = decode_probe["barrier"]
        assert isinstance(barrier, dict)
        barrier["native_entry_us"] = entered
        barrier["signal_sent_us"] = sent
        barrier["native_return_us"] = returned
        with pytest.raises(EvidenceContractError, match="unsignalled control decode"):
            assert_todo10_contract(evidence)

    for control in (0, -1):
        evidence = _valid_evidence(tmp_path)
        decode_probe = _first_probe(evidence, "native_decode", "SIGTERM")
        barrier = decode_probe["barrier"]
        assert isinstance(barrier, dict)
        barrier["control_native_us"] = control
        with pytest.raises(EvidenceContractError, match="unsignalled control decode"):
            assert_todo10_contract(evidence)

    # The signal must land strictly between native entry and native return: before
    # entry and after return are exactly the orderings that prove nothing.
    for sent in (999_999, 1_000_000, 6_000_000, 6_000_001):
        evidence = _valid_evidence(tmp_path)
        decode_probe = _first_probe(evidence, "native_decode", "SIGTERM")
        barrier = decode_probe["barrier"]
        assert isinstance(barrier, dict)
        barrier["signal_sent_us"] = sent
        with pytest.raises(EvidenceContractError, match="inside the native call"):
            assert_todo10_contract(evidence)

    evidence = _valid_evidence(tmp_path)
    decode_probe = _first_probe(evidence, "native_decode", "SIGINT")
    barrier = decode_probe["barrier"]
    assert isinstance(barrier, dict)
    barrier["native_entry_us"] = True
    with pytest.raises(EvidenceContractError, match="native_entry_us is not an integer"):
        assert_todo10_contract(evidence)

    evidence = _valid_evidence(tmp_path)
    decode_probe = _first_probe(evidence, "native_decode", "SIGTERM")
    barrier = decode_probe["barrier"]
    assert isinstance(barrier, dict)
    barrier["output_finals_exist"] = True
    with pytest.raises(EvidenceContractError, match="final outputs"):
        assert_todo10_contract(evidence)


def test_cancellable_acquisition_signal_phases_are_required(tmp_path: Path) -> None:
    # Given otherwise valid evidence without production acquisition probes.
    evidence = _valid_evidence(tmp_path)
    signals = evidence["signals"]
    assert isinstance(signals, dict)
    probes = signals["probes"]
    assert isinstance(probes, list)
    signals["probes"] = [
        probe
        for probe in probes
        if isinstance(probe, dict) and probe["phase"] != "cancellable_acquisition"
    ]

    # When/Then the evidence contract rejects the missing production path.
    with pytest.raises(EvidenceContractError, match="missing signal probes"):
        assert_todo10_contract(evidence)


def test_cancellable_acquisition_signal_phase_rejects_staging_residue(
    tmp_path: Path,
) -> None:
    # Given production acquisition evidence that retains its staging file.
    evidence = _valid_evidence(tmp_path)
    probe = _first_probe(evidence, "cancellable_acquisition", "SIGINT")
    probe["staging"] = [".silero_vad.onnx.token.tmp"]

    # When/Then the evidence contract rejects the leaked staging file.
    with pytest.raises(EvidenceContractError, match="left Silero staging"):
        assert_todo10_contract(evidence)


def test_cleanup_probe_inside_pytest_must_be_marked_non_final(tmp_path: Path) -> None:
    evidence = _valid_evidence(tmp_path)
    cleanup = evidence["cleanup"]
    assert isinstance(cleanup, dict)
    cleanup["live_process_probe"] = {
        "phase": "final",
        "requires_post_pytest_refresh": False,
        "returncode": 0,
        "output": "123 pytest -q -m integration tests/integration/test_real_pipeline.py",
    }
    with pytest.raises(EvidenceContractError, match="non-final marker"):
        assert_todo10_contract(evidence)


@pytest.mark.parametrize(("fault", "reason"), [
    ("missing configuration", "configurations"),
    ("wrong hash", "embedding.sha256"),
    ("wrong pattern", "speaker_pattern"),
    ("missing phase", "missing signal probes"),
])
def test_rejects_incomplete_diarization_evidence(tmp_path: Path, fault: str, reason: str) -> None:
    evidence = _valid_evidence(tmp_path)
    diar = evidence["diarization"]
    assert isinstance(diar, dict)
    configs = diar["configurations"]
    assert isinstance(configs, dict)
    config = configs["eres2net-base"]
    assert isinstance(config, dict)
    match fault:
        case "missing configuration":
            del configs["eres2net-base"]
        case "wrong hash":
            assets = config["assets"]
            assert isinstance(assets, dict)
            embedding = assets["embedding"]
            assert isinstance(embedding, dict)
            embedding["sha256"] = pins.DIARIZATION_EMBEDDINGS["titanet-small"]["sha256"]
        case "wrong pattern":
            config["speaker_pattern"] = ["SPEAKER_00", "SPEAKER_01"]
        case "missing phase":
            signals = evidence["signals"]
            assert isinstance(signals, dict)
            probes = signals["probes"]
            assert isinstance(probes, list)
            probes.remove(_first_probe(evidence, "diarize", "SIGTERM"))
        case _:
            raise AssertionError(fault)
    with pytest.raises(EvidenceContractError, match=reason):
        assert_todo10_contract(evidence)


@pytest.mark.parametrize("field", ["full_counts", "clip_warning_requests", "clip_counts"])
@pytest.mark.parametrize("invalid", [True, 1.0])
def test_rejects_noninteger_speaker_evidence(tmp_path: Path, field: str, invalid: bool | float) -> None:
    evidence = _valid_evidence(tmp_path)
    diar = evidence["diarization"]
    assert isinstance(diar, dict)
    if field == "clip_counts":
        diar.update(
            clip_counts=[1, 1], clip_warning_requests=[3],
            text_warning="warning: requested 3 speakers but diarization found 1",
        )
    assert_todo10_contract(evidence)
    values = diar[field]
    assert isinstance(values, list)
    values[1 if field == "clip_counts" else 0] = invalid
    document = json_mapping(json.loads(json.dumps(evidence)), "evidence")
    with pytest.raises(EvidenceContractError, match=field):
        assert_todo10_contract(document)


@pytest.mark.parametrize(("requested", "found"), [(1, 2), (3, 1)])
@pytest.mark.parametrize("invalid", [True, 1.0])
def test_rejects_noninteger_live_warning(requested: int, found: int, invalid: bool | float) -> None:
    warning: dict[str, JsonValue] = {
        "warning": "speaker_count_mismatch",
        "requested_speakers": requested,
        "found_speakers": found,
    }
    assert checked_warning_request(warning, requested, found) == requested
    warning["requested_speakers" if requested == 1 else "found_speakers"] = invalid
    with pytest.raises(AssertionError):
        _ = checked_warning_request(warning, requested, found)


def _valid_diarization(tmp_path: Path) -> dict[str, JsonValue]:
    resources = {"audio_seconds": 54.0, "wall_seconds": 8.0, "cpu_seconds": 7.0, "peak_rss_kb": 1234}
    configs: dict[str, JsonValue] = {}
    for model in pins.SPEAKER_MODELS:
        other = "eres2net-base" if model == "titanet-small" else "titanet-small"
        home = tmp_path / model / "home"
        assets: dict[str, JsonValue] = {}
        for key, pin in (
            ("segmentation", pins.DIARIZATION_SEGMENTATION),
            ("embedding", pins.DIARIZATION_EMBEDDINGS[model]),
        ):
            path = str(home / ".cache" / "sttx" / "diarization" / pin["filename"])
            assets[key] = {"path": path, "resolved_path": path, "size": 64, "sha256": pin["sha256"]}
        configs[model] = {
            "env": {"values": {"HOME": str(home)}}, "assets": assets,
            "speaker_pattern": list(EXPECTED_FIXTURE_PATTERN), "word_conservation": True,
            "txt_labels": True, "timestamp_json_identical": True, "cold_anonymous": True,
            "segmentation_reused": True, "first_embedding_retained": True, "switched_to": other,
            "warm_offline_identical": True, "explicit_offline_identical": True,
            "resources": {
                **resources, "wall_seconds": 10.0, "cpu_seconds": 9.0,
                "wall_delta_seconds": 2.0, "cpu_delta_seconds": 2.0,
            },
        }
    fixture = str(tmp_path / "fixture.wav")
    return {
        "wall_seconds": 100.0, "configurations": configs,
        "fixture": {
            "url": pins.DIARIZATION_FIXTURE_URL, "sha256": pins.DIARIZATION_FIXTURE_SHA256,
            "path": fixture, "resolved_path": fixture, "size": 64,
        },
        "plain_resources": resources, "rss_scope": "largest process, not a sum",
        "plain_cache_absent": True, "plain_speaker_absent": True, "invalid_assets_clean": True,
        "failure_exits": {
            "missing_embedding": 1, "missing_directory": 2, "text_embedding": 2,
            "wrong_segmentation": 2,
        },
        "silence_auto_and_requested": True, "full_counts": [1, 2], "clip_counts": [2, 2],
        "clip_warning_requests": [1, 3],
        "text_warning": "warning: requested 1 speakers but diarization found 2",
    }


def _valid_evidence(tmp_path: Path) -> dict[str, JsonValue]:
    repo_id = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    commit = "commit"
    hf_hub = tmp_path / "cold" / "hf" / "hub"
    snapshot = hf_hub / "models--repo" / "snapshots" / commit
    blob = hf_hub / "models--repo" / "blobs" / "hash"
    assets = {
        name: {
            "path": str(snapshot / filename),
            "resolved_path": str(blob / filename),
            "size": 64,
            "sha256": f"{name}-sha256",
        }
        for name, filename in {
            "encoder": "encoder.int8.onnx",
            "decoder": "decoder.int8.onnx",
            "joiner": "joiner.int8.onnx",
            "tokens": "tokens.txt",
        }.items()
    }
    assets["silero"] = {
        "path": str(tmp_path / "cold" / "home" / ".cache" / "sttx" / "silero_vad.onnx"),
        "resolved_path": str(tmp_path / "cold" / "home" / ".cache" / "sttx" / "silero_vad.onnx"),
        "size": 64,
        "sha256": "silero-sha256",
    }
    warm_assets = {name: dict(identity) for name, identity in assets.items()}
    probes: list[JsonValue] = []
    for phase in ("hf", "silero", "cancellable_acquisition", "native_decode", "diarize_assets", "diarize"):
        for signum in ("SIGINT", "SIGTERM"):
            probes.append({
                "phase": phase,
                "signum": signum,
                "barrier": _barrier(tmp_path, phase),
                "staging": [],
                "root": str(tmp_path),
                "stdout": "",
                "live_after": False,
                "returncode": 130 if signum == "SIGINT" else 143,
            })
    return {
        "wall_seconds": 300.0,
        "diarization": _valid_diarization(tmp_path),
        "cold_env": {"values": {"HF_HUB_CACHE": str(hf_hub)}},
        "model": {
            "repo_id": repo_id,
            "silero_official_url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
            "commit": commit,
            "assets": assets,
        },
        "qa_wav": {
            "runtime_asset": False,
            "repo_id": repo_id,
            "commit": commit,
            "sample_rate": 24000,
            "path": str(tmp_path / "en.wav"),
            "size": 64,
            "sha256": "qa-wav-sha256",
        },
        "warm_identity": {"repo_id": repo_id, "commit": commit, "assets": warm_assets},
        "cold_warm_identity_match": True,
        "signals": {"probes": probes},
        "cleanup": {
            "diarization_root_removed": True,
            "live_process_probe": {
                "phase": "in_pytest_non_final",
                "requires_post_pytest_refresh": True,
                "output": "pytest tests/integration/test_real_pipeline.py",
            }
        },
    }


def _barrier(tmp_path: Path, phase: str) -> dict[str, JsonValue]:
    match phase:
        case "diarize_assets" | "diarize":
            barrier: dict[str, JsonValue] = {
                "worker_pid": 123, "worker_gone": True, "signal_sent_us": 200,
                "exit_us": 500, "output_finals_exist": False, "temporary_wav_removed": True,
            }
            if phase == "diarize_assets":
                path = tmp_path / "home/.cache/sttx/diarization/.model.onnx.token.tmp"
                barrier.update(staged_path=str(path), staged_size=4096, cache_empty=True)
            else:
                barrier.update(
                    native_entry_us=100, native_return_recorded=False,
                    control_entry_us=10, control_return_us=90,
                )
            return barrier
        case "hf":
            partial = tmp_path / "cold" / "hf" / "hub" / "blobs" / "encoder.incomplete"
            return {
                "partial_asset_candidates": [str(partial)],
                "partial_asset_kinds": {str(partial): "hub_incomplete"},
                "partial_asset_sizes": {str(partial): 64},
                "process_live_at_barrier": True,
                "runtime_complete_count": 0,
                "missing_runtime_finals": ["encoder.int8.onnx"],
            }
        case "silero":
            staged = str(tmp_path / ".silero_vad.onnx.tmp")
            return {"ready": staged, "staged_path": staged, "staged_size": 64}
        case "cancellable_acquisition":
            staged = str(tmp_path / ".silero_vad.onnx.token.tmp")
            return {
                "connect_target": "github.com:443",
                "process_live_at_barrier": True,
                "staging_at_barrier": [staged],
            }
        case "native_decode":
            return {
                "real_decode_entered": "decode_entered",
                "native_entry_us": 1_000_000,
                "signal_sent_us": 1_500_000,
                "native_return_us": 6_000_000,
                "control_native_us": 5_000_000,
                "output_finals_exist": False,
            }
        case _:
            raise AssertionError(f"unknown phase {phase}")


def _first_probe(evidence: dict[str, JsonValue], phase: str, signum: str) -> dict[str, JsonValue]:
    signals = evidence["signals"]
    assert isinstance(signals, dict)
    probes = signals["probes"]
    assert isinstance(probes, list)
    for probe in probes:
        assert isinstance(probe, dict)
        if probe["phase"] == phase and probe["signum"] == signum:
            return probe
    raise AssertionError(f"missing probe {phase}/{signum}")
