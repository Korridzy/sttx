# noqa: SIZE_OK because all acceptance checks validate one fingerprint-bound evidence document
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from sttx import backend_contract as pins

from .real_pipeline_artifacts import JsonValue
from .real_pipeline_diarization import EXPECTED_FIXTURE_PATTERN

HF_ASSETS = ("encoder", "decoder", "joiner", "tokens")
RUNTIME_ASSETS = (*HF_ASSETS, "silero")


class EvidenceContractError(AssertionError):
    pass


def assert_todo10_contract(evidence: Mapping[str, JsonValue]) -> None:
    cold_env = _mapping(evidence, "cold_env")
    cold_values = _mapping(cold_env, "values")
    hf_hub = Path(_text(cold_values, "HF_HUB_CACHE")).resolve()
    model = _mapping(evidence, "model")
    _text(model, "repo_id")
    _text(model, "silero_official_url")
    _assert_qa_wav(_mapping(evidence, "qa_wav"), _text(model, "commit"), _text(model, "repo_id"))
    assets = _mapping(model, "assets")
    for name in HF_ASSETS:
        identity = _mapping(assets, name)
        _assert_descendant(Path(_text(identity, "path")), hf_hub, f"{name}.path")
        _assert_descendant(
            Path(_text(identity, "resolved_path")),
            hf_hub,
            f"{name}.resolved_path",
        )
    _assert_warm_identity(evidence, model)
    _assert_signal_barriers(
        _sequence(_mapping(evidence, "signals"), "probes"),
        _text(model, "silero_official_url"),
    )
    _assert_cleanup(_mapping(evidence, "cleanup"))
    _assert_diarization(evidence)


def _seconds(source: Mapping[str, JsonValue], key: str) -> float:
    value = source.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EvidenceContractError(f"invalid {key}")
    return value


def _resources(source: Mapping[str, JsonValue]) -> tuple[float, float, float]:
    audio = _seconds(source, "audio_seconds")
    wall = _seconds(source, "wall_seconds")
    cpu = _seconds(source, "cpu_seconds")
    if audio <= 10 or min(wall, cpu, _number(source, "peak_rss_kb")) <= 0:
        raise EvidenceContractError("invalid resource measurement")
    return audio, wall, cpu


def _require_true(source: Mapping[str, JsonValue], *keys: str) -> None:
    for key in keys:
        if source.get(key) is not True:
            raise EvidenceContractError(f"{key} is not true")


def _speaker_integers(source: Mapping[str, JsonValue], key: str) -> list[int]:
    values: list[int] = []
    for value in _sequence(source, key):
        if type(value) is not int:
            raise EvidenceContractError(f"{key} contains a non-integer")
        values.append(value)
    return values


def _assert_diarization(evidence: Mapping[str, JsonValue]) -> None:
    diar = _mapping(evidence, "diarization")
    if not 0 < _seconds(diar, "wall_seconds") <= _seconds(evidence, "wall_seconds"):
        raise EvidenceContractError("invalid diarization wall_seconds")
    _require_true(_mapping(evidence, "cleanup"), "diarization_root_removed")
    fixture = _mapping(diar, "fixture")
    root = Path(_text(fixture, "path")).parent
    if (
        _text(fixture, "sha256") != pins.DIARIZATION_FIXTURE_SHA256
        or _text(fixture, "url") != pins.DIARIZATION_FIXTURE_URL
        or _number(fixture, "size") <= 0 or _text(fixture, "resolved_path") != fixture["path"]
    ):
        raise EvidenceContractError("wrong diarization fixture")
    configs = _mapping(diar, "configurations")
    if set(configs) != set(pins.SPEAKER_MODELS):
        raise EvidenceContractError("incomplete diarization configurations")
    if _text(diar, "rss_scope") != "largest process, not a sum":
        raise EvidenceContractError("wrong RSS scope")
    audio, wall, cpu = _resources(_mapping(diar, "plain_resources"))
    for model in pins.SPEAKER_MODELS:
        config = _mapping(configs, model)
        env = _mapping(_mapping(config, "env"), "values")
        home = Path(_text(env, "HOME"))
        if home != root / model / "home" or {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}.intersection(env):
            raise EvidenceContractError("invalid isolated diarization HOME")
        assets = _mapping(config, "assets")
        for name, pin in (
            ("segmentation", pins.DIARIZATION_SEGMENTATION),
            ("embedding", pins.DIARIZATION_EMBEDDINGS[model]),
        ):
            asset = _mapping(assets, name)
            expected = home / ".cache/sttx/diarization" / pin["filename"]
            if _text(asset, "sha256") != pin["sha256"]:
                raise EvidenceContractError(f"wrong {model} {name}.sha256")
            if _number(asset, "size") <= 0 or any(
                Path(_text(asset, key)) != expected for key in ("path", "resolved_path")
            ):
                raise EvidenceContractError(f"invalid {model} {name} identity")
        if tuple(_sequence(config, "speaker_pattern")) != EXPECTED_FIXTURE_PATTERN:
            raise EvidenceContractError(f"wrong {model} speaker_pattern")
        _require_true(
            config, "word_conservation", "txt_labels", "timestamp_json_identical",
            "cold_anonymous", "segmentation_reused", "first_embedding_retained",
            "warm_offline_identical", "explicit_offline_identical",
        )
        if _text(config, "switched_to") not in set(configs) - {model}:
            raise EvidenceContractError("invalid model switch")
        usage = _mapping(config, "resources")
        duration, elapsed, compute = _resources(usage)
        if (
            duration != audio or _seconds(usage, "wall_delta_seconds") != elapsed - wall
            or _seconds(usage, "cpu_delta_seconds") != compute - cpu
        ):
            raise EvidenceContractError("inconsistent resource comparison")
    _require_true(
        diar, "plain_cache_absent", "plain_speaker_absent", "invalid_assets_clean",
        "silence_auto_and_requested",
    )
    exits = _mapping(diar, "failure_exits")
    for case in ("missing_embedding", "missing_directory", "text_embedding", "wrong_segmentation"):
        if _number(exits, case) != (1 if case == "missing_embedding" else 2):
            raise EvidenceContractError(f"wrong {case} exit")
    clip = _speaker_integers(diar, "clip_counts")
    if len(clip) != 2 or clip[0] <= 0 or clip[0] != clip[1]:
        raise EvidenceContractError("inconsistent clip counts")
    requests = [n for n in (1, 3) if n != clip[0]]
    if (
        _speaker_integers(diar, "full_counts") != [1, 2]
        or _speaker_integers(diar, "clip_warning_requests") != requests
        or _text(diar, "text_warning") !=
        f"warning: requested {requests[0]} speakers but diarization found {clip[0]}"
    ):
        raise EvidenceContractError("invalid speaker count evidence")


def _assert_qa_wav(qa_wav: Mapping[str, JsonValue], commit: str, repo_id: str) -> None:
    if _text(qa_wav, "runtime_asset") != "false":
        raise EvidenceContractError("qa_wav is not explicitly marked non-runtime")
    if _text(qa_wav, "repo_id") != repo_id:
        raise EvidenceContractError("qa_wav repo id does not match model repo id")
    if _text(qa_wav, "commit") != commit:
        raise EvidenceContractError("qa_wav commit does not match model commit")
    if _number(qa_wav, "sample_rate") <= 0:
        raise EvidenceContractError("qa_wav source sample rate must be a positive integer")


def _assert_warm_identity(
    evidence: Mapping[str, JsonValue],
    model: Mapping[str, JsonValue],
) -> None:
    warm_identity = _mapping(evidence, "warm_identity")
    if _text(warm_identity, "repo_id") != _text(model, "repo_id"):
        raise EvidenceContractError("warm repo id does not match cold repo id")
    if _text(warm_identity, "commit") != _text(model, "commit"):
        raise EvidenceContractError("warm commit does not match cold commit")
    if _text(evidence, "cold_warm_identity_match") != "true":
        raise EvidenceContractError("cold/warm identity comparison is not recorded true")
    cold_assets = _mapping(model, "assets")
    warm_assets = _mapping(warm_identity, "assets")
    for name in RUNTIME_ASSETS:
        cold = _mapping(cold_assets, name)
        warm = _mapping(warm_assets, name)
        for field in ("path", "resolved_path", "size", "sha256"):
            if cold.get(field) != warm.get(field):
                raise EvidenceContractError(f"warm {name}.{field} does not match cold identity")


def _assert_signal_barriers(
    probes: Sequence[JsonValue],
    silero_url: str,
) -> None:
    expected = {
        ("hf", "SIGINT"),
        ("hf", "SIGTERM"),
        ("silero", "SIGINT"),
        ("silero", "SIGTERM"),
        ("cancellable_acquisition", "SIGINT"),
        ("cancellable_acquisition", "SIGTERM"),
        ("native_decode", "SIGINT"),
        ("native_decode", "SIGTERM"),
        ("diarize_assets", "SIGINT"),
        ("diarize_assets", "SIGTERM"),
        ("diarize", "SIGINT"),
        ("diarize", "SIGTERM"),
    }
    seen: set[tuple[str, str]] = set()
    for item in probes:
        probe = _as_mapping(item, "signal probe")
        phase = _text(probe, "phase")
        signum = _text(probe, "signum")
        seen.add((phase, signum))
        barrier = _mapping(probe, "barrier")
        match phase:
            case "hf":
                _assert_hf_barrier(barrier)
            case "silero":
                _assert_silero_barrier(barrier)
            case "cancellable_acquisition":
                _assert_cancellable_acquisition_barrier(barrier, silero_url)
                if _sequence(probe, "staging"):
                    raise EvidenceContractError(
                        "cancelled acquisition left Silero staging files"
                    )
            case "native_decode":
                _assert_native_decode_barrier(barrier)
            case "diarize_assets" | "diarize":
                _assert_diarization_barrier(probe, barrier)
            case _:
                raise EvidenceContractError(f"unknown signal phase: {phase}")
    missing = sorted(expected - seen)
    if missing:
        raise EvidenceContractError(f"missing signal probes: {missing}")


def _assert_diarization_barrier(
    probe: Mapping[str, JsonValue], barrier: Mapping[str, JsonValue],
) -> None:
    sent = _number(barrier, "signal_sent_us")
    code = {"SIGINT": 130, "SIGTERM": 143}.get(_text(probe, "signum"))
    if (
        _number(probe, "returncode") != code or probe.get("stdout") != ""
        or probe.get("live_after") is not False or _sequence(probe, "staging")
        or _number(barrier, "worker_pid") <= 0 or barrier.get("worker_gone") is not True
        or barrier.get("output_finals_exist") is not False
        or barrier.get("temporary_wav_removed") is not True
        or not 0 < _number(barrier, "exit_us") - sent < 5_000_000
    ):
        raise EvidenceContractError("incomplete diarization cancellation")
    if probe["phase"] == "diarize_assets":
        cache = Path(_text(probe, "root")) / "home/.cache/sttx/diarization"
        path = Path(_text(barrier, "staged_path"))
        if (
            path.parent != cache or not path.match(".model.onnx.*.tmp")
            or _number(barrier, "staged_size") <= 0 or barrier.get("cache_empty") is not True
        ):
            raise EvidenceContractError("invalid diarization staging barrier")
    elif (
        not 0 < _number(barrier, "native_entry_us") < sent
        or not 0 < _number(barrier, "control_entry_us") < _number(barrier, "control_return_us")
        or barrier.get("native_return_recorded") is not False or "native_return_us" in barrier
    ):
        raise EvidenceContractError("invalid diarization native interruption")


def _assert_hf_barrier(barrier: Mapping[str, JsonValue]) -> None:
    if _number(barrier, "runtime_complete_count") >= len(HF_ASSETS):
        raise EvidenceContractError("HF barrier fired after all runtime assets completed")
    if _text(barrier, "process_live_at_barrier") != "true":
        raise EvidenceContractError("HF barrier did not prove a live acquisition child")
    candidates = [
        _text(value, "partial asset path")
        for value in _sequence(barrier, "partial_asset_candidates")
    ]
    if not candidates:
        raise EvidenceContractError("HF barrier has no runtime partial candidates")
    if not _sequence(barrier, "missing_runtime_finals"):
        raise EvidenceContractError("HF barrier did not record an absent runtime final")
    sizes = _mapping(barrier, "partial_asset_sizes")
    kinds = _mapping(barrier, "partial_asset_kinds")
    for candidate in candidates:
        if _number(sizes, candidate) <= 0:
            raise EvidenceContractError(f"HF partial is not recorded as nonzero: {candidate}")
        kind = _text(kinds, candidate)
        if not _is_hf_runtime_partial(candidate, kind):
            raise EvidenceContractError(f"HF partial is bookkeeping, not runtime data: {candidate}")


def _assert_silero_barrier(barrier: Mapping[str, JsonValue]) -> None:
    ready = _text(barrier, "ready")
    if not ready.endswith(".tmp"):
        raise EvidenceContractError(f"Silero barrier is not a staging temp file: {ready}")
    staged = _text(barrier, "staged_path")
    if staged != ready:
        raise EvidenceContractError("Silero barrier staged path does not match ready marker")
    if _number(barrier, "staged_size") <= 0:
        raise EvidenceContractError("Silero barrier did not record nonzero staged bytes")


def _assert_cancellable_acquisition_barrier(
    barrier: Mapping[str, JsonValue],
    silero_url: str,
) -> None:
    parsed_url = urlsplit(silero_url)
    expected_target = f"{parsed_url.hostname}:{parsed_url.port or 443}"
    if _text(barrier, "connect_target") != expected_target:
        raise EvidenceContractError("acquisition proxy did not intercept the Silero host")
    if _text(barrier, "process_live_at_barrier") != "true":
        raise EvidenceContractError("acquisition driver was not live at the CONNECT barrier")
    staging = [
        Path(_text(value, "staging path")).name
        for value in _sequence(barrier, "staging_at_barrier")
    ]
    if len(staging) != 1 or not (
        staging[0].startswith(".silero_vad.onnx.") and staging[0].endswith(".tmp")
    ):
        raise EvidenceContractError("acquisition CONNECT barrier has no owned Silero staging file")


def _assert_native_decode_barrier(barrier: Mapping[str, JsonValue]) -> None:
    if "real_decode_entered" not in barrier:
        raise EvidenceContractError("native decode barrier did not record real decode marker")
    if _text(barrier, "real_decode_entered") != "decode_entered":
        raise EvidenceContractError("native decode barrier did not record real decode marker")
    entered = _number(barrier, "native_entry_us")
    sent = _number(barrier, "signal_sent_us")
    returned = _number(barrier, "native_return_us")
    control = _number(barrier, "control_native_us")
    if not entered < sent < returned:
        raise EvidenceContractError(
            "native decode barrier did not prove the signal arrived inside the native call"
        )
    # An unsignalled control decode of the same media bounds how long the native
    # call really runs. A signal that landed before the native call began would
    # leave a near-empty interval, so requiring most of the control duration
    # closes that window.
    if control <= 0 or 2 * (returned - entered) < control:
        raise EvidenceContractError(
            "native decode barrier interval is too short against the unsignalled control decode"
        )
    if _text(barrier, "output_finals_exist") != "false":
        raise EvidenceContractError("native decode barrier fired after final outputs existed")


def _assert_cleanup(cleanup: Mapping[str, JsonValue]) -> None:
    probe = _mapping(cleanup, "live_process_probe")
    output = _text(probe, "output")
    phase = _text(probe, "phase")
    requires_refresh = _text(probe, "requires_post_pytest_refresh")
    if "test_real_pipeline" in output and (phase, requires_refresh) != ("in_pytest_non_final", "true"):
        raise EvidenceContractError("cleanup process probe captured pytest without a non-final marker")


def _assert_descendant(path: Path, root: Path, label: str) -> None:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise EvidenceContractError(f"{label} is outside isolated HF cache: {resolved}")


def _is_hf_runtime_partial(path: str, kind: str) -> bool:
    parts = Path(path).parts
    match kind:
        case "hub_incomplete":
            return path.endswith(".incomplete")
        case "xet_data_partial":
            return (
                "xet" in parts
                and not path.endswith("CACHEDIR.TAG")
                and not any(part in parts for part in ("logs", "metadata", "refs", "snapshots"))
                and any(part in parts for part in ("chunk-cache", "chunks", "data", "staging"))
            )
        case _:
            return False


def _mapping(source: Mapping[str, JsonValue], key: str) -> Mapping[str, JsonValue]:
    return _as_mapping(source.get(key), key)


def _as_mapping(value: JsonValue, label: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise EvidenceContractError(f"{label} is not an object")
    return value


def _sequence(source: Mapping[str, JsonValue], key: str) -> Sequence[JsonValue]:
    value = source.get(key)
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise EvidenceContractError(f"{key} is not a list")
    return value


def _text(source: Mapping[str, JsonValue] | JsonValue, key: str) -> str:
    value = source.get(key) if isinstance(source, Mapping) else source
    if isinstance(value, bool):
        return "true" if value else "false"
    if not isinstance(value, str):
        raise EvidenceContractError(f"{key} is not text")
    return value


def _number(source: Mapping[str, JsonValue], key: str) -> int:
    value = source.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvidenceContractError(f"{key} is not an integer")
    return value
