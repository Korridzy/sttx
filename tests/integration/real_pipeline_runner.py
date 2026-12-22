from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from sttx import backend_contract as pins

from .real_pipeline_artifacts import JsonValue

STTX_BIN: Final = Path(sys.executable).with_name("sttx")
ENV_UNSET: Final = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_CACHE",
    "HUGGINGFACE_ASSETS_CACHE",
    "TRANSFORMERS_CACHE",
)
ENV_KEYS: Final = (
    "HOME",
    "XDG_CACHE_HOME",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_XET_CACHE",
    "HF_ASSETS_CACHE",
    "HF_TOKEN_PATH",
)


@dataclass(frozen=True, slots=True)
class CommandResult:
    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "args": list(self.args),
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


@dataclass(frozen=True, slots=True)
class CacheEnv:
    root: Path
    values: dict[str, str]

    def subprocess_env(self, *, offline: bool = False) -> dict[str, str]:
        env = {key: value for key, value in os.environ.items() if key not in ENV_UNSET}
        env.update(self.values)
        if offline:
            env["HF_HUB_OFFLINE"] = "1"
        return env

    def json(self) -> dict[str, JsonValue]:
        return {"root": str(self.root), "values": self.values}


def sanitized_env(root: Path) -> CacheEnv:
    values = {
        "HOME": str(root / "home"),
        "XDG_CACHE_HOME": str(root / "xdg"),
        "HF_HOME": str(root / "hf"),
        "HF_HUB_CACHE": str(root / "hf" / "hub"),
        "HF_XET_CACHE": str(root / "hf" / "xet"),
        "HF_ASSETS_CACHE": str(root / "hf" / "assets"),
        "HF_TOKEN_PATH": str(root / "hf" / "token"),
    }
    for path in values.values():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return CacheEnv(root=root, values=values)


def seeded_env(root: Path, bundle_dir: Path, *, silero: bool = True) -> CacheEnv:
    env = sanitized_env(root)
    snapshot = (
        Path(env.values["HF_HUB_CACHE"])
        / f"models--{pins.PARAKEET_REPO_ID.replace('/', '--')}"
        / "snapshots"
        / pins.PARAKEET_REVISION
    )
    snapshot.mkdir(parents=True)
    for name in pins.PARAKEET_FILENAMES:
        _ = shutil.copy2(bundle_dir / name, snapshot / name)
    if silero:
        cache = Path(env.values["HOME"]) / ".cache" / "sttx"
        cache.mkdir(parents=True)
        _ = shutil.copy2(bundle_dir / pins.SILERO_FILENAME, cache)
    return env


def poisoned_env(root: Path) -> CacheEnv:
    values = {
        "HOME": str(root / "home"),
        "XDG_CACHE_HOME": str(root / "xdg"),
        "HF_HOME": str(root / "hf"),
        "HF_HUB_CACHE": str(root / "hf-hub"),
        "HF_XET_CACHE": str(root / "hf-xet"),
        "HF_ASSETS_CACHE": str(root / "hf-assets"),
        "HF_TOKEN_PATH": str(root / "hf-token"),
    }
    root.mkdir(parents=True, exist_ok=True)
    for path in values.values():
        Path(path).write_text("poison", encoding="utf-8")
    return CacheEnv(root=root, values=values)


def run_command(
    args: tuple[str, ...],
    *,
    env: dict[str, str],
    cwd: Path,
    timeout: float = 900.0,
) -> CommandResult:
    completed = subprocess.run(
        args,
        check=False,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return CommandResult(args, completed.returncode, completed.stdout, completed.stderr)


def run_sttx(
    media: Path,
    outdir: Path,
    *,
    env: CacheEnv,
    model_dir: Path | None = None,
    offline: bool = False,
    extra_args: tuple[str, ...] = (),
    timeout: float = 900.0,
) -> CommandResult:
    args = (str(STTX_BIN), str(media), "-d", str(outdir), *extra_args)
    if model_dir is not None:
        args = (*args, "--model-dir", str(model_dir))
    return run_command(
        args,
        env=env.subprocess_env(offline=offline),
        cwd=Path.cwd(),
        timeout=timeout,
    )


@dataclass(frozen=True, slots=True)
class Resources:
    audio_seconds: float
    wall_seconds: float
    cpu_seconds: float
    peak_rss_kb: int


def measure_sttx(
    args: tuple[str, ...], env: CacheEnv, audio_seconds: float,
) -> Resources:
    with tempfile.TemporaryFile() as log:
        start = time.monotonic()
        with subprocess.Popen(
            (str(STTX_BIN), *args), env=env.subprocess_env(offline=True),
            stdout=log, stderr=log, start_new_session=True,
        ) as process:
            # Popen.wait would reap the usage record before wait4 can read it.
            with ThreadPoolExecutor(max_workers=1) as pool:
                exit_record = pool.submit(os.wait4, process.pid, 0)
                try:
                    _, status, usage = exit_record.result(timeout=900.0)
                finally:
                    if not exit_record.done():
                        os.killpg(process.pid, signal.SIGKILL)
                process.returncode = os.waitstatus_to_exitcode(status)
                wall = time.monotonic() - start
            _ = log.seek(0)
            assert process.returncode == 0, log.read()
    return Resources(audio_seconds, wall, usage.ru_utime + usage.ru_stime, usage.ru_maxrss)


def assert_session_stopped(pid: int) -> None:
    result = subprocess.run(
        ("ps", "--sid", str(pid), "-o", "stat=,pid=,comm="),
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode in (0, 1) and not result.stderr, result
    assert all(line.startswith("Z") for line in result.stdout.splitlines()), result


def invalid_asset_run(args: tuple[str, ...], env: CacheEnv) -> CommandResult:
    with subprocess.Popen(
        (str(STTX_BIN), *args), env=env.subprocess_env(offline=True),
        start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=900.0)
            assert_session_stopped(process.pid)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            raise
    return CommandResult(args, process.returncode, stdout, stderr)


def trace_command(
    trace_prefix: Path,
    command: tuple[str, ...],
    *,
    network_only: bool,
) -> tuple[str, ...]:
    traces = "network" if network_only else "network,file"
    return (
        "strace",
        "-ff",
        "-qq",
        "-s",
        "0",
        "-yy",
        "-e",
        f"trace={traces}",
        "-o",
        str(trace_prefix),
        "unshare",
        "--map-root-user",
        "--net",
        "--kill-child",
        "--",
        *command,
    )
