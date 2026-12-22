from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from collections.abc import Iterable, Mapping
from itertools import groupby
from pathlib import Path
from typing import Final

from sttx.model import DOWNLOAD_TIMEOUT_SECONDS, DiarizationAssets

from .real_pipeline_artifacts import JsonValue, asset_identity, sha256 as file_sha256

EXPECTED_FIXTURE_PATTERN: Final = (
    "SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00",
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
