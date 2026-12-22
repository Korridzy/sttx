from __future__ import annotations

import os
from pathlib import Path

import pytest

from sttx.backend_contract import SPEAKER_MODELS, SpeakerModel

from .model_helpers import (
    ALL_NAMES,
    bundle_paths,
    diarization_names,
    model_module,
    url_writer,
    write_files,
)


def test_complete_model_dir_is_zero_network(tmp_path: Path) -> None:
    # Given: a complete flat bundle and network seams that fail if reached.
    model = model_module()
    bundle_dir = tmp_path / "bundle"
    write_files(bundle_dir, ALL_NAMES)

    def forbidden_snapshot(**_kwargs) -> str:
        raise AssertionError("Hugging Face network seam was called")

    def forbidden_silero(_destination: Path) -> None:
        raise AssertionError("Silero network seam was called")

    # When: the explicit directory is resolved.
    bundle = model.resolve_bundle(
        bundle_dir,
        _snapshot_download=forbidden_snapshot,
        _silero_downloader=forbidden_silero,
        _silero_expected_sha256="explicit-bundles-do-not-use-hashes",
    )

    # Then: exact local paths are returned without consulting either seam.
    assert tuple(path.name for path in bundle_paths(bundle)) == ALL_NAMES
    assert all(path.parent == bundle_dir for path in bundle_paths(bundle))
    assert bundle.source == "explicit"


def test_each_missing_bundle_file_is_environment_error(tmp_path: Path) -> None:
    model = model_module()
    for missing in ALL_NAMES:
        # Given: one required exact file is absent from an otherwise complete bundle.
        bundle_dir = tmp_path / missing.replace(".", "-")
        write_files(bundle_dir, tuple(name for name in ALL_NAMES if name != missing))

        # When/Then: validation identifies the incomplete environment.
        with pytest.raises(model.ModelEnvironmentError) as captured:
            model.resolve_bundle(bundle_dir)
        assert captured.value.path == bundle_dir / missing


@pytest.mark.parametrize("bad_kind", ["empty", "unreadable"])
def test_each_invalid_bundle_file_is_environment_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_kind: str,
) -> None:
    model = model_module()
    for invalid in ALL_NAMES:
        # Given: one exact asset is empty or unreadable.
        bundle_dir = tmp_path / f"{bad_kind}-{invalid.replace('.', '-')}"
        write_files(bundle_dir, ALL_NAMES)
        invalid_path = bundle_dir / invalid
        if bad_kind == "empty":
            invalid_path.write_bytes(b"")
        else:
            real_access = os.access
            monkeypatch.setattr(
                os,
                "access",
                lambda path, mode, *, _bad=invalid_path: (
                    False if Path(path) == _bad else real_access(path, mode)
                ),
            )

        # When/Then: the boundary rejects that exact asset.
        with pytest.raises(model.ModelEnvironmentError) as captured:
            model.resolve_bundle(bundle_dir)
        assert captured.value.path == invalid_path
        monkeypatch.undo()


@pytest.mark.parametrize("speaker_model", SPEAKER_MODELS)
def test_diarization_model_dir_with_selected_pair_is_zero_network(
    tmp_path: Path, speaker_model: SpeakerModel,
) -> None:
    # Given: a flat directory holding only the segmentation and selected embedding,
    # whose bytes match no pinned digest.
    model = model_module()
    directory = tmp_path / "diarization"
    segmentation, embedding = diarization_names(speaker_model)
    write_files(directory, (segmentation, embedding))
    calls: list[str] = []

    # When: the explicit directory is resolved.
    assets = model.resolve_diarization_assets(
        speaker_model, directory, _downloader=url_writer(calls),
    )

    # Then: the exact local files are returned unhashed and without a download.
    assert assets == model.DiarizationAssets(
        segmentation=directory / segmentation,
        embedding=directory / embedding,
        speaker_model=speaker_model,
        source="explicit",
    )
    assert calls == []


@pytest.mark.parametrize("with_segmentation", [False, True])
@pytest.mark.parametrize("speaker_model", SPEAKER_MODELS)
def test_diarization_model_dir_never_substitutes_other_embedding(
    tmp_path: Path, speaker_model: SpeakerModel, with_segmentation: bool,
) -> None:
    # Given: a directory holding the other configuration's embedding but not the selected one.
    model = model_module()
    directory = tmp_path / "diarization"
    segmentation, embedding = diarization_names(speaker_model)
    [other_embedding] = [
        diarization_names(name)[1] for name in SPEAKER_MODELS if name != speaker_model
    ]
    write_files(
        directory,
        (segmentation, other_embedding) if with_segmentation else (other_embedding,),
    )
    calls: list[str] = []

    # When/Then: resolution names the missing selected file and never downloads.
    with pytest.raises(model.ModelEnvironmentError) as captured:
        model.resolve_diarization_assets(
            speaker_model, directory, _downloader=url_writer(calls),
        )
    assert captured.value.path == directory / embedding
    assert calls == []


@pytest.mark.parametrize("bad_kind", ["missing", "empty"])
@pytest.mark.parametrize("speaker_model", SPEAKER_MODELS)
def test_each_invalid_diarization_file_in_model_dir_is_environment_error(
    tmp_path: Path, speaker_model: SpeakerModel, bad_kind: str,
) -> None:
    model = model_module()
    names = diarization_names(speaker_model)
    for invalid in names:
        # Given: one required file is absent or empty in an otherwise complete directory.
        directory = tmp_path / f"{bad_kind}-{invalid.replace('.', '-')}"
        write_files(directory, names)
        invalid_path = directory / invalid
        if bad_kind == "missing":
            invalid_path.unlink()
        else:
            _ = invalid_path.write_bytes(b"")

        # When/Then: the boundary rejects that exact file.
        with pytest.raises(model.ModelEnvironmentError) as captured:
            model.resolve_diarization_assets(speaker_model, directory)
        assert captured.value.path == invalid_path
