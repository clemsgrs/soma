"""Tests for soma.extract.cache — shared feature-cache utilities."""

from __future__ import annotations

import json
import errno
import csv
import os
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
import torch

from soma.extract.cache import (
    CACHE_METADATA_NAME,
    CacheValidationResult,
    build_slide_cache_key,
    build_tiling_cache_key,
    build_hierarchical_cache_key,
    build_tile_cache_key,
    commit_extracted_samples,
    manifest_digest,
    probe_resolved_backends,
    record_empty_sample_ids,
    record_feature_dim,
    record_sample_identity_signatures,
    resolve_cache_root,
    resolve_feature_payload_dir,
    resolve_tiling_cache,
    resolve_tiling_cache_root,
    resolve_hierarchical_cache,
    resolve_slide_cache,
    resolve_tile_cache,
    sample_identity_signature,
    write_feature_payload,
    write_tiling_cache_payload,
    write_tiling_cache_stub,
    write_cache_payload,
)
from soma.extract.cache.features import FeatureCacheResolution
from slide2vec import ExecutionOptions

from soma.config import CacheOptions
from tests.extraction_configs import extraction
from soma.data import ImageManifest


def _make_dataset(tmp_path: Path, rows: list[dict[str, object]] | None = None) -> ImageManifest:
    csv_path = tmp_path / "dataset.csv"
    pd.DataFrame(
        rows
        or [
            {"sample_id": "s2", "image_path": "/slides/s2.svs", "label": "normal"},
            {"sample_id": "s1", "image_path": "/slides/s1.svs", "label": "tumor"},
        ]
    ).to_csv(csv_path, index=False)
    return ImageManifest.from_csv(csv_path)


def _write_sidecar(resolution: FeatureCacheResolution, sample_id: str) -> None:
    """The sidecar slide2vec publishes beside a payload, with the feature identity."""
    payload_path = resolution.feature_path_for_id(sample_id)
    payload_path.with_name(f"{payload_path.stem}.meta.json").write_text(
        json.dumps({"compatibility": {"encoder_name": "virchow", "feature_dtype": "fp16"}})
    )


def _save_payload(resolution: FeatureCacheResolution, sample_id: str, tensor: torch.Tensor) -> None:
    """Write one sample's features the way slide2vec does: payload, then sidecar."""
    torch.save(tensor, resolution.feature_path_for_id(sample_id))
    _write_sidecar(resolution, sample_id)


class _FakeRichProgress:
    def __init__(self) -> None:
        self.started = False
        self.added_tasks: list[tuple[str, int]] = []
        self.updates: list[dict[str, object]] = []
        self.removed_tasks: list[int] = []

    def start(self) -> None:
        self.started = True

    def add_task(self, description: str, total: int) -> int:
        self.added_tasks.append((description, total))
        return 1

    def update(self, task_id: int, **kwargs) -> None:
        self.updates.append({"task_id": task_id, **kwargs})

    def remove_task(self, task_id: int) -> None:
        self.removed_tasks.append(task_id)


class _FakeRichReporter:
    def __init__(self) -> None:
        self.console = object()
        self.progress = _FakeRichProgress()

    def _ensure_progress_started(self) -> None:
        self.progress.start()


def test_manifest_digest_stable_under_row_order(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    rows = [
        {
            "sample_id": sample.sample_id,
            "image_path": str(sample.image_path),
            "mask_path": None,
        }
        for sample in dataset
    ]
    assert manifest_digest(rows) == manifest_digest(list(reversed(rows)))


def test_tile_cache_key_changes_with_preprocessing(tmp_path: Path):
    key_a = build_tile_cache_key(
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    key_b = build_tile_cache_key(
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 256),
        execution=ExecutionOptions(precision="fp16"),
    )
    assert key_a != key_b


def test_tile_cache_key_changes_with_precision(tmp_path: Path):
    key_a = build_tile_cache_key(
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    key_b = build_tile_cache_key(
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp32"),
    )
    assert key_a != key_b


def test_tile_cache_key_changes_with_output_variant(tmp_path: Path):
    key_a = build_tile_cache_key(
        tile_encoder_name="h0-mini",
        preprocessing=extraction(),
        execution=None,
        output_variant="cls",
    )
    key_b = build_tile_cache_key(
        tile_encoder_name="h0-mini",
        preprocessing=extraction(),
        execution=None,
        output_variant="cls_patch_mean",
    )
    assert key_a != key_b


def test_tile_cache_key_changes_with_backend(tmp_path: Path):
    key_a = build_tile_cache_key(
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224, tiling_fields={"backend": "auto"}),
        execution=ExecutionOptions(precision="fp16"),
    )
    key_b = build_tile_cache_key(
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224, tiling_fields={"backend": "openslide"}),
        execution=ExecutionOptions(precision="fp16"),
    )
    assert key_a != key_b


def test_cache_validation_surfaces_payload_errors(tmp_path: Path, caplog):
    """Phase 3.1: corrupt cached payloads must raise (or WARN) loudly.

    Before this fix, ``_validate_feature_cache_contents`` swallowed
    ``torch.load`` failures at DEBUG log level. A user with a corrupted
    ``.pt`` file in their feature cache would see a silent "partial hit"
    and then face confusing downstream errors. With ``validate_payloads=True``
    the corrupt file must surface immediately.
    """
    import logging

    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"

    # First resolve: builds metadata, no payloads.
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata["feature_dim"] = 16
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))

    # Write a valid payload for s1 and a CORRUPT payload for s2.
    _save_payload(resolution, "s1", torch.randn(4, 16))
    resolution.feature_path_for_id("s2").write_bytes(b"not-a-real-tensor")
    _write_sidecar(resolution, "s2")
    record_sample_identity_signatures(resolution, list(dataset.sample_ids))

    # With validate_payloads=True, the corrupt file should surface as a WARNING
    # mentioning the path, and the resolution must not silently report "partial hit".
    caplog.set_level(logging.WARNING, logger="soma.extract.cache.features")
    resumed = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
        validate_payloads=True,
    )
    assert resumed.complete is False
    assert any(
        record.levelno >= logging.WARNING
        and "s2.pt" in record.getMessage()
        for record in caplog.records
    ), (
        f"expected a WARNING log mentioning the corrupt s2.pt; got: "
        f"{[r.getMessage() for r in caplog.records]}"
    )


def test_sample_identity_is_path_based(tmp_path: Path):
    image_path = tmp_path / "slide.svs"
    image_path.write_bytes(b"original")

    signature_before = sample_identity_signature(
        sample_id="s1",
        image_path=image_path,
        mask_path=None,
    )

    image_path.write_bytes(b"changed")

    signature_after = sample_identity_signature(
        sample_id="s1",
        image_path=image_path,
        mask_path=None,
    )

    assert signature_before == signature_after


def test_build_tiling_cache_key_changes_with_preprocessing(tmp_path: Path):
    key_a = build_tiling_cache_key(
        preprocessing=extraction(0.5, 224),
    )
    key_b = build_tiling_cache_key(
        preprocessing=extraction(0.5, 256),
    )
    assert key_a != key_b


def test_resolve_tiling_cache_root_is_inside_the_cache_root(tmp_path: Path):
    root = resolve_tiling_cache_root(
        CacheOptions(root_dir=tmp_path / "shared" / "uni2"),
        tiling_dir=tmp_path / "run" / "tiling",
    )
    assert root == tmp_path / "shared" / "uni2" / "tiling"


def test_resolve_cache_root_uses_output_root_when_provided(tmp_path: Path):
    root = resolve_cache_root(
        CacheOptions(),
        feature_dir=tmp_path / "run" / "features",
        output_root=tmp_path / "outputs",
    )
    assert root == tmp_path / "outputs" / "cache"


def test_resolve_cache_root_defaults_beside_the_feature_dir(tmp_path: Path):
    root = resolve_cache_root(CacheOptions(), feature_dir=tmp_path / "run" / "features")
    assert root == tmp_path / "run" / "cache"


def test_resolve_tiling_cache_root_uses_output_root_when_provided(tmp_path: Path):
    root = resolve_tiling_cache_root(
        CacheOptions(),
        tiling_dir=tmp_path / "run" / "tiling",
        output_root=tmp_path / "outputs",
    )
    assert root == tmp_path / "outputs" / "cache" / "tiling"


def _slides_with_and_without_a_mask(tmp_path: Path) -> ImageManifest:
    """``s1`` with a tissue mask and a declared level-0 spacing, ``s2`` with neither. No
    file exists."""
    return _make_dataset(
        tmp_path,
        rows=[
            {"sample_id": "s1", "image_path": "/slides/s1.svs", "mask_path": "/masks/s1.tif", "spacing_at_level_0": 0.25},
            {"sample_id": "s2", "image_path": "/slides/s2.svs", "mask_path": None, "spacing_at_level_0": None},
        ],
    )


def _readers(resolved) -> dict[str, tuple[str, str | None]]:
    return {sample_id: (item.slide_backend, item.mask_backend) for sample_id, item in resolved.items()}


def test_explicit_slide_and_mask_backends_open_no_files(tmp_path: Path):
    images = _slides_with_and_without_a_mask(tmp_path)
    # Under auto, resolving reads the files, which do not exist.
    with pytest.raises(RuntimeError, match="Unable to open"):
        probe_resolved_backends(images=images, requested_backend="auto", requested_mask_backend="auto")

    resolved = probe_resolved_backends(
        images=images, requested_backend="openslide", requested_mask_backend="tifffile"
    )

    assert _readers(resolved) == {"s1": ("openslide", "tifffile"), "s2": ("openslide", None)}


def test_the_backend_probe_resolves_each_sample_as_tiling_does(tmp_path: Path):
    """hs2p's tiling resolves the readers with ``resolve_backends``: the configured slide
    and mask backends, the sample's mask and its declared level-0 spacing."""
    from hs2p.wsi.reader import BackendSelection, ResolvedBackends

    calls: list[dict[str, object]] = []

    def _resolve_backends(**kwargs):
        calls.append({key: None if value is None else str(value) for key, value in kwargs.items()})
        mask = None if kwargs["mask_path"] is None else BackendSelection(backend="tifffile")
        return ResolvedBackends(
            slide=BackendSelection(backend="cucim"),
            mask=mask,
            requested_slide_backend=kwargs["requested_slide_backend"],
            requested_mask_backend=kwargs["requested_mask_backend"],
        )

    with patch("soma.extract.cache.keys.resolve_backends", side_effect=_resolve_backends):
        resolved = probe_resolved_backends(
            images=_slides_with_and_without_a_mask(tmp_path),
            requested_backend="auto",
            requested_mask_backend="auto",
        )

    assert _readers(resolved) == {"s1": ("cucim", "tifffile"), "s2": ("cucim", None)}
    assert sorted(calls, key=lambda call: str(call["wsi_path"])) == [
        {
            "requested_slide_backend": "auto",
            "requested_mask_backend": "auto",
            "wsi_path": "/slides/s1.svs",
            "mask_path": "/masks/s1.tif",
            "slide_spacing_override": "0.25",
        },
        {
            "requested_slide_backend": "auto",
            "requested_mask_backend": "auto",
            "wsi_path": "/slides/s2.svs",
            "mask_path": None,
            "slide_spacing_override": None,
        },
    ]


def test_the_backend_probe_leaves_the_warning_filters_as_it_found_them(tmp_path: Path):
    """Each hs2p probe enters ``warnings.catch_warnings()``, which is not thread-safe:
    interleaved on the probe's threads, one can exit onto a filter list that holds
    another's ignore filter, installed for the rest of the process. Whatever the probes
    leave installed, the filters after the probe are the ones before it."""
    from hs2p.wsi.reader import BackendSelection, ResolvedBackends

    def _resolve_backends(**kwargs):
        # What two interleaved catch_warnings blocks leave behind.
        warnings.filterwarnings("ignore", message=r"^Slide spacing override conflict:", category=UserWarning)
        mask = None if kwargs["mask_path"] is None else BackendSelection(backend="tifffile")
        return ResolvedBackends(
            slide=BackendSelection(backend="cucim"),
            mask=mask,
            requested_slide_backend=kwargs["requested_slide_backend"],
            requested_mask_backend=kwargs["requested_mask_backend"],
        )

    filters_before = list(warnings.filters)
    with patch("soma.extract.cache.keys.resolve_backends", side_effect=_resolve_backends):
        probe_resolved_backends(
            images=_slides_with_and_without_a_mask(tmp_path),
            requested_backend="auto",
            requested_mask_backend="auto",
            num_workers=2,
        )

    assert warnings.filters == filters_before


def _slides_resolved_by_any_reader(tmp_path: Path) -> ImageManifest:
    """``s0``, a PNG slide with a 16-bit TIFF tissue mask, and ``s1``, a PNG slide without
    one. Under ``auto``, hs2p reads a PNG with PIL and a TIFF mask that a display reader
    would rescale with ``tifffile``, whatever readers the machine has."""
    import tifffile
    from PIL import Image

    image = np.full((64, 64, 3), 200, dtype=np.uint8)
    mask = np.ones((64, 64), dtype=np.uint16)
    for sample_id in ("s0", "s1"):
        Image.fromarray(image).save(tmp_path / f"{sample_id}.png")
    tifffile.imwrite(tmp_path / "s0_mask.tif", mask)
    return _make_dataset(
        tmp_path,
        rows=[
            {"sample_id": "s0", "image_path": str(tmp_path / "s0.png"), "mask_path": str(tmp_path / "s0_mask.tif"), "spacing_at_level_0": 0.5},
            {"sample_id": "s1", "image_path": str(tmp_path / "s1.png"), "mask_path": None, "spacing_at_level_0": 0.5},
        ],
    )


def _write_tiled_rows(cache_dir: Path, images: ImageManifest, backends: dict[str, tuple[str, str]]) -> None:
    """A ``process_list.csv`` with a successful row per sample, read by ``backends``
    (sample id → slide reader, mask reader)."""
    rows = [
        {
            "sample_id": sample_id,
            "annotation": "tissue",
            "image_path": str(images[sample_id].image_path),
            "mask_path": "" if images[sample_id].mask_path is None else str(images[sample_id].mask_path),
            "requested_backend": "auto",
            "backend": backend,
            "requested_mask_backend": "auto",
            "mask_backend": mask_backend,
            "tiling_status": "success",
            "num_tiles": 1,
            "coordinates_npz_path": "",
            "coordinates_meta_path": "",
            "error": "",
            "traceback": "",
        }
        for sample_id, (backend, mask_backend) in backends.items()
    ]
    pd.DataFrame(rows).to_csv(cache_dir / "process_list.csv", index=False)


@pytest.mark.parametrize(
    ("recorded", "reason"),
    [
        pytest.param({"s0": ("pil", "tifffile"), "s1": ("pil", "")}, None, id="same-readers"),
        # A maskless sample has no mask reader to compare.
        pytest.param({"s0": ("pil", "tifffile"), "s1": ("pil", "cucim")}, None, id="maskless-ignores-mask-backend"),
        pytest.param({"s0": ("openslide", "tifffile"), "s1": ("pil", "")}, "backend mismatch for s0", id="slide-reader"),
        # Tiled while a display reader rescaled the 16-bit labels.
        pytest.param({"s0": ("pil", "pil"), "s1": ("pil", "")}, "mask backend mismatch for s0", id="mask-reader"),
        # Tiled by an hs2p that recorded no mask reader.
        pytest.param({"s0": ("pil", ""), "s1": ("pil", "")}, "mask backend mismatch for s0", id="no-mask-reader"),
    ],
)
def test_a_tiling_is_reused_only_while_its_slide_and_mask_readers_resolve_the_same(
    tmp_path: Path, capsys: pytest.CaptureFixture, recorded: dict[str, tuple[str, str]], reason: str | None
):
    images = _slides_resolved_by_any_reader(tmp_path)
    preprocessing = extraction(0.5, 224, tiling_fields={"backend": "auto", "mask_backend": "auto"})
    cache_root = tmp_path / "tiling_cache"
    created = resolve_tiling_cache(cache_root=cache_root, images=images, preprocessing=preprocessing)
    _write_tiled_rows(created.cache_dir, images, recorded)
    capsys.readouterr()

    resolution = resolve_tiling_cache(cache_root=cache_root, images=images, preprocessing=preprocessing)

    printed = capsys.readouterr().out
    assert resolution.complete is (reason is None)
    if reason is None:
        assert "✓ tiling cache hit" in printed
    else:
        assert f"✗ tiling cache miss: {created.cache_dir.resolve()} ({reason})" in printed


def test_resolve_tiling_cache_records_the_requested_backend(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "tiling_cache"
    resolution = resolve_tiling_cache(
        cache_root=cache_root,
        images=dataset,
        preprocessing=extraction(0.5, 224),
        requested_preprocessing={"backend": "auto", "requested_tile_size_px": None},
    )

    metadata = json.loads(resolution.metadata_path.read_text())
    assert metadata["requested_backend"] == "auto"
    assert metadata["requested_preprocessing"] == {"backend": "auto", "requested_tile_size_px": None}
    assert "raw_preprocessing" not in metadata
    assert resolution.complete is False


def test_write_tiling_cache_stub_points_to_shared_cache_paths(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "tiling_cache"
    resolution = resolve_tiling_cache(
        cache_root=cache_root,
        images=dataset,
        preprocessing=extraction(0.5, 224),
    )
    canonical_process_list = resolution.cache_dir / "process_list.csv"
    canonical_process_list.write_text(
        "sample_id,image_path,mask_path,requested_backend,backend,tiling_status,num_tiles,"
        "coordinates_npz_path,coordinates_meta_path,mask_preview_path,tiling_preview_path,annotation,error,traceback\n"
        f"s1,/slides/s1.svs,,openslide,openslide,success,1,{resolution.artifacts_dir / 's1.coordinates.npz'},{resolution.artifacts_dir / 's1.coordinates.meta.json'},{resolution.previews_dir / 'mask' / 's1.jpg'},{resolution.previews_dir / 'tiling' / 's1.jpg'},,,\n"
        f"s2,/slides/s2.svs,,openslide,openslide,success,1,{resolution.artifacts_dir / 's2.coordinates.npz'},{resolution.artifacts_dir / 's2.coordinates.meta.json'},{resolution.previews_dir / 'mask' / 's2.jpg'},{resolution.previews_dir / 'tiling' / 's2.jpg'},,,\n",
        encoding="utf-8",
    )
    for sample_id in dataset.sample_ids:
        (resolution.artifacts_dir / f"{sample_id}.coordinates.npz").write_bytes(b"npz")
        (resolution.artifacts_dir / f"{sample_id}.coordinates.meta.json").write_text("{}", encoding="utf-8")
        (resolution.previews_dir / "mask" / f"{sample_id}.jpg").parent.mkdir(parents=True, exist_ok=True)
        (resolution.previews_dir / "mask" / f"{sample_id}.jpg").write_bytes(b"mask")
        (resolution.previews_dir / "tiling" / f"{sample_id}.jpg").parent.mkdir(parents=True, exist_ok=True)
        (resolution.previews_dir / "tiling" / f"{sample_id}.jpg").write_bytes(b"tiling")

    write_tiling_cache_stub(tiling_dir=tmp_path / "run" / "tiling", cache_resolution=resolution)

    stub_process_list = pd.read_csv(tmp_path / "run" / "tiling" / "process_list.csv").set_index("sample_id")
    assert Path(stub_process_list.loc["s1", "coordinates_meta_path"]).is_absolute()
    assert Path(stub_process_list.loc["s1", "coordinates_meta_path"]).parent == resolution.artifacts_dir
    assert Path(stub_process_list.loc["s1", "mask_preview_path"]).parent == resolution.previews_dir / "mask"
    assert Path(stub_process_list.loc["s1", "tiling_preview_path"]).parent == resolution.previews_dir / "tiling"
    assert (tmp_path / "run" / "tiling" / "README.txt").is_file()


def test_write_tiling_cache_payload_rewrites_paths_into_cache(tmp_path: Path):
    dataset = _make_dataset(tmp_path, rows=[{"sample_id": "s1", "image_path": "/slides/s1.svs", "label": "tumor"}])
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    (live_dir / "s1.coordinates.npz").write_bytes(b"npz")
    (live_dir / "s1.coordinates.meta.json").write_text("{}", encoding="utf-8")
    (live_dir / "s1.mask.jpg").write_bytes(b"mask")
    (live_dir / "s1.tiling.jpg").write_bytes(b"tiling")
    (live_dir / "process_list.csv").write_text(
        "sample_id,image_path,mask_path,requested_backend,backend,tiling_status,num_tiles,coordinates_npz_path,coordinates_meta_path,mask_preview_path,tiling_preview_path,annotation,error,traceback\n"
        f"s1,/slides/s1.svs,,openslide,openslide,success,1,{live_dir / 's1.coordinates.npz'},{live_dir / 's1.coordinates.meta.json'},{live_dir / 's1.mask.jpg'},{live_dir / 's1.tiling.jpg'},,,\n",
        encoding="utf-8",
    )
    resolution = resolve_tiling_cache(
        cache_root=tmp_path / "tiling_cache",
        images=dataset,
        preprocessing=extraction(0.5, 224),
    )

    write_tiling_cache_payload(live_dir=live_dir, cache_resolution=resolution)

    recorded = pd.read_csv(resolution.process_list_path)
    assert Path(recorded.loc[0, "coordinates_npz_path"]).parent == resolution.artifacts_dir
    assert Path(recorded.loc[0, "coordinates_npz_path"]).name == f"{resolution.cache_stem_by_id['s1']}.coordinates.npz"
    assert Path(recorded.loc[0, "coordinates_meta_path"]).name == f"{resolution.cache_stem_by_id['s1']}.coordinates.meta.json"
    assert Path(recorded.loc[0, "mask_preview_path"]).parent == resolution.previews_dir / "mask"
    assert Path(recorded.loc[0, "tiling_preview_path"]).parent == resolution.previews_dir / "tiling"
    assert "sample_cache_stem" in set(recorded.columns)
    assert len(list(resolution.artifacts_dir.glob("*.npz"))) == 1
    assert len(list((resolution.previews_dir / "mask").glob("*.jpg"))) == 1


@pytest.mark.parametrize("spelling", ["symlink", "relative"])
def test_write_tiling_cache_payload_leaves_the_cached_artifacts_a_resumed_run_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str
):
    """A resumed run lists the cached artifacts it reused in place, here through a symlink
    or a path relative to the working directory: each stays as it is, modification time
    included, and its row names it at its place in the cache."""
    dataset = _make_dataset(tmp_path, rows=[{"sample_id": "s1", "image_path": "/slides/s1.svs", "label": "tumor"}])
    resolution = resolve_tiling_cache(
        cache_root=tmp_path / "tiling_cache",
        images=dataset,
        preprocessing=extraction(0.5, 224),
    )
    stem = resolution.cache_stem_by_id["s1"]
    cached = {
        "coordinates_npz_path": resolution.artifacts_dir / f"{stem}.coordinates.npz",
        "coordinates_meta_path": resolution.artifacts_dir / f"{stem}.coordinates.meta.json",
        "mask_preview_path": resolution.previews_dir / "mask" / f"{stem}.jpg",
        "tiling_preview_path": resolution.previews_dir / "tiling" / f"{stem}.jpg",
    }
    stamp_ns = 1_577_836_800 * 10**9
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    listed: dict[str, Path] = {}
    for column, path in cached.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"cached")
        os.utime(path, ns=(stamp_ns, stamp_ns))
        if spelling == "symlink":
            listed[column] = live_dir / f"{column}.link"
            listed[column].symlink_to(path)
        else:
            listed[column] = path.relative_to(tmp_path)
    (live_dir / "process_list.csv").write_text(
        "sample_id,image_path,mask_path,requested_backend,backend,tiling_status,num_tiles,coordinates_npz_path,coordinates_meta_path,mask_preview_path,tiling_preview_path,annotation,error,traceback\n"
        f"s1,/slides/s1.svs,,openslide,openslide,success,1,{listed['coordinates_npz_path']},{listed['coordinates_meta_path']},{listed['mask_preview_path']},{listed['tiling_preview_path']},,,\n",
        encoding="utf-8",
    )

    write_tiling_cache_payload(live_dir=live_dir, cache_resolution=resolution)

    assert {column: path.stat().st_mtime_ns for column, path in cached.items()} == dict.fromkeys(cached, stamp_ns)
    assert {column: path.read_bytes() for column, path in cached.items()} == dict.fromkeys(cached, b"cached")
    recorded = pd.read_csv(resolution.process_list_path)
    assert {column: recorded.loc[0, column] for column in cached} == {
        column: str(path.resolve()) for column, path in cached.items()
    }


def test_write_tiling_cache_payload_keeps_a_reused_tile_archive_under_its_cached_name(tmp_path: Path):
    """A resumed run lists the tile archive it reused at its place in the cache, under the
    name entries already hold: the archive is not copied to a new name, and its row still
    names it."""
    dataset = _make_dataset(tmp_path, rows=[{"sample_id": "s1", "image_path": "/slides/s1.svs", "label": "tumor"}])
    resolution = resolve_tiling_cache(
        cache_root=tmp_path / "tiling_cache",
        images=dataset,
        preprocessing=extraction(0.5, 224),
    )
    stem = resolution.cache_stem_by_id["s1"]
    resolution.artifacts_dir.mkdir(parents=True, exist_ok=True)
    coordinates_npz = resolution.artifacts_dir / f"{stem}.coordinates.npz"
    coordinates_meta = resolution.artifacts_dir / f"{stem}.coordinates.meta.json"
    archive = resolution.artifacts_dir / f"{stem}.tiles_tar.tiles.tar"
    coordinates_npz.write_bytes(b"npz")
    coordinates_meta.write_text("{}", encoding="utf-8")
    archive.write_bytes(b"tar")
    stamp_ns = 1_577_836_800 * 10**9
    os.utime(archive, ns=(stamp_ns, stamp_ns))
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    (live_dir / "process_list.csv").write_text(
        "sample_id,image_path,mask_path,requested_backend,backend,tiling_status,num_tiles,coordinates_npz_path,coordinates_meta_path,tiles_tar_path,mask_preview_path,tiling_preview_path,annotation,error,traceback\n"
        f"s1,/slides/s1.svs,,openslide,openslide,success,1,{coordinates_npz},{coordinates_meta},{archive},,,,,\n",
        encoding="utf-8",
    )

    write_tiling_cache_payload(live_dir=live_dir, cache_resolution=resolution)

    recorded = pd.read_csv(resolution.process_list_path)
    assert recorded.loc[0, "tiles_tar_path"] == str(archive.resolve())
    assert archive.stat().st_mtime_ns == stamp_ns
    assert list(resolution.artifacts_dir.glob("*.tar")) == [archive]


def test_write_tiling_cache_payload_caches_a_fresh_tile_archive_under_the_name_a_reused_one_has(tmp_path: Path):
    """hs2p writes a slide's tile archive as ``tiles/<sample_id>.tiles.tar``: the cache
    stores it under the name a resumed run then lists, so a resume reuses it in place."""
    dataset = _make_dataset(tmp_path, rows=[{"sample_id": "s1", "image_path": "/slides/s1.svs", "label": "tumor"}])
    resolution = resolve_tiling_cache(
        cache_root=tmp_path / "tiling_cache",
        images=dataset,
        preprocessing=extraction(0.5, 224),
    )
    stem = resolution.cache_stem_by_id["s1"]
    live_dir = tmp_path / "live"
    (live_dir / "tiles").mkdir(parents=True)
    coordinates_npz = live_dir / "s1.coordinates.npz"
    coordinates_meta = live_dir / "s1.coordinates.meta.json"
    fresh_archive = live_dir / "tiles" / "s1.tiles.tar"
    coordinates_npz.write_bytes(b"npz")
    coordinates_meta.write_text("{}", encoding="utf-8")
    fresh_archive.write_bytes(b"tar")
    (live_dir / "process_list.csv").write_text(
        "sample_id,image_path,mask_path,requested_backend,backend,tiling_status,num_tiles,coordinates_npz_path,coordinates_meta_path,tiles_tar_path,mask_preview_path,tiling_preview_path,annotation,error,traceback\n"
        f"s1,/slides/s1.svs,,openslide,openslide,success,1,{coordinates_npz},{coordinates_meta},{fresh_archive},,,,,\n",
        encoding="utf-8",
    )

    write_tiling_cache_payload(live_dir=live_dir, cache_resolution=resolution)

    archive = resolution.artifacts_dir / f"{stem}.tiles_tar.tiles.tar"
    recorded = pd.read_csv(resolution.process_list_path)
    assert recorded.loc[0, "tiles_tar_path"] == str(archive.resolve())
    assert archive.read_bytes() == b"tar"


def test_write_feature_payload_writes_tensor_directly_to_features_dir(tmp_path: Path):
    feature_dir = tmp_path / "feature_cache" / "slide" / "abc123" / "slide_embeddings"
    tensor = torch.ones(3, 4)

    output_path = write_feature_payload(
        feature_dir=feature_dir,
        sample_id="s1",
        tensor=tensor,
        metadata={"feature_dim": 4, "artifact_type": "slide_embeddings"},
    )

    assert output_path == feature_dir / "s1.pt"
    assert output_path.is_file()
    assert torch.equal(torch.load(output_path, weights_only=True, map_location="cpu"), tensor)
    metadata = json.loads((feature_dir / "s1.meta.json").read_text(encoding="utf-8"))
    assert metadata["feature_dim"] == 4
    assert metadata["artifact_type"] == "slide_embeddings"


def test_resolve_tiling_cache_accepts_hipt_region_size_metadata(tmp_path: Path):
    dataset = _make_dataset(
        tmp_path,
        rows=[{"sample_id": "s1", "image_path": "/slides/s1.svs", "label": "tumor"}],
    )
    cache_root = tmp_path / "tiling_cache"
    preprocessing = extraction(
        0.5,
        224,
        requested_region_size_px=1792,
        region_tile_multiple=8,
        tiling_fields={"backend": "openslide"},
    )

    resolution = resolve_tiling_cache(
        cache_root=cache_root,
        images=dataset,
        preprocessing=preprocessing,
    )
    (resolution.cache_dir / "process_list.csv").write_text(
        "sample_id,tiling_status,backend,requested_backend\n"
        "s1,success,openslide,openslide\n",
        encoding="utf-8",
    )

    with (
        patch(
            "soma.extract.cache.tiling.load_tiling_process_df",
            return_value=pd.DataFrame(
                [
                    {
                        "sample_id": "s1",
                        "sample_cache_stem": resolution.cache_stem_by_id["s1"],
                        "tiling_status": "success",
                        "backend": "openslide",
                        "requested_backend": "openslide",
                    }
                ]
            ),
        ),
    ):
        refreshed = resolve_tiling_cache(
            cache_root=cache_root,
            images=dataset,
            preprocessing=preprocessing,
        )

    assert refreshed.complete is True
    assert refreshed.reused is True


def test_resolve_tile_cache_records_backend_provenance(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    provenance = {
        "requested_backend": "auto",
        "backend": "openslide",
        "backend_by_sample_id": {
            "s1": "openslide",
            "s2": "openslide",
        },
    }
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224, tiling_fields={"backend": "auto"}),
        execution=ExecutionOptions(precision="fp16"),
        backend_provenance=provenance,
    )

    metadata = json.loads(resolution.metadata_path.read_text())
    assert metadata["requested_backend"] == "auto"
    assert metadata["backend"] == "openslide"
    assert metadata["backend_by_sample_id"] == {"s1": "openslide", "s2": "openslide"}


def test_resolve_feature_cache_treats_known_empty_samples_as_complete(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"

    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata["feature_dim"] = 16
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    # Empty markers are recorded with the sample's signature, like features.
    record_empty_sample_ids(resolution, ["s2"])
    _save_payload(resolution, "s1", torch.randn(4, 16))
    record_sample_identity_signatures(resolution, ["s1"])

    reused = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )

    assert reused.complete is True
    assert reused.reused is True


def test_record_empty_sample_ids_records_sample_identity(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )

    record_empty_sample_ids(resolution, ["s1"])

    metadata = json.loads(resolution.metadata_path.read_text())
    assert metadata["empty_sample_ids"] == ["s1"]
    assert metadata["sample_identity_signature_by_id"]["s1"] == resolution.cache_stem_by_id["s1"]


def test_hierarchical_cache_key_changes_with_region_geometry(tmp_path: Path):
    key_a = build_hierarchical_cache_key(
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224, requested_region_size_px=1344, region_tile_multiple=6),
        execution=ExecutionOptions(precision="fp16"),
    )
    key_b = build_hierarchical_cache_key(
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224, requested_region_size_px=896, region_tile_multiple=4),
        execution=ExecutionOptions(precision="fp16"),
    )
    assert key_a != key_b


def test_slide_cache_key_changes_with_upstream_tile_cache_key(tmp_path: Path):
    tile_dependency_a = {
        "tile_encoder_name": "virchow",
        "tile_preprocessing": {"requested_tile_size_px": 224},
        "tile_execution": {"output_variant": "default"},
    }
    tile_dependency_b = {
        "tile_encoder_name": "virchow",
        "tile_preprocessing": {"requested_tile_size_px": 256},
        "tile_execution": {"output_variant": "default"},
    }
    key_a = build_slide_cache_key(
        slide_encoder_name="prism",
        tile_dependency_signature=tile_dependency_a,
        execution=ExecutionOptions(precision="fp16"),
    )
    key_b = build_slide_cache_key(
        slide_encoder_name="prism",
        tile_dependency_signature=tile_dependency_b,
        execution=ExecutionOptions(precision="fp16"),
    )
    assert key_a != key_b


def test_resolve_tile_cache_reuses_complete_store(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata["feature_dim"] = 16
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    for sample_id in dataset.sample_ids:
        _save_payload(resolution, sample_id, torch.randn(4, 16))
    record_sample_identity_signatures(resolution, list(dataset.sample_ids))

    reused = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    assert reused.complete is True
    assert reused.reused is True


def test_feature_cache_metadata_mutations_return_refreshed_resolution(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    for sample_id in dataset.sample_ids:
        _save_payload(resolution, sample_id, torch.randn(4, 16))

    with_dim = record_feature_dim(resolution, 16)
    assert with_dim.metadata["feature_dim"] == 16
    assert with_dim.complete is False
    assert with_dim.validation.reason == "missing cache identity for s1"

    refreshed = record_sample_identity_signatures(with_dim, list(dataset.sample_ids))

    assert refreshed.complete is True
    assert refreshed.reused is True
    assert refreshed.metadata["feature_dim"] == 16
    assert refreshed.missing_sample_ids() == []
    assert refreshed.metadata["sample_identity_signature_by_id"] == {
        "s1": refreshed.cache_stem_by_id["s1"],
        "s2": refreshed.cache_stem_by_id["s2"],
    }


def test_resolve_tile_cache_marks_incomplete_store(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata["feature_dim"] = 16
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    _save_payload(resolution, "s1", torch.randn(4, 16))
    record_sample_identity_signatures(resolution, ["s1"])

    resumed = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    assert resumed.complete is False
    assert resumed.missing_sample_ids() == ["s2"]


def test_non_dense_missing_sample_ids_ignores_sidecar(tmp_path: Path):
    # A non-dense (tile) cache's .pt is self-describing: missing_sample_ids() must
    # NOT require a sidecar. The dense-sidecar gate (#140) is intentionally asymmetric.
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    for sample_id in dataset.sample_ids:
        _save_payload(resolution, sample_id, torch.randn(4, 16))
    record_sample_identity_signatures(resolution, list(dataset.sample_ids))
    for sidecar_path in resolution.features_dir.glob("*.meta.json"):
        sidecar_path.unlink()  # bare .pt, no sidecar
    reused = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    assert reused.missing_sample_ids() == []


def test_resolve_tile_cache_logs_partial_state_when_some_samples_exist(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata["feature_dim"] = 16
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    _save_payload(resolution, "s1", torch.randn(4, 16))
    record_sample_identity_signatures(resolution, ["s1"])

    with patch("soma.extract.cache.io.slide2vec_progress.emit_progress_log") as emit_progress_log:
        resolve_tile_cache(
            cache_root=cache_root,
            images=dataset,
            tile_encoder_name="virchow",
            preprocessing=extraction(0.5, 224),
            execution=ExecutionOptions(precision="fp16"),
        )

    messages = [str(call.args[0]) for call in emit_progress_log.call_args_list]
    assert any("feature cache partial" in message for message in messages)
    assert any(
        "1/2 feature file already materialized on disk; embedding the 1 missing sample"
        in message
        for message in messages
    )


def test_resolve_tile_cache_logs_missing_count_when_no_samples_exist(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata["feature_dim"] = 16
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    _write_sidecar(resolution, "s1")
    record_sample_identity_signatures(resolution, ["s1", "s2"])

    with patch("soma.extract.cache.io.slide2vec_progress.emit_progress_log") as emit_progress_log:
        resolve_tile_cache(
            cache_root=cache_root,
            images=dataset,
            tile_encoder_name="virchow",
            preprocessing=extraction(0.5, 224),
            execution=ExecutionOptions(precision="fp16"),
        )

    messages = [str(call.args[0]) for call in emit_progress_log.call_args_list]
    assert any("feature cache miss" in message for message in messages)
    assert any("2/2 feature files missing" in message for message in messages)
    assert any("first issue: missing feature for" in message for message in messages)


def _resolve_virchow_tile_cache(cache_root: Path, dataset: ImageManifest) -> FeatureCacheResolution:
    return resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )


def _resolve_tile_cache_messages(cache_root: Path, dataset: ImageManifest) -> list[str]:
    with patch("soma.extract.cache.io.slide2vec_progress.emit_progress_log") as emit_progress_log:
        _resolve_virchow_tile_cache(cache_root, dataset)
    return [str(call.args[0]) for call in emit_progress_log.call_args_list]


def test_resolve_tile_cache_partial_message_counts_samples_without_identity(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = _resolve_virchow_tile_cache(cache_root, dataset)
    _save_payload(resolution, "s1", torch.randn(4, 16))
    record_sample_identity_signatures(resolution, ["s1"])

    messages = _resolve_tile_cache_messages(cache_root, dataset)

    assert any(
        "1/2 feature file already materialized on disk; embedding the 1 missing sample; "
        "first issue: missing cache identity for s2" in message
        for message in messages
    )


def test_resolve_tile_cache_partial_message_counts_samples_with_mismatched_identity(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = _resolve_virchow_tile_cache(cache_root, dataset)
    # s2's feature file exists, but under a stale identity: it is not trusted.
    for sample_id in ("s1", "s2"):
        _save_payload(resolution, sample_id, torch.randn(4, 16))
    record_sample_identity_signatures(resolution, ["s1", "s2"])
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata["sample_identity_signature_by_id"]["s2"] = "stale-identity"
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))

    messages = _resolve_tile_cache_messages(cache_root, dataset)

    assert any(
        "1/2 feature file already materialized on disk; embedding the 1 missing sample; "
        "first issue: cache identity mismatch for s2" in message
        for message in messages
    )


def test_resolve_tile_cache_miss_message_counts_samples_without_identity(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    _resolve_virchow_tile_cache(cache_root, dataset)

    messages = _resolve_tile_cache_messages(cache_root, dataset)

    assert any("feature cache miss" in message for message in messages)
    assert any(
        "2/2 feature files missing; first issue: missing cache identity for" in message
        for message in messages
    )


def test_resolve_tile_cache_partial_message_excludes_empty_samples(tmp_path: Path):
    rows = [
        {"sample_id": f"s{i}", "image_path": f"/slides/s{i}.svs", "label": "tumor"}
        for i in range(1, 6)
    ]
    dataset = _make_dataset(tmp_path, rows=rows)
    cache_root = tmp_path / "feature_cache"
    resolution = _resolve_virchow_tile_cache(cache_root, dataset)
    _save_payload(resolution, "s1", torch.randn(4, 16))
    # s1: on disk. s2: empty, identity recorded. s3: empty, no identity.
    # s4: empty, mismatched identity. s5: never reached.
    record_sample_identity_signatures(resolution, ["s1", "s2", "s4"])
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata["empty_sample_ids"] = ["s2", "s3", "s4"]
    metadata["sample_identity_signature_by_id"]["s4"] = "stale-identity"
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))

    messages = _resolve_tile_cache_messages(cache_root, dataset)

    assert any(
        "1/2 feature file already materialized on disk; embedding the 1 missing sample"
        in message
        for message in messages
    )


@pytest.mark.parametrize("payload", ["payload_only", "payload_and_sidecar"])
def test_matching_manifest_does_not_sign_unsigned_features(tmp_path: Path, payload):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = _resolve_virchow_tile_cache(cache_root, dataset)
    # Features left by an extraction that never committed them; the manifest still
    # describes this very dataset.
    torch.save(torch.randn(4, 16), resolution.feature_path_for_id("s1"))
    if payload == "payload_and_sidecar":
        _write_sidecar(resolution, "s1")

    reused = _resolve_virchow_tile_cache(cache_root, dataset)

    assert json.loads(reused.metadata_path.read_text())["sample_identity_signature_by_id"] == {}
    assert reused.complete is False
    assert reused.missing_sample_ids() == ["s1", "s2"]


def test_matching_manifest_does_not_restore_invalidated_signatures(tmp_path: Path):
    from soma.extract.cache import invalidate_sample_identities

    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = _resolve_virchow_tile_cache(cache_root, dataset)
    for sample_id in ("s1", "s2"):
        _save_payload(resolution, sample_id, torch.randn(4, 16))
    committed = record_sample_identity_signatures(resolution, ["s1", "s2"])
    invalidate_sample_identities(committed, ["s1"])

    reused = _resolve_virchow_tile_cache(cache_root, dataset)

    assert sorted(json.loads(reused.metadata_path.read_text())["sample_identity_signature_by_id"]) == ["s2"]
    assert reused.missing_sample_ids() == ["s1"]


def test_resolve_tile_cache_logs_resolving_state(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    with patch("soma.extract.cache.io.slide2vec_progress.emit_progress_log") as emit_progress_log:
        resolve_tile_cache(
            cache_root=cache_root,
            images=dataset,
            tile_encoder_name="virchow",
            preprocessing=extraction(0.5, 224),
            execution=ExecutionOptions(precision="fp16"),
        )
    messages = [str(call.args[0]) for call in emit_progress_log.call_args_list]
    assert any("resolving feature cache" in message for message in messages)


def test_resolve_tiling_cache_logs_resolving_state(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "tiling_cache"
    with patch("soma.extract.cache.io.slide2vec_progress.emit_progress_log") as emit_progress_log:
        resolve_tiling_cache(
            cache_root=cache_root,
            images=dataset,
            preprocessing=extraction(0.5, 224),
        )
    messages = [str(call.args[0]) for call in emit_progress_log.call_args_list]
    assert any("resolving tiling cache" in message for message in messages)


def test_resolve_tile_cache_logs_validation_progress_for_large_dataset(tmp_path: Path):
    rows = [
        {"sample_id": f"s{i}", "image_path": f"/slides/s{i}.svs", "label": "tumor"}
        for i in range(1100)
    ]
    dataset = _make_dataset(tmp_path, rows=rows)
    cache_root = tmp_path / "feature_cache"
    resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    reporter = _FakeRichReporter()
    with patch("soma.extract.cache.io.slide2vec_progress.get_progress_reporter", return_value=reporter):
        resolve_tile_cache(
            cache_root=cache_root,
            images=dataset,
            tile_encoder_name="virchow",
            preprocessing=extraction(0.5, 224),
            execution=ExecutionOptions(precision="fp16"),
        )
    assert reporter.progress.started is True
    assert reporter.progress.added_tasks == [("Validating feature cache entries", 1100)]
    assert reporter.progress.updates[0]["completed"] == 1
    assert reporter.progress.updates[999]["completed"] == 1000
    assert reporter.progress.updates[-1]["completed"] == 1100
    assert reporter.progress.removed_tasks == [1]


def test_resolve_cache_fails_on_metadata_mismatch(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata.pop("artifact_kind")
    metadata["encoder_name"] = "other-encoder"
    metadata["unexpected_field"] = "boom"
    metadata["schema_version"] = "v1"
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))

    with pytest.raises(ValueError) as excinfo:
        resolve_tile_cache(
            cache_root=cache_root,
            images=dataset,
            tile_encoder_name="virchow",
            preprocessing=extraction(0.5, 224),
            execution=ExecutionOptions(precision="fp16"),
        )

    message = str(excinfo.value)
    assert f"Feature cache metadata mismatch for {resolution.cache_dir}" in message
    assert "missing=[" in message
    assert "artifact_kind=" in message
    assert "extra=[" in message
    assert "unexpected_field=" in message
    assert "changed=[" in message
    assert "encoder_name:" in message
    assert "schema_version:" in message


def test_resolve_tiling_cache_reports_metadata_mismatch_details(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "tiling_cache"
    resolution = resolve_tiling_cache(
        cache_root=cache_root,
        images=dataset,
        preprocessing=extraction(0.5, 224),
    )
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata.pop("preprocessing")
    metadata["schema_version"] = "v1"
    metadata["unexpected_field"] = "boom"
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))

    with pytest.raises(ValueError) as excinfo:
        resolve_tiling_cache(
            cache_root=cache_root,
            images=dataset,
            preprocessing=extraction(0.5, 224),
        )

    message = str(excinfo.value)
    assert f"Tiling cache metadata mismatch for {resolution.cache_dir}" in message
    assert "missing=[" in message
    assert "preprocessing=" in message
    assert "extra=[" in message
    assert "unexpected_field=" in message
    assert "changed=[" in message
    assert "schema_version:" in message


def test_resolve_tiling_cache_reuses_shared_sample_across_datasets(tmp_path: Path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    cache_root = tmp_path / "tiling_cache"
    dataset_a = _make_dataset(
        tmp_path / "a",
        rows=[{"sample_id": "s1", "image_path": "/slides/shared.svs", "label": "tumor"}],
    )
    dataset_b = _make_dataset(
        tmp_path / "b",
        rows=[
            {"sample_id": "s1", "image_path": "/slides/shared.svs", "label": "tumor"},
            {"sample_id": "s2", "image_path": "/slides/other.svs", "label": "normal"},
        ],
    )
    preprocessing = extraction(0.5, 224)
    resolution_a = resolve_tiling_cache(
        cache_root=cache_root,
        images=dataset_a,
        preprocessing=preprocessing,
    )
    stem_a = resolution_a.cache_stem_by_id["s1"]
    npz_a = resolution_a.artifacts_dir / f"{stem_a}.coordinates.npz"
    meta_a = resolution_a.artifacts_dir / f"{stem_a}.coordinates.meta.json"
    mask_preview_a = resolution_a.previews_dir / "mask" / f"{stem_a}.jpg"
    tiling_preview_a = resolution_a.previews_dir / "tiling" / f"{stem_a}.jpg"
    npz_a.write_bytes(b"npz")
    meta_a.write_text("{}", encoding="utf-8")
    mask_preview_a.parent.mkdir(parents=True, exist_ok=True)
    mask_preview_a.write_bytes(b"mask")
    tiling_preview_a.parent.mkdir(parents=True, exist_ok=True)
    tiling_preview_a.write_bytes(b"tiling")
    resolution_a.process_list_path.write_text(
        "sample_id,sample_cache_stem,tiling_status,backend,requested_backend,coordinates_npz_path,coordinates_meta_path,mask_preview_path,tiling_preview_path\n"
        f"s1,{stem_a},success,openslide,openslide,{npz_a},{meta_a},{mask_preview_a},{tiling_preview_a}\n",
        encoding="utf-8",
    )

    resolution_b = resolve_tiling_cache(
        cache_root=cache_root,
        images=dataset_b,
        preprocessing=preprocessing,
    )
    assert resolution_b.complete is False
    assert resolution_b.reused is False
    assert resolution_b.cache_stem_by_id["s1"] == stem_a


def test_resolve_tiling_cache_treats_changed_image_path_as_distinct_sample(tmp_path: Path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    cache_root = tmp_path / "tiling_cache"
    dataset_a = _make_dataset(
        tmp_path / "a",
        rows=[{"sample_id": "s1", "image_path": "/slides/path-a.svs", "label": "tumor"}],
    )
    dataset_b = _make_dataset(
        tmp_path / "b",
        rows=[{"sample_id": "s1", "image_path": "/slides/path-b.svs", "label": "tumor"}],
    )
    preprocessing = extraction(0.5, 224)
    resolution_a = resolve_tiling_cache(
        cache_root=cache_root,
        images=dataset_a,
        preprocessing=preprocessing,
    )
    stem_a = resolution_a.cache_stem_by_id["s1"]
    npz_a = resolution_a.artifacts_dir / f"{stem_a}.coordinates.npz"
    meta_a = resolution_a.artifacts_dir / f"{stem_a}.coordinates.meta.json"
    npz_a.write_bytes(b"npz")
    meta_a.write_text("{}", encoding="utf-8")
    resolution_a.process_list_path.write_text(
        "sample_id,sample_cache_stem,tiling_status,backend,requested_backend,coordinates_npz_path,coordinates_meta_path\n"
        f"s1,{stem_a},success,openslide,openslide,{npz_a},{meta_a}\n",
        encoding="utf-8",
    )

    resolution_b = resolve_tiling_cache(
        cache_root=cache_root,
        images=dataset_b,
        preprocessing=preprocessing,
    )
    assert resolution_b.complete is False
    assert resolution_b.cache_stem_by_id["s1"] != stem_a


def test_resolve_feature_payload_dir_understands_cache_dir(tmp_path: Path):
    cache_dir = tmp_path / "feature_cache" / "tile" / "abc123"
    features_dir = cache_dir / "tile_embeddings"
    features_dir.mkdir(parents=True)
    (cache_dir / CACHE_METADATA_NAME).write_text("{}")
    assert resolve_feature_payload_dir(cache_dir) == features_dir
    plain_dir = tmp_path / "plain_features"
    plain_dir.mkdir()
    assert resolve_feature_payload_dir(plain_dir) == plain_dir


def test_resolve_feature_payload_dir_understands_slide2vec_root(tmp_path: Path):
    artifact_root = tmp_path / "artifacts"
    slide_dir = artifact_root / "slide_embeddings"
    hier_dir = artifact_root / "hierarchical_embeddings"
    slide_dir.mkdir(parents=True)
    hier_dir.mkdir(parents=True)
    assert resolve_feature_payload_dir(artifact_root) == slide_dir


def test_resolve_feature_payload_dir_prefers_hierarchical_embeddings(tmp_path: Path):
    artifact_root = tmp_path / "artifacts"
    hier_dir = artifact_root / "hierarchical_embeddings"
    tile_dir = artifact_root / "tile_embeddings"
    hier_dir.mkdir(parents=True)
    tile_dir.mkdir(parents=True)
    assert resolve_feature_payload_dir(artifact_root) == hier_dir


def test_write_cache_payload_reuses_pt_artifacts_without_reserializing(tmp_path: Path):
    artifact_dir = tmp_path / "artifacts" / "tile_embeddings"
    artifact_dir.mkdir(parents=True)
    artifact_path = artifact_dir / "s1.pt"
    torch.save(torch.ones(3, 7), artifact_path)
    cache_dir = tmp_path / "cache" / "features"

    artifact = SimpleNamespace(sample_id="s1", path=artifact_path)

    with patch(
        "soma.extract.cache.io.torch.save",
        side_effect=AssertionError("torch.save should not be used"),
    ):
        feature_dim = write_cache_payload([artifact], feature_dir=cache_dir)

    cached_path = cache_dir / "s1.pt"
    assert feature_dim == 7
    assert cached_path.is_file()
    assert torch.load(cached_path, weights_only=True, map_location="cpu").shape == (3, 7)


def test_write_cache_payload_falls_back_to_content_copy_across_devices(tmp_path: Path):
    artifact_dir = tmp_path / "artifacts" / "tile_embeddings"
    artifact_dir.mkdir(parents=True)
    artifact_path = artifact_dir / "s1.pt"
    torch.save(torch.ones(3, 7), artifact_path)
    cache_dir = tmp_path / "cache" / "features"

    artifact = SimpleNamespace(sample_id="s1", path=artifact_path)

    with patch("soma.extract.cache.io.os.link", side_effect=OSError(errno.EXDEV, "Invalid cross-device link")), patch(
        "soma.extract.cache.io.shutil.copyfile",
        wraps=__import__("shutil").copyfile,
    ) as copyfile:
        feature_dim = write_cache_payload([artifact], feature_dir=cache_dir)

    cached_path = cache_dir / "s1.pt"
    assert feature_dim == 7
    assert copyfile.called
    assert cached_path.is_file()
    assert torch.load(cached_path, weights_only=True, map_location="cpu").shape == (3, 7)


def test_resolve_hierarchical_cache_reuses_complete_store(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    cache_root = tmp_path / "feature_cache"
    resolution = resolve_hierarchical_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224, requested_region_size_px=1344, region_tile_multiple=6),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata = json.loads(resolution.metadata_path.read_text())
    metadata["feature_dim"] = 16
    resolution.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    for sample_id in dataset.sample_ids:
        _save_payload(resolution, sample_id, torch.randn(4, 9, 16))
    record_sample_identity_signatures(resolution, list(dataset.sample_ids))

    reused = resolve_hierarchical_cache(
        cache_root=cache_root,
        images=dataset,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224, requested_region_size_px=1344, region_tile_multiple=6),
        execution=ExecutionOptions(precision="fp16"),
    )
    assert reused.complete is True
    assert reused.reused is True


def test_resolve_tile_cache_reuses_shared_sample_across_datasets(tmp_path: Path):
    cache_root = tmp_path / "feature_cache"
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    dataset_a = _make_dataset(
        tmp_path / "a",
        rows=[{"sample_id": "s1", "image_path": "/slides/shared.svs", "label": "tumor"}],
    )
    dataset_b = _make_dataset(
        tmp_path / "b",
        rows=[
            {"sample_id": "s1", "image_path": "/slides/shared.svs", "label": "tumor"},
            {"sample_id": "s2", "image_path": "/slides/other.svs", "label": "normal"},
        ],
    )
    resolution_a = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset_a,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata_a = json.loads(resolution_a.metadata_path.read_text())
    metadata_a["feature_dim"] = 8
    resolution_a.metadata_path.write_text(json.dumps(metadata_a, indent=2, sort_keys=True))
    _save_payload(resolution_a, "s1", torch.randn(4, 8))
    record_sample_identity_signatures(resolution_a, ["s1"])

    resolution_b = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset_b,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    assert resolution_b.complete is False
    assert resolution_b.missing_sample_ids() == ["s2"]


def test_resolve_tile_cache_treats_changed_image_path_as_distinct_sample(tmp_path: Path):
    cache_root = tmp_path / "feature_cache"
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    dataset_a = _make_dataset(
        tmp_path / "a",
        rows=[{"sample_id": "s1", "image_path": "/slides/path-a.svs", "label": "tumor"}],
    )
    dataset_b = _make_dataset(
        tmp_path / "b",
        rows=[{"sample_id": "s1", "image_path": "/slides/path-b.svs", "label": "tumor"}],
    )
    resolution_a = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset_a,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    metadata_a = json.loads(resolution_a.metadata_path.read_text())
    metadata_a["feature_dim"] = 8
    resolution_a.metadata_path.write_text(json.dumps(metadata_a, indent=2, sort_keys=True))
    _save_payload(resolution_a, "s1", torch.randn(4, 8))
    record_sample_identity_signatures(resolution_a, ["s1"])

    resolution_b = resolve_tile_cache(
        cache_root=cache_root,
        images=dataset_b,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )
    assert resolution_b.complete is False
    assert resolution_b.missing_sample_ids() == ["s1"]


# Feature cache keys depend on the encoder and its preprocessing, not on the dataset, so
# datasets that resolve the same encoder share one cache directory. Each kind is resolved
# with the settings of one shared cache, and stores one sample's features in this shape.
def _resolve_shared_tile_cache(cache_root: Path, images: ImageManifest) -> FeatureCacheResolution:
    return resolve_tile_cache(
        cache_root=cache_root,
        images=images,
        tile_encoder_name="virchow",
        preprocessing=extraction(0.5, 224),
        execution=ExecutionOptions(precision="fp16"),
    )


def _resolve_shared_slide_cache(cache_root: Path, images: ImageManifest) -> FeatureCacheResolution:
    return resolve_slide_cache(
        cache_root=cache_root,
        images=images,
        slide_encoder_name="prism",
        tile_encoder_name="virchow",
        tile_preprocessing=extraction(0.5, 224),
        tile_execution=ExecutionOptions(precision="fp16"),
        execution=ExecutionOptions(precision="fp16"),
    )


SHARED_CACHE_KINDS = [
    pytest.param(_resolve_shared_tile_cache, (4, 16), id="tile"),
    pytest.param(_resolve_shared_slide_cache, (16,), id="slide"),
]


def _extract_into_cache(
    resolution: FeatureCacheResolution,
    *,
    feature_shape: tuple[int, ...],
    empty: list[str],
) -> None:
    """Record one extraction the way soma does: the empty samples, then the features of
    every other sample, signed in one commit."""
    resolution = record_empty_sample_ids(resolution, empty)
    extracted = [sample_id for sample_id in resolution.cache_ids if sample_id not in empty]
    for sample_id in extracted:
        _save_payload(resolution, sample_id, torch.randn(*feature_shape))
    commit_extracted_samples(resolution, extracted, feature_dim=feature_shape[-1])


def _make_named_dataset(tmp_path: Path, name: str, sample_ids: list[str]) -> ImageManifest:
    (tmp_path / name).mkdir()
    return _make_dataset(
        tmp_path / name,
        rows=[
            {"sample_id": sample_id, "image_path": f"/slides/{sample_id}.svs", "label": "tumor"}
            for sample_id in sample_ids
        ],
    )


@pytest.mark.parametrize(("resolve", "feature_shape"), SHARED_CACHE_KINDS)
def test_another_dataset_resolves_a_shared_cache_holding_an_empty_sample_as_a_hit(
    tmp_path: Path, resolve, feature_shape
):
    cache_root = tmp_path / "feature_cache"
    dataset_a = _make_named_dataset(tmp_path, "a", ["a1", "a_no_tissue"])
    dataset_b = _make_named_dataset(tmp_path, "b", ["b1", "b2"])
    resolution_a = resolve(cache_root, dataset_a)
    _extract_into_cache(resolution_a, feature_shape=feature_shape, empty=["a_no_tissue"])
    resolution_b = resolve(cache_root, dataset_b)
    assert resolution_b.cache_dir == resolution_a.cache_dir
    _extract_into_cache(resolution_b, feature_shape=feature_shape, empty=[])

    reused = resolve(cache_root, dataset_b)

    assert reused.validation == CacheValidationResult(complete=True)
    assert reused.complete is True
    assert reused.reused is True
    assert reused.missing_sample_ids() == []


@pytest.mark.parametrize(("resolve", "feature_shape"), SHARED_CACHE_KINDS)
def test_dataset_keeps_its_empty_sample_in_a_cache_another_dataset_extracted_into(
    tmp_path: Path, resolve, feature_shape
):
    cache_root = tmp_path / "feature_cache"
    dataset_a = _make_named_dataset(tmp_path, "a", ["a1", "a_no_tissue"])
    dataset_b = _make_named_dataset(tmp_path, "b", ["b1", "b2"])
    _extract_into_cache(resolve(cache_root, dataset_a), feature_shape=feature_shape, empty=["a_no_tissue"])
    _extract_into_cache(resolve(cache_root, dataset_b), feature_shape=feature_shape, empty=[])

    reused = resolve(cache_root, dataset_a)

    assert reused.validation == CacheValidationResult(complete=True)
    assert reused.complete is True
    assert reused.reused is True
    assert reused.empty_sample_ids == {"a_no_tissue"}
    assert reused.missing_sample_ids() == []


@pytest.mark.parametrize(("resolve", "feature_shape"), SHARED_CACHE_KINDS)
def test_empty_sample_with_a_feature_file_fails_a_shared_cache_holding_another_datasets_empty(
    tmp_path: Path, resolve, feature_shape
):
    cache_root = tmp_path / "feature_cache"
    dataset_a = _make_named_dataset(tmp_path, "a", ["a1", "a_no_tissue"])
    dataset_b = _make_named_dataset(tmp_path, "b", ["b1", "b_no_tissue"])
    _extract_into_cache(resolve(cache_root, dataset_a), feature_shape=feature_shape, empty=["a_no_tissue"])
    resolution_b = resolve(cache_root, dataset_b)
    _extract_into_cache(resolution_b, feature_shape=feature_shape, empty=["b_no_tissue"])
    _save_payload(resolution_b, "b_no_tissue", torch.randn(*feature_shape))

    reused = resolve(cache_root, dataset_b)

    assert reused.validation == CacheValidationResult(
        complete=False, reason="unexpected feature for empty sample b_no_tissue"
    )
    assert reused.complete is False
    assert reused.reused is False
