"""``soma.extract`` over whole slides: ``segmentation.method`` alone decides whether the
slides' masks (``mask_path``) are tiled with.

Under ``precomputed_mask`` every slide is tiled with its mask, and a slide without one is
refused. Under any other method the masks are not read, and do not enter the cache keys.
"""

from __future__ import annotations

import json
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hs2p import FilterConfig, MaskSamplingConfig
from hs2p.artifacts import load_tiling_result
from slide2vec import ExecutionOptions

import soma
from soma.config import CacheOptions
from soma.data import ImageManifest
from soma.testing import synthetic_cohort
from tests.extraction_configs import annotation_masks, extraction, tissue_masks
from tests.e2e.synthetic import write_coordinates_artifact
from tests.whole_slides import write_mask

#: The side of a synthetic slide, in pixels.
SIDE = 384
UNREAD = r"slide\(s\) have a mask_path that is not read.*segmentation\.method: precomputed_mask"


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)


@pytest.fixture
def slides(tmp_path: Path) -> pd.DataFrame:
    """Two synthetic slides (a tissue disc on a light background), each with a tissue mask
    over its top-left quadrant only: tiled with its mask, a slide has other tiles than
    tiled by its own segmentation."""
    records, _ = synthetic_cohort(tmp_path / "cohort", n=2)
    frame = pd.read_csv(records)[["sample_id", "image_path"]]
    quadrant = np.zeros((SIDE, SIDE), dtype=np.uint8)
    quadrant[: SIDE // 2, : SIDE // 2] = 1
    frame["mask_path"] = [
        str(write_mask(tmp_path / "cohort" / f"{sample_id}_mask.tif", quadrant)) for sample_id in frame["sample_id"]
    ]
    return frame


def _manifest(frame: pd.DataFrame) -> ImageManifest:
    return ImageManifest.from_frame(frame.reset_index(drop=True))


def _extract(
    images: ImageManifest,
    output_dir: Path,
    *,
    method: str,
    masks: MaskSamplingConfig | None = None,
    cache: CacheOptions | None = None,
    **kwargs,
):
    """``soma.extract`` of ``images`` with soma.testing's weight-free ``fake`` encoder on the
    CPU, segmenting with ``method`` and selecting tiles with ``masks`` (binary tissue at 0.5
    by default); the cache is off unless ``cache`` is given."""
    return soma.extract(
        images,
        encoder="fake",
        extraction=extraction(
            0.5,
            32,
            method=method,
            seg_downsample=16,
            masks=masks if masks is not None else tissue_masks(0.5),
            filter=FilterConfig(ref_tile_size=32, a_t=1),
            tiling_fields={"backend": "openslide", "mask_backend": "tifffile"},
        ),
        execution=ExecutionOptions(
            num_gpus=1, num_workers_per_gpu=0, num_preprocessing_workers=0, precision="fp32", batch_size=256
        ),
        cache=cache if cache is not None else CacheOptions(enabled=False),
        output_dir=output_dir,
        **kwargs,
    )


def _tiles(output_dir: Path) -> dict[str, list[tuple[int, int]]]:
    """Each slide's tile origins in the tiling the extraction into ``output_dir`` read."""
    record = json.loads((output_dir / "extraction_provenance.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(Path(record["artifacts"]["tiling_dir"]) / "process_list.csv")
    tiles = {}
    for row in rows.itertuples():
        result = load_tiling_result(Path(row.coordinates_npz_path), Path(row.coordinates_meta_path))
        tiles[str(row.sample_id)] = sorted(zip(result.tiles.x.tolist(), result.tiles.y.tolist()))
    return tiles


def test_otsu_tiles_slides_that_have_masks_as_it_tiles_them_without_and_warns_once(tmp_path, slides):
    """The masks cover a quadrant only: ``precomputed_mask`` tiles otherwise."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _extract(_manifest(slides), tmp_path / "with", method="otsu")
    _extract(_manifest(slides.drop(columns="mask_path")), tmp_path / "without", method="otsu")
    _extract(_manifest(slides), tmp_path / "precomputed", method="precomputed_mask")

    assert _tiles(tmp_path / "with") == _tiles(tmp_path / "without")
    assert _tiles(tmp_path / "precomputed") != _tiles(tmp_path / "without")
    unread = [str(warning.message) for warning in caught if "mask_path" in str(warning.message)]
    assert len(unread) == 1
    assert re.search(rf"^2 {UNREAD}", unread[0])


def test_precomputed_mask_refuses_a_slide_without_a_mask_before_any_file_is_written(tmp_path, slides):
    slides.loc[slides["sample_id"] == "slide01", "mask_path"] = None
    cache = CacheOptions(enabled=True, root_dir=tmp_path / "cache")

    refusal = r"precomputed_mask tiles each slide with its tissue mask, but 1 slide\(s\) have no mask_path: \['slide01'\]"
    with pytest.raises(ValueError, match=refusal):
        _extract(_manifest(slides), tmp_path / "out", method="precomputed_mask", cache=cache)
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "cache").exists()


def _relaunch(images: ImageManifest, output_dir: Path, *, method: str, cache: CacheOptions) -> tuple[int, bool]:
    """Extract ``images`` again under ``cache``; return how many rows' features were cached
    and whether the slides were tiled."""
    snapshots = []
    _extract(images, output_dir, method=method, cache=cache, on_progress=snapshots.append)
    return snapshots[-1].samples_cached, any(snapshot.phase == "tiling" for snapshot in snapshots)


def test_with_otsu_a_mask_path_changes_no_cache_key(tmp_path, slides):
    cache = CacheOptions(enabled=True, root_dir=tmp_path / "cache")
    _extract(_manifest(slides.drop(columns="mask_path")), tmp_path / "first", method="otsu", cache=cache)

    with pytest.warns(UserWarning, match=UNREAD):
        cached, tiled = _relaunch(_manifest(slides), tmp_path / "second", method="otsu", cache=cache)
    assert (cached, tiled) == (2, False)


def test_with_precomputed_mask_another_mask_is_another_cache_key(tmp_path, slides):
    cache = CacheOptions(enabled=True, root_dir=tmp_path / "cache")
    _extract(_manifest(slides), tmp_path / "first", method="precomputed_mask", cache=cache)
    assert _relaunch(_manifest(slides), tmp_path / "again", method="precomputed_mask", cache=cache) == (2, False)

    moved = slides.copy()
    moved["mask_path"] = [shutil.copy(path, f"{path}.copy.tif") for path in slides["mask_path"]]
    assert _relaunch(_manifest(moved), tmp_path / "moved", method="precomputed_mask", cache=cache) == (0, True)


def test_otsu_tiles_every_slide_of_a_cohort_where_only_some_have_a_mask(tmp_path, slides):
    slides.loc[slides["sample_id"] == "slide01", "mask_path"] = None

    with pytest.warns(UserWarning, match=rf"^1 {UNREAD}"):
        _extract(_manifest(slides), tmp_path / "some", method="otsu")
    _extract(_manifest(slides.drop(columns="mask_path")), tmp_path / "none", method="otsu")

    assert _tiles(tmp_path / "some") == _tiles(tmp_path / "none")


def test_annotation_sampling_reads_each_slide_s_mask_as_its_annotation_raster_whatever_the_method(tmp_path, slides):
    """An annotation vocabulary selects tiles by their coverage of the ``mask_path``
    raster: the masks are read under ``otsu`` too, without a warning."""
    tumor = annotation_masks({"background": 0, "tumor": 1}, {"tumor": 0.5}, colors={"background": None, "tumor": (255, 0, 0)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _extract(_manifest(slides), tmp_path / "out", method="otsu", masks=tumor)

    tiles = _tiles(tmp_path / "out")
    assert all(tiles.values())
    assert all(x + 32 <= SIDE // 2 and y + 32 <= SIDE // 2 for origins in tiles.values() for x, y in origins)


@pytest.mark.parametrize("method", ["otsu", "precomputed_mask"])
def test_supplied_tiles_need_no_mask_and_warn_of_none_unread(tmp_path, slides, method):
    """With supplied tile coordinates soma tiles nothing, so no method reads a mask: a
    slide without one is not refused, and the masks of the others are not warned about."""
    slides.loc[slides["sample_id"] == "slide01", "mask_path"] = None
    slides["coordinates_path"] = [
        str(
            write_coordinates_artifact(
                tmp_path / "coordinates",
                sample_id=sample_id,
                image_path=Path(image_path),
                x=np.array([0, 32, 64]),
                y=np.zeros(3, dtype=int),
                tile_size_px=32,
                slide_size=SIDE,
            )
        )
        for sample_id, image_path in zip(slides["sample_id"], slides["image_path"])
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        source = _extract(_manifest(slides), tmp_path / "out", method=method)

    assert {sid: tuple(source.load(sid).shape) for sid in source.sample_ids} == {"slide00": (3, 3), "slide01": (3, 3)}
