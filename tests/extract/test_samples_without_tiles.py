"""``soma.extract`` over whole slides some or all of which have no tiles.

A slide whose tissue mask is all background has no tiles, so it has no features. The
extraction returns the samples it could embed and names the others as empty: in the
source it returns (``empty_feature_samples``) and in its record (``zero_sample_ids``).
These scenarios tile and extract synthetic slides with the weight-free encoders.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from slide2vec import ExecutionOptions

import soma
from soma.config import CacheOptions
from soma.data import ImageManifest
from soma.testing import synthetic_cohort
from tests.extraction_configs import extraction, tissue_masks
from tests.patient_encoders import FAKE_PATIENT_ENCODER
from tests.whole_slides import TIFFFILE, write_mask

SLIDES = ("slide00", "slide01")
#: The side of a synthetic slide, in pixels.
SIDE = 384


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)


@pytest.fixture(scope="module")
def slides(tmp_path_factory) -> pd.DataFrame:
    """Four synthetic slides (a tissue disc on a light background), each with two tissue
    masks: one over the whole slide (``full_mask``) and one all background (``empty_mask``)."""
    root = tmp_path_factory.mktemp("cohort")
    records, _ = synthetic_cohort(root, n=4)
    frame = pd.read_csv(records)[["sample_id", "image_path", "patient_id"]]
    for name, value in (("full_mask", 1), ("empty_mask", 0)):
        raster = np.full((SIDE, SIDE), value, dtype=np.uint8)
        frame[name] = [str(write_mask(root / f"{sid}_{name}.tif", raster)) for sid in frame["sample_id"]]
    return frame


def _manifest(slides: pd.DataFrame, sample_ids, *, empty) -> ImageManifest:
    """The rows of ``sample_ids``, each slide of ``empty`` with its all-background mask."""
    rows = slides[slides["sample_id"].isin(sample_ids)].reset_index(drop=True)
    rows["mask_path"] = [
        row.empty_mask if row.sample_id in empty else row.full_mask for row in rows.itertuples()
    ]
    return ImageManifest.from_frame(rows.drop(columns=["full_mask", "empty_mask"]))


def _extract(images: ImageManifest, root: Path, *, encoder: str = "fake", cache: bool = True, **fields):
    """``soma.extract`` of ``images`` into ``root / "out"`` on the CPU, each slide tiled
    with its tissue mask in 32 px tiles at 0.5 µm/px; ``fields`` are further extraction
    settings."""
    return soma.extract(
        images,
        encoder=encoder,
        extraction=extraction(
            0.5, 32, method="precomputed_mask", masks=tissue_masks(0.5), tiling_fields=TIFFFILE, **fields
        ),
        execution=ExecutionOptions(
            num_gpus=1, num_workers_per_gpu=0, num_preprocessing_workers=0, precision="fp32", batch_size=256
        ),
        cache=CacheOptions(enabled=cache, root_dir=root / "cache"),
        output_dir=root / "out",
    )


def _provenance(root: Path) -> dict:
    return json.loads((root / "out" / "extraction_provenance.json").read_text(encoding="utf-8"))["provenance"]


@pytest.mark.parametrize(("encoder", "kind"), [("fake", "pooled_bag"), ("fake-slide", "pooled_slide")])
@pytest.mark.parametrize("cache", [True, False], ids=["cache on", "cache off"])
def test_a_cohort_no_slide_of_which_has_tiles_extracts_to_a_source_with_no_sample(
    tmp_path, slides, encoder, kind, cache
):
    source = _extract(_manifest(slides, SLIDES, empty=SLIDES), tmp_path, encoder=encoder, cache=cache)

    assert source.sample_ids == []
    assert sorted(source.empty_feature_samples) == list(SLIDES)
    provenance = _provenance(tmp_path)
    assert sorted(provenance["zero_sample_ids"]) == list(SLIDES)
    assert provenance["kind"] == kind
    with pytest.raises(ValueError, match=r"No sample of this source has features.*\['slide00', 'slide01'\] \(no tiles\)"):
        source.feature_dim


@pytest.mark.parametrize(
    "regions",
    [{"region_tile_multiple": 2}, {"requested_region_size_px": 64}],
    ids=["region_tile_multiple", "requested_region_size_px"],
)
@pytest.mark.parametrize("empty", [(), SLIDES], ids=["slides with tiles", "no slide with tiles"])
def test_a_hierarchical_extraction_records_its_kind_whichever_field_sets_its_regions(
    tmp_path, slides, regions, empty
):
    """32 px tiles in 64 px regions: either field alone makes the extraction hierarchical."""
    source = _extract(_manifest(slides, SLIDES, empty=empty), tmp_path, **regions)

    assert _provenance(tmp_path)["kind"] == "hierarchical"
    assert sorted(source.empty_feature_samples) == sorted(empty)
    if not empty:
        assert source.rank == 3


@pytest.mark.parametrize(("encoder", "shape"), [("fake", (144, 3)), ("fake-slide", (3,))])
@pytest.mark.parametrize("cache", [True, False], ids=["cache on", "cache off"])
def test_a_cohort_one_slide_of_which_has_no_tiles_extracts_the_other(tmp_path, slides, encoder, shape, cache):
    source = _extract(_manifest(slides, SLIDES, empty={"slide00"}), tmp_path, encoder=encoder, cache=cache)

    assert source.sample_ids == ["slide01"]
    assert source.empty_feature_samples == ["slide00"]
    assert _provenance(tmp_path)["zero_sample_ids"] == ["slide00"]
    assert tuple(source.load("slide01").shape) == shape


def test_a_patient_no_slide_of_which_has_tiles_is_named_empty_and_the_others_are_extracted(tmp_path, slides):
    """Patient pA's two slides have no tiles; pB has one slide without tiles and one with:
    pB's embedding is that slide's."""
    patients = slides.assign(patient_id=["pA", "pA", "pB", "pB"])
    empty = {"slide00", "slide01", "slide02"}

    source = _extract(_manifest(patients, patients["sample_id"], empty=empty), tmp_path, encoder=FAKE_PATIENT_ENCODER)

    assert source.sample_ids == ["pB"]
    assert source.empty_feature_samples == ["pA"]
    assert _provenance(tmp_path)["zero_sample_ids"] == ["pA"]
    alone = _extract(_manifest(patients, ["slide03"], empty=()), tmp_path / "alone", encoder="fake-slide")
    assert torch.equal(source.load("pB"), alone.load("slide03"))


def test_a_patient_level_extraction_without_the_cache_is_refused_before_any_slide_is_tiled(tmp_path, slides):
    """Without the cache, the slides' features would never be aggregated by patient."""
    refusal = (
        r"'fake-patient' is a patient-level encoder.*by patient through the feature cache only.*"
        r"Turn the feature cache on"
    )
    with pytest.raises(ValueError, match=refusal):
        _extract(_manifest(slides, SLIDES, empty=()), tmp_path, encoder=FAKE_PATIENT_ENCODER, cache=False)
    assert not (tmp_path / "out").exists()
