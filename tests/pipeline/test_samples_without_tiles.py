"""A run over a cohort no slide of which has tiles is refused, naming the cause."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from slide2vec import ExecutionOptions

from soma.config import CacheOptions, FeaturesConfig
from soma.data import CachedSetSource
from soma.pipeline import Pipeline
from tests.experiment_configs import experiment
from tests.extraction_configs import extraction, tissue_masks
from tests.whole_slides import SPACING_UM, TIFFFILE, TILE, blocky, write_mask, write_records, write_slide


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)


@pytest.mark.parametrize("unpredicted", ["error", "exclude"])
def test_a_run_over_a_cohort_no_slide_of_which_has_tiles_is_refused_before_any_fold_trains(
    tmp_path: Path, unpredicted
):
    """Each slide is tiled with an all-background tissue mask, so it has no tile. The
    refusal comes before the policy for samples without features applies."""
    rows = []
    for index, label in enumerate(("tumor", "normal", "tumor", "normal")):
        sample_id = f"s{index}"
        slide = write_slide(tmp_path / f"{sample_id}.tif", blocky(128, 128, seed=index))
        mask = write_mask(tmp_path / f"{sample_id}_mask.tif", np.zeros((128, 128), dtype=np.uint8))
        rows.append({"sample_id": sample_id, "image_path": str(slide), "mask_path": str(mask), "label": label})
    records = write_records(tmp_path / "dataset.csv", rows)
    splits = write_records(
        tmp_path / "splits.csv",
        [{"sample_id": f"s{i}", "split": split} for i, split in enumerate(("train", "train", "tune", "test"))],
    )
    features = FeaturesConfig(
        encoder="fake",
        extraction=extraction(
            SPACING_UM, TILE, method="precomputed_mask", masks=tissue_masks(0.5), tiling_fields=TIFFFILE
        ),
        execution=ExecutionOptions(num_gpus=1, num_workers_per_gpu=0, num_preprocessing_workers=0, precision="fp32"),
        cache=CacheOptions(root_dir=tmp_path / "cache"),
    )
    config = experiment(
        records,
        splits,
        output_dir=tmp_path / "runs",
        aggregator="mean_pool",
        features=features,
        loaders={"batch_size": 1, "num_workers": 0, "pin_memory": False, "persistent_workers": False},
        trainer={"max_epochs": 1},
        evaluation={"unpredicted": unpredicted},
    )

    refusal = (
        r"No sample of the cohort has features, so the run has nothing to train on: "
        r"\['s0', 's1', 's2', 's3'\] \(no tiles\)\. A slide has no tiles when tiling finds no tissue"
    )
    with pytest.raises(ValueError, match=refusal):
        Pipeline(config).run()
    assert not list((tmp_path / "runs").rglob("bundle"))


def test_a_run_on_a_supplied_source_whose_listed_samples_have_no_payload_is_refused_naming_the_missing_payloads(
    tmp_path: Path,
):
    """The supplied source's feature manifest lists two samples ``success`` and one
    ``empty``, but no payload is on disk: the run refusal says so, as the source's own
    error does. The refusal comes before anything reads the source's feature dimension."""
    ids = ("s0", "s1", "s2")
    records = write_records(
        tmp_path / "dataset.csv",
        [
            {"sample_id": sample_id, "image_path": f"/slides/{sample_id}.svs", "label": label}
            for sample_id, label in zip(ids, ("tumor", "normal", "tumor"))
        ],
    )
    splits = write_records(
        tmp_path / "splits.csv",
        [{"sample_id": sample_id, "split": split} for sample_id, split in zip(ids, ("train", "tune", "test"))],
    )
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    write_records(
        feature_dir / "process_list.csv",
        [
            {"sample_id": "s0", "feature_status": "success"},
            {"sample_id": "s1", "feature_status": "success"},
            {"sample_id": "s2", "feature_status": "empty"},
        ],
    )
    config = experiment(
        records,
        splits,
        output_dir=tmp_path / "runs",
        aggregator="mean_pool",
        loaders={"batch_size": 1, "num_workers": 0, "pin_memory": False, "persistent_workers": False},
        trainer={"max_epochs": 1},
    )
    source = CachedSetSource(feature_dir)

    listing = r"\['s0', 's1'\] \(no payload\); \['s2'\] \(no tiles\)"
    with pytest.raises(ValueError, match=rf"nothing to train on: {listing}\. A slide has no tiles"):
        Pipeline(config, source=source).run()
    assert not list((tmp_path / "runs").rglob("bundle"))
    with pytest.raises(ValueError, match=listing):
        source.feature_dim
