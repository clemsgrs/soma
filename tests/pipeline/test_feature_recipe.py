"""The feature recipe a set-shape bundle records is the extraction the run tiled with."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from slide2vec import ExecutionOptions

from soma.config import CacheOptions, FeaturesConfig
from soma.pipeline import Pipeline
from tests.experiment_configs import experiment
from tests.extraction_configs import extraction, tissue_masks
from tests.whole_slides import SPACING_UM, TIFFFILE, TILE, blocky, write_mask, write_records, write_slide


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)


def test_a_cohort_with_a_mask_for_every_slide_records_the_precomputed_mask_segmentation(tmp_path: Path):
    """``soma.extract`` tiles a cohort whose every slide has a ``mask_path`` with those
    masks (segmentation ``precomputed_mask``), whatever method the config names. The
    bundle records that method, so a later prediction tiles its slides the same way."""
    rows = []
    for index, label in enumerate(("tumor", "normal", "tumor", "normal")):
        sample_id = f"s{index}"
        slide = write_slide(tmp_path / f"{sample_id}.tif", blocky(128, 128, seed=index))
        mask = write_mask(tmp_path / f"{sample_id}_mask.tif", np.ones((128, 128), dtype=np.uint8))
        rows.append({"sample_id": sample_id, "image_path": str(slide), "mask_path": str(mask), "label": label})
    records = write_records(tmp_path / "dataset.csv", rows)
    splits = write_records(
        tmp_path / "splits.csv",
        [{"sample_id": f"s{i}", "split": split} for i, split in enumerate(("train", "train", "tune", "test"))],
    )
    features = FeaturesConfig(
        encoder="fake",
        extraction=extraction(SPACING_UM, TILE, method="otsu", masks=tissue_masks(0.5), tiling_fields=TIFFFILE),
        execution=ExecutionOptions(num_gpus=1, num_workers_per_gpu=0, num_preprocessing_workers=0, precision="fp32"),
        cache=CacheOptions(enabled=False),
    )
    config = experiment(
        records,
        splits,
        output_dir=tmp_path / "runs",
        aggregator="mean_pool",
        features=features,
        loaders={"batch_size": 1, "num_workers": 0, "pin_memory": False, "persistent_workers": False},
        trainer={"max_epochs": 1},
    )

    result = Pipeline(config).run()

    recipe = json.loads((result.run_dir / "bundle" / "preprocessing.json").read_text())["features"]
    assert recipe["extraction"]["segmentation"]["method"] == "precomputed_mask"
