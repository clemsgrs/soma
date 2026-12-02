"""The feature recipe a set-shape bundle records is the extraction the run tiled with."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from slide2vec import ExecutionOptions

import soma
from soma.config import CacheOptions, FeaturesConfig
from soma.pipeline import Pipeline
from tests.experiment_configs import experiment
from tests.extraction_configs import extraction, tissue_masks
from tests.whole_slides import SPACING_UM, TIFFFILE, TILE, blocky, write_mask, write_records, write_slide


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)


def _run(tmp_path: Path, *, precision: str | None):
    """A run of the ``fake`` encoder over 4 slides, each with a tissue mask, its config
    naming Otsu segmentation and ``precision``; returns its result and its records."""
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
        execution=ExecutionOptions(
            num_gpus=1, num_workers_per_gpu=0, num_preprocessing_workers=0, precision=precision
        ),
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
    return Pipeline(config).run(), records


def test_a_cohort_with_a_mask_for_every_slide_records_the_configured_segmentation(tmp_path: Path):
    """The config names Otsu segmentation, so ``soma.extract`` segments each slide itself
    and reads none of the masks, with a warning. The bundle records the configured method,
    so a later prediction tiles its slides the same way."""
    with pytest.warns(UserWarning, match=r"4 slide\(s\) have a mask_path that is not read"):
        result, _ = _run(tmp_path, precision="fp32")

    recipe = json.loads((result.run_dir / "bundle" / "preprocessing.json").read_text())["features"]
    assert recipe["extraction"]["segmentation"]["method"] == "otsu"
    assert recipe["execution"] == {"precision": "fp32"}


def test_a_run_that_leaves_the_precision_unset_records_null_and_its_prediction_keeps_it(tmp_path: Path):
    """Left unset, each encoder runs at its own recommended precision: a slide encoder and
    its tile encoder may run at different ones. So the recipe records the run's null, not
    one resolved precision, and a prediction extracts with it unset, as the run did."""
    result, records = _run(tmp_path, precision=None)

    recipe = json.loads((result.run_dir / "bundle" / "preprocessing.json").read_text())["features"]
    assert recipe["execution"] == {"precision": None}

    execution = {"num_gpus": 1, "num_workers_per_gpu": 0, "num_preprocessing_workers": 0}
    soma.predict_cohort(
        output_dir=tmp_path / "predicted", bundles=result.run_dir, records=records, features={"execution": execution}
    )
    plan = yaml.safe_load((tmp_path / "predicted" / "plan.yaml").read_text())
    assert plan["features"]["execution"]["precision"] is None
