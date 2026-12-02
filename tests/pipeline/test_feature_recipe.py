"""The feature recipe a set-shape bundle records is the extraction the run tiled with."""

from __future__ import annotations

import dataclasses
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


#: SAM2 paths relative to the launch directory. The runs segment with Otsu, so SAM2 never
#: runs, but the paths are recorded and keyed all the same.
SAM2 = {"sam2_checkpoint_path": "sam2/model.pt", "sam2_config_path": "sam2/model.yaml"}


def _cohort(directory: Path) -> tuple[str, str]:
    """4 slides, each with a tissue mask, and their records and splits."""
    rows = []
    for index, label in enumerate(("tumor", "normal", "tumor", "normal")):
        sample_id = f"s{index}"
        slide = write_slide(directory / f"{sample_id}.tif", blocky(128, 128, seed=index))
        mask = write_mask(directory / f"{sample_id}_mask.tif", np.ones((128, 128), dtype=np.uint8))
        rows.append({"sample_id": sample_id, "image_path": str(slide), "mask_path": str(mask), "label": label})
    records = write_records(directory / "dataset.csv", rows)
    splits = write_records(
        directory / "splits.csv",
        [{"sample_id": f"s{i}", "split": split} for i, split in enumerate(("train", "train", "tune", "test"))],
    )
    return records, splits


def _run(
    records: str,
    splits: str,
    *,
    output_dir: Path,
    precision: str | None = "fp32",
    segmentation: dict | None = None,
    cache: CacheOptions | None = None,
):
    """A run of the ``fake`` encoder over the cohort, its config naming Otsu segmentation
    (with ``segmentation``'s other fields), ``precision`` and ``cache`` (none by default)."""
    tiled = extraction(SPACING_UM, TILE, method="otsu", masks=tissue_masks(0.5), tiling_fields=TIFFFILE)
    segmentation = dataclasses.replace(tiled.segmentation, **(segmentation or {}))
    features = FeaturesConfig(
        encoder="fake",
        extraction=dataclasses.replace(tiled, segmentation=segmentation),
        execution=ExecutionOptions(
            num_gpus=1, num_workers_per_gpu=0, num_preprocessing_workers=0, precision=precision
        ),
        cache=cache if cache is not None else CacheOptions(enabled=False),
    )
    config = experiment(
        records,
        splits,
        output_dir=output_dir,
        aggregator="mean_pool",
        features=features,
        loaders={"batch_size": 1, "num_workers": 0, "pin_memory": False, "persistent_workers": False},
        trainer={"max_epochs": 1},
    )
    return Pipeline(config).run()


def test_a_cohort_with_a_mask_for_every_slide_records_the_configured_segmentation(tmp_path: Path):
    """The config names Otsu segmentation, so ``soma.extract`` segments each slide itself
    and reads none of the masks, with a warning. The bundle records the configured method,
    so a later prediction tiles its slides the same way."""
    with pytest.warns(UserWarning, match=r"4 slide\(s\) have a mask_path that is not read"):
        result = _run(*_cohort(tmp_path), output_dir=tmp_path / "runs", precision="fp32")

    recipe = json.loads((result.run_dir / "bundle" / "preprocessing.json").read_text())["features"]
    assert recipe["extraction"]["segmentation"]["method"] == "otsu"
    assert recipe["execution"] == {"precision": "fp32"}


def test_a_run_that_leaves_the_precision_unset_records_null_and_its_prediction_keeps_it(tmp_path: Path):
    """Left unset, each encoder runs at its own recommended precision: a slide encoder and
    its tile encoder may run at different ones. So the recipe records the run's null, not
    one resolved precision, and a prediction extracts with it unset, as the run did."""
    records, splits = _cohort(tmp_path)
    result = _run(records, splits, output_dir=tmp_path / "runs", precision=None)

    recipe = json.loads((result.run_dir / "bundle" / "preprocessing.json").read_text())["features"]
    assert recipe["execution"] == {"precision": None}

    execution = {"num_gpus": 1, "num_workers_per_gpu": 0, "num_preprocessing_workers": 0}
    soma.predict_cohort(
        output_dir=tmp_path / "predicted", bundles=result.run_dir, records=records, features={"execution": execution}
    )
    plan = yaml.safe_load((tmp_path / "predicted" / "plan.yaml").read_text())
    assert plan["features"]["execution"]["precision"] is None


@pytest.fixture(scope="module")
def relative_sam2_run(tmp_path_factory):
    """A run launched from its own directory, its config giving the SAM2 paths relative to
    it and caching under ``cache/`` there; returns the directory and the run's result."""
    launch = tmp_path_factory.mktemp("launch")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.cuda, "device_count", lambda: 0)
        patch.chdir(launch)
        result = _run(*_cohort(launch), output_dir=launch / "runs", segmentation=SAM2, cache=CacheOptions(root_dir="cache"))
    return launch, result


def test_a_run_given_relative_sam2_paths_records_them_absolute_in_its_feature_recipe(relative_sam2_run):
    """The paths are made absolute against the launch directory when the config loads, so
    a prediction launched from anywhere reads the same files."""
    launch, result = relative_sam2_run

    recipe = json.loads((result.run_dir / "bundle" / "preprocessing.json").read_text())["features"]
    segmentation = recipe["extraction"]["segmentation"]
    assert segmentation["sam2_checkpoint_path"] == str(launch.resolve() / "sam2" / "model.pt")
    assert segmentation["sam2_config_path"] == str(launch.resolve() / "sam2" / "model.yaml")


def test_a_run_keys_its_caches_alike_whether_its_sam2_paths_are_relative_or_absolute(
    relative_sam2_run, tmp_path: Path, monkeypatch
):
    """A run that names the same SAM2 files by their absolute paths, launched from another
    directory, reuses the tiling and the features of the run that named them relative."""
    launch, relative = relative_sam2_run
    monkeypatch.chdir(tmp_path)
    absolute = {key: str(launch / value) for key, value in SAM2.items()}

    result = _run(
        str(launch / "dataset.csv"),
        str(launch / "splits.csv"),
        output_dir=tmp_path / "runs",
        segmentation=absolute,
        cache=CacheOptions(root_dir=launch / "cache"),
    )

    def cache_key(run) -> str:
        return json.loads((run.run_dir / "bundle" / "provenance.json").read_text())["feature_source"]["cache_key"]

    assert cache_key(result) == cache_key(relative)
    entries = {kind: len(list((launch / "cache" / kind).iterdir())) for kind in ("tiling", "tile")}
    assert entries == {"tiling": 1, "tile": 1}
