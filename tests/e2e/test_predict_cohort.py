"""``soma.predict_cohort``: a trained run's set-shape bundles predict a cohort.

The features come from a ready source. Each bundle writes one ``predictions.parquet``, in
the format a run writes, and a ``not_predicted.parquet`` that lists the samples the source
cannot serve. A relaunch skips the bundles already done.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

import soma
from soma.data import CachedSetSource
from soma.evaluation import Predictions
from tests.e2e.harness import CPU_EXECUTION, CPU_LOADER, learner_section, run_soma, sha256, trainer_section
from tests.e2e.synthetic import SPACING_UM, SlideCohort, make_slide_cohort, write_cached_bags

TILE_PX = 32


def _cv_config(cohort: SlideCohort, workdir: Path, encoder_name: str, splits_csv: Path) -> dict:
    """ABMIL on the slide cohort, cross-validated over ``splits_csv``, with the fake encoder."""
    return {
        "run": {"output_dir": str(workdir / "runs"), "seed": 0},
        "cohort": {"records": str(cohort.manifest("binary_classification")), "splits": str(splits_csv)},
        "features": {
            "encoder": {"name": encoder_name},
            "extraction": {
                "tiling": {
                    "requested_spacing_um": SPACING_UM,
                    "requested_tile_size_px": TILE_PX,
                    "tolerance": 0.05,
                    "overlap": 0.0,
                    "backend": "openslide",
                },
                "segmentation": {"method": "otsu", "downsample": 16},
                "filter": {"ref_tile_size": TILE_PX, "a_t": 1},
                "masks": {"pixel_mapping": {"background": 0, "tissue": 1}, "min_coverage": {"tissue": 0.5}},
            },
            "execution": {**CPU_EXECUTION, "precision": "fp32", "batch_size": 256},
            "cache": {"enabled": True, "root_dir": str(workdir / "cache")},
        },
        "loaders": {"batch_size": 1, **CPU_LOADER},
        "learner": learner_section(
            "mil",
            {"aggregator": {"name": "abmil"}, "head": {"name": "binary_classification"}},
            learning_rate=5e-3,
            normalization={"method": "zscore"},
        ),
        "trainer": trainer_section(25),
        "evaluation": {"metrics": ["auroc"]},
    }


def _not_predicted(path: Path) -> list[dict]:
    return pd.read_parquet(path).to_dict("records")


def _stamp(path: Path) -> int:
    return path.stat().st_mtime_ns


def test_each_fold_bundle_predicts_its_own_held_out_samples_and_a_relaunch_resumes(
    tmp_path, encoder_name, new_artifact, scored_models
):
    """A 2-fold run predicted with ``fold: bundle`` and ``subset: test``: each fold's
    ``predictions.parquet`` holds the same bytes as the run's own test predictions for that
    fold, and its ``not_predicted.parquet`` is empty. A relaunch predicts nothing; after one
    bundle's predictions are removed, it predicts that bundle only."""
    artifact = new_artifact("predict_cohort_cv_folds")
    cohort = make_slide_cohort(tmp_path / "cohort")
    splits_csv = cohort.cv_splits(2)
    run = run_soma(_cv_config(cohort, tmp_path, encoder_name, splits_csv), tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)
    artifact.check_at_least("run/test/auroc_mean", run.summary["test/auroc_mean"], 0.9)

    output_dir = tmp_path / "predicted"
    source = CachedSetSource(run.run_dir / "features")

    def predict() -> dict[str, Predictions]:
        return soma.predict_cohort(
            output_dir=output_dir,
            bundles=run.run_dir,
            records=cohort.manifest("binary_classification"),
            splits=splits_csv,
            subset="test",
            fold="bundle",
            source=source,
        )

    scored_models.clear()
    predicted = predict()
    artifact.check_equal("bundles", sorted(predicted), ["fold_0", "fold_1"])
    artifact.check_equal("model_passes", len(scored_models), 2)
    for name in ("fold_0", "fold_1"):
        written = output_dir / name / "predictions.parquet"
        run_test = run.run_dir / name / "predictions_test.parquet"
        artifact.check_equal(f"{name}/same_bytes_as_run_test", sha256(written), sha256(run_test))
        artifact.check_equal(
            f"{name}/same_frame_as_run_test",
            Predictions.from_parquet(written).frame.equals(Predictions.from_parquet(run_test).frame),
            True,
        )
        artifact.check_equal(
            f"{name}/returned_is_written", predicted[name].frame.equals(Predictions.from_parquet(written).frame), True
        )
        artifact.check_equal(f"{name}/not_predicted", _not_predicted(output_dir / name / "not_predicted.parquet"), [])
    plan = yaml.safe_load((output_dir / "plan.yaml").read_text())
    artifact.check_equal("plan/cohort", [plan["cohort"]["subset"], plan["cohort"]["fold"]], ["test", "bundle"])
    provenance = json.loads((output_dir / "provenance.json").read_text())
    trained_on = [
        json.loads((run.run_dir / f"fold_{k}" / "bundle" / "provenance.json").read_text())["fold_assignments"]
        for k in (0, 1)
    ]
    artifact.check_equal("provenance/folds", [entry["fold"] for entry in provenance["bundles"]], [0, 1])
    artifact.check_equal(
        "provenance/fold_assignments", [entry["fold_assignments"] for entry in provenance["bundles"]], trained_on
    )

    files = {name: output_dir / name / "predictions.parquet" for name in predicted}
    stamps = {name: _stamp(path) for name, path in files.items()}
    scored_models.clear()
    again = predict()
    artifact.check_equal("relaunch/model_passes", len(scored_models), 0)
    artifact.check_equal(
        "relaunch/files_untouched", {name: _stamp(path) for name, path in files.items()} == stamps, True
    )
    artifact.check_equal(
        "relaunch/returned", all(again[name].frame.equals(predicted[name].frame) for name in predicted), True
    )

    files["fold_1"].unlink()
    scored_models.clear()
    predict()
    artifact.check_equal("rerun_one/model_passes", len(scored_models), 1)
    artifact.check_equal("rerun_one/fold_0_untouched", _stamp(files["fold_0"]) == stamps["fold_0"], True)
    artifact.check_equal(
        "rerun_one/fold_1_same_bytes",
        sha256(files["fold_1"]),
        sha256(run.run_dir / "fold_1" / "predictions_test.parquet"),
    )
    artifact.assert_passed()


def test_a_cohort_without_splits_or_targets_is_predicted_and_samples_without_features_are_listed(
    tmp_path, new_artifact
):
    """A run over a pooled cache, then a new cohort of sample ids alone (no split, no
    target) predicted with the run's bundle and cache: the samples with features get a row
    each, in the cohort's order, with the run's own test values. The others have no row
    and are listed with their reason: ``no tiles`` and ``feature status 'error'`` as the run
    lists them, and ``not in the source`` for a sample the cache does not know."""
    artifact = new_artifact("predict_cohort_unsplit_cohort")
    dataset_csv, splits_csv, feature_dir = write_cached_bags(
        tmp_path / "data", n=17, tileless=("s15",), statuses={"s16": "error"}
    )
    config = {
        "run": {"output_dir": str(tmp_path / "runs"), "seed": 0},
        "cohort": {"records": str(dataset_csv), "splits": str(splits_csv)},
        "features": {"execution": CPU_EXECUTION},
        "loaders": {"batch_size": 1, **CPU_LOADER},
        "learner": learner_section(
            "mil",
            {"aggregator": {"name": "abmil"}, "head": {"name": "binary_classification"}},
            learning_rate=5e-3,
        ),
        "trainer": trainer_section(6),
        "evaluation": {"metrics": ["auroc"], "unpredicted": "exclude"},
    }
    run = run_soma(config, tmp_path / "config.yaml", "--feature-dir", str(feature_dir))
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)

    records = tmp_path / "new_cohort.csv"
    pd.DataFrame({"sample_id": ["s14", "s99", "s15", "s13", "s16", "s00"]}).to_csv(records, index=False)
    output_dir = tmp_path / "predicted"
    predicted = soma.predict_cohort(
        output_dir=output_dir, bundles=run.run_dir, records=records, source=CachedSetSource(feature_dir)
    )

    artifact.check_equal("one_bundle_named_after_the_run", list(predicted) == [run.run_dir.name], True)
    (name,) = predicted
    frame = Predictions.from_parquet(output_dir / name / "predictions.parquet").frame
    artifact.check_equal("predictions/ids", list(frame["sample_id"]), ["s14", "s13", "s00"])
    run_test = Predictions.from_parquet(run.run_dir / "predictions_test.parquet").frame.set_index("sample_id")
    artifact.check_equal(
        "predictions/run_test_values",
        frame.set_index("sample_id").loc[["s13", "s14"]].equals(run_test.loc[["s13", "s14"]]),
        True,
    )
    not_predicted = _not_predicted(output_dir / name / "not_predicted.parquet")
    artifact.check_equal(
        "not_predicted",
        not_predicted,
        [
            {"sample_id": "s99", "reason": "not in the source"},
            {"sample_id": "s15", "reason": "no tiles"},
            {"sample_id": "s16", "reason": "feature status 'error'"},
        ],
    )
    artifact.check_equal(
        "not_predicted/as_the_run_lists_them",
        [row for row in not_predicted if row["sample_id"] != "s99"],
        _not_predicted(run.run_dir / "not_predicted_test.parquet"),
    )
    plan = yaml.safe_load((output_dir / "plan.yaml").read_text())
    artifact.check_equal(
        "plan/cohort", [plan["cohort"][key] for key in ("splits", "subset", "fold")], [None, None, None]
    )
    artifact.assert_passed()
