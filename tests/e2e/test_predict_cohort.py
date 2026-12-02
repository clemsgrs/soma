"""``soma.predict_cohort`` and ``soma predict``: a trained run's set-shape bundles predict
a cohort.

The features come from a ready source, or are rebuilt from the bundles' feature recipe
through soma's cache. Each bundle writes one ``predictions.parquet``, in the format a run
writes, and a ``not_predicted.parquet`` that lists the samples without features. A
relaunch skips the bundles already done.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd
import pytest
import yaml

import soma
from soma.cli import main as soma_main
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


def test_soma_predict_rebuilds_a_cross_validated_run_s_features_through_the_cache(
    tmp_path, monkeypatch, capsys, encoder_name, encoded_images, opened_files, scored_models, new_artifact
):
    """``soma predict`` on a 2-fold run directory with ``fold: bundle`` and ``subset:
    test``, and no feature source: the features are rebuilt from the bundles' recipe
    through soma's cache. With the run's cache root, no slide is read and no tile is
    encoded, and each fold's ``predictions.parquet`` holds the same bytes as the run's own
    test predictions for that fold."""
    artifact = new_artifact("predict_cohort_cli_cv_folds")
    cohort = make_slide_cohort(tmp_path / "cohort")
    splits_csv = cohort.cv_splits(2)
    run = run_soma(_cv_config(cohort, tmp_path, encoder_name, splits_csv), tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)
    slides = {(cohort.root / "slides" / f"{sid}.tif").resolve() for sid in cohort.sample_ids}

    def predict(name: str, cache_root: Path, **sections) -> Path:
        """``soma predict`` with a config of relative paths, run from ``tmp_path``, and
        ``sections`` added to it."""
        config = {
            "predict": {"output_dir": name, "bundles": str(run.run_dir.relative_to(tmp_path)), "devices": ["cpu"]},
            "cohort": {
                "records": str(cohort.manifest("binary_classification").relative_to(tmp_path)),
                "splits": str(splits_csv.relative_to(tmp_path)),
                "subset": "test",
                "fold": "bundle",
            },
            # No precision: the bundles decide it.
            "features": {
                "cache": {"root_dir": str(cache_root.relative_to(tmp_path))},
                "execution": {key: value for key, value in CPU_EXECUTION.items() if key != "precision"},
            },
            **sections,
        }
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        soma_main(["predict", f"{name}.yaml"])
        return tmp_path / name

    monkeypatch.chdir(tmp_path)
    encoded_images.clear()
    opened_files.clear()
    scored_models.clear()
    output_dir = predict("predicted", tmp_path / "cache")
    artifact.check_equal("run_cache/tiles_encoded", sum(encoded_images), 0)
    artifact.check_equal("run_cache/slides_read", len({path for path, _ in opened_files if path in slides}), 0)
    artifact.check_equal("run_cache/model_passes", len(scored_models), 2)
    for name in ("fold_0", "fold_1"):
        artifact.check_equal(
            f"run_cache/{name}/same_bytes_as_run_test",
            sha256(output_dir / name / "predictions.parquet"),
            sha256(run.run_dir / name / "predictions_test.parquet"),
        )
        artifact.check_equal(
            f"run_cache/{name}/not_predicted", _not_predicted(output_dir / name / "not_predicted.parquet"), []
        )
    # plan.yaml spells out the recipe read from the bundles, every path absolute.
    plan = yaml.safe_load((output_dir / "plan.yaml").read_text())
    recipe = json.loads((run.run_dir / "fold_0" / "bundle" / "preprocessing.json").read_text())["features"]
    artifact.check_equal("plan/sections", list(plan), ["predict", "cohort", "features", "extraction"])
    artifact.check_equal("plan/encoder", plan["features"]["encoder"], recipe["encoder"])
    artifact.check_equal("plan/precision", plan["features"]["execution"]["precision"], "fp32")
    artifact.check_equal("plan/extraction_is_the_recipe", plan["extraction"] == recipe["extraction"], True)
    paths = [
        plan["predict"]["output_dir"],
        *plan["predict"]["bundles"],
        plan["cohort"]["records"],
        plan["cohort"]["splits"],
        plan["features"]["cache"]["root_dir"],
    ]
    artifact.check_equal("plan/paths_absolute", all(Path(path).is_absolute() for path in paths), True)
    artifact.check_equal("plan/cache_root_is_the_run_s", plan["features"]["cache"]["root_dir"] == str(tmp_path / "cache"), True)

    # soma evaluate on each bundle directory, with the fold's split: the run's own test
    # metrics for that fold, with the metrics the bundle records (auroc) by default.
    manifest = str(cohort.manifest("binary_classification").relative_to(tmp_path))
    evaluate = ["evaluate", "--cohort", manifest, "--splits", str(splits_csv.relative_to(tmp_path))]
    for fold, name in enumerate(("fold_0", "fold_1")):
        soma_main([*evaluate, f"predicted/{name}", "--fold", str(fold), "--out", f"{name}.json"])
        run_test = json.loads((run.run_dir / name / "metrics.json").read_text())["test"]
        scored = json.loads((tmp_path / f"{name}.json").read_text())["metrics"]
        artifact.check_equal(f"evaluate/{name}/run_test_metrics", scored, run_test)
    soma_main([*evaluate, "predicted/fold_1", "--fold", "1", "--metrics", "balanced_accuracy", "--out", "chosen.json"])
    artifact.check_equal(
        "evaluate/metrics_override",
        sorted(json.loads((tmp_path / "chosen.json").read_text())["metrics"]),
        ["balanced_accuracy", "coverage", "num_predicted", "num_samples"],
    )
    # One bundle per call: the output directory itself is refused, and its bundles named.
    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        soma_main([*evaluate, "predicted"])
    artifact.check_equal("evaluate/output_dir/exit_code", refused.value.code, 2)
    artifact.check_equal(
        "evaluate/output_dir/names_the_bundles",
        "score one bundle per call" in capsys.readouterr().err,
        True,
    )

    # The plan replays a finished prediction without work: no slide read, no tile encoded,
    # no model pass, and no prediction file written.
    files = {name: output_dir / name / "predictions.parquet" for name in ("fold_0", "fold_1")}
    stamps = {name: _stamp(path) for name, path in files.items()}
    encoded_images.clear()
    opened_files.clear()
    scored_models.clear()
    soma_main(["predict", "predicted/plan.yaml"])
    artifact.check_equal("replay/tiles_encoded", sum(encoded_images), 0)
    artifact.check_equal("replay/slides_read", len({path for path, _ in opened_files if path in slides}), 0)
    artifact.check_equal("replay/model_passes", len(scored_models), 0)
    artifact.check_equal("replay/files_untouched", {name: _stamp(path) for name, path in files.items()} == stamps, True)

    # A new cache root: the test slides of both folds are tiled and encoded again, and the
    # predictions are the same.
    test_ids = sorted(set(pd.read_csv(splits_csv, dtype=str).query("split == 'test'")["sample_id"]))
    encoded_images.clear()
    opened_files.clear()
    fresh = predict("fresh", tmp_path / "new_cache")
    artifact.check_at_least("new_cache/tiles_encoded", sum(encoded_images), 1)
    artifact.check_equal(
        "new_cache/slides_read_are_the_test_slides",
        sorted({path.stem for path, _ in opened_files if path in slides}),
        test_ids,
    )
    for name in ("fold_0", "fold_1"):
        artifact.check_equal(
            f"new_cache/{name}/same_bytes_as_run_test",
            sha256(fresh / name / "predictions.parquet"),
            sha256(run.run_dir / name / "predictions_test.parquet"),
        )

    # Another slide reader than the run's: the reader is part of the cache key, so the
    # features extracted with it are not the ones the bundles record, and the feature
    # check refuses them before any bundle predicts.
    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        predict("reader", tmp_path / "cache", extraction={"tiling": {"backend": "tifffile"}})
    error = capsys.readouterr().err
    artifact.check_equal("other_reader/exit_code", refused.value.code, 2)
    artifact.check_equal("other_reader/names_the_cache_key", "differ in cache_key (recorded" in error, True)
    artifact.check_equal(
        "other_reader/names_the_readers", "read with 'tifffile' and the bundles' with 'openslide'" in error, True
    )
    artifact.check_equal(
        "other_reader/nothing_predicted", sorted(p.name for p in (tmp_path / "reader").glob("*/predictions.parquet")), []
    )
    artifact.assert_passed()


def test_soma_evaluate_scores_a_bundle_against_the_target_columns_its_run_mapped(
    tmp_path, capsys, encoder_name, new_artifact
):
    """A 2-fold run whose head reads its ``label`` from the column ``grade`` (``targets:
    {label: grade}``), over a cohort CSV whose own ``label`` column holds each label
    flipped. Each bundle records the mapping. ``soma predict`` with ``fold: bundle``, then
    ``soma evaluate`` on each bundle directory, with that fold's split and no other
    option: the run's own test metrics for that fold. On a run's predictions parquet,
    ``--targets label=grade`` (with the run's ``--metrics``) gives the same metrics. On a
    bundle directory, ``--targets
    label=label`` replaces the recorded column: the flipped labels give an AUROC of one
    minus the run's. A key that is not a target of the predictions is refused."""
    artifact = new_artifact("predict_cohort_mapped_targets")
    cohort = make_slide_cohort(tmp_path / "cohort")
    splits_csv = cohort.cv_splits(2)
    frame = pd.read_csv(cohort.manifest("binary_classification"))
    frame["grade"] = frame["label"]
    frame["label"] = 1 - frame["grade"]
    records = cohort.root / "dataset_grade.csv"
    frame.to_csv(records, index=False)
    config = _cv_config(cohort, tmp_path, encoder_name, splits_csv)
    config["cohort"]["records"] = str(records)
    config["learner"]["params"]["head"]["params"] = {"targets": {"label": "grade"}}
    run = run_soma(config, tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)
    artifact.check_at_least("run/test/auroc_mean", run.summary["test/auroc_mean"], 0.9)
    for name in ("fold_0", "fold_1"):
        recorded = json.loads((run.run_dir / name / "bundle" / "preprocessing.json").read_text())
        artifact.check_equal(f"bundle/{name}/targets", recorded.get("targets"), {"label": "grade"})

    predict = {
        "predict": {"output_dir": str(tmp_path / "predicted"), "bundles": str(run.run_dir), "devices": ["cpu"]},
        "cohort": {"records": str(records), "splits": str(splits_csv), "subset": "test", "fold": "bundle"},
        "features": {
            "cache": {"root_dir": str(tmp_path / "cache")},
            "execution": {key: value for key, value in CPU_EXECUTION.items() if key != "precision"},
        },
    }
    (tmp_path / "predict.yaml").write_text(yaml.safe_dump(predict, sort_keys=False))
    soma_main(["predict", str(tmp_path / "predict.yaml")])

    def evaluate(predictions: Path, fold: int, *options: str) -> dict:
        out = tmp_path / "evaluation.json"
        soma_main(
            ["evaluate", str(predictions), "--cohort", str(records), "--splits", str(splits_csv),
             "--fold", str(fold), *options, "--out", str(out)]
        )
        return json.loads(out.read_text())["metrics"]

    run_tests = {
        name: json.loads((run.run_dir / name / "metrics.json").read_text())["test"] for name in ("fold_0", "fold_1")
    }
    for fold, name in enumerate(("fold_0", "fold_1")):
        artifact.check_equal(
            f"evaluate/{name}/recorded_mapping", evaluate(tmp_path / "predicted" / name, fold), run_tests[name]
        )
        artifact.check_equal(
            f"evaluate/{name}/parquet_with_targets",
            evaluate(
                run.run_dir / name / "predictions_test.parquet", fold, "--targets", "label=grade", "--metrics", "auroc"
            ),
            run_tests[name],
        )
    flipped = evaluate(tmp_path / "predicted" / "fold_0", 0, "--targets", "label=label")
    artifact.check_equal(
        "evaluate/override/flipped_auroc", round(flipped["auroc"], 9), round(1.0 - run_tests["fold_0"]["auroc"], 9)
    )

    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        evaluate(tmp_path / "predicted" / "fold_0", 0, "--targets", "grade=label")
    error = capsys.readouterr().err
    artifact.check_equal("evaluate/unknown_key/exit_code", refused.value.code, 2)
    artifact.check_equal(
        "evaluate/unknown_key/names_the_keys", "'grade'" in error and "['label']" in error, True
    )
    artifact.assert_passed()


def _run_over_cached_bags(tmp_path: Path):
    """An ABMIL run handed a pooled cache of 17 bags (``--feature-dir``) under
    ``evaluation.unpredicted: exclude``: test sample s15 has no tiles and s16 the feature
    status ``error``. Returns the dataset and splits CSVs, the feature directory and the run."""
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
    return dataset_csv, splits_csv, feature_dir, run


def test_a_cohort_without_splits_or_targets_is_predicted_and_samples_without_features_are_listed(
    tmp_path, new_artifact
):
    """A run over a pooled cache, then a new cohort of sample ids alone (no split, no
    target) predicted with the run's bundle and cache: the samples with features get a row
    each, in the cohort's order, with the run's own test values. The others have no row
    and are listed with their reason: ``no tiles`` and ``feature status 'error'`` as the run
    lists them, and ``not in the source`` for a sample the cache does not know."""
    artifact = new_artifact("predict_cohort_unsplit_cohort")
    dataset_csv, splits_csv, feature_dir, run = _run_over_cached_bags(tmp_path)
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


def test_soma_evaluate_follows_the_unpredicted_policy_on_a_bundle_directory(tmp_path, capsys, new_artifact):
    """The run's test split predicted with its bundle and its pooled cache: s13 and s14 are
    predicted with the bytes of the run's own test predictions, and s15 (no tiles) and s16
    (feature status ``error``) are listed as not predicted. The run was handed its features
    outside a soma cache, so its bundle records no identity of them: one warning says the
    features cannot be checked. ``soma evaluate`` on the bundle directory refuses by default
    and names both samples with their reasons; with ``--unpredicted exclude`` it gives the
    run's own test metrics, a coverage of 0.5 included."""
    artifact = new_artifact("predict_cohort_evaluate_unpredicted")
    dataset_csv, splits_csv, feature_dir, run = _run_over_cached_bags(tmp_path)
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)

    output_dir = tmp_path / "predicted"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predicted = soma.predict_cohort(
            output_dir=output_dir,
            bundles=run.run_dir,
            records=dataset_csv,
            splits=splits_csv,
            subset="test",
            source=CachedSetSource(feature_dir),
        )
    unchecked = [str(w.message) for w in caught if "record no identity of the features" in str(w.message)]
    artifact.check_equal("feature_check/one_warning", len(unchecked), 1)
    (name,) = predicted
    bundle_dir = output_dir / name
    artifact.check_equal(
        "predictions/same_bytes_as_run_test",
        sha256(bundle_dir / "predictions.parquet"),
        sha256(run.run_dir / "predictions_test.parquet"),
    )
    artifact.check_equal(
        "not_predicted",
        _not_predicted(bundle_dir / "not_predicted.parquet"),
        [{"sample_id": "s15", "reason": "no tiles"}, {"sample_id": "s16", "reason": "feature status 'error'"}],
    )

    evaluate = ["evaluate", str(bundle_dir), "--cohort", str(dataset_csv), "--splits", str(splits_csv)]
    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        soma_main(evaluate)
    error = capsys.readouterr().err
    artifact.check_equal("error/exit_code", refused.value.code, 2)
    artifact.check_equal(
        "error/names_the_samples_and_reasons",
        "2 target(s) have no prediction" in error and "['s15'] (no tiles), ['s16'] (feature status 'error')" in error,
        True,
    )
    artifact.check_equal("error/ways_forward", "--unpredicted exclude" in error, True)
    soma_main([*evaluate, "--unpredicted", "exclude", "--out", str(tmp_path / "evaluation.json")])
    run_test = json.loads((run.run_dir / "metrics.json").read_text())["test"]
    scored = json.loads((tmp_path / "evaluation.json").read_text())["metrics"]
    artifact.check_equal("exclude/run_test_metrics", scored, run_test)
    artifact.check_equal("exclude/coverage", scored["coverage"], 0.5)
    artifact.assert_passed()
