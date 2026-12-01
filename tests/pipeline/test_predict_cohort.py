"""``soma.predict_cohort``: set-shape bundles over a cohort, from a ready feature source.

The scenarios of ``tests/e2e/test_predict_cohort.py`` cover a cross-validated run, a
cohort without splits and the resume. These tests cover the other units and source
ranks, the learner record and the refusals.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

import soma
from soma.data import CachedSetSource, from_arrays
from soma.evaluation import Predictions
from soma.learn import FitResult, MILLearner
from soma.learn.bundle import record_leaf
from soma.pipeline.build import build_set_model
from tests.experiment_configs import experiment
from tests.whole_slides import save_bundle

D = 4
HEAD = {"name": "binary_classification", "params": {"num_classes": 2}}


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)


class PlusOneLearner(MILLearner):
    """A learner that predicts otherwise than the default one."""

    def predict_step(self, batch):
        step = super().predict_step(batch)
        return type(step)(columns={**step.columns, "plus_one": step.columns["prob_1"] + 1}, raw=step.raw)


def _set_bundle(path: Path, *, unit: str = "slide", feature_dim: int = D, learner=None, seed: int = 0) -> Path:
    """A set-shape bundle with random weights: a mean-pool MIL model, or a patient-level
    embedding model, wrapped in the ``mil`` learner the pipeline builds unless
    ``learner(model)`` builds another."""
    torch.manual_seed(seed)
    if unit == "patient":
        model = build_set_model(kind="embedding", feature_dim=feature_dim, head=HEAD)
    else:
        model = build_set_model(
            kind="mil", feature_dim=feature_dim, head=HEAD, aggregator={"name": "mean_pool", "params": {}}
        )
    built = record_leaf(MILLearner(model), "mil", {}) if learner is None else learner(model)
    preprocessing = {"shape": "set", "unit": unit, "task_family": "classification", "feature_dim": feature_dim}
    return soma.save(FitResult(built, pd.DataFrame(), 0, ("loss", 0.0), None, 0), path, preprocessing=preprocessing)


def _records(path: Path, ids, **columns) -> Path:
    pd.DataFrame({"sample_id": list(ids), **columns}).to_csv(path, index=False)
    return path


def _bags(ids, *, rank: int = 2, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    shape = {1: (D,), 2: (3, D), 3: (2, 2, D)}[rank]
    return from_arrays({sid: torch.randn(*shape, generator=generator) for sid in ids})


def _predict(tmp_path: Path, bundles, ids, source, **kwargs):
    """``soma.predict_cohort`` into ``tmp_path / "out"`` over a records CSV of ``ids``."""
    records = _records(tmp_path / "records.csv", ids)
    return soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundles, records=records, source=source, **kwargs)


def _expected(bundle: Path, source, ids) -> pd.DataFrame:
    """``soma.predict`` with the bundle's model over ``ids``."""
    model = soma.load(bundle).model
    loader = soma.learn.predict_loader(source, pd.DataFrame({"sample_id": list(ids)}), head=model.task_head)
    return soma.predict(model, loader).frame


def test_a_bundle_predicts_every_row_of_the_records_with_its_model(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle")
    source = _bags(["a", "b", "c"])
    records = _records(tmp_path / "records.csv", ["c", "a", "b"])

    predicted = soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=source)

    assert list(predicted) == ["run"]
    assert predicted["run"].frame.equals(_expected(bundle, source, ["c", "a", "b"]))
    assert Predictions.from_parquet(tmp_path / "out" / "run" / "predictions.parquet").frame.equals(
        predicted["run"].frame
    )


def test_a_bundle_without_a_learner_record_predicts_with_the_default_learner(tmp_path):
    """A bundle written before soma recorded the learner."""
    bundle = _set_bundle(tmp_path / "run" / "bundle", learner=PlusOneLearner)
    model_json = json.loads((bundle / "model.json").read_text())
    del model_json["learner"]
    (bundle / "model.json").write_text(json.dumps(model_json))
    source = _bags(["a", "b"])

    predicted = _predict(tmp_path, bundle, ["a", "b"], source)

    assert predicted["run"].frame.equals(_expected(bundle, source, ["a", "b"]))


def test_a_learner_built_by_hand_that_predicts_as_the_default_one_needs_no_leaf(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle", learner=MILLearner)
    source = _bags(["a", "b"])

    predicted = _predict(tmp_path, bundle, ["a", "b"], source)

    assert predicted["run"].frame.equals(_expected(bundle, source, ["a", "b"]))


def test_a_learner_class_built_by_hand_that_cannot_be_imported_is_refused(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle", learner=MILLearner)
    model_json = json.loads((bundle / "model.json").read_text())
    model_json["learner"] = {"class": "__main__.ScriptLearner", "leaf": None}
    (bundle / "model.json").write_text(json.dumps(model_json))

    refusal = r"(?s)__main__\.ScriptLearner cannot be imported here.*soma\.predict\(learner, loader\)"
    with pytest.raises(ValueError, match=refusal):
        _predict(tmp_path, bundle, ["a"], _bags(["a"]))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("leaf", "match"),
    [
        ("mil", r"PlusOneLearner \(leaf 'mil'\), but 'mil' now resolves to soma\.learn\.mil\.MILLearner"),
        ("no_such_learner", r"built from the leaf 'no_such_learner', which does not resolve here"),
    ],
)
def test_a_leaf_that_does_not_resolve_to_the_recorded_class_is_refused(tmp_path, leaf, match):
    bundle = _set_bundle(
        tmp_path / "run" / "bundle", learner=lambda model: record_leaf(PlusOneLearner(model), leaf, {})
    )

    with pytest.raises(ValueError, match=match):
        _predict(tmp_path, bundle, ["a"], _bags(["a"]))
    assert not (tmp_path / "out").exists()


def test_a_patient_level_run_predicts_its_test_patients_as_it_did(tmp_path):
    """Patient vectors keyed by patient id, slide-level splits: each test patient gets one
    row, in the order the run predicted them, with the run's values."""
    sample_ids = [f"s{i:02d}" for i in range(24)]
    patient_ids = [f"p{i // 2:02d}" for i in range(24)]
    dataset_csv = tmp_path / "dataset.csv"
    pd.DataFrame(
        {
            "sample_id": sample_ids,
            "image_path": [f"/slides/{sid}.svs" for sid in sample_ids],
            "patient_id": patient_ids,
            "label": ["tumor" if int(p[1:]) % 2 == 0 else "normal" for p in patient_ids],
        }
    ).to_csv(dataset_csv, index=False)
    split_of = lambda p: "train" if int(p[1:]) < 6 else ("tune" if int(p[1:]) < 8 else "test")  # noqa: E731
    splits_csv = tmp_path / "splits.csv"
    pd.DataFrame({"sample_id": sample_ids[::-1], "split": [split_of(p) for p in patient_ids[::-1]]}).to_csv(
        splits_csv, index=False
    )
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    torch.manual_seed(0)
    for patient in sorted(set(patient_ids)):
        torch.save(torch.randn(D), feature_dir / f"{patient}.pt")
    config = experiment(
        dataset_csv,
        splits_csv,
        output_dir=tmp_path / "runs",
        cohort={"collapse": "patient_id"},
        loaders={"batch_size": 1},
        trainer={"max_epochs": 2},
    )
    run = soma.Pipeline(config, source=CachedSetSource(feature_dir)).run()

    predicted = soma.predict_cohort(
        output_dir=tmp_path / "out",
        bundles=run.run_dir,
        records=dataset_csv,
        splits=splits_csv,
        source=CachedSetSource(feature_dir),
        devices=["cpu"],
    )

    (name,) = predicted
    assert list(predicted[name].frame["sample_id"]) == ["p11", "p10", "p09", "p08"]
    written = (tmp_path / "out" / name / "predictions.parquet").read_bytes()
    assert written == (run.run_dir / "predictions_test.parquet").read_bytes()


def test_a_patient_level_bundle_needs_the_patient_id_of_every_sample(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle", unit="patient")
    records = _records(tmp_path / "r.csv", ["s0", "s1"], patient_id=["p0", None])

    refusal = r"needs a patient_id for every sample to predict; 1 sample\(s\) have none: \['s1'\]"
    with pytest.raises(ValueError, match=refusal):
        soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=_bags(["p0"], rank=1))


def test_a_hierarchical_source_is_read_as_flat_bags_by_a_bag_aggregator(tmp_path):
    """As in a run: only HIPT reads a hierarchical source grouped."""
    bundle = _set_bundle(tmp_path / "run" / "bundle")
    source = _bags(["a", "b"], rank=3)

    predicted = _predict(tmp_path, bundle, ["a", "b"], source)

    assert predicted["run"].frame.equals(_expected(bundle, soma.data.FlatSetSource(source), ["a", "b"]))


def test_a_grid_bundle_is_refused_with_a_pointer_to_predict_slides(tmp_path):
    grid = save_bundle(tmp_path / "grid" / "bundle")

    with pytest.raises(ValueError, match=r"grid/bundle is a grid bundle \(segmentation\).*soma\.predict_slides"):
        _predict(tmp_path, grid, ["a"], _bags(["a"]))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("other", "match"),
    [
        ({"unit": "patient"}, r"must share one unit; these record .*a/bundle: unit slide; .*b/bundle: unit patient"),
        ({"feature_dim": 8}, r"must share one feature dimension; these record .*: feature_dim 4; .*: feature_dim 8"),
    ],
)
def test_bundles_of_different_units_or_feature_dimensions_are_refused(tmp_path, other, match):
    bundles = [_set_bundle(tmp_path / "a" / "bundle"), _set_bundle(tmp_path / "b" / "bundle", **other)]

    with pytest.raises(ValueError, match=match):
        _predict(tmp_path, bundles, ["a"], _bags(["a"]))


def test_more_than_one_device_is_refused(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle")

    with pytest.raises(ValueError, match=r"predict\.devices names 2 devices \(\['cpu', 'cpu'\]\).*Name one device"):
        _predict(tmp_path, bundle, ["a"], _bags(["a"]), devices=["cpu", "cpu"])


def test_a_source_of_another_feature_dimension_is_refused_before_anything_is_written(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle", feature_dim=8)

    with pytest.raises(ValueError, match=r"serves features of dimension 4, but bundle .*run/bundle was trained on"):
        _predict(tmp_path, bundle, ["a"], _bags(["a"]))
    assert not (tmp_path / "out").exists()


def test_a_cohort_no_sample_of_which_has_features_writes_empty_predictions(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle")

    predicted = _predict(tmp_path, bundle, ["x"], _bags(["a"]))

    assert predicted["run"].frame.empty
    assert predicted["run"].prediction_columns == ("prob_0", "prob_1", "predicted_label")
    assert pd.read_parquet(tmp_path / "out" / "run" / "not_predicted.parquet").to_dict("records") == [
        {"sample_id": "x", "reason": "not in the source"}
    ]


def test_a_relaunch_with_another_cohort_is_refused_and_one_with_another_device_is_not(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle")
    source = _bags(["a", "b"])
    records = _records(tmp_path / "r.csv", ["a", "b"])
    soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=source)

    soma.predict_cohort(
        output_dir=tmp_path / "out", bundles=bundle, records=records, source=source, devices=["cpu"], batch_size=2
    )
    other = _records(tmp_path / "other.csv", ["a"])
    refusal = r"plan\.yaml differs from the current plan \(differing keys: \['cohort\.records'\]\)"
    with pytest.raises(ValueError, match=refusal):
        soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=other, source=source)


def test_a_relaunch_with_a_changed_bundle_is_refused(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle")
    source = _bags(["a"])
    records = _records(tmp_path / "r.csv", ["a"])
    soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=source)
    _set_bundle(bundle, seed=1)

    with pytest.raises(ValueError, match=r"run/bundle changed since its predictions were written into it"):
        soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=source)


def test_fold_bundle_needs_a_bundle_that_records_its_fold(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle")
    records = _records(tmp_path / "r.csv", ["a", "b", "c"])
    splits = tmp_path / "splits.csv"
    pd.DataFrame({"sample_id": ["a", "b", "c"], "split": ["train", "tune", "test"]}).to_csv(splits, index=False)

    with pytest.raises(ValueError, match=r"records no fold_assignments.*predicts the samples it held out"):
        soma.predict_cohort(
            output_dir=tmp_path / "out",
            bundles=bundle,
            records=records,
            splits=splits,
            fold="bundle",
            source=_bags(["c"]),
        )
