"""``soma.predict_cohort``: set-shape bundles over a cohort, from a ready feature source or
from the features their recipe rebuilds.

The scenarios of ``tests/e2e/test_predict_cohort.py`` cover a cross-validated run, a
cohort without splits, the resume, and the rebuild through the cache. These tests cover
the other units and source ranks, the learner record, the slide reader, the samples
without tiles and the refusals.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch import nn

import soma
from soma.config import plain
from soma.data import CachedSetSource, from_arrays
from soma.learn import FitResult, MILLearner
from soma.learn.bundle import record_builder, record_leaf
from soma.pipeline.build import build_set_model
from tests.experiment_configs import experiment
from tests.extraction_configs import annotation_masks
from tests.patient_encoders import FAKE_PATIENT_ENCODER
from tests.whole_slides import (
    blocky,
    feature_recipe,
    fold_provenance,
    save_bundle,
    save_set_bundle,
    write_mask,
    write_records,
    write_slide,
)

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


class ScaledLearner(MILLearner):
    """A learner with a parameter of its own, outside its model, that its predictions use."""

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.scale = nn.Parameter(torch.ones(()))

    def predict_step(self, batch):
        step = super().predict_step(batch)
        scaled = step.columns["prob_1"] * float(self.scale)
        return type(step)(columns={**step.columns, "scaled": scaled}, raw=step.raw)


class WeightedLearner(MILLearner):
    """A learner whose own keyword is a mapping with integer keys."""

    def __init__(self, model, *, class_weights, **kwargs):
        super().__init__(model, **kwargs)
        self.class_weights = class_weights

    def predict_step(self, batch):
        step = super().predict_step(batch)
        weighted = step.columns["prob_1"] * self.class_weights[1]
        return type(step)(columns={**step.columns, "weighted": weighted}, raw=step.raw)


class DoubledLogitsLearner(MILLearner):
    """Overrides ``forward_batch`` alone, which the default ``predict_step`` calls."""

    def forward_batch(self, batch):
        output = super().forward_batch(batch)
        return dataclasses.replace(output, logits=2 * output.logits)


class HalvedFeaturesLearner(MILLearner):
    """Overrides ``transfer_batch`` alone, which ``soma.predict`` calls before ``predict_step``."""

    def transfer_batch(self, batch, device):
        batch = super().transfer_batch(batch, device)
        return dataclasses.replace(batch, features=batch.features / 2)


class OtherHeadLearner(MILLearner):
    """Overrides ``head`` alone, which ``predict_step`` and ``soma.predict`` read."""

    @property
    def head(self):
        return super().head


def mean_pool_model(*, feature_dim: int, aggregator: str):
    """A builder of one's own, whose aggregator argument is a registry name, not a leaf."""
    return build_set_model(
        kind="mil", feature_dim=feature_dim, head=HEAD, aggregator={"name": aggregator, "params": {}}
    )


def _dotted(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _set_bundle(
    path: Path,
    *,
    unit: str = "slide",
    feature_dim: int = D,
    learner=None,
    seed: int = 0,
    recipe=None,
    feature_source=None,
) -> Path:
    """A set-shape bundle with random weights: a mean-pool MIL model, or a patient- or
    tile-level embedding model, wrapped in the ``mil`` learner the pipeline builds unless
    ``learner(model)`` builds another. ``recipe`` is the feature recipe it records, if any,
    and ``feature_source`` the identity of the features it was trained on, if any."""
    torch.manual_seed(seed)
    if unit in ("patient", "tile"):
        model = build_set_model(kind="embedding", feature_dim=feature_dim, head=HEAD)
    else:
        model = build_set_model(
            kind="mil", feature_dim=feature_dim, head=HEAD, aggregator={"name": "mean_pool", "params": {}}
        )
    built = record_leaf(MILLearner(model), "mil", {}) if learner is None else learner(model)
    preprocessing = {"shape": "set", "unit": unit, "task_family": "classification", "feature_dim": feature_dim}
    if recipe is not None:
        preprocessing["features"] = recipe
    provenance = None if feature_source is None else {"feature_source": feature_source}
    fit = FitResult(built, pd.DataFrame(), 0, ("loss", 0.0), None, 0)
    return soma.save(fit, path, preprocessing=preprocessing, provenance=provenance)


def _records(path: Path, ids, **columns) -> Path:
    pd.DataFrame({"sample_id": list(ids), **columns}).to_csv(path, index=False)
    return path


def _bags(ids, *, rank: int = 2, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    shape = {1: (D,), 2: (3, D), 3: (2, 2, D)}[rank]
    return from_arrays({sid: torch.randn(*shape, generator=generator) for sid in ids})


def _cache(path: Path, key: str, ids, **record) -> CachedSetSource:
    """A feature cache entry of ``ids``' bags, identified by ``key`` and ``record`` in its
    own record."""
    path.mkdir(parents=True)
    generator = torch.Generator().manual_seed(0)
    for sid in ids:
        torch.save(torch.randn(3, D, generator=generator), path / f"{sid}.pt")
    (path / "cache_metadata.json").write_text(json.dumps({"cache_key": key, **record}))
    return CachedSetSource(path)


#: What a feature cache entry records of its features, beside its key, as soma writes it:
#: the feature identity block is the one slide2vec wrote, with the slide2vec version that
#: last verified it.
CACHE_RECORD = {
    "artifact_kind": "tile",
    "encoder_name": "fake",
    "feature_type": "bag",
    "dtype": "fp32",
    "feature_identity": {
        "slide2vec_version": "7.1.4",
        "identity": {
            "encoder_name": "fake",
            "encoder_code": {"object": "soma.testing.FakeEncoder", "fingerprint": "f" * 64},
            "precision": "fp32",
            "feature_dtype": "fp32",
        },
    },
}


def _identity(key: str = "key-a", **changes) -> dict:
    """The ``feature_source`` a bundle trained on :func:`_cache`'s entry records, with
    ``changes``."""
    return {"type": "soma.data.cached.CachedSetSource", "cache_key": key, **copy.deepcopy(CACHE_RECORD), **changes}


def _with_identity(**changes) -> dict:
    """:data:`CACHE_RECORD`'s feature identity block, with ``changes`` to its identity."""
    block = copy.deepcopy(CACHE_RECORD["feature_identity"])
    block["identity"].update(changes)
    return block


def _predict(tmp_path: Path, bundles, ids, source, **kwargs):
    """``soma.predict_cohort`` into ``tmp_path / "out"`` over a records CSV of ``ids``."""
    records = _records(tmp_path / "records.csv", ids)
    return soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundles, records=records, source=source, **kwargs)


def _expected(bundle: Path, source, ids) -> pd.DataFrame:
    """``soma.predict`` with the bundle's model over ``ids``."""
    model = soma.load(bundle).model
    loader = soma.learn.predict_loader(source, pd.DataFrame({"sample_id": list(ids)}), head=model.task_head)
    return soma.predict(model, loader).frame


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


@pytest.mark.parametrize(
    ("learner", "hook"),
    [(DoubledLogitsLearner, "forward_batch"), (HalvedFeaturesLearner, "transfer_batch"), (OtherHeadLearner, "head")],
)
def test_a_learner_built_by_hand_that_overrides_a_prediction_hook_is_refused(tmp_path, learner, hook):
    bundle = _set_bundle(tmp_path / "run" / "bundle", learner=learner)

    refusal = rf"(?s){learner.__name__} overrides {hook}, so the default learner.*soma\.predict\(learner, loader\)"
    with pytest.raises(ValueError, match=refusal):
        _predict(tmp_path, bundle, ["a"], _bags(["a"]))
    assert not (tmp_path / "out").exists()


def test_a_learner_leaf_is_rebuilt_with_its_params_decoded(tmp_path):
    """As ``soma.load`` decodes them: a mapping with integer keys stays one."""
    weights = {0: 1.0, 1: 2.0}
    bundle = _set_bundle(
        tmp_path / "run" / "bundle",
        learner=lambda model: record_leaf(
            WeightedLearner(model, class_weights=weights), _dotted(WeightedLearner), {"class_weights": weights}
        ),
    )
    source = _bags(["a", "b"])

    predicted = _predict(tmp_path, bundle, ["a", "b"], source)

    expected = _expected(bundle, source, ["a", "b"])["prob_1"] * 2
    assert predicted["run"].frame["weighted"].tolist() == pytest.approx(expected.tolist())


def test_a_learner_with_parameters_of_its_own_is_refused(tmp_path):
    """The bundle holds the model's weights alone: a learner rebuilt from its leaf would
    predict with its own parameters as they are initialized, not as they were trained."""

    def trained(model):
        learner = record_leaf(ScaledLearner(model), _dotted(ScaledLearner), {})
        with torch.no_grad():
            learner.scale.fill_(5.0)
        return learner

    bundle = _set_bundle(tmp_path / "run" / "bundle", learner=trained)

    refusal = (
        r"ScaledLearner, which has parameters of its own outside its model \(scale\)\. The bundle "
        r"holds the model's weights alone, so it cannot reproduce the predictions of this learner\. "
        r"Predict with the fitted learner itself: soma\.predict\(learner, loader\)\. Or restore"
    )
    with pytest.raises(ValueError, match=refusal) as refused:
        _predict(tmp_path, bundle, ["a"], _bags(["a"]))
    assert "soma.load" not in str(refused.value)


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


def test_a_bundle_of_a_builder_of_ones_own_predicts(tmp_path):
    """``soma.load`` rebuilds it, although its recipe holds no aggregator leaf."""

    def built(model):
        record_builder(model, mean_pool_model, feature_dim=D, aggregator="mean_pool")
        return record_leaf(MILLearner(model), "mil", {})

    bundle = _set_bundle(tmp_path / "run" / "bundle", learner=built)
    source = _bags(["a", "b"])

    predicted = _predict(tmp_path, bundle, ["a", "b"], source)

    assert predicted["run"].frame.equals(_expected(bundle, source, ["a", "b"]))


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


def test_a_bundle_directory_is_refused_as_the_output_dir_and_left_as_it_was(tmp_path):
    """Its ``provenance.json`` holds the selected epoch and the fold record."""
    bundle = _set_bundle(tmp_path / "run" / "bundle")
    records = _records(tmp_path / "r.csv", ["a"])
    provenance = (bundle / "provenance.json").read_bytes()

    with pytest.raises(ValueError, match=r"Refusing to predict into .*run/bundle: it is a bundle directory"):
        soma.predict_cohort(output_dir=bundle, bundles=bundle, records=records, source=_bags(["a"]))
    assert (bundle / "provenance.json").read_bytes() == provenance
    assert not (bundle / "plan.yaml").exists()


def test_a_relaunch_with_another_feature_cache_is_refused(tmp_path):
    """Each cache is told apart by its own record, ``cache_metadata.json``."""
    bundle = _set_bundle(tmp_path / "run" / "bundle")
    records = _records(tmp_path / "r.csv", ["a"])
    first = _cache(tmp_path / "cache_a", "key-a", ["a"])
    soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=first)
    provenance = (tmp_path / "out" / "provenance.json").read_bytes()

    soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=first)
    other = _cache(tmp_path / "cache_b", "key-b", ["a"])
    refusal = r"(?s)made from another feature source.*key-a.*key-b.*Use another predict\.output_dir"
    with pytest.raises(ValueError, match=refusal):
        soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=other)
    assert (tmp_path / "out" / "provenance.json").read_bytes() == provenance


@pytest.mark.parametrize(
    "edited",
    [["b", "a", "x"], ["a", "b", "x", "c"], ["a", "b"]],
    ids=["reordered", "a sample added", "the not-predicted sample removed"],
)
def test_a_relaunch_after_the_records_were_edited_in_place_is_refused(tmp_path, edited):
    """The plan names the records by their path: a done bundle's files must still list
    the ids the records give it, in their order."""
    bundle = _set_bundle(tmp_path / "run" / "bundle")
    source = _bags(["a", "b", "c"])
    records = _records(tmp_path / "r.csv", ["a", "b", "x"])
    soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=source)
    soma.predict_cohort(output_dir=tmp_path / "out", bundles=bundle, records=records, source=source)
    _records(records, edited)

    refusal = r"bundle run there do not list the samples the cohort gives it now.*Use another predict\.output_dir"
    with pytest.raises(ValueError, match=refusal):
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


# --- features rebuilt from the bundles' recipe ------------------------------------------ #


def _slides(
    tmp_path: Path, ids=("s0", "s1"), *, masks: bool = True, empty=(), seed: int = 0, **columns
) -> Path:
    """128 px slides of random blocks (the ``seed + index``-th for the ``index``-th id),
    each with a tissue mask over all of it unless ``masks`` is false, and their records.
    The mask of each id of ``empty`` is all background: tiled with it, the slide has no tile."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, sid in enumerate(ids):
        image = blocky(128, 128, seed=seed + index)
        row = {"sample_id": sid, "image_path": str(write_slide(tmp_path / f"{sid}.tif", image))}
        if masks:
            tissue = np.zeros if sid in empty else np.ones
            row["mask_path"] = str(write_mask(tmp_path / f"{sid}_mask.tif", tissue((128, 128), dtype=np.uint8)))
        rows.append({**row, **{key: values[index] for key, values in columns.items()}})
    return Path(write_records(tmp_path / "slides.csv", rows))


def _masked_recipe(**changes) -> dict:
    """The recipe of a run whose every slide had a tissue mask: soma tiled with them."""
    recipe = feature_recipe(**changes)
    recipe["extraction"]["segmentation"]["method"] = "precomputed_mask"
    return recipe


def _rebuild(tmp_path: Path, bundles, records, **kwargs):
    """``soma.predict_cohort`` into ``tmp_path / "out"``, the features rebuilt from the
    bundles' recipe under the cache root ``tmp_path / "cache"``."""
    features = kwargs.pop("features", {"cache": {"root_dir": str(tmp_path / "cache")}})
    return soma.predict_cohort(
        output_dir=tmp_path / "out", bundles=bundles, records=records, features=features, **kwargs
    )


@pytest.mark.parametrize("recorded", ["no key", "null"], ids=["saved by hand", "handed its features"])
def test_a_bundle_that_records_no_feature_recipe_is_refused_without_a_source(tmp_path, recorded):
    bundle = save_set_bundle(tmp_path / "run" / "bundle")
    if recorded == "null":
        preprocessing = json.loads((bundle / "preprocessing.json").read_text())
        (bundle / "preprocessing.json").write_text(json.dumps({**preprocessing, "features": None}))

    refusal = (
        r"(?s)run/bundle'\] record no feature recipe.*handed its features, they were saved with "
        r"soma\.save, or an older soma wrote them.*soma\.predict_cohort\(\.\.\., source=\.\.\.\)"
    )
    with pytest.raises(ValueError, match=refusal):
        _rebuild(tmp_path, bundle, _slides(tmp_path))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("execution", ["no key", {}], ids=["no execution", "no precision"])
def test_a_recipe_without_its_precision_is_refused_without_a_source(tmp_path, execution):
    """An older soma wrote the recipe without the precision: it is not guessed."""
    recipe = feature_recipe()
    if execution == "no key":
        del recipe["execution"]
    else:
        recipe["execution"] = execution
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=recipe)

    refusal = (
        r"(?s)run/bundle'\] record a feature recipe without its precision \(features\.execution\.precision\): "
        r"an older soma wrote them.*Retrain them.*soma\.predict_cohort\(\.\.\., source=\.\.\.\)"
    )
    with pytest.raises(ValueError, match=refusal):
        _rebuild(tmp_path, bundle, _slides(tmp_path, masks=False))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("setting", ["read_tiles_from", "read_coordinates_from"])
def test_a_recipe_that_read_tile_or_coordinate_archives_is_refused_without_a_source(tmp_path, setting):
    """An older soma passed the archives to slide2vec unchecked: the recipe does not say
    which tiles the bundle's features were made from."""
    recipe = feature_recipe()
    recipe["extraction"][setting] = str(tmp_path / "archives")
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=recipe)

    refusal = (
        rf"(?s)run/bundle'\] record a feature recipe whose extraction sets {setting}: an older soma "
        r"wrote them.*soma\.predict_cohort\(\.\.\., source=\.\.\.\)"
    )
    with pytest.raises(ValueError, match=refusal):
        _rebuild(tmp_path, bundle, _slides(tmp_path, masks=False))
    assert not (tmp_path / "out").exists()


def test_bundles_that_record_different_feature_recipes_are_refused(tmp_path):
    other = feature_recipe()
    other["extraction"]["tiling"]["requested_spacing_um"] = 0.25
    bundles = [
        save_set_bundle(tmp_path / "a" / "bundle", recipe=feature_recipe()),
        save_set_bundle(tmp_path / "b" / "bundle", recipe=other),
    ]

    refusal = (
        r"must record one feature recipe, but theirs differ in "
        r"features\.extraction\.tiling\.requested_spacing_um .*Predict the bundles of each recipe in a call of their own"
    )
    with pytest.raises(ValueError, match=refusal):
        _rebuild(tmp_path, bundles, _slides(tmp_path))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("features", "match"),
    [
        ({"kind": "cached"}, r"features sets features\.kind, which the bundles decide.*takes cache and execution only"),
        (
            {"extraction": {"tiling": {"backend": "openslide"}}},
            r"features sets features\.extraction, which the bundles decide.*extraction\.tiling\.backend\): remove",
        ),
        ({"encoder": "fake-slide"}, r"features\.encoder is 'fake-slide', but the bundles decide it: they record"),
        ({"spacing_policy": "native_if_coarser"}, r"features\.spacing_policy is 'native_if_coarser', but the bundles"),
        (
            {"execution": {"precision": "fp16"}},
            r"features\.execution\.precision is 'fp16', but the bundles decide it: their features were computed "
            r"at 'fp32', and the precision is part of the feature cache key\. Remove features\.execution\.precision",
        ),
    ],
    ids=["kind", "extraction", "encoder", "spacing_policy", "precision"],
)
def test_a_features_key_the_bundles_decide_is_refused(tmp_path, features, match):
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=feature_recipe())

    with pytest.raises(ValueError, match=match):
        _rebuild(tmp_path, bundle, _slides(tmp_path), features=features)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("features", "match"),
    [
        ({"cache": False}, r"features\.cache is False, not a mapping.*To extract without a cache, set features\.cache\.enabled: false"),
        ({"execution": 4}, r"features\.execution is 4, not a mapping.*such as \{batch_size: 256\}"),
    ],
    ids=["cache", "execution"],
)
def test_a_features_section_that_is_not_a_mapping_is_refused(tmp_path, features, match):
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=feature_recipe())

    with pytest.raises(ValueError, match=match):
        _rebuild(tmp_path, bundle, _slides(tmp_path, masks=False), features=features)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("extraction", "named"),
    [
        ({"tiling": {"backend": "openslide", "overlap": 0.5}}, r"extraction\.tiling\.overlap"),
        ({"segmentation": {"method": "hsv"}}, r"extraction\.segmentation\.method"),
        ({"segmentation": None}, r"extraction\.segmentation"),
        ({"segmentation": "otsu"}, r"extraction\.segmentation"),
        ({"segmentation": 3}, r"extraction\.segmentation"),
        ({"masks": {"min_coverage": {"tissue": 0.1}}}, r"extraction\.masks\.min_coverage\.tissue"),
    ],
    ids=["overlap", "segmentation", "no segmentation", "segmentation as a word", "segmentation as a number", "coverage"],
)
def test_an_extraction_key_other_than_the_slide_reader_is_refused(tmp_path, extraction, named):
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=feature_recipe())

    refusal = rf"extraction sets {named} to another value than the bundles' feature recipe.*Only extraction\.tiling\.backend"
    with pytest.raises(ValueError, match=refusal):
        _rebuild(tmp_path, bundle, _slides(tmp_path), extraction=extraction)
    assert not (tmp_path / "out").exists()


def test_a_recipe_with_a_relative_sam2_path_predicts_with_a_warning_that_names_it(tmp_path, monkeypatch):
    """An older soma recorded the SAM2 paths as given. The path is read from the launch
    directory, as that soma read it, and the plan holds it absolute. (The recipe segments
    with Otsu, so SAM2 does not run.)"""
    recipe = feature_recipe()
    recipe["extraction"]["segmentation"]["sam2_checkpoint_path"] = "sam2/model.pt"
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=recipe)
    records = _slides(tmp_path, masks=False)
    monkeypatch.chdir(tmp_path)

    older = (
        r"(?s)run/bundle'\] were saved by an older soma, which recorded "
        r"extraction\.segmentation\.sam2_checkpoint_path as 'sam2/model\.pt'.*from the launch directory"
    )
    with pytest.warns(UserWarning, match=older):
        predicted = _rebuild(tmp_path, bundle, records)

    assert list(predicted["run"].frame["sample_id"]) == ["s0", "s1"]
    segmentation = yaml.safe_load((tmp_path / "out" / "plan.yaml").read_text())["extraction"]["segmentation"]
    assert segmentation["sam2_checkpoint_path"] == str(tmp_path.resolve() / "sam2" / "model.pt")


def test_a_slide_reader_is_refused_for_bundles_trained_on_images_read_whole(tmp_path):
    recipe = feature_recipe()
    recipe["extraction"]["tiling"] = None
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=recipe)

    with pytest.raises(ValueError, match=r"trained on images read whole, without tiling\. Remove extraction\.tiling"):
        _rebuild(tmp_path, bundle, _slides(tmp_path), extraction={"tiling": {"backend": "openslide"}})


def test_another_slide_reader_reads_the_slides_with_a_warning_and_the_plan_records_it(tmp_path):
    """The bundles' run read its slides with OpenSlide; these are read with tifffile."""
    recipe = _masked_recipe()
    recipe["extraction"]["tiling"].update(backend="openslide", requested_backend="openslide")
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=recipe)

    with pytest.warns(UserWarning, match=r"extraction\.tiling\.backend is 'tifffile'.*read with 'openslide'"):
        predicted = _rebuild(tmp_path, bundle, _slides(tmp_path), extraction={"tiling": {"backend": "tifffile"}})

    assert list(predicted["run"].frame["sample_id"]) == ["s0", "s1"]
    tiling = yaml.safe_load((tmp_path / "out" / "plan.yaml").read_text())["extraction"]["tiling"]
    assert (tiling["backend"], tiling["requested_backend"]) == ("tifffile", "tifffile")


def test_a_plan_yaml_replays_with_the_readers_it_names_whatever_hs2p_s_record_of_them_holds(tmp_path):
    """A plan.yaml holds hs2p's ``requested_backend`` and ``requested_mask_backend``, its
    record of ``backend`` and ``mask_backend``. The record is not a setting: the replay
    reads the slides and masks with the readers ``backend`` and ``mask_backend`` name."""
    from soma.pipeline.cohort_prediction import cohort_prediction_kwargs

    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=_masked_recipe())
    _rebuild(tmp_path, bundle, _slides(tmp_path))
    plan = yaml.safe_load((tmp_path / "out" / "plan.yaml").read_text())
    plan["predict"]["output_dir"] = str(tmp_path / "replayed")
    plan["extraction"]["tiling"].update(requested_backend="openslide", requested_mask_backend="pil")

    predicted = soma.predict_cohort(**cohort_prediction_kwargs(plan))

    assert list(predicted["run"].frame["sample_id"]) == ["s0", "s1"]
    tiling = yaml.safe_load((tmp_path / "replayed" / "plan.yaml").read_text())["extraction"]["tiling"]
    assert tiling["backend"] == tiling["requested_backend"] == "tifffile"
    assert tiling["mask_backend"] == tiling["requested_mask_backend"] == "tifffile"


def test_features_or_extraction_with_a_source_is_refused(tmp_path):
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=feature_recipe())
    records = _records(tmp_path / "records.csv", ["a"])

    with pytest.raises(ValueError, match=r"features set how the features are rebuilt.*give one or the other"):
        soma.predict_cohort(
            output_dir=tmp_path / "out", bundles=bundle, records=records, source=_bags(["a"]), features={}
        )


def test_a_recipe_tiled_with_masks_needs_a_mask_for_every_slide_to_predict(tmp_path):
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=_masked_recipe())
    records = _slides(tmp_path, ["s0", "s1"], masks=False)

    refusal = r"recipe records the segmentation precomputed_mask.*2 slide\(s\) to predict have no mask_path: \['s0', 's1'\]\. Add"
    with pytest.raises(ValueError, match=refusal):
        _rebuild(tmp_path, bundle, records)
    assert not (tmp_path / "out").exists()


def test_an_annotation_sampled_recipe_needs_an_annotation_raster_for_every_slide_to_predict(tmp_path):
    """An annotation vocabulary reads each slide's mask_path as the raster that selects
    its tiles, whatever the segmentation method."""
    recipe = feature_recipe()
    recipe["extraction"]["masks"] = plain(annotation_masks())
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=recipe)
    records = _slides(tmp_path, ["s0", "s1"], masks=False)

    refusal = r"annotation vocabulary.*2 slide\(s\) to predict have no mask_path: \['s0', 's1'\]\. Add"
    with pytest.raises(ValueError, match=refusal):
        _rebuild(tmp_path, bundle, records)
    assert not (tmp_path / "out").exists()


def test_a_tile_level_recipe_with_masks_needs_no_mask_for_the_images_to_predict(tmp_path):
    """Tile-level extraction reads each row as one pre-cropped image: it never tiles them
    and never reads a mask."""
    bundle = _set_bundle(tmp_path / "run" / "bundle", unit="tile", feature_dim=3, recipe=_masked_recipe())
    records = _slides(tmp_path, ["s0", "s1"], masks=False)

    predicted = _rebuild(tmp_path, bundle, records)

    assert list(predicted["run"].frame["sample_id"]) == ["s0", "s1"]


def test_an_otsu_recipe_predicts_slides_that_all_have_a_mask_and_a_partial_relaunch_does_the_rest(tmp_path):
    """The recipe segments each slide itself, so the masks are not read, with a warning:
    the predictions are those of the same slides without a mask_path. Each fold bundle
    predicts its own test slide; a relaunch after one bundle's predictions are removed
    extracts that bundle's slide alone and predicts it as the first launch did."""
    records = _slides(tmp_path, ["s0", "s1", "s2", "s3"])
    splits = tmp_path / "splits.csv"
    roles = {0: ("test", "train", "train", "tune"), 1: ("train", "test", "tune", "train")}
    pd.DataFrame(
        [(fold, f"s{index}", role) for fold, row in roles.items() for index, role in enumerate(row)],
        columns=["fold", "sample_id", "split"],
    ).to_csv(splits, index=False)
    bundles = [
        save_set_bundle(
            tmp_path / "run" / f"fold_{fold}" / "bundle",
            recipe=feature_recipe(),
            seed=fold,
            provenance=fold_provenance(records, splits, fold),
        )
        for fold in (0, 1)
    ]

    def predict(output_dir: Path, records: Path):
        return soma.predict_cohort(
            output_dir=output_dir,
            bundles=bundles,
            records=records,
            splits=splits,
            fold="bundle",
            features={"cache": {"root_dir": str(tmp_path / "cache")}},
        )

    with pytest.warns(UserWarning, match=r"^2 slide\(s\) have a mask_path that is not read"):
        predicted = predict(tmp_path / "out", records)
    assert {name: list(p.frame["sample_id"]) for name, p in predicted.items()} == {"fold_0": ["s0"], "fold_1": ["s1"]}
    bare = tmp_path / "bare.csv"
    pd.read_csv(records).drop(columns="mask_path").to_csv(bare, index=False)
    unmasked = predict(tmp_path / "bare", bare)
    assert all(predicted[name].frame.equals(unmasked[name].frame) for name in predicted)

    (tmp_path / "out" / "fold_1" / "predictions.parquet").unlink()
    with pytest.warns(UserWarning, match=r"^1 slide\(s\) have a mask_path that is not read"):
        again = predict(tmp_path / "out", records)
    assert again["fold_1"].frame.equals(predicted["fold_1"].frame)


@pytest.mark.parametrize(
    ("recorded", "given", "match"),
    [
        (True, False, r"supplied_coordinates: true\), but .* gives no coordinates_path.*Add a coordinates_path column"),
        (False, True, r"gives each slide's tile coordinates.*supplied_coordinates: false\)\. Drop the coordinates_path"),
    ],
    ids=["recorded, not given", "given, not recorded"],
)
def test_the_records_must_give_tile_coordinates_as_the_run_was_given_them(tmp_path, recorded, given, match):
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=feature_recipe(supplied_coordinates=recorded))
    coordinates = {"coordinates_path": [str(tmp_path / "s0.npz"), str(tmp_path / "s1.npz")]} if given else {}
    records = _slides(tmp_path, masks=False, **coordinates)

    with pytest.raises(ValueError, match=match):
        _rebuild(tmp_path, bundle, records)
    assert not (tmp_path / "out").exists()


def test_the_roi_table_of_an_annotation_sampled_extraction_is_refused(tmp_path):
    """Its rows name the ROIs' parent slides as image_path: each would be extracted whole."""
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=feature_recipe())
    records = _slides(tmp_path, ["s0_0_0", "s0_64_0"], masks=False, region_x=[0, 64], region_y=[0, 0])

    refusal = r"(?s)has the ROI columns \['region_x', 'region_y'\].*Point cohort\.records at the slide manifest"
    with pytest.raises(ValueError, match=refusal):
        _rebuild(tmp_path, bundle, records)
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "cache").exists()


def test_a_relaunch_may_change_the_extraction_s_execution_but_not_its_cache(tmp_path):
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=_masked_recipe())
    records = _slides(tmp_path)
    execution = {"num_gpus": 1, "num_workers_per_gpu": 0, "num_preprocessing_workers": 0}
    cache = {"root_dir": str(tmp_path / "cache")}
    first = _rebuild(tmp_path, bundle, records, features={"cache": cache, "execution": {**execution, "batch_size": 8}})

    again = _rebuild(tmp_path, bundle, records, features={"cache": cache, "execution": {**execution, "batch_size": 4}})
    assert again["run"].frame.equals(first["run"].frame)
    other = {"cache": {"root_dir": str(tmp_path / "other")}, "execution": execution}
    with pytest.raises(ValueError, match=r"differing keys: \['features\.cache\.root_dir'\]"):
        _rebuild(tmp_path, bundle, records, features=other)


def test_a_set_shape_config_takes_the_whole_slide_settings_at_their_defaults():
    """A config written for whole slides keeps its defaults: they do not apply."""
    from soma.pipeline.cohort_prediction import cohort_prediction_kwargs

    defaults = {
        "ensemble": False,
        "stitch": "pick_one",
        "restrict_to_mask": False,
        "probabilities": None,
        "split": "slides",
    }
    config = {"predict": {"output_dir": "out", "bundles": "runs/r", **defaults}, "cohort": {"records": "r.csv"}}

    kwargs = cohort_prediction_kwargs(config)

    assert sorted(kwargs) == ["bundles", "extraction", "features", "output_dir", "records"]


# --- the feature check ------------------------------------------------------------------ #


@pytest.mark.parametrize(
    ("recorded", "named"),
    [
        ({"cache_key": "key-b"}, [r"cache_key \(recorded 'key-b', current 'key-a'\)"]),
        ({"encoder_name": "uni"}, [r"encoder_name \(recorded 'uni', current 'fake'\)"]),
        (
            {"feature_identity": _with_identity(encoder_code={"object": "soma.testing.FakeEncoder", "fingerprint": "e" * 64})},
            [r"feature_identity\.encoder_code\.fingerprint \(recorded 'e{64}', current 'f{64}'\)"],
        ),
        (
            {"artifact_kind": "hierarchical", "feature_type": "hierarchical"},
            [
                r"artifact_kind \(recorded 'hierarchical', current 'tile'\)",
                r"feature_type \(recorded 'hierarchical', current 'bag'\)",
            ],
        ),
    ],
    ids=["cache key", "encoder", "identity block", "two fields"],
)
def test_features_other_than_the_bundle_s_are_refused_with_each_differing_field(tmp_path, recorded, named):
    source = _cache(tmp_path / "cache", "key-a", ["a"], **CACHE_RECORD)
    bundle = _set_bundle(tmp_path / "run" / "bundle", feature_source=_identity(**recorded))

    with pytest.raises(ValueError, match=r"(?s)not the ones bundle\(s\) \[.*run/bundle'\] were trained on") as refused:
        _predict(tmp_path, bundle, ["a"], source)
    for field in named:
        assert re.search(field, str(refused.value)), field
    assert not (tmp_path / "out").exists()


def test_features_verified_with_another_slide2vec_version_are_the_bundle_s(tmp_path):
    """The cache records the slide2vec version that last verified its features: a newer
    one that extracts the same features is not a difference."""
    source = _cache(tmp_path / "cache", "key-a", ["a"], **CACHE_RECORD)
    trained_on = _identity(feature_identity={**CACHE_RECORD["feature_identity"], "slide2vec_version": "7.0.0"})
    bundle = _set_bundle(tmp_path / "run" / "bundle", feature_source=trained_on)

    predicted = _predict(tmp_path, bundle, ["a"], source)

    assert predicted["run"].frame.equals(_expected(bundle, source, ["a"]))


def test_a_source_with_no_identity_is_refused_for_a_bundle_that_records_one(tmp_path):
    """A source outside a soma feature cache records nothing to compare."""
    bundle = _set_bundle(tmp_path / "run" / "bundle", feature_source=_identity())

    refusal = (
        r"(?s)bundle\(s\) \[.*run/bundle'\] record the identity of the features they were trained on "
        r"\(cache_key 'key-a'\), but the source records none.*not read from a soma feature cache.*check_features=False"
    )
    with pytest.raises(ValueError, match=refusal):
        _predict(tmp_path, bundle, ["a"], _bags(["a"]))
    assert not (tmp_path / "out").exists()


def test_bundles_that_record_no_identity_predict_with_one_warning(tmp_path):
    """One saved by hand, one of a run handed features outside a soma cache (its source's
    type alone): a single warning names both."""
    source = _cache(tmp_path / "cache", "key-a", ["a"], **CACHE_RECORD)
    bundles = [
        _set_bundle(tmp_path / "a" / "bundle"),
        _set_bundle(tmp_path / "b" / "bundle", seed=1, feature_source={"type": "soma.data.cached.CachedSetSource"}),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predicted = _predict(tmp_path, bundles, ["a"], source)

    checks = [str(w.message) for w in caught if "record no identity" in str(w.message)]
    assert len(checks) == 1
    assert re.search(r"bundle\(s\) \[.*a/bundle', .*b/bundle'\] record no identity of the features", checks[0])
    assert predicted["a"].frame.equals(_expected(bundles[0], source, ["a"]))


def test_check_features_false_predicts_from_features_other_than_the_bundle_s(tmp_path):
    source = _cache(tmp_path / "cache", "key-a", ["a"], **CACHE_RECORD)
    bundle = _set_bundle(tmp_path / "run" / "bundle", feature_source=_identity("key-b", encoder_name="uni"))

    predicted = _predict(tmp_path, bundle, ["a"], source, check_features=False)

    assert predicted["run"].frame.equals(_expected(bundle, source, ["a"]))


def test_a_prediction_config_has_no_key_to_skip_the_feature_check():
    from soma.pipeline.cohort_prediction import cohort_prediction_kwargs

    config = {"predict": {"output_dir": "out", "bundles": "runs/r", "check_features": False}, "cohort": {"records": "r.csv"}}

    with pytest.raises(ValueError, match=r"predict\.check_features.*Python only.*soma\.predict_cohort\(\.\.\., check_features=False\)"):
        cohort_prediction_kwargs(config)


def _trained_on(tmp_path: Path, records: Path, **cache) -> dict:
    """The identity of the features of ``records`` extracted with the masked recipe under
    the cache root ``tmp_path / "cache"``, with the ``cache`` settings (such as
    ``dtype="fp16"``): the ``feature_source`` a bundle trained on them records."""
    by_hand = save_set_bundle(tmp_path / "by_hand" / "bundle", recipe=_masked_recipe())
    cache = {"root_dir": str(tmp_path / "cache"), **cache}
    with pytest.warns(UserWarning, match=r"record no identity"):
        soma.predict_cohort(output_dir=tmp_path / "trained", bundles=by_hand, records=records, features={"cache": cache})
    return json.loads((tmp_path / "trained" / "provenance.json").read_text())["feature_source"]


def test_features_stored_at_another_dtype_are_refused_by_default_and_predicted_with_a_warning(tmp_path):
    """The bundle's run stored its features as fp16; the prediction leaves features.cache.dtype
    unset, so they are stored as fp32, the precision's dtype. The dtype is part of the cache
    key and of slide2vec's identity block: under warn, those differences follow from it."""
    records = _slides(tmp_path)
    trained_on = _trained_on(tmp_path, records, dtype="fp16")
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=_masked_recipe(), provenance={"feature_source": trained_on})

    with pytest.raises(ValueError) as refused:
        _rebuild(tmp_path, bundle, records)
    message = str(refused.value)
    for field in (
        r"dtype \(recorded 'fp16', current 'fp32'\)",
        r"cache_key \(recorded '\w+', current '\w+'\)",
        r"feature_identity\.feature_dtype \(recorded 'fp16', current 'fp32'\)",
        r"features\.cache\.dtype: fp16",
        r"predict\.on_dtype_mismatch: warn",
    ):
        assert re.search(field, message), field

    with pytest.warns(UserWarning, match=r"stored as 'fp32'.*bundle\(s\) \[.*run/bundle'\] were trained on features stored as 'fp16'"):
        predicted = _rebuild(tmp_path, bundle, records, on_dtype_mismatch="warn")
    assert list(predicted["run"].frame["sample_id"]) == ["s0", "s1"]


def test_a_prediction_the_feature_check_refused_is_relaunched_with_the_fix_into_its_output_dir(tmp_path):
    """Its plan.yaml was written before the extraction, but nothing was predicted from it:
    the fix the refusal names (features.cache.dtype) does not need another output_dir."""
    records = _slides(tmp_path)
    trained_on = _trained_on(tmp_path, records, dtype="fp16")
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=_masked_recipe(), provenance={"feature_source": trained_on})
    with pytest.raises(ValueError, match=r"set features\.cache\.dtype: fp16"):
        _rebuild(tmp_path, bundle, records)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predicted = _rebuild(tmp_path, bundle, records, features={"cache": {"root_dir": str(tmp_path / "cache"), "dtype": "fp16"}})

    assert list(predicted["run"].frame["sample_id"]) == ["s0", "s1"]
    assert yaml.safe_load((tmp_path / "out" / "plan.yaml").read_text())["features"]["cache"]["dtype"] == "fp16"


@pytest.mark.parametrize(
    ("cache", "check_features"),
    [({}, True), ({"enabled": False}, False)],
    ids=["cache on", "cache off, unchecked"],
)
def test_a_relaunch_with_another_plan_after_a_refusal_predicts_from_its_own_features(tmp_path, cache, check_features):
    """The refused launch tiled and extracted other slides under the same ids without the
    cache, into the output directory's extraction; the relaunch with the right slides
    predicts from the tiles and features it extracts, as into a fresh output_dir."""
    records = _slides(tmp_path)
    bundle = save_set_bundle(
        tmp_path / "run" / "bundle", recipe=_masked_recipe(), provenance={"feature_source": _trained_on(tmp_path, records)}
    )
    with pytest.raises(ValueError, match=r"record the identity of the features they were trained on.*the source records none"):
        _rebuild(tmp_path, bundle, _slides(tmp_path / "other", seed=2), features={"cache": {"enabled": False}})

    features = {"cache": {"root_dir": str(tmp_path / "cache"), **cache}}
    predicted = _rebuild(tmp_path, bundle, records, features=features, check_features=check_features)

    fresh = soma.predict_cohort(
        output_dir=tmp_path / "fresh", bundles=bundle, records=records, features=features, check_features=check_features
    )
    assert predicted["run"].frame.equals(fresh["run"].frame)


@pytest.mark.parametrize(
    ("cache", "launched_with", "refused", "holder"),
    [
        ("out/extraction", "cache", r"holds tiling cache entries", "tiling"),
        ("out/extraction/features", "out/extraction/features", r"set features\.cache\.dtype: fp16", "features"),
    ],
    ids=["another run's tiling cache in extraction/tiling", "the cache root is extraction/features"],
)
def test_a_relaunch_with_another_plan_after_a_refusal_keeps_the_cache_entries_in_its_extraction(
    tmp_path, cache, launched_with, refused, holder
):
    """Deleting the stopped launch's extraction/tiling or extraction/features would delete
    the cache entries inside them: the relaunch is refused, and the entries are kept."""
    records = _slides(tmp_path)
    trained_on = _trained_on(tmp_path, records, root_dir=str(tmp_path / cache), dtype="fp16")
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=_masked_recipe(), provenance={"feature_source": trained_on})
    with pytest.raises(ValueError, match=refused):
        _rebuild(tmp_path, bundle, records, features={"cache": {"root_dir": str(tmp_path / launched_with)}})
    entries = sorted((tmp_path / cache).rglob("cache_metadata.json"))
    assert entries

    held = re.escape(str(tmp_path / "out" / "extraction" / holder))
    with pytest.raises(ValueError, match=rf"{held} holds cache entries.*another predict\.output_dir or features\.cache\.root_dir"):
        _rebuild(tmp_path, bundle, records, features={"cache": {"root_dir": str(tmp_path / launched_with), "dtype": "fp16"}})
    assert sorted((tmp_path / cache).rglob("cache_metadata.json")) == entries


def test_a_relaunch_that_fails_to_delete_the_stopped_launch_s_extraction_keeps_its_plan(tmp_path, monkeypatch):
    """plan.yaml is replaced only once the stopped launch's tiling and features are deleted:
    a relaunch that stops before then leaves a plan that still differs, so the next launch
    deletes them again instead of reading them."""
    records = _slides(tmp_path)
    trained_on = _trained_on(tmp_path, records, dtype="fp16")
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=_masked_recipe(), provenance={"feature_source": trained_on})
    with pytest.raises(ValueError, match=r"set features\.cache\.dtype: fp16"):
        _rebuild(tmp_path, bundle, records)
    stopped = (tmp_path / "out" / "plan.yaml").read_text()

    def fail(path, *args, **kwargs):
        raise PermissionError(f"cannot delete {path}")

    with monkeypatch.context() as patched:
        patched.setattr(shutil, "rmtree", fail)
        with pytest.raises(PermissionError, match=r"cannot delete .*extraction"):
            _rebuild(tmp_path, bundle, records, features={"cache": {"root_dir": str(tmp_path / "cache"), "dtype": "fp16"}})
    assert (tmp_path / "out" / "plan.yaml").read_text() == stopped


def test_with_on_dtype_mismatch_warn_a_cache_key_that_differs_beyond_the_dtype_is_refused(tmp_path):
    records = _slides(tmp_path)
    trained_on = {**_trained_on(tmp_path, records, dtype="fp16"), "cache_key": "0123456789abcdef"}
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=_masked_recipe(), provenance={"feature_source": trained_on})

    with pytest.raises(ValueError, match=r"cache_key \(recorded '0123456789abcdef', current '\w+'\)"):
        _rebuild(tmp_path, bundle, records, on_dtype_mismatch="warn")


def test_an_unknown_dtype_mismatch_policy_is_refused(tmp_path):
    bundle = _set_bundle(tmp_path / "run" / "bundle")

    with pytest.raises(ValueError, match=r"predict\.on_dtype_mismatch must be one of \['error', 'warn'\], got 'ignore'"):
        _predict(tmp_path, bundle, ["a"], _bags(["a"]), on_dtype_mismatch="ignore")


# --- samples without tiles ------------------------------------------------------------- #


def test_a_cohort_no_slide_of_which_has_tiles_is_listed_not_predicted_and_a_relaunch_does_no_work(tmp_path):
    """The bundle records the identity of the features it was trained on. Each slide to
    predict is tiled with an all-background mask, so it has no tile: nothing is encoded into
    the new cache root's entry, and nothing is predicted."""
    trained_on = _trained_on(tmp_path, _slides(tmp_path / "trained"))
    bundle = save_set_bundle(tmp_path / "run" / "bundle", recipe=_masked_recipe(), provenance={"feature_source": trained_on})
    records = _slides(tmp_path / "background", empty=("s0", "s1"))
    features = {"cache": {"root_dir": str(tmp_path / "new-cache")}}

    predicted = _rebuild(tmp_path, bundle, records, features=features)

    assert predicted["run"].frame.empty
    written = [tmp_path / "out" / "run" / name for name in ("predictions.parquet", "not_predicted.parquet")]
    assert pd.read_parquet(written[1]).to_dict("records") == [
        {"sample_id": "s0", "reason": "no tiles"},
        {"sample_id": "s1", "reason": "no tiles"},
    ]
    written.append(tmp_path / "out" / "extraction" / "extraction_provenance.json")
    stamps = [path.stat().st_mtime_ns for path in written]

    again = _rebuild(tmp_path, bundle, records, features=features)

    assert again["run"].frame.empty
    assert [path.stat().st_mtime_ns for path in written] == stamps


def test_a_patient_no_slide_of_which_has_tiles_is_listed_not_predicted_and_the_others_are_predicted(tmp_path):
    """Patient pA's two slides have no tiles; pB has one slide with tiles and one without.
    pB is predicted as it is alone in a cohort."""
    recipe = _masked_recipe(encoder={"name": FAKE_PATIENT_ENCODER, "params": {}})
    bundle = _set_bundle(tmp_path / "run" / "bundle", unit="patient", feature_dim=3, recipe=recipe)
    patients = {"patient_id": ["pA", "pA", "pB", "pB"]}
    records = _slides(tmp_path, ["s0", "s1", "s2", "s3"], empty=("s0", "s1", "s3"), **patients)

    with pytest.warns(UserWarning, match=r"record no identity"):
        predicted = _rebuild(tmp_path, bundle, records)

    assert list(predicted["run"].frame["sample_id"]) == ["pB"]
    assert pd.read_parquet(tmp_path / "out" / "run" / "not_predicted.parquet").to_dict("records") == [
        {"sample_id": "pA", "reason": "no tiles"}
    ]
    alone = tmp_path / "alone.csv"
    pd.read_csv(records).query("patient_id == 'pB'").to_csv(alone, index=False)
    cache = {"cache": {"root_dir": str(tmp_path / "cache")}}
    with pytest.warns(UserWarning, match=r"record no identity"):
        expected = soma.predict_cohort(output_dir=tmp_path / "alone", bundles=bundle, records=alone, features=cache)
    assert predicted["run"].frame.equals(expected["run"].frame)
