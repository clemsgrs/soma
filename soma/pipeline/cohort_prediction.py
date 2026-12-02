"""``soma.predict_cohort``: set-shape bundles predict a cohort, one predictions parquet each.

The set-shape counterpart of :func:`soma.predict_slides`, for the bundles a run trains on
vectors, bags of tiles or patients. It takes one keyword per key of a prediction config::

    predict:
      output_dir: predictions/tcga-test
      bundles: runs/tcga/            # a run directory or a list of bundles
      batch_size: 1
      num_workers: 0
      devices: [0]                   # one device
    cohort:
      records: dataset.csv
      splits: splits.csv             # optional
      subset: test
      fold: bundle                   # or a fold number

and the features in ``source=``, a set source over the cohort's samples. It writes::

    <output_dir>/
      plan.yaml                 # the resolved call, written first
      provenance.json           # versions, bundle identities and the source's identity
      <bundle>/
        predictions.parquet     # one row per predicted sample, the format a run writes
        not_predicted.parquet   # sample_id and reason; written even when empty

A bundle is done when its ``predictions.parquet`` exists. It is written atomically, after
``not_predicted.parquet``, so a relaunch skips the bundles already done and predicts the
others. A relaunch may change ``devices``, ``num_workers`` and ``batch_size``; any other
change is refused.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from soma._internal.atomic_io import atomic_write_text
from soma._internal.main_module import launch_name
from soma.pipeline.slide_prediction import (
    BUNDLE_FOLD,
    PLAN_FILENAME,
    PROVENANCE_FILENAME,
    _absolute,
    _bundle_dirs,
    _bundle_fold,
    _cohort,
    _differences,
    _guard_bundles,
    _guard_not_a_bundle,
    _identities,
    _subset,
    bundle_names,
)

if TYPE_CHECKING:
    from soma.evaluation import Predictions

logger = logging.getLogger(__name__)

__all__ = ["predict_cohort"]

PREDICTIONS_FILENAME = "predictions.parquet"
NOT_PREDICTED_FILENAME = "not_predicted.parquet"
#: Why a sample has no prediction when the source does not serve it and has no feature
#: manifest row that says why.
NOT_IN_SOURCE = "not in the source"
#: Plan keys a relaunch may change. The bundles already done keep their predictions.
RELAUNCH_KEYS = ("devices", "num_workers", "batch_size")
#: The unit of a bundle that predicts one row per patient.
PATIENT_UNIT = "patient"
#: The learner members a prediction runs through: ``soma.predict`` calls ``transfer_batch``
#: then ``predict_step``, ``MILLearner.predict_step`` calls ``forward_batch``, and both read
#: ``head``.
PREDICTION_HOOKS = ("predict_step", "forward_batch", "transfer_batch", "head")


def predict_cohort(
    *,
    output_dir: str | Path,
    bundles: str | Path | Sequence[str | Path],
    records: str | Path,
    source: Any,
    splits: str | Path | None = None,
    subset: str | None = None,
    fold: int | str | None = None,
    batch_size: int = 1,
    num_workers: int = 0,
    devices: Sequence[str | int] | None = None,
) -> dict[str, Predictions]:
    """Predict a cohort with set-shape bundles, one predictions parquet per bundle.

    Use it for the bundles a run trains on vectors, bags of tiles or patients. For a
    segmentation or detection bundle, use :func:`soma.predict_slides`.

    The features come from ``source``: a set source that serves the cohort's samples,
    extracted as the bundles' were. The model pass runs on one device.

    Args:
        output_dir: Where to write the predictions. It is created if needed.
        bundles: Bundle directories, or one run directory: then its ``bundle/``, or each
            ``fold_<k>/bundle/`` in fold order. Every bundle must be set-shape. All must
            have one unit (such as slide or patient) and one feature dimension.
        records: A CSV with a ``sample_id`` column. No target column is read. A
            patient-level bundle also needs ``patient_id``.
        source: The features of the samples, such as
            ``soma.data.CachedSetSource("runs/.../features")``.
        splits: A splits CSV. Without it, every row of ``records`` is predicted.
        subset: The split to predict (``"test"`` by default). Needs ``splits``.
        fold: The fold of ``splits`` to read ``subset`` from (0 by default), or
            ``"bundle"``: each bundle predicts ``subset`` of the fold it was trained on.
            Each bundle must record the fold assignments it was trained on, and they must
            match ``splits``.
        batch_size: Samples per batch.
        num_workers: ``DataLoader`` worker processes.
        devices: One device, such as ``[0]``, ``["cuda:1"]`` or ``["cpu"]``. By default,
            the GPU when there is one, else the CPU.

    Returns:
        Each bundle's :class:`~soma.evaluation.Predictions`, by bundle name. The name is
        the bundle's directory under ``output_dir``: ``fold_<k>`` for the bundles of a
        cross-validated run.

    Each bundle writes ``<output_dir>/<bundle>/predictions.parquet``, one row per predicted
    sample, in the format a run writes. A patient-level bundle predicts one row per
    patient, with the patient id as ``sample_id``. The rows are in the order of ``splits``
    when it is given (the order a run predicts them in), else of ``records``.

    No prediction is made up. A sample the source does not serve has no row. It is
    listed in ``not_predicted.parquet`` with a reason: ``no tiles``, ``feature status
    '<status>'`` or ``not in the source``. The file is written even when it is empty.

    The learner is rebuilt from the bundle's record, so a learner that overrides
    ``predict_step`` predicts as it did in its run. A bundle with no record uses the
    default learner. A learner built by hand records no leaf to rebuild it from: if its
    class overrides ``predict_step``, ``forward_batch``, ``transfer_batch`` or ``head``,
    the bundle is refused. So is a learner with parameters of its own, outside its model:
    the bundle holds the model's weights alone. Predict them with
    ``soma.predict(learner, loader)`` instead.

    A relaunch into the same ``output_dir`` skips the bundles whose
    ``predictions.parquet`` exists, and returns their predictions as written.

    Raises:
        ValueError: For a grid bundle, bundles of different units or feature
            dimensions, more than one device, a learner that cannot be rebuilt, a fold
            that does not match ``splits``, an ``output_dir`` that is a bundle directory, or
            an ``output_dir`` written with another plan, other bundles, another feature
            source or other samples.
    """
    plan, infos = _resolve(
        output_dir=output_dir,
        bundles=bundles,
        records=records,
        splits=splits,
        subset=subset,
        fold=fold,
        batch_size=batch_size,
        num_workers=num_workers,
        devices=devices,
    )
    return _run(plan, infos, source)


# --- the plan --------------------------------------------------------------------------- #


def _resolve(*, output_dir, bundles, records, splits, subset, fold, batch_size, num_workers, devices):
    """The plan (every value resolved, written as ``plan.yaml``) and what each bundle
    needs to predict."""
    for name, value, minimum in (("batch_size", batch_size, 1), ("num_workers", num_workers, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"predict.{name} must be an integer >= {minimum}, got {value!r}")
    if devices is not None:
        from soma.pipeline.parallel import resolve_devices

        devices = list(resolve_devices(list(devices)))
        if len(devices) > 1:
            raise ValueError(
                f"predict.devices names {len(devices)} devices ({devices}), but set-shape "
                "bundles predict on one device. Name one device, such as [0] or ['cpu']."
            )
    bundle_dirs = _bundle_dirs(bundles)
    infos = [_bundle_info(path) for path in bundle_dirs]
    for key, what in (("unit", "unit"), ("feature_dim", "feature dimension")):
        if len({info[key] for info in infos}) > 1:
            listing = "; ".join(f"{info['path']}: {key} {info[key]}" for info in infos)
            raise ValueError(f"the bundles of one prediction must share one {what}; these record {listing}")
    plan = {
        "predict": {
            "output_dir": str(_absolute(output_dir)),
            "bundles": [str(path) for path in bundle_dirs],
            "batch_size": batch_size,
            "num_workers": num_workers,
            "devices": devices,
        },
        "cohort": _cohort(records, splits, subset, fold, samples="samples"),
    }
    return plan, infos


def _bundle_info(path: Path) -> dict[str, Any]:
    """What predicting with a bundle needs, read from its ``model.json`` and
    ``preprocessing.json`` without loading its weights."""
    from soma.learn.bundle import MODEL, PREPROCESSING, read_learner_record

    model = json.loads((path / MODEL).read_text(encoding="utf-8"))
    preprocessing_path = path / PREPROCESSING
    preprocessing = json.loads(preprocessing_path.read_text(encoding="utf-8")) if preprocessing_path.is_file() else {}
    shape = model.get("shape")
    if shape == "grid":
        raise ValueError(
            f"bundle {path} is a grid bundle ({preprocessing.get('task_family', 'segmentation or detection')}); "
            "soma.predict_cohort predicts set-shape bundles. Predict whole slides with it "
            "through soma.predict_slides."
        )
    if shape != "set":
        raise ValueError(f"bundle {path} records the shape {shape!r}; soma.predict_cohort predicts set-shape bundles")
    return {
        "path": str(path),
        # A bundle saved by hand may record no unit: it predicts the rows of the records.
        "unit": str(preprocessing.get("unit") or "slide"),
        "feature_dim": preprocessing.get("feature_dim"),
        "learner": _learner_leaf(path, read_learner_record(path)),
    }


def _learner_leaf(path: Path, record: Mapping[str, Any] | None) -> tuple[type, dict[str, Any]] | None:
    """The learner class and params a bundle's learner record rebuilds, or ``None`` for
    the default learner of the set shape.

    A record with a registry leaf is rebuilt from it, once the leaf resolves to the class
    the record names. A record with no leaf (a learner built by hand) uses the default
    learner when its class predicts as the default does, and is refused otherwise.
    """
    from soma.learn import MILLearner, learner_registry, resolve_leaf

    if record is None:
        # A bundle written before soma recorded its learner.
        return None
    recorded = str(record.get("class"))
    leaf = record.get("leaf")
    if leaf is not None:
        try:
            cls, params, _ = resolve_leaf(leaf, learner_registry)
        except KeyError as error:
            raise ValueError(
                f"bundle {path} was trained with the learner {recorded}, built from the leaf "
                f"{leaf['name']!r}, which does not resolve here ({error}). Register the learner "
                "under that name, or import the module that registers it, before predicting."
            ) from None
        resolved = launch_name(f"{cls.__module__}.{cls.__qualname__}")
        if resolved != recorded:
            raise ValueError(
                f"bundle {path} was trained with the learner {recorded} (leaf {leaf['name']!r}), but "
                f"{leaf['name']!r} now resolves to {resolved}. Register {recorded} under that name "
                "again, or predict with soma.predict(learner, loader)."
            )
        return cls, params
    try:
        cls = _import_class(recorded)
    except (ImportError, AttributeError) as error:
        raise ValueError(
            f"bundle {path} was trained with a learner built by hand ({recorded}): it records no "
            f"registry leaf, and {recorded} cannot be imported here ({error}), so soma cannot "
            f"tell whether it predicts as the default learner does. {_by_hand(path, recorded)}"
        ) from None
    overridden = [hook for hook in PREDICTION_HOOKS if getattr(cls, hook, None) is not getattr(MILLearner, hook)]
    if overridden:
        raise ValueError(
            f"bundle {path} was trained with a learner built by hand ({recorded}): it records no "
            f"registry leaf to rebuild it from, and {recorded} overrides {', '.join(overridden)}, so the "
            f"default learner would not predict as it does. {_by_hand(path, recorded)}"
        )
    return None


def _by_hand(path: Path, recorded: str) -> str:
    """How to predict a bundle through its own learner, built by hand."""
    return (
        "Build the learner and predict through it:\n\n"
        f"    bundle = soma.load({str(path)!r})\n"
        f"    learner = {recorded.rpartition('.')[2]}(bundle.model, ...)\n"
        "    loader = soma.learn.predict_loader(source, records, head=bundle.model.task_head)\n"
        "    predictions = soma.predict(learner, loader)"
    )


def _import_class(dotted: str) -> type:
    """The class at ``dotted`` (``module.Qualified.Name``): the longest importable module
    prefix, then the attributes."""
    parts = dotted.split(".")
    for split in range(len(parts) - 1, 0, -1):
        try:
            target: Any = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        for attribute in parts[split:]:
            target = getattr(target, attribute)
        return target
    raise ImportError(f"no module of {dotted!r} can be imported")


# --- the run ---------------------------------------------------------------------------- #


def _run(plan: dict[str, Any], infos: Sequence[Mapping[str, Any]], source: Any) -> dict[str, Predictions]:
    from soma.evaluation import Predictions
    from soma.pipeline.layout import source_identity

    output_dir = Path(plan["predict"]["output_dir"])
    targets, folds = _work(plan, unit=infos[0]["unit"])
    _guard_not_a_bundle(output_dir)
    _guard_plan(output_dir, plan)
    identities = _identities(plan)
    if folds is not None:
        identities = [{**identity, **fold} for identity, fold in zip(identities, folds)]
    _guard_bundles(output_dir, identities)
    feature_source = source_identity(source)
    _guard_source(output_dir, feature_source)
    names = bundle_names([Path(path) for path in plan["predict"]["bundles"]])
    pending = [index for index, name in enumerate(names) if not (output_dir / name / PREDICTIONS_FILENAME).is_file()]
    for index, name in enumerate(names):
        if index not in pending:
            _guard_done(output_dir, name, targets[index])
    reasons = _unserved(source, [sid for index in pending for sid in targets[index]])
    if any(sid not in reasons for index in pending for sid in targets[index]):
        _check_feature_dim(source, [infos[index] for index in pending])
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(output_dir / PLAN_FILENAME, yaml.safe_dump(plan, sort_keys=False))
    _write_provenance(output_dir, identities, feature_source)
    devices = plan["predict"]["devices"]
    device = "auto" if devices is None else devices[0]
    results: dict[str, Predictions] = {}
    counts: dict[str, int] = {}
    for index, (name, info, ids) in enumerate(zip(names, infos, targets)):
        directory = output_dir / name
        if index not in pending:
            results[name] = Predictions.from_parquet(directory / PREDICTIONS_FILENAME)
            counts[name] = _count_rows(directory / NOT_PREDICTED_FILENAME)
            logger.info("bundle %s: already predicted in %s, skipped", name, directory)
            continue
        not_predicted = {sid: reasons[sid] for sid in ids if sid in reasons}
        predictions = _predict(
            info,
            source,
            [sid for sid in ids if sid not in reasons],
            batch_size=plan["predict"]["batch_size"],
            num_workers=plan["predict"]["num_workers"],
            device=device,
        )
        directory.mkdir(parents=True, exist_ok=True)
        _write_atomically(directory / NOT_PREDICTED_FILENAME, lambda path: _write_not_predicted(not_predicted, path))
        _write_atomically(directory / PREDICTIONS_FILENAME, predictions.to_parquet)
        results[name], counts[name] = predictions, len(not_predicted)
        logger.info(
            "bundle %s: predicted %d of %d sample(s); %d not predicted, listed in %s",
            name,
            len(ids) - len(not_predicted),
            len(ids),
            len(not_predicted),
            directory / NOT_PREDICTED_FILENAME,
        )
    total = sum(counts.values())
    if total:
        listing = ", ".join(f"{name}: {count}" for name, count in counts.items() if count)
        logger.warning(
            "%d sample(s) not predicted (%s); each bundle lists them, with the reason, in its %s under %s",
            total,
            listing,
            NOT_PREDICTED_FILENAME,
            output_dir,
        )
    else:
        logger.info("every sample predicted by every bundle, under %s", output_dir)
    return results


def _work(plan: Mapping[str, Any], *, unit: str) -> tuple[list[list[str]], list[dict[str, Any]] | None]:
    """The ids each bundle predicts, and with ``cohort.fold: bundle`` each bundle's checked
    ``fold`` and ``fold_assignments`` (``None`` otherwise). The ids are sample ids, or
    patient ids for a patient-level bundle."""
    from soma.data import Cohort
    from soma.data.validation import read_manifest_csv, validate_patient_ids, validate_sample_ids

    cohort, bundles = plan["cohort"], plan["predict"]["bundles"]
    frame = read_manifest_csv(cohort["records"])
    validate_sample_ids(frame, what=f"cohort.records {cohort['records']}")
    validate_patient_ids(frame)
    recorded = None
    if cohort["splits"] is None:
        wanted = [[str(sid) for sid in frame["sample_id"]]] * len(bundles)
    else:
        folds = Cohort.from_csv(cohort["records"], cohort["splits"], targets=[], allow_missing_test=True).folds
        if cohort["fold"] != BUNDLE_FOLD:
            if cohort["fold"] >= len(folds):
                raise ValueError(f"cohort.fold is {cohort['fold']}, but {cohort['splits']} has {len(folds)} fold(s)")
            wanted = [list(_subset(folds[cohort["fold"]], cohort["subset"], where=f"fold {cohort['fold']}"))] * len(
                bundles
            )
        else:
            recorded = [_bundle_fold(Path(path), folds, cohort["splits"], samples="samples") for path in bundles]
            wanted = []
            for path, entry in zip(bundles, recorded):
                where = f"fold {entry['fold']} of bundle {path}"
                ids = list(_subset(folds[entry["fold"]], cohort["subset"], where=where))
                if not ids:
                    raise ValueError(
                        f"cohort.subset {cohort['subset']!r} of {where} has no samples in it, so the "
                        "bundle would predict nothing. Predict another subset, or leave the bundle "
                        "out of predict.bundles."
                    )
                wanted.append(ids)
    if unit == PATIENT_UNIT:
        wanted = _patients(frame, wanted, records=cohort["records"])
    return wanted, recorded


def _patients(frame, wanted: list[list[str]], *, records: str) -> list[list[str]]:
    """Each bundle's patients: those of its samples, in order of first appearance."""
    patient_of = (
        dict(zip(frame["sample_id"].astype(str), frame["patient_id"]))
        if "patient_id" in frame.columns
        else {}
    )
    bare = sorted({sid for ids in wanted for sid in ids if not isinstance(patient_of.get(sid), str)})
    if bare:
        raise ValueError(
            f"the bundles predict patients (unit patient), so {records} needs a patient_id for "
            f"every sample to predict; {len(bare)} sample(s) have none: {bare[:20]}"
        )
    return [list(dict.fromkeys(patient_of[sid] for sid in ids)) for ids in wanted]


def _guard_plan(output_dir: Path, plan: Mapping[str, Any]) -> None:
    """Refuse a launch whose plan differs from the one ``output_dir`` was written with,
    but for the keys a relaunch may change; log a changed ``batch_size``."""
    path = output_dir / PLAN_FILENAME
    if not path.is_file():
        return
    saved = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    differing = _differences(_comparable(saved), _comparable(plan))
    if differing:
        raise ValueError(
            f"Refusing to predict into {output_dir}: its {PLAN_FILENAME} differs from the "
            f"current plan (differing keys: {differing}). Use another predict.output_dir, or "
            "the settings it was written with."
        )
    before, now = (saved.get("predict") or {}).get("batch_size"), plan["predict"]["batch_size"]
    if before is not None and before != now:
        logger.info(
            "predict.batch_size changed from %s to %s: the bundles already done in %s keep "
            "their predictions, and the others are predicted with %s",
            before,
            now,
            output_dir,
            now,
        )


def _comparable(plan: Mapping[str, Any]) -> dict[str, Any]:
    payload = {section: dict(values or {}) for section, values in plan.items()}
    for key in RELAUNCH_KEYS:
        payload.get("predict", {}).pop(key, None)
    return payload


def _guard_source(output_dir: Path, feature_source: Mapping[str, Any]) -> None:
    """Refuse a launch whose source is not the one ``output_dir``'s predictions were made
    from, by its identity (:func:`~soma.pipeline.layout.source_identity`): a source that
    reads a soma feature cache is told apart by the cache's record, any other by its type."""
    try:
        saved = json.loads((output_dir / PROVENANCE_FILENAME).read_text(encoding="utf-8"))["feature_source"]
    except (OSError, ValueError, KeyError, TypeError):
        return
    if saved != feature_source:
        raise ValueError(
            f"Refusing to predict into {output_dir}: its predictions were made from another "
            f"feature source ({saved} then, {dict(feature_source)} now). Use another "
            "predict.output_dir."
        )


def _guard_done(output_dir: Path, name: str, ids: Sequence[str]) -> None:
    """Refuse a launch whose cohort gives a bundle already done other ids than its files
    list: the plan names the records and splits by their paths, not their contents. The
    predicted ids, in order, must be ``ids`` without the not-predicted ones, and each
    not-predicted id must be one of ``ids``."""
    import pandas as pd

    def listed(path: Path) -> list[str]:
        return [str(sid) for sid in pd.read_parquet(path, columns=["sample_id"])["sample_id"]] if path.is_file() else []

    predicted = listed(output_dir / name / PREDICTIONS_FILENAME)
    skipped = set(listed(output_dir / name / NOT_PREDICTED_FILENAME))
    if skipped - set(ids) or predicted != [sid for sid in ids if sid not in skipped]:
        raise ValueError(
            f"Refusing to predict into {output_dir}: the predictions of bundle {name} there do "
            f"not list the samples the cohort gives it now, in its order ({len(predicted)} "
            f"predicted and {len(skipped)} not predicted then, {len(ids)} now): the records or "
            "the splits changed since they were written. Use another predict.output_dir."
        )


def _write_provenance(
    output_dir: Path, identities: Sequence[Mapping[str, Any]], feature_source: Mapping[str, Any]
) -> None:
    import hs2p
    import slide2vec
    import torch

    import soma

    provenance = {
        "soma_version": str(soma.__version__),
        "hs2p_version": str(getattr(hs2p, "__version__", None)),
        "slide2vec_version": str(getattr(slide2vec, "__version__", None)),
        "torch_version": str(torch.__version__),
        "bundles": list(identities),
        "feature_source": dict(feature_source),
    }
    atomic_write_text(output_dir / PROVENANCE_FILENAME, json.dumps(provenance, indent=2) + "\n")


def _unserved(source: Any, ids: Sequence[str]) -> dict[str, str]:
    """Why ``source`` serves no features, for each of ``ids`` it does not serve: the reason
    a run gives for the feature manifest's status, else ``not in the source``."""
    from soma.pipeline.build import _feature_statuses, _not_predicted_reason

    served = set(source.sample_ids)
    statuses = _feature_statuses(source) or {}
    reasons: dict[str, str] = {}
    for sid in ids:
        if sid in served or sid in reasons:
            continue
        status = statuses.get(sid)
        reasons[sid] = NOT_IN_SOURCE if status in (None, "success") else _not_predicted_reason(status)
    return reasons


def _check_feature_dim(source: Any, infos: Sequence[Mapping[str, Any]]) -> None:
    """Refuse a source whose features are not as wide as the ones the bundles were trained on."""
    served = int(source.feature_dim)
    for info in infos:
        if info["feature_dim"] is not None and int(info["feature_dim"]) != served:
            raise ValueError(
                f"the source serves features of dimension {served}, but bundle {info['path']} was "
                f"trained on features of dimension {info['feature_dim']}. Give the features "
                "extracted as the bundle's were."
            )


def _predict(info: Mapping[str, Any], source: Any, ids: Sequence[str], *, batch_size, num_workers, device):
    """One bundle's predictions of ``ids``, all of which ``source`` serves."""
    import pandas as pd

    from soma import evaluation
    from soma.data import FlatSetSource
    from soma.learn import learner_for, load, predict_loader
    from soma.models.aggregators import aggregator_registry

    model = load(info["path"]).model
    leaf = info["learner"]
    learner = learner_for(model) if leaf is None else leaf[0](model, **leaf[1])
    in_model = {id(parameter) for parameter in learner.model.parameters()}
    own = [name for name, parameter in learner.named_parameters() if id(parameter) not in in_model]
    if own:
        recorded = f"{type(learner).__module__}.{type(learner).__qualname__}"
        raise ValueError(
            f"bundle {info['path']} was trained with the learner {recorded}, which has parameters "
            f"of its own outside its model ({', '.join(own)}). The bundle holds the model's "
            "weights alone, so it cannot reproduce the predictions of this learner. Predict with "
            "the fitted learner itself: soma.predict(learner, loader). Or restore the learner's "
            "own state before you predict."
        )
    loader: Any = ()
    if ids:
        hipt = aggregator_registry.resolve("hipt")
        if source.rank == 3 and not isinstance(getattr(model, "aggregator", None), hipt):
            # As in a run: only HIPT reads a hierarchical source grouped; any other
            # aggregator reads each sample's tiles as one flat bag.
            source = FlatSetSource(source)
        loader = predict_loader(
            source,
            pd.DataFrame({"sample_id": list(ids)}),
            head=learner.head,
            batch_size=batch_size,
            num_workers=num_workers,
        )
    return evaluation.predict(learner, loader, device=device)


def _write_not_predicted(not_predicted: Mapping[str, str], path: Path) -> None:
    from soma.pipeline.folds import _write_not_predicted as write

    write(dict(not_predicted), path)


def _write_atomically(path: Path, write: Callable[[Path], Any]) -> None:
    """``write(staging)``, then the staging file renamed to ``path``: a reader never sees
    a partial file."""
    staging = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    write(staging)
    os.replace(staging, path)


def _count_rows(path: Path) -> int:
    import pyarrow.parquet as pq

    return int(pq.read_metadata(path).num_rows) if path.is_file() else 0
