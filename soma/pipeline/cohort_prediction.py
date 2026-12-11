"""``soma.predict_cohort``: set-shape bundles predict a cohort, one predictions parquet each.

The set-shape counterpart of :func:`soma.predict_slides`, for the bundles a run trains on
vectors, bags of tiles or patients. It takes one keyword per key of a prediction config::

    predict:
      output_dir: predictions/tcga-test
      bundles: runs/tcga/            # a run directory or a list of bundles
      batch_size: 1
      num_workers: 0
      devices: [0]                   # one device
      on_dtype_mismatch: error       # or warn
    cohort:
      records: dataset.csv
      splits: splits.csv             # optional
      subset: test
      fold: bundle                   # or a fold number
    features:                        # the features.cache and features.execution schemas
      cache: {root_dir: cache/}
      execution: {batch_size: 256, num_workers_per_gpu: 8}
    extraction:                      # tiling.backend only: the slide reader
      tiling: {backend: openslide}

The features are rebuilt from the feature recipe the bundles record (encoder, extraction,
spacing policy and precision) through soma's feature cache, as a run extracts them, or
come from ``source=``, a set source over the cohort's samples (Python only). Either way,
their identity is checked against the one each bundle records before it predicts. It
writes::

    <output_dir>/
      plan.yaml                 # the resolved call, written first
      provenance.json           # versions, bundle identities and the source's identity
      extraction/               # the extraction's record (tiling, features manifest)
      <bundle>/
        predictions.parquet     # one row per predicted sample, the format a run writes
        not_predicted.parquet   # sample_id and reason; written even when empty

``plan.yaml`` spells out the recipe read from the bundles (``features`` and
``extraction``), every path absolute; ``soma predict <output_dir>/plan.yaml`` replays or
resumes it. A bundle is done when its ``predictions.parquet`` exists. It is written
atomically, after ``not_predicted.parquet``, so a relaunch skips the bundles already done
and predicts the others; the extraction resumes through the cache. Once
``provenance.json`` is written (just before the first bundle predicts), a relaunch may
change ``devices``, ``num_workers``, ``batch_size``, ``on_dtype_mismatch`` and
``features.execution`` but its precision; any other change is refused.
"""

from __future__ import annotations

import copy
import importlib
import json
import logging
import os
import shutil
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from soma._internal.atomic_io import atomic_write_text
from soma._internal.main_module import launch_name
from soma.config import plain
from soma.extract.preprocessing import ARCHIVE_SETTINGS, SAM2_PATH_KEYS
from soma.pipeline.slide_prediction import (
    BUNDLE_FOLD,
    COHORT_KEYS,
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
    from soma.data import ImageManifest
    from soma.evaluation import Predictions

logger = logging.getLogger(__name__)

__all__ = ["cohort_prediction_kwargs", "predict_cohort"]

PREDICTIONS_FILENAME = "predictions.parquet"
NOT_PREDICTED_FILENAME = "not_predicted.parquet"
#: Where the extraction of a rebuilt source writes its record, under ``output_dir``.
EXTRACTION_DIRNAME = "extraction"
#: Why a sample has no prediction when the source does not serve it and has no feature
#: manifest row that says why.
NOT_IN_SOURCE = "not in the source"
#: Plan keys a relaunch may change. The bundles already done keep their predictions; a
#: relaunch checks the features of the others under its own ``on_dtype_mismatch``.
RELAUNCH_KEYS = ("devices", "num_workers", "batch_size", "on_dtype_mismatch")
#: The ``predict`` keys of a set-shape prediction config.
PREDICT_KEYS = ("output_dir", "bundles", "batch_size", "num_workers", "devices", "on_dtype_mismatch")
#: What ``predict.on_dtype_mismatch`` does with features stored at another dtype than the
#: ones a bundle was trained on: refuse them, or predict from them with a warning.
DTYPE_MISMATCH_POLICIES = ("error", "warn")
#: The fields of a feature source's identity that differ, from a bundle's, when its
#: features are stored at another dtype: the cache key hashes the dtype, and slide2vec's
#: identity block records it.
DTYPE_FIELDS = ("dtype", "feature_identity.feature_dtype")
#: The ``predict`` keys of whole-slide prediction, each with its default: a set-shape
#: config may hold them at their default only, and each other value is refused.
WHOLE_SLIDE_KEYS = {
    "ensemble": False,
    "stitch": "pick_one",
    "restrict_to_mask": False,
    "probabilities": None,
    "split": "slides",
}
#: The ``features`` keys a prediction sets. The bundles decide the others.
FEATURES_KEYS = ("cache", "execution")
#: The keys of the bundles' feature recipe that ``features`` may repeat, at the bundles'
#: values only: ``plan.yaml`` spells them out, and replays.
RECIPE_KEYS = ("encoder", "spacing_policy", "supplied_coordinates")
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
    source: Any = None,
    splits: str | Path | None = None,
    subset: str | None = None,
    fold: int | str | None = None,
    batch_size: int = 1,
    num_workers: int = 0,
    devices: Sequence[str | int] | None = None,
    features: Mapping[str, Any] | None = None,
    extraction: Mapping[str, Any] | None = None,
    on_dtype_mismatch: str = "error",
    check_features: bool = True,
) -> dict[str, Predictions]:
    """Predict a cohort with set-shape bundles, one predictions parquet per bundle.

    Use it for the bundles a run trains on vectors, bags of tiles or patients. For a
    segmentation or detection bundle, use :func:`soma.predict_slides`.

    Without ``source``, the features are rebuilt as the bundles' were: each bundle records
    the feature recipe of its run (encoder, extraction, spacing policy and precision), and
    :func:`soma.extract` extracts the samples to predict with it, through soma's feature
    cache. All bundles must record the same recipe. With the cache root of the run, the
    features it extracted are reused, and nothing is extracted again. ``features`` sets
    the cache and the execution of the extraction, ``extraction`` the slide reader. A
    bundle that records no recipe (its run was handed its features, it was saved with
    :func:`soma.save`, or an older soma wrote it) is refused: give its features as
    ``source``. So is a recipe that an older soma wrote with ``read_tiles_from`` or
    ``read_coordinates_from``, which soma refuses now. A recipe that an older soma wrote
    with a relative SAM2 path is read from the working directory, with a warning that
    names the path. The model pass runs on one device.

    Args:
        output_dir: Where to write the predictions. It is created if needed.
        bundles: Bundle directories, or one run directory: then its ``bundle/``, or each
            ``fold_<k>/bundle/`` in fold order. Every bundle must be set-shape. All must
            have one unit (such as slide or patient) and one feature dimension.
        records: A CSV with a ``sample_id`` column. No target column is read. A
            patient-level bundle also needs ``patient_id``. To rebuild the features, the
            rows to predict also need ``image_path``, as in a run's records, and the other
            columns the bundles' extraction read: ``mask_path`` when its segmentation is
            ``precomputed_mask`` or its masks are an annotation vocabulary (else the masks
            are not read, with a warning), ``coordinates_path`` when the run was given each
            slide's tiles.
        source: The features of the samples, extracted as the bundles' were, such as
            ``soma.data.CachedSetSource("runs/.../features")``. Then ``features`` and
            ``extraction`` are refused.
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
        features: The ``cache`` (:class:`~soma.config.CacheOptions`) and ``execution``
            (``slide2vec.ExecutionOptions``) of the extraction, as in a run config's
            ``features`` section. The cache root defaults to ``<output_dir>/cache``: set
            it to the run's to reuse its features. ``execution.precision`` is the
            bundles': it changes the features. Every other key is the bundles' to decide,
            and is refused unless it holds the value they record.
        extraction: ``{"tiling": {"backend": ...}}``: the hs2p reader of the slides, when
            not the one the bundles were trained with (a warning says so). Every other
            key is the bundles' to decide, and is refused unless it holds the value they
            record.
        on_dtype_mismatch: ``"error"`` or ``"warn"``: what features stored at another
            dtype than a bundle's do (see below).
        check_features: ``False`` skips the feature check (see below). A prediction
            config has no such key.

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

    Before a bundle predicts, the features are checked: the identity of the source, read
    from the record of its feature cache, must be the one the bundle's ``provenance.json``
    records as ``feature_source``. The cache key, the
    artifact kind, the encoder name, the feature type, the dtype and slide2vec's feature
    identity block are compared; the slide2vec version that last verified the block is
    not. A difference is refused, and the message lists each differing field as recorded
    and current. With ``on_dtype_mismatch="warn"``, features stored at another dtype are
    predicted from, with a warning, when all that differs follows from the dtype (the
    dtype, slide2vec's ``feature_dtype`` and the cache key, which hashes the dtype). A
    source with no identity (it reads no soma feature cache) is refused for a bundle that
    records one. A bundle that records none (saved with :func:`soma.save`, or its run read
    features outside a soma cache) is not checked, and one warning names such bundles. A
    rebuilt source is checked once it is extracted: ``features.cache.dtype`` and the slide
    reader (``extraction.tiling.backend``) change the cache key, so another value than the
    run's is refused, the dtype unless ``on_dtype_mismatch="warn"``.

    A relaunch into the same ``output_dir`` skips the bundles whose
    ``predictions.parquet`` exists, and returns their predictions as written. When every
    bundle is done, nothing is extracted.

    Raises:
        ValueError: For a grid bundle, bundles of different units or feature
            dimensions, more than one device, a learner that cannot be rebuilt, a fold
            that does not match ``splits``, an ``output_dir`` that is a bundle directory, or
            an ``output_dir`` written with another plan, other bundles, another feature
            source or other samples, and features that are not the ones a bundle was
            trained on (the feature check). Without ``source``: a bundle that records no
            feature recipe, one without its precision or one that reads tile archives
            (an older soma wrote it), bundles that record different ones, a ``features``
            or ``extraction`` key the bundles decide, set to another value than theirs, an
            ``extraction`` that sets ``read_tiles_from`` or ``read_coordinates_from``, and
            records that do not give what the recipe reads (``mask_path``,
            ``coordinates_path``).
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
        on_dtype_mismatch=on_dtype_mismatch,
        rebuild=source is None,
        features=features,
        extraction=extraction,
    )
    return _run(plan, infos, source, check_features=check_features)


def cohort_prediction_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """The :func:`predict_cohort` keywords of a parsed prediction config of set-shape
    bundles (or of its ``plan.yaml``): its ``predict`` and ``cohort`` keys, ``features``
    and ``extraction``. A config has no ``source``: the features are rebuilt from the
    bundles' recipe.

    The whole-slide keys of ``predict`` (``ensemble``, ``stitch``, ``restrict_to_mask``,
    ``probabilities``, ``split``) are accepted at their default and dropped. Raises ``ValueError`` for another
    value of one, an unknown section or key (``predict.check_features`` included: skipping
    the feature check is for Python only), or a missing ``predict.output_dir``,
    ``predict.bundles`` or ``cohort.records``.
    """
    if not isinstance(config, Mapping):
        raise ValueError(f"a prediction config is a mapping of sections, got {type(config).__name__}")
    unknown = sorted(set(config) - {"predict", "cohort", "features", "extraction"})
    if unknown:
        raise ValueError(
            f"a prediction config of set-shape bundles has no section(s) {unknown}; its sections are "
            "predict, cohort, features, extraction"
        )
    sections = {}
    for name in ("predict", "cohort"):
        section = config.get(name) or {}
        if not isinstance(section, Mapping):
            raise ValueError(f"{name} must be a mapping, got {type(section).__name__}")
        sections[name] = dict(section)
    for key, default in WHOLE_SLIDE_KEYS.items():
        if key in sections["predict"] and sections["predict"].pop(key) != default:
            raise ValueError(_WHOLE_SLIDE_REFUSALS[key])
    if "check_features" in sections["predict"]:
        raise ValueError(
            "predict.check_features is refused: a prediction config always checks that the "
            "features are the ones the bundles were trained on. Skipping the check is for Python "
            "only: soma.predict_cohort(..., check_features=False)."
        )
    kwargs: dict[str, Any] = {}
    for name, keys in (("predict", PREDICT_KEYS), ("cohort", COHORT_KEYS)):
        extra = sorted(set(sections[name]) - set(keys))
        if extra:
            raise ValueError(f"{name} has no key(s) {extra} for set-shape bundles; its keys are {list(keys)}")
        kwargs.update(sections[name])
    kwargs["features"] = config.get("features")
    kwargs["extraction"] = config.get("extraction")
    for required, section in (("output_dir", "predict"), ("bundles", "predict"), ("records", "cohort")):
        if kwargs.get(required) is None:
            raise ValueError(f"{section}.{required} is required")
    return kwargs


#: Why each whole-slide ``predict`` key is refused, at another value than its default, for
#: set-shape bundles.
_WHOLE_SLIDE_REFUSALS = {
    "ensemble": (
        "predict.ensemble: true is refused for set-shape bundles: soma predict does not "
        "average their predictions. Set predict.ensemble: false, and each bundle writes its "
        "own predictions.parquet."
    ),
    "stitch": (
        "predict.stitch combines the tiles of a whole-slide label map, which set-shape "
        "bundles do not write: they predict one row per sample. Remove predict.stitch."
    ),
    "restrict_to_mask": (
        "predict.restrict_to_mask applies to the label maps of segmentation bundles; "
        "set-shape bundles predict one row per sample. Remove predict.restrict_to_mask."
    ),
    "probabilities": (
        "predict.probabilities writes the probability maps of segmentation bundles beside "
        "their label maps; set-shape bundles predict one row per sample. Remove "
        "predict.probabilities."
    ),
    "split": (
        "predict.split deals the tiles of one slide across devices, for segmentation and "
        "detection bundles; set-shape bundles predict on one device. Remove predict.split."
    ),
}


# --- the plan --------------------------------------------------------------------------- #


def _resolve(
    *,
    output_dir,
    bundles,
    records,
    splits,
    subset,
    fold,
    batch_size,
    num_workers,
    devices,
    on_dtype_mismatch,
    rebuild,
    features,
    extraction,
):
    """The plan (every value resolved, written as ``plan.yaml``) and what each bundle
    needs to predict. With ``rebuild`` (no source), the plan also holds the features and
    the extraction the samples are extracted with."""
    if not rebuild:
        given = [name for name, value in (("features", features), ("extraction", extraction)) if value is not None]
        if given:
            raise ValueError(
                f"{' and '.join(given)} set how the features are rebuilt from the bundles' recipe, "
                "but a source is given, which serves them ready: give one or the other."
            )
    for name, value, minimum in (("batch_size", batch_size, 1), ("num_workers", num_workers, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"predict.{name} must be an integer >= {minimum}, got {value!r}")
    if on_dtype_mismatch not in DTYPE_MISMATCH_POLICIES:
        raise ValueError(
            f"predict.on_dtype_mismatch must be one of {list(DTYPE_MISMATCH_POLICIES)}, got {on_dtype_mismatch!r}"
        )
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
            "on_dtype_mismatch": on_dtype_mismatch,
        },
        "cohort": _cohort(records, splits, subset, fold, samples="samples"),
    }
    if rebuild:
        output = Path(plan["predict"]["output_dir"])
        plan["features"], plan["extraction"] = _feature_plan(_recipe(infos), features, extraction, output_dir=output)
    return plan, infos


def _recipe(infos: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The one feature recipe the bundles record."""
    bare = [info["path"] for info in infos if info["recipe"] is None]
    if bare:
        raise ValueError(
            f"bundle(s) {bare} record no feature recipe (no features in preprocessing.json): their "
            "run was handed its features, they were saved with soma.save, or an older soma wrote "
            "them. soma predict cannot rebuild their features. Predict them in Python with "
            "soma.predict_cohort(..., source=...), the features extracted as theirs were."
        )
    older = [
        info["path"]
        for info in infos
        if not isinstance(info["recipe"].get("execution"), Mapping) or "precision" not in info["recipe"]["execution"]
    ]
    if older:
        raise ValueError(
            f"bundle(s) {older} record a feature recipe without its precision "
            "(features.execution.precision): an older soma wrote them, and the precision is part "
            "of the feature cache key, so soma predict cannot rebuild their features. Retrain them "
            "with this soma, or predict them in Python with soma.predict_cohort(..., source=...), "
            "the features extracted as theirs were."
        )
    archived: dict[str, list[str]] = {}
    for info in infos:
        extraction = info["recipe"].get("extraction") or {}
        names = [name for name in ARCHIVE_SETTINGS if extraction.get(name)]
        if names:
            archived[info["path"]] = names
    if archived:
        settings = " and ".join(sorted({name for names in archived.values() for name in names}))
        raise ValueError(
            f"bundle(s) {list(archived)} record a feature recipe whose extraction sets {settings}: an "
            "older soma wrote them, and read the tiles or tile coordinates that another extraction "
            "stored in archives, without a check. soma reads no such archives now, so soma predict "
            "cannot rebuild their features. Predict them in Python with "
            "soma.predict_cohort(..., source=...), the features extracted as theirs were."
        )
    first = infos[0]["recipe"]
    differing = sorted({key for info in infos[1:] for key in _differences(first, info["recipe"])})
    if differing:
        listing = "; ".join(info["path"] for info in infos)
        raise ValueError(
            "the bundles of one prediction must record one feature recipe, but theirs differ in "
            f"{', '.join(f'features.{key}' for key in differing)} ({listing}). Predict the bundles "
            "of each recipe in a call of their own."
        )
    segmentation = (first.get("extraction") or {}).get("segmentation") or {}
    relative = {
        key: segmentation[key]
        for key in SAM2_PATH_KEYS
        if segmentation.get(key) is not None and not Path(segmentation[key]).expanduser().is_absolute()
    }
    if relative:
        named = " and ".join(f"extraction.segmentation.{key} as {str(path)!r}" for key, path in relative.items())
        paths = "This path is" if len(relative) == 1 else "These paths are"
        warnings.warn(
            f"bundle(s) {[info['path'] for info in infos]} were saved by an older soma, which recorded "
            f"{named}, relative to the directory it was launched from. {paths} read from the launch "
            f"directory, {str(Path.cwd())!r}. soma now keys features with the absolute path, so the "
            "run's cached features are not reused, and the feature check refuses the new features for "
            "a bundle that records the identity of its run's features.",
            stacklevel=4,
        )
    return dict(first)


def _feature_plan(
    recipe: Mapping[str, Any], given: Mapping[str, Any] | None, extraction: Any, *, output_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The plan's ``features`` (the recipe's encoder, spacing policy, supplied coordinates
    and precision, with the config's cache and execution) and ``extraction`` (the recipe's,
    with the config's slide reader)."""
    from soma.config import FeaturesConfig, hydrate
    from soma.models.encoders import EncoderLeaf

    given = copy.deepcopy(plain(given)) if given is not None else {}
    if not isinstance(given, dict):
        raise ValueError(f"features must be a mapping, got {type(given).__name__}")
    unknown = sorted(set(given) - {*FEATURES_KEYS, *RECIPE_KEYS})
    if unknown:
        raise ValueError(
            f"features sets {', '.join(f'features.{key}' for key in unknown)}, which the bundles decide: "
            "the cohort's features are extracted with the recipe they record. The features section "
            "takes cache and execution only (the slide reader is extraction.tiling.backend): remove "
            f"{', '.join(f'features.{key}' for key in unknown)}."
        )
    canonical = {"encoder": lambda value: plain(EncoderLeaf.of(value))}
    for key in RECIPE_KEYS:
        same = canonical.get(key, lambda value: value)
        if key in given and same(given[key]) != same(recipe.get(key)):
            raise ValueError(
                f"features.{key} is {given[key]!r}, but the bundles decide it: they record "
                f"{recipe.get(key)!r}. Remove features.{key} from the config."
            )
    for key, example in (("cache", "{root_dir: cache/}"), ("execution", "{batch_size: 256}")):
        if given.get(key) is not None and not isinstance(given[key], Mapping):
            hint = " To extract without a cache, set features.cache.enabled: false." if key == "cache" else ""
            raise ValueError(
                f"features.{key} is {given[key]!r}, not a mapping: give its settings, such as {example}.{hint}"
            )
    execution = dict(given.get("execution") or {})
    # The run's precision, None when it left it unset: then each encoder runs at its own
    # recommendation, the tile encoder of a slide encoder included, as in the run.
    precision = recipe["execution"]["precision"]
    if execution.get("precision") is not None and str(execution["precision"]) != str(precision):
        computed = (
            f"at {precision!r}"
            if precision is not None
            else "at each encoder's recommended precision (their run left features.execution.precision unset)"
        )
        raise ValueError(
            f"features.execution.precision is {execution['precision']!r}, but the bundles decide it: their "
            f"features were computed {computed}, and the precision is part of the feature cache "
            "key. Remove features.execution.precision from the config."
        )
    execution["precision"] = precision
    cache = dict(given.get("cache") or {})
    root = cache.get("root_dir")
    cache["root_dir"] = str(output_dir / "cache" if root is None else _absolute(root))
    hydrated = hydrate(
        FeaturesConfig,
        {
            "encoder": recipe["encoder"],
            "extraction": _extraction(recipe["extraction"], extraction),
            "spacing_policy": recipe["spacing_policy"],
            "execution": execution,
            "cache": cache,
        },
        "features",
    )
    features = {
        "encoder": plain(hydrated.encoder),
        "spacing_policy": hydrated.spacing_policy,
        "supplied_coordinates": bool(recipe["supplied_coordinates"]),
        "execution": plain(hydrated.execution),
        "cache": plain(hydrated.cache),
    }
    return features, plain(hydrated.extraction)


def _extraction(recorded: Mapping[str, Any], given: Any) -> dict[str, Any]:
    """The recipe's extraction, read with ``given``'s slide reader (``tiling.backend``)
    when it names one. Any other key of ``given`` must hold the recipe's value."""
    import slide2vec

    from soma.config import hydrate
    from soma.extract.preprocessing import held_extraction, without_requested_backends

    data = copy.deepcopy(plain(given)) if given is not None else {}
    if not isinstance(data, dict):
        raise ValueError(f"extraction must be a mapping, got {type(given).__name__}")
    reader = None
    if isinstance(data.get("tiling"), Mapping):
        # hs2p's record of the readers, which a saved plan.yaml holds, is not a setting.
        tiling = without_requested_backends(data["tiling"])
        reader = tiling.pop("backend", None)
        if tiling:
            data["tiling"] = tiling
        else:
            del data["tiling"]
    # Both are held as a config would be: an older recipe's relative SAM2 paths are read from
    # the launch directory, as the plan.yaml that replays this prediction holds them.
    asked = plain(held_extraction(hydrate(slide2vec.PreprocessingConfig, _overlay(recorded, data), "extraction")))
    expected = plain(held_extraction(hydrate(slide2vec.PreprocessingConfig, dict(recorded), "extraction")))
    differing = _differences(expected, asked)
    if differing:
        named = ", ".join(f"extraction.{key}" for key in differing)
        raise ValueError(
            f"extraction sets {named} to another value than the bundles' feature recipe: the bundles "
            "decide how the cohort's slides are tiled. Only extraction.tiling.backend, the slide "
            f"reader, can be set. Remove {named}."
        )
    tiling = expected.get("tiling")
    if reader is None or (tiling is not None and reader == tiling["backend"]):
        return expected
    if tiling is None:
        raise ValueError(
            "extraction.tiling.backend names the reader of whole slides, but the bundles were "
            "trained on images read whole, without tiling. Remove extraction.tiling.backend."
        )
    warnings.warn(
        f"extraction.tiling.backend is {reader!r}, but the bundles' features were extracted from "
        f"slides read with {tiling['backend']!r}. The slides are read with {reader!r}, which may "
        "decode their pixels differently than in training.",
        stacklevel=4,
    )
    return plain(hydrate(slide2vec.PreprocessingConfig, {**expected, "tiling": {**tiling, "backend": reader}}))


def _overlay(base: Any, top: Any) -> Any:
    """``top`` laid over ``base``: mappings merged key by key, any other value replaced."""
    if isinstance(base, Mapping) and isinstance(top, Mapping):
        return {**base, **{key: _overlay(base.get(key), value) for key, value in top.items()}}
    return top


def _bundle_info(path: Path) -> dict[str, Any]:
    """What predicting with a bundle needs, read from its ``model.json`` and
    ``preprocessing.json`` without loading its weights."""
    from soma.learn.bundle import MODEL, PREPROCESSING, PROVENANCE, read_learner_record

    model = json.loads((path / MODEL).read_text(encoding="utf-8"))
    preprocessing, provenance = (
        json.loads((path / name).read_text(encoding="utf-8")) if (path / name).is_file() else {}
        for name in (PREPROCESSING, PROVENANCE)
    )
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
        # The run's feature recipe; None when the run was handed its features, or the
        # bundle was saved by hand.
        "recipe": preprocessing.get("features"),
        # The identity of the features the run was trained on
        # (soma.pipeline.layout.source_identity); its type alone when they were not read
        # from a soma feature cache, None when the bundle was saved by hand.
        "feature_source": provenance.get("feature_source"),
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


def _run(
    plan: dict[str, Any], infos: Sequence[Mapping[str, Any]], source: Any, *, check_features: bool = True
) -> dict[str, Predictions]:
    """Predict with each bundle not done yet, from ``source`` or, when it is ``None``, from
    the features the plan's recipe extracts (only those of the bundles not done)."""
    from soma.evaluation import Predictions

    output_dir = Path(plan["predict"]["output_dir"])
    unit = infos[0]["unit"]
    targets, folds = _work(plan, unit=unit)
    _guard_not_a_bundle(output_dir)
    replaced = _guard_plan(output_dir, plan)
    identities = _identities(plan)
    if folds is not None:
        identities = [{**identity, **fold} for identity, fold in zip(identities, folds)]
    _guard_bundles(output_dir, identities)
    names = bundle_names([Path(path) for path in plan["predict"]["bundles"]])
    pending = [index for index, name in enumerate(names) if not (output_dir / name / PREDICTIONS_FILENAME).is_file()]
    for index, name in enumerate(names):
        if index not in pending:
            _guard_done(output_dir, name, targets[index])
    wanted = list(dict.fromkeys(sid for index in pending for sid in targets[index]))
    pending_infos = [infos[index] for index in pending]
    if source is None:
        images = _images(plan, wanted, unit=unit) if wanted else None
    else:
        feature_source, reasons = _check_source(output_dir, source, wanted, plan, pending_infos, check=check_features)
    output_dir.mkdir(parents=True, exist_ok=True)
    if source is None and images is not None and replaced:
        # Before the new plan is written: a launch that stops before then leaves a plan
        # that still differs, so the next launch deletes them again.
        _delete_stopped_extraction(output_dir)
    atomic_write_text(output_dir / PLAN_FILENAME, yaml.safe_dump(plan, sort_keys=False))
    if source is None and images is not None:
        source = _extract(plan, images, unit=unit)
        feature_source, reasons = _check_source(output_dir, source, wanted, plan, pending_infos, check=check_features)
    elif source is None:
        # No sample to predict (every bundle is done): nothing is extracted, and the
        # source is the one the bundles were predicted from.
        feature_source, reasons = _saved_source(output_dir), {}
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


def _delete_stopped_extraction(output_dir: Path) -> None:
    """Delete the tiling and the features a stopped launch of a replaced plan wrote under
    ``output_dir``: they belong to other features under the same ids, and an uncached
    extraction resumes from its tiles. Raises ``ValueError``, before deleting anything,
    when either holds a cache entry (a ``cache_metadata.json`` at any depth): a cache root
    is there."""
    from soma.extract.cache import CACHE_METADATA_NAME

    directories = [output_dir / EXTRACTION_DIRNAME / work for work in ("tiling", "features")]
    for directory in directories:
        if next(directory.rglob(CACHE_METADATA_NAME), None) is not None:
            raise ValueError(
                f"{directory} holds cache entries (a {CACHE_METADATA_NAME} under it). This launch "
                f"replaces the plan of a launch that stopped before predicting, so soma deletes the "
                f"tiling and the features that launch wrote there, and would delete these cache "
                f"entries with them. Choose another predict.output_dir or features.cache.root_dir."
            )
    for directory in directories:
        if directory.exists():
            shutil.rmtree(directory)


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


def _guard_plan(output_dir: Path, plan: Mapping[str, Any]) -> bool:
    """Refuse a launch whose plan differs from the one ``output_dir`` was written with,
    but for the keys a relaunch may change; log a changed ``batch_size``. A plan nothing
    was predicted from (no ``provenance.json``: the launch stopped before its first bundle,
    such as at the feature check) binds nothing, and is replaced. Whether it is replaced
    by one that differs: then the features its launch extracted into ``output_dir`` are
    not this launch's."""
    path = output_dir / PLAN_FILENAME
    if not path.is_file():
        return False
    saved = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    differing = _differences(_comparable(saved), _comparable(plan))
    if not (output_dir / PROVENANCE_FILENAME).is_file():
        return bool(differing)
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
    return False


def _comparable(plan: Mapping[str, Any]) -> dict[str, Any]:
    payload = {section: dict(values or {}) for section, values in plan.items()}
    for key in RELAUNCH_KEYS:
        payload.get("predict", {}).pop(key, None)
    execution = payload.get("features", {}).get("execution")
    if isinstance(execution, Mapping):
        # How the extraction runs; of its settings, only the precision changes the features.
        payload["features"]["execution"] = {"precision": execution.get("precision")}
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


def _check_source(
    output_dir: Path,
    source: Any,
    ids: Sequence[str],
    plan: Mapping[str, Any],
    infos: Sequence[Mapping[str, Any]],
    *,
    check: bool,
) -> tuple[dict[str, Any], dict[str, str]]:
    """The identity of ``source``, once it is the one ``output_dir``'s predictions were made
    from, and why it serves no features for each of ``ids`` it does not serve. A source
    that serves any of ``ids`` must serve features as wide as the bundles of ``infos``
    (those to predict) were trained on and, with ``check``, the features they were trained
    on (:func:`_check_features`). So must a source given as ``source=`` that serves none.
    One rebuilt from the bundles' recipe that serves none (no sample to predict has tiles)
    is not checked: it was extracted under the bundles' cache key, and nothing was encoded
    whose identity could differ from theirs."""
    from soma.pipeline.layout import feature_cache_record, source_identity

    feature_source = source_identity(source)
    _guard_source(output_dir, feature_source)
    reasons = _unserved(source, ids)
    serves = any(sid not in reasons for sid in ids)
    if serves:
        _check_feature_dim(source, infos)
    if check and infos and (serves or "features" not in plan):
        _check_features(infos, feature_source, feature_cache_record(source), plan)
    return feature_source, reasons


def _check_features(
    infos: Sequence[Mapping[str, Any]],
    feature_source: Mapping[str, Any],
    record: Mapping[str, Any] | None,
    plan: Mapping[str, Any],
) -> None:
    """Refuse a source whose features are not the ones each bundle was trained on: the
    fields of :func:`~soma.pipeline.layout.feature_source_differences`, recorded in the
    bundle's ``provenance.json`` and read from the source's feature cache (``record``).

    Under ``predict.on_dtype_mismatch: warn``, features stored at another dtype are
    predicted from with a warning, when all that differs follows from the dtype: the
    dtype, slide2vec's ``feature_dtype`` and the cache key, when the source's cache rebuilds
    the bundle's key at the bundle's dtype. A bundle that records no identity of its
    features is not compared, and one warning names such bundles. A source with no
    identity is refused for a bundle that records one."""
    from soma.pipeline.layout import feature_source_differences, records_features

    rebuilt = "features" in plan
    recorded = [info for info in infos if records_features(info["feature_source"])]
    bare = [info["path"] for info in infos if not records_features(info["feature_source"])]
    if recorded and not records_features(feature_source):
        keys = list(dict.fromkeys(repr(info["feature_source"].get("cache_key")) for info in recorded))
        how = (
            "they were extracted without the feature cache (features.cache.enabled: false). Extract "
            "them through the cache"
            if rebuilt
            else "they were not read from a soma feature cache. Give them through the cache, such as "
            "soma.data.CachedSetSource over the run's features directory or a cache entry"
        )
        raise ValueError(
            f"Refusing to predict: bundle(s) {[info['path'] for info in recorded]} record the identity "
            f"of the features they were trained on (cache_key {', '.join(keys)}), but the source records "
            f"none ({feature_source.get('type')}): {how}, or skip the check in Python with "
            "soma.predict_cohort(..., check_features=False)."
        )
    refused: dict[str, list[str]] = {}
    relaxed: dict[tuple[Any, Any], list[str]] = {}
    hints: list[str] = []
    for info in recorded:
        trained_on = info["feature_source"]
        differing = feature_source_differences(trained_on, feature_source)
        fields = {field for field, _, _ in differing}
        stored = (trained_on.get("dtype"), feature_source.get("dtype"))
        if "dtype" in fields and fields <= {*DTYPE_FIELDS, "cache_key"} and _keyed_by_dtype(trained_on, record, fields):
            if plan["predict"]["on_dtype_mismatch"] == "warn":
                relaxed.setdefault(stored, []).append(info["path"])
                continue
            fix = f"set features.cache.dtype: {stored[0]} to extract them as the bundles' were, or " if rebuilt else ""
            hints.append(
                f"The features are stored as {stored[1]!r} and the bundles' were stored as {stored[0]!r}: "
                f"{fix}set predict.on_dtype_mismatch: warn to predict from them as they are."
            )
        if "cache_key" in fields and rebuilt:
            hints.append(_reader_hint(info, plan))
        if differing:
            details = "; ".join(f"{field} (recorded {old!r}, current {new!r})" for field, old, new in differing)
            refused.setdefault(details, []).append(info["path"])
    if refused:
        listing = " ".join(
            f"The source's features are not the ones bundle(s) {paths} were trained on: they differ in {details}."
            for details, paths in refused.items()
        )
        ways = " ".join(dict.fromkeys(hint for hint in hints if hint))
        raise ValueError(
            f"Refusing to predict. {listing} {ways + ' ' if ways else ''}Give the features extracted as "
            "the bundles' were, or skip the check in Python with soma.predict_cohort(..., check_features=False)."
        )
    for (trained, current), paths in relaxed.items():
        warnings.warn(
            f"The source's features are stored as {current!r}, but bundle(s) {paths} were trained on "
            f"features stored as {trained!r} (predict.on_dtype_mismatch: warn). Their values differ from "
            "the bundles' by the rounding of the other dtype.",
            stacklevel=5,
        )
    if bare:
        warnings.warn(
            f"bundle(s) {bare} record no identity of the features they were trained on: they were "
            "saved with soma.save, or their run read features outside a soma feature cache. soma "
            "cannot check that the source's features are theirs, and predicts from them as they are.",
            stacklevel=5,
        )


def _keyed_by_dtype(trained_on: Mapping[str, Any], record: Mapping[str, Any] | None, fields: set[str]) -> bool:
    """Whether the source's cache key is the bundle's but for the dtype it hashes: the
    source's cache record rebuilds the bundle's key at the bundle's dtype."""
    from soma.extract.cache.keys import cache_key_at_dtype

    if "cache_key" not in fields:
        return True
    return record is not None and cache_key_at_dtype(dict(record), trained_on["dtype"]) == trained_on["cache_key"]


def _reader_hint(info: Mapping[str, Any], plan: Mapping[str, Any]) -> str:
    """Why a rebuilt source's cache key differs when its slides were read with another
    reader than the bundle's run; empty otherwise."""
    tiling = (info["recipe"].get("extraction") or {}).get("tiling") or {}
    reader = (plan["extraction"].get("tiling") or {}).get("backend")
    if not tiling or reader == tiling.get("backend"):
        return ""
    return (
        f"The slides were read with {reader!r} and the bundles' with {tiling.get('backend')!r}: the slide "
        "reader is part of the cache key. Remove extraction.tiling.backend to read them as the bundles' were."
    )


def _saved_source(output_dir: Path) -> dict[str, Any] | None:
    """The feature source ``output_dir``'s ``provenance.json`` records, if any."""
    try:
        return json.loads((output_dir / PROVENANCE_FILENAME).read_text(encoding="utf-8"))["feature_source"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _images(plan: Mapping[str, Any], ids: Sequence[str], *, unit: str) -> ImageManifest:
    """The rows of ``cohort.records`` the features of ``ids`` are extracted from (the
    slides of each patient, for a patient-level bundle), once they give what the bundles'
    recipe read: each slide's tile coordinates when the run was given them, else none, and
    each slide's mask when the recipe's segmentation is ``precomputed_mask`` or its masks
    are an annotation vocabulary (each ``mask_path`` is then the annotation raster). Else
    :func:`soma.extract` reads no mask, so a ``mask_path`` is left as given. The records
    may not be the ROI table an annotation-sampled extraction wrote."""
    import slide2vec

    from soma.config import hydrate
    from soma.data import ImageManifest
    from soma.data.validation import read_manifest_csv
    from soma.extract.preprocessing import is_annotation_sampling
    from soma.pipeline.build import check_not_roi_table

    records = plan["cohort"]["records"]
    check_not_roi_table(records)
    frame = read_manifest_csv(records)
    key = "patient_id" if unit == PATIENT_UNIT else "sample_id"
    wanted = set(ids)
    images = ImageManifest.from_frame(frame[frame[key].astype(str).isin(wanted)].reset_index(drop=True))
    supplied = bool(plan["features"]["supplied_coordinates"])
    if supplied and not images.supplies_coordinates:
        raise ValueError(
            "the bundles' features were extracted from the tiles each slide's coordinates_path "
            f"lists (their recipe records supplied_coordinates: true), but {records} gives no "
            "coordinates_path for the slides to predict. Add a coordinates_path column with each "
            "slide's hs2p tiling artifact."
        )
    if not supplied and images.supplies_coordinates:
        raise ValueError(
            f"{records} gives each slide's tile coordinates (coordinates_path), but the bundles' "
            "features were extracted from the tiles hs2p laid on each slide (their recipe records "
            "supplied_coordinates: false). Drop the coordinates_path column to tile the slides as "
            "the bundles' were."
        )
    if supplied or unit == "tile":
        return images
    extraction = hydrate(slide2vec.PreprocessingConfig, dict(plan["extraction"]), "extraction")
    if is_annotation_sampling(extraction.masks):
        read = (
            "the tiles each slide's annotation raster selects (their recipe records an annotation "
            "vocabulary in extraction.masks, which reads each mask_path as that raster)"
        )
    elif extraction.segmentation.method == "precomputed_mask":
        read = "the tiles each slide's tissue mask covers (their recipe records the segmentation precomputed_mask)"
    else:
        return images
    bare = [entry.sample_id for entry in images if entry.mask_path is None]
    if bare:
        raise ValueError(
            f"the bundles' features were extracted from {read}, but {len(bare)} slide(s) to "
            f"predict have no mask_path: {bare[:20]}. Add their mask_path to {records}."
        )
    return images


def _extract(plan: Mapping[str, Any], images: ImageManifest, *, unit: str) -> Any:
    """The features of ``images``, extracted with the plan's recipe through soma's feature
    cache (:func:`soma.extract`)."""
    from soma.config import FeaturesConfig, hydrate
    from soma.extract import extract

    recorded = {key: value for key, value in plan["features"].items() if key != "supplied_coordinates"}
    features = hydrate(FeaturesConfig, {**recorded, "extraction": plan["extraction"]}, "features")
    output_dir = Path(plan["predict"]["output_dir"]) / EXTRACTION_DIRNAME
    logger.info("Extracting the features of %d sample(s) with the bundles' recipe into %s", len(images), output_dir)
    return extract(
        images,
        encoder=features.encoder,
        cache=features.cache,
        # A tile-level bundle reads each row as one pre-cropped image; the others tile slides.
        unit="tile" if unit == "tile" else "slide",
        execution=features.execution,
        extraction=features.extraction,
        spacing_policy=features.spacing_policy,
        output_dir=output_dir,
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
    output_dir: Path, identities: Sequence[Mapping[str, Any]], feature_source: Mapping[str, Any] | None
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
        "feature_source": None if feature_source is None else dict(feature_source),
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
