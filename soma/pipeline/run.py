"""``Pipeline``: the managed run, composed of the public verbs (ADR 0017).

``Pipeline(config)`` reads the cohort and resolves the config into its
:class:`~soma.plan.Plan` once (ADR 0020); everything after reads the plan. ``run()`` only
orchestrates: the canonical per-fold order is :func:`~soma.pipeline.folds.run_fold`,
plan → objects is :mod:`soma.pipeline.build`, the run layout and resume guards are
:mod:`soma.pipeline.layout`. With ``devices``, the pending folds train in worker processes
(:func:`~soma.pipeline.parallel.run_on_devices`), each a ``run.folds`` launch of the run.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
import pickle
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rich.console import Console

from soma import extract
from soma._internal.logging import ensure_default_logging
from soma._internal.atomic_io import atomic_write_json
from soma.extract.cache import resolve_cache_root
from soma.extract.preprocessing.resolution import prefer_precomputed_masks
from soma.config import ExperimentConfig
from soma.data import AnnotationManifest, Cohort, FoldSplit, GridSource, ImageManifest, TileImageSource
from soma.extract import ExtractionProgress, RoiSet
from soma.pipeline.aggregate import aggregate_fold_metrics_from_disk, save_summary
from soma.pipeline.build import (
    FoldSetup,
    RunInputs,
    annotation_sampled,
    build_composite_dense_store,
    build_fold,
    check_unpredicted,
    extraction_options,
    extraction_unit,
    feature_recipe,
    live_encoder_for,
    load_pipeline_data,
)
from soma.pipeline.console import build_completed_run_panel, build_run_summary_panel
from soma.pipeline.folds import FoldResult, run_fold
from soma.pipeline.layout import (
    RunRecorder,
    fold_dir,
    fold_is_complete,
    open_run,
    record_plan,
    reject_undeclared_fold_dirs,
    register_test_result,
    source_identity,
    test_identity_digest,
)
from soma.pipeline.parallel import DeviceJob, free_device_memory, resolve_devices, run_on_devices
from soma.pipeline.representation import run_representation
from soma.plan import Plan, check, component_leaves, load_train_subset, resolve, revalidated
from soma.pipeline.extraction import resolve_pipeline_dense, resolve_pipeline_preprocessing

__all__ = ["FoldContext", "Pipeline", "PipelineResult"]

logger = logging.getLogger(__name__)

#: The file in a run dir that a fold's worker holds while it prepares its features.
_PREPARE_LOCK = ".fold_prepare.lock"


@dataclass(frozen=True)
class PipelineResult:
    """Result of a full pipeline run across all folds."""

    #: The folds this launch trained in its own process. With ``devices`` the folds train
    #: in worker processes, so it holds none; their artifacts are on disk.
    fold_results: list[FoldResult]
    summary: dict[str, float]
    run_dir: Path
    #: Folds still incomplete when this launch ended (``run.folds`` left them to another
    #: launch). Non-empty means no ``summary.json`` was written.
    pending_folds: tuple[int, ...] = ()
    #: The manifests this run trained and scored against, as ``experiment.json`` and
    #: ``run.yaml`` record them: the dataset and splits identity digests and the
    #: test-identity digest (issue #247).
    dataset_checksum: str = ""
    splits_checksum: str = ""
    test_checksum: str = ""


@dataclass(frozen=True)
class FoldContext:
    """The fold a :class:`Pipeline` is about to train, as its ``callback_factory`` gets it.

    ``seed`` is the run's base seed (``run.seed``): the fold trains under
    ``soma.seed_everything(seed, fold=fold)``, so its effective seed is ``seed + fold``.
    A single-fold run's ``fold_dir`` is its ``run_dir``.
    """

    run_id: str
    run_dir: Path
    fold_dir: Path
    fold: int
    num_folds: int
    seed: int


@dataclass(frozen=True)
class RunFeatures:
    """The run's features and the cohort they serve.

    Annotation sampling turns slides into ROIs: ``cohort`` is then the ROI cohort
    (:meth:`~soma.data.Cohort.derived`) and ``rois`` the source's ROIs. On the live grid
    path ``source`` is the pixels' image source and ``encoder_stage`` the frozen encoder.
    """

    source: Any
    cohort: Cohort
    encoder_stage: Any = None
    rois: RoiSet | None = None


class Pipeline:
    """Runs a config: extract features (:func:`soma.extract`) → train every fold → summarize.

    The constructor reads the cohort and resolves ``config`` into its :attr:`plan`
    (:func:`soma.resolve`), so a bad config fails before anything is extracted.

    Args:
        config: The experiment (:class:`~soma.config.ExperimentConfig`).
        source: Features to train on (a :class:`~soma.data.SetSource`,
            :class:`~soma.data.GridSource` or, for a live grid run, the pixels'
            :class:`~soma.data.ImageSource`). Without one, ``run()`` extracts them as the
            config describes (or builds the live encoder stage).
        callback_factory: Builds runtime observers for each fold ``run()`` trains:
            ``callback_factory(context)`` gets the fold's :class:`FoldContext` and
            returns Trainer callbacks, which run after the plan's. Like ``source``, it
            is not part of the config, the plan or the experiment identity.
        devices: Train the pending folds side by side, one new process per fold, at
            most one fold per entry at a time: ``"cuda:<n>"`` (the n-th GPU this
            process sees), a GPU number ``n``, or ``"cpu"``; an entry may repeat.
            ``run()`` extracts the features first, in this process, and writes the
            summary once every fold is done; each fold's output goes to
            ``<fold_dir>/worker.log``. The config, ``source`` and ``callback_factory``
            must pickle. A one-fold run or a representation run ignores ``devices``
            with a warning. Like ``source``, it is not part of the config or the plan.
            ``None`` (the default) trains the folds one after another, here.
        on_extraction_progress: Follows the run's feature extraction: passed as
            ``on_progress`` to every :func:`soma.extract` call ``run()`` makes (one per
            member of a composite encoder). Extraction runs in this process, also with
            ``devices``, so it is never pickled. Like ``callback_factory``, it is not part
            of the config, the plan or the experiment identity.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        source: Any = None,
        callback_factory: Callable[[FoldContext], Sequence[Any]] | None = None,
        devices: Sequence[str | int] | None = None,
        on_extraction_progress: Callable[[ExtractionProgress], Any] | None = None,
    ) -> None:
        ensure_default_logging()
        if not isinstance(config, ExperimentConfig):
            raise TypeError(f"Pipeline takes an ExperimentConfig, got {type(config).__name__}")
        # The run reads a validated copy: a field write after this does not reach it.
        config = revalidated(config)
        check(config)  # config errors surface before any data is read
        self._config = config
        self._source = source
        self._callback_factory = callback_factory
        self._devices = None if devices is None else resolve_devices(devices)
        if on_extraction_progress is not None and not callable(on_extraction_progress):
            raise TypeError(
                f"on_extraction_progress must be callable, got {type(on_extraction_progress).__name__}."
            )
        self._on_extraction_progress = on_extraction_progress
        #: False in a fold's worker process: the launch that started it summarizes the run.
        self._summarizes = True
        self._cohort, self._image_manifest, self._annotation_manifest = load_pipeline_data(config)
        self._train_subset = load_train_subset(config)
        trained = self._cohort
        if self._train_subset is not None and not annotation_sampled(config):
            # A list that does not fit the folds fails here, before anything is extracted,
            # and the head's fit check in resolve sees the folds the run trains. The plan
            # does not move: what resolve infers reads the records, which narrowing keeps.
            # ROI ids exist only once the slides are sampled: _trained_folds checks those.
            trained = self._cohort.with_train_subset(self._train_subset)
        self._plan = resolve(config, trained)

    @property
    def config(self) -> ExperimentConfig:
        """The config as given (``config.yaml``)."""
        return self._config

    @property
    def plan(self) -> Plan:
        """The resolved plan (``plan.yaml``) every step of the run reads."""
        return self._plan

    @property
    def source(self) -> Any:
        return self._source

    @property
    def cohort(self) -> Cohort:
        """The cohort the config names (sample-level splits)."""
        return self._cohort

    @property
    def image_manifest(self) -> ImageManifest:
        return self._image_manifest

    @property
    def annotation_manifest(self) -> AnnotationManifest | None:
        return self._annotation_manifest

    def run(self) -> PipelineResult:
        """Run every fold not yet complete on disk, then summarize the run from disk.

        With ``devices``, the pending folds train in worker processes first; the loop
        below then finds them complete and only summarizes.
        """
        plan, num_folds = self._plan, self._cohort.num_folds
        devices = self._fold_devices()
        if plan.evaluation.representation is not None:
            return run_representation(self)
        if devices is not None:
            self._require_worker_inputs()
        layout, mirror = open_run(plan, config=self._config, num_folds=num_folds)
        with RunRecorder(layout, plan) as recorder:
            with self._preparing(layout.run_dir):
                inputs = self._prepare(layout, recorder.components)
            # The samples without features are known now: under evaluation.unpredicted
            # error, a tune or test one stops the run before any fold trains.
            check_unpredicted(inputs)
            if devices is not None:
                # This launch trains no fold, so it drops a live run's frozen encoder before
                # a worker loads its own, maybe on the same GPU.
                inputs = replace(inputs, encoder_stage=None)
                self._train_on_devices(layout, devices)
            results = []
            for fold, fold_split in enumerate(inputs.folds):
                directory = fold_dir(layout.run_dir, fold, num_folds)
                if self._skips(fold, directory):
                    if mirror is not None and fold_is_complete(directory):
                        mirror.fold_completed(fold=fold, fold_dir=directory)
                    continue
                setup = build_fold(inputs, fold, fold_split)
                results.append(run_fold(directory, setup, observers=self._observers(inputs, setup, directory)))
                if mirror is not None:
                    mirror.fold_completed(fold=fold, fold_dir=directory)
            pending = self._pending_folds(layout.run_dir)
            if not self._summarizes:  # a fold's worker: the launch that started it summarizes
                recorder.partial(pending)
                return recorder.with_identity(PipelineResult(results, {}, layout.run_dir, pending_folds=pending))
            if pending:  # only with run.folds: the launch completing the run summarizes it
                logger.info("Fold(s) %s still pending; the launch completing them writes summary.json.", list(pending))
                recorder.partial(pending)
                return recorder.with_identity(PipelineResult(results, {}, layout.run_dir, pending_folds=pending))
            # The configured protocol decides the summary's splits, not the clobber guard's
            # hold-out of an already-scored test identity.
            summary = aggregate_fold_metrics_from_disk(
                layout.run_dir,
                single_fold=num_folds == 1,
                include_tune=plan.evaluation.holdout_test,
                num_folds=num_folds,
            )
            save_summary(summary, layout.run_dir / "summary.json")
            _warn_partial_coverage(layout.run_dir, num_folds, unit=plan.unit)
            if plan.evaluation.attention_heatmaps is not None:
                self._render_heatmaps(layout.run_dir, inputs)
            _write_source_provenance(layout.run_dir, inputs.source)
            Console().print(build_completed_run_panel(summary_metrics=summary))
            recorder.complete(summary)
        return recorder.with_identity(PipelineResult(results, summary, layout.run_dir))

    # -- run() helpers ------------------------------------------------------------

    def _fold_devices(self) -> tuple[str, ...] | None:
        """The devices the folds spread over, or ``None``: a one-fold run and a
        representation run have no folds to spread, so they warn and ignore them."""
        if self._devices is None:
            return None
        if self._plan.evaluation.representation is not None:
            reason = "a representation run trains no folds"
        elif self._cohort.num_folds == 1:
            reason = "this run has one fold"
        else:
            return self._devices
        warnings.warn(
            f"devices={list(self._devices)} is ignored: {reason}, so it runs in this process, "
            f"on {_device_in_this_process(self._plan)}. CUDA_VISIBLE_DEVICES picks the GPU "
            "this process sees as cuda:0 (for example CUDA_VISIBLE_DEVICES=1).",
            UserWarning,
            stacklevel=3,
        )
        return None

    def _require_worker_inputs(self) -> None:
        """Fail before any extraction when a fold's worker could not get what it needs:
        each receives the config, the source and the callback factory pickled, reads
        the features this launch extracts from the feature cache, and sees only the GPU
        ``devices`` gives it, as ``cuda:0``."""
        for name, value in (
            ("config", self._config),
            ("source", self._source),
            ("callback_factory", self._callback_factory),
        ):
            try:
                pickle.dumps(value)
            except Exception as exc:  # noqa: BLE001 - pickle raises several types
                raise TypeError(
                    f"devices trains each fold in a new process, which receives the {name} "
                    f"pickled, but it does not pickle ({type(exc).__name__}: {exc}). Define "
                    "the callables and classes it holds at module level: lambdas, nested "
                    "functions and classes defined inside a function do not pickle."
                ) from exc
        features = self._plan.features
        if self._source is None and features.kind != "live" and not features.cache.enabled:
            raise ValueError(
                "devices trains each fold in a new process, which reads the features this "
                "run extracts from the feature cache, but features.cache.enabled is false. "
                "Enable the cache, or pass the features as source."
            )
        device = str(self._plan.trainer.device)
        kind, _, index = device.partition(":")
        if kind == "cuda" and index.isdigit() and int(index) >= 1:
            raise ValueError(
                f"trainer.device is {device!r}, but devices picks the GPU each fold trains on: "
                "a fold's worker sees only its own GPU, as cuda:0. Set trainer.device to auto "
                "or cuda."
            )

    @contextlib.contextmanager
    def _preparing(self, run_dir: Path) -> Iterator[None]:
        """In a fold's worker, prepare the features while no other fold's worker does.

        Every worker extracts into the same run dir (a cache hit, but one that rewrites
        the run dir's tiling stub and extraction record), so they take turns. The
        launch that started them prepared first and removes the lock file afterwards.
        """
        if self._summarizes:
            yield
            return
        import fcntl

        with open(Path(run_dir) / _PREPARE_LOCK, "a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX)
            except OSError as exc:  # a file system without locks: prepare at once
                logger.warning("Could not lock %s (%s); preparing without it.", handle.name, exc)
            try:
                yield
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(handle, fcntl.LOCK_UN)

    def _train_on_devices(self, layout, devices: tuple[str, ...]) -> None:
        """Train each pending fold in a worker process, at most one per device entry at a
        time.

        A worker runs this pipeline again with ``run.folds`` set to its fold and
        ``run.run_id`` to this run's id, so it trains the fold into this run dir exactly
        as a ``run.folds`` launch would. It first imports the modules of the plan's
        components, so a key that a module of this process registered (such as a
        benchmark's, under ``python -m soma``) resolves there too. If a fold fails, no
        new fold starts, the running ones finish and the first error is raised
        (:func:`run_on_devices`).
        """
        run_dir, num_folds = layout.run_dir, self._cohort.num_folds
        selected = self._plan.run.folds
        pending = [fold for fold in self._pending_folds(run_dir) if selected is None or fold in selected]
        if not pending:
            return
        free_device_memory()
        modules = sorted(
            {getattr(obj, "__module__", None) for _, _, obj in component_leaves(self._plan) if obj is not None}
            - {"__main__", None}
        )
        jobs = [
            DeviceJob(
                label=f"fold {fold}",
                log_path=fold_dir(run_dir, fold, num_folds) / "worker.log",
                target=_train_fold,
                args=(self._fold_config(fold, layout.run_id), self._source, self._callback_factory, modules),
            )
            for fold in pending
        ]
        logger.info("Training fold(s) %s side by side on %s.", pending, ", ".join(devices))
        try:
            run_on_devices(jobs, devices)
        finally:
            # Each worker recorded its own config (its run.folds and run.run_id); the run
            # keeps the one it was started with, so config.yaml and plan.yaml replay it.
            record_plan(run_dir, self._plan, config=self._config)
            (run_dir / _PREPARE_LOCK).unlink(missing_ok=True)

    def _fold_config(self, fold: int, run_id: str) -> ExperimentConfig:
        """The config a fold's worker runs: this one, trained on ``fold`` into this run."""
        config = self._config
        return replace(config, run=replace(config.run, folds=(fold,), run_id=run_id))

    def _prepare(self, layout, components: list[dict[str, Any]]) -> RunInputs:
        """Extract the features, apply the test-clobber guard and print the run summary;
        every fold bundle carries ``components``, the run's component record."""
        plan = self._plan
        folds = plan.run.folds
        num_folds = self._cohort.num_folds
        if num_folds > 1:
            reject_undeclared_fold_dirs(layout.run_dir, num_folds)
        if folds is not None:
            unknown = sorted(set(folds) - set(range(num_folds)))
            if num_folds == 1 or unknown:
                raise ValueError(
                    f"run.folds={list(folds)} does not fit the splits: they declare "
                    f"{num_folds} fold(s), indexed from 0."
                )
        context = self._features(layout.run_dir)
        preprocessing = resolve_pipeline_preprocessing(plan)
        dense = None
        if plan.shape == "grid":
            dense = plan.features.dense
            if dense is None and preprocessing.tiling is not None:
                dense = resolve_pipeline_dense(plan)
        Console().print(build_run_summary_panel(plan=plan, preprocessing=preprocessing, feature_store=context.source))
        extracted_with = preprocessing
        if plan.shape == "set" and extraction_unit(plan) == "slide":
            # soma.extract tiles whole slides with their own masks when every slide has one.
            extracted_with = prefer_precomputed_masks(preprocessing, self._image_manifest)
        return RunInputs(
            plan=plan,
            preprocessing=preprocessing,
            evaluation=self._guard_test_clobber(layout),
            source=context.source,
            cohort=context.cohort,
            folds=self._trained_folds(context.cohort),
            images=self._image_manifest,
            annotations=self._annotation_manifest,
            run_id=layout.run_id,
            run_dir=layout.run_dir,
            source_identity=source_identity(context.source),
            fold_assignments=tuple(fold.assignments_digest() for fold in self._cohort.folds),
            encoder_stage=context.encoder_stage,
            dense=dense,
            roi_population_cache_root=(
                resolve_cache_root(
                    plan.features.cache, feature_dir=layout.run_dir / "features", output_root=plan.run.output_dir
                )
                / "segmentation_roi_population"
                if plan.features.cache.enabled
                else layout.run_dir / "segmentation_roi_population"
            ),
            components=components,
            rois=context.rois,
            # A handed source's features were made elsewhere: the plan does not say how.
            feature_recipe=(
                None
                if self._source is not None
                else feature_recipe(
                    plan, extracted_with, supplied_coordinates=self._image_manifest.supplies_coordinates
                )
            ),
        )

    def _features(self, run_dir: Path) -> RunFeatures:
        """The run's features: the supplied source, the live path's pixels and frozen
        encoder stage, a composite's members, or what :func:`soma.extract` extracts (or
        reuses from the feature cache) as the plan says.

        A supplied image source on the live grid path gets the run's frozen encoder stage;
        a supplied :class:`~soma.data.GridSource` (cached grids) takes the cached path, so
        it cannot be augmented. Annotation sampling keys the extracted grids by ROI: the
        run then trains on the ROI cohort its source's ROIs derive.
        """
        plan, features, source = self._plan, self._plan.features, self._source
        grid = plan.shape == "grid"
        live = grid and features.kind == "live"
        roi_sampled = annotation_sampled(plan)
        if roi_sampled and source is not None:
            raise ValueError(
                "a supplied source is not supported for annotation-sampled segmentation; "
                "soma.extract samples the ROIs and owns their cache identity."
            )
        if roi_sampled and features.kind == "live":
            raise NotImplementedError(
                "Live extraction over annotation-sampled segmentation ROIs is outside the "
                "persistent soma.extract contract."
            )
        if roi_sampled and features.is_composite:
            raise NotImplementedError(
                "Multi-encoder extraction over annotation-sampled segmentation ROIs is not implemented."
            )
        if source is not None:
            # A supplied image source under ``features.kind: live`` is re-encoded by the
            # run's frozen encoder stage, like the one built below; supplied grids are cached.
            cached_grids = isinstance(source, GridSource)
            if live and cached_grids and plan.loaders.augment is not None:
                raise ValueError(
                    "loaders.augment needs pixels re-encoded by an encoder stage, but the supplied "
                    "source is cached grids (frozen features); supply an ImageSource or clear "
                    "loaders.augment."
                )
            stage = live_encoder_for(plan) if live and not cached_grids else None
            return RunFeatures(source=source, cohort=self._cohort, encoder_stage=stage)
        if live:
            dense = resolve_pipeline_dense(plan)
            pixels = TileImageSource.from_manifest(
                self._image_manifest,
                size=int(dense.target_size),
                spacing_um=float(dense.spacing_um),
                spacing_policy=features.spacing_policy,
                backend=dense.backend,
                tolerance=float(dense.tolerance),
            )
            return RunFeatures(source=pixels, cohort=self._cohort, encoder_stage=live_encoder_for(plan))
        if grid and features.is_composite:
            from soma.extract.dense import DenseSourceProvenance

            store = build_composite_dense_store(
                plan,
                self._image_manifest,
                output_root=run_dir / "features",
                on_progress=self._on_extraction_progress,
            )
            store.provenance = DenseSourceProvenance(kind="composite_dense_cache", dataset_csv=plan.cohort.records)
            return RunFeatures(source=store, cohort=self._cohort)
        if features.encoder is None:
            raise ValueError("features.encoder is required when no source is supplied.")
        source = extract(
            self._image_manifest,
            annotations=self._annotation_manifest if roi_sampled else None,
            **extraction_options(plan, run_dir=run_dir),
            on_progress=self._on_extraction_progress,
        )
        _record_cohort_csv(source, plan.cohort.records)
        rois = getattr(source, "rois", None)
        if rois is None:
            return RunFeatures(source=source, cohort=self._cohort)
        return RunFeatures(source=source, cohort=self._cohort.derived(rois.children), rois=rois)

    def _trained_folds(self, cohort: Cohort) -> tuple[FoldSplit, ...]:
        """The folds the run trains: ``cohort``'s, each train split narrowed to the ids
        ``cohort.train_subset`` lists. ``cohort`` keeps every sample, so what is keyed by
        it (the ROI population) is the same with and without a subset."""
        if self._train_subset is None:
            return cohort.folds
        return cohort.with_train_subset(self._train_subset).folds

    def _observers(self, inputs: RunInputs, setup: FoldSetup, directory: Path) -> tuple[Any, ...]:
        """The fold's runtime observers, built before ``run_fold`` seeds the fold, so
        building them cannot move its random state."""
        if self._callback_factory is None:
            return ()
        context = FoldContext(
            run_id=inputs.run_id,
            run_dir=inputs.run_dir,
            fold_dir=directory,
            fold=setup.fold,
            num_folds=setup.num_folds,
            seed=setup.seed,
        )
        return tuple(self._callback_factory(context))

    def _pending_folds(self, run_dir: Path) -> tuple[int, ...]:
        num_folds = self._cohort.num_folds
        return tuple(f for f in range(num_folds) if not fold_is_complete(fold_dir(run_dir, f, num_folds)))

    def _skips(self, fold: int, directory: Path) -> bool:
        """Resume (issue #244): a complete fold is skipped on a relaunch into its run
        dir (a single fold only under ``resume``/``run_id``); ``run.folds`` leaves the
        other folds to another launch."""
        run = self._plan.run
        resuming = self._cohort.num_folds > 1 or bool(run.resume or run.run_id)
        if resuming and fold_is_complete(directory):
            logger.info("Fold %d already complete (%s); skipping (resume).", fold, directory)
            return True
        if run.folds is not None and fold not in run.folds:
            logger.info("Fold %d is not in run.folds; leaving it to another launch.", fold)
            return True
        return False

    def _guard_test_clobber(self, layout):
        """Test-results clobber guard (issue #247): a test identity already scored for
        this run is not re-scored unless ``evaluation.overwrite_test``; its test splits
        are held out instead. A resume scoring still-pending folds is not a re-score."""
        plan, evaluation = self._plan, self._plan.evaluation
        if evaluation.holdout_test:
            return evaluation
        digest = test_identity_digest(plan)
        decision = register_test_result(
            layout.run_dir,
            digest,
            split_names=sorted({name for fold in self._cohort.folds for name in fold.test_split_names}),
            run_id=layout.run_id,
            overwrite=evaluation.overwrite_test,
        )
        if not decision.skipped:
            return evaluation
        pending = self._pending_folds(layout.run_dir)
        if pending:
            logger.info(
                "Test identity %s already recorded, but %d fold(s) are unscored; resuming "
                "and scoring them (completed folds are skipped, not re-scored).",
                digest[:12],
                len(pending),
            )
            return evaluation
        logger.warning(
            "Test identity %s was ALREADY scored for this run (recorded %s, splits %s); "
            "skipping test inference so the existing result is not clobbered. Set "
            "evaluation.overwrite_test=True to re-score.",
            digest[:12],
            (decision.prior or {}).get("recorded_at", "?"),
            (decision.prior or {}).get("split_names", []),
        )
        return replace(evaluation, holdout_test=True)

    def _render_heatmaps(self, run_dir: Path, inputs: RunInputs) -> None:
        """Attention heatmaps over the fold bundles (a fresh pass with the attention hook)."""
        from soma.evaluation.heatmaps import generate_heatmaps

        plan = self._plan
        if plan.shape == "grid":
            logger.info("evaluation.attention_heatmaps: a %s run has no tile attention; skipping.", plan.task_family)
            return
        logger.info("Rendering attention heatmaps...")
        generate_heatmaps(
            run_dir=run_dir,
            images=inputs.images,
            feature_store=inputs.source,
            tiling_dir=run_dir / "tiling",
            seg_downsample=plan.features.extraction.segmentation.downsample,
            **plan.evaluation.attention_heatmaps,
        )


def _warn_partial_coverage(run_dir: Path, num_folds: int, *, unit: str) -> None:
    """Warn once when a scored split left targets out (``evaluation.unpredicted:
    exclude``): its metrics are over the predicted samples only."""
    noun = "patients" if unit == "patient" else "samples"
    partial: list[str] = []
    for fold in range(num_folds):
        directory = fold_dir(run_dir, fold, num_folds)
        metrics_path = directory / "metrics.json"
        if not metrics_path.is_file():
            continue
        where = f"fold {fold} " if num_folds > 1 else ""
        for split, values in json.loads(metrics_path.read_text()).items():
            coverage = values.get("coverage")
            if coverage is None or coverage >= 1.0:
                continue
            listed = directory / f"not_predicted_{split}.parquet"
            see = f"; see {listed.name}" if listed.is_file() else ""
            partial.append(
                f"{where}{split} scored {int(values['num_predicted'])} of {int(values['num_samples'])} "
                f"{noun} (coverage {coverage:.3f}{see})"
            )
    if partial:
        logger.warning(
            "The metrics leave out the %s the model could not predict "
            "(evaluation.unpredicted: exclude): %s.",
            noun,
            "; ".join(partial),
        )


def _train_fold(config: ExperimentConfig, source: Any, callback_factory: Any, modules: Sequence[str]) -> None:
    """A fold's worker process: train the one fold ``config.run.folds`` names into the
    run dir ``config.run.run_id`` pins, and leave the summary to the launch that started
    this process. ``modules`` are those of the run's components, imported first so the
    keys they register resolve."""
    for module in modules:
        importlib.import_module(module)
    pipeline = Pipeline(config, source=source, callback_factory=callback_factory)
    pipeline._summarizes = False
    pipeline.run()


def _device_in_this_process(plan: Plan) -> str:
    """The device this process trains on: the trainer's, with ``auto`` resolved."""
    import torch

    device = str(plan.trainer.device)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda:0" if device == "cuda" else device


def _record_cohort_csv(source: Any, cohort_csv: str | Path) -> None:
    """Name the cohort CSV in a grid source's provenance: the CSV its grids were extracted
    from, or, for annotation-sampled ROIs, the parent of the ROI table."""
    provenance = getattr(source, "provenance", None)
    if provenance is None:
        return
    if provenance.dataset_csv is None:
        source.provenance = replace(provenance, dataset_csv=cohort_csv)
    else:
        source.provenance = replace(provenance, parent_dataset_csv=cohort_csv)


def _write_source_provenance(run_dir: Path, source: Any) -> None:
    """``dense_source.json``: where a cache-backed grid source came from, when it says."""
    provenance = getattr(source, "provenance", None)
    if provenance is None:
        return
    atomic_write_json(run_dir / "dense_source.json", provenance.to_dict(), sort_keys=True)
