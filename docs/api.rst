API
===

Use the Python API to extract features once, train downstream models, and
inspect results. Start with :doc:`getting-started` for the complete pipeline;
the recipes here cover custom orchestration.

Main building blocks
--------------------

.. list-table::
   :header-rows: 1

   * - Page
     - Focus
   * - :doc:`Dataset and splits <dataset>`
     - CSV manifest schema and fold assignment rules
   * - :doc:`Preprocessing <preprocessing>`
     - Tissue segmentation and slide tiling at a given spacing
   * - :doc:`Encoders <encoders>`
     - Feature extraction backends
   * - :doc:`Aggregators <aggregators>`
     - MIL pooling and bag-level aggregation
   * - :doc:`Tasks <tasks>`
     - Prediction heads and metric contracts
   * - :doc:`Evaluation <evaluation>`
     - Metric contracts, subgroup analysis, predictions and evaluations
   * - :doc:`Training <training>`
     - Optimization behavior and training defaults

Extract once, cache, and reuse features across experiments
----------------------------------------------------------

Extract a shared feature source, then train each downstream model in its own
run directory. This example uses ``uni2``; see :doc:`encoders` for model access
requirements.

.. code-block:: python

   from dataclasses import replace

   import soma
   from soma import Cohort, ExperimentConfig, ImageManifest, Pipeline
   from soma.config import CacheOptions, CohortConfig, LearnerConfig, RunConfig, TrainerConfig

   # The cohort holds identity, targets and folds; the image manifest holds the paths.
   cohort = Cohort.from_csv("dataset.csv", "splits.csv", targets=["label"])
   images = ImageManifest.from_csv("dataset.csv")
   cache = CacheOptions(enabled=True, root_dir="shared/cache")

   # Features enter through soma.extract: it reads the image manifest and returns the source.
   features = soma.extract(images, encoder="uni2", cache=cache, output_dir="output")

   def experiment(aggregator: dict) -> ExperimentConfig:
       return ExperimentConfig(
           run=RunConfig(output_dir="output"),
           cohort=CohortConfig(records="dataset.csv", splits="splits.csv"),
           learner=LearnerConfig(
               "mil", {"aggregator": aggregator, "head": "binary_classification"}
           ),
           trainer=TrainerConfig(max_epochs=50),
       )

   abmil = experiment({"name": "abmil", "params": {"hidden_dim": 256}})
   clam = experiment({"name": "clam_sb", "params": {"hidden_dim": 256, "attn_dim": 128}})

   abmil_result = Pipeline(abmil, source=features).run()
   clam_result = Pipeline(clam, source=features).run()

Each config trains in its own run directory under ``run.output_dir``; the source
is attached, never re-extracted.

``soma.extract`` is the single way features enter soma; a :class:`~soma.Pipeline`
without a source extracts through it too. It is also the namespace of
:func:`soma.extract.live_encoder`.

.. autofunction:: soma.extract.extract

.. autoclass:: soma.extract.RoiSet
   :members: children, label_maps, pixels, subset

Each feature entry records the tiling its features came from (see
:ref:`tiling-record`). :func:`soma.extract.adopt_tilings` takes the same arguments
and ties the entries that have no record to the current tiling.

.. autofunction:: soma.extract.adopt_tilings

.. autoclass:: soma.extract.TilingAdoption

The source can be reused across experiments as long as the upstream dataset,
preprocessing, and encoder settings do not change; :doc:`caching` gives the
rules.

.. _extraction-progress:

Follow an extraction
--------------------

``soma.extract(..., on_progress=fn)`` calls ``fn`` with the state of the
extraction each time it changes. Use it to show progress where there is no
terminal: a batch job, or a user interface that runs soma. The terminal display
does not change: ``on_progress`` comes in addition to it.

.. code-block:: python

   from soma.extract import ExtractionProgress

   def show(progress: ExtractionProgress) -> None:
       if progress.samples_cached is None:
           print(f"{progress.encoder}: {progress.phase}")
           return
       pending = progress.samples_total - progress.samples_cached
       line = f"{progress.encoder}: {progress.phase} {progress.samples_done}/{pending}"
       if progress.tiles_total is not None:
           line += f" ({progress.tiles_done}/{progress.tiles_total} tiles)"
       print(line)

   features = soma.extract(images, encoder="uni2", cache=cache, output_dir="output", on_progress=show)

Each call gets the whole state, so ``fn`` needs to keep nothing. A sample is one
row of the image manifest: a whole slide, or a pre-cropped image with
``unit="tile"``. This is also true for dense grids and for ROIs sampled from
slides.

The phases come in this order. An extraction skips the phases it does not have,
and a phase never comes back:

.. list-table::
   :header-rows: 1

   * - Phase
     - When
   * - ``checking_cache``
     - Always first.
   * - ``tiling``
     - Whole slides only: tiling the slides, or sampling ROIs from them.
   * - ``loading_model``
     - Loading the encoder. With several GPUs, until the first GPU starts to
       encode.
   * - ``embedding``
     - Encoding tiles, images or ROIs.
   * - ``aggregating``
     - Slide encoders only: the second pass, from tile features to one
       feature per slide.
   * - ``finished``
     - Always the last call of an extraction that succeeds. An extraction that
       fails raises and sends no ``finished``.

When every sample is in the cache and no slide has to be tiled or sampled
again, ``fn`` sees ``checking_cache``, then ``finished``. If a slide has to be
tiled or sampled again, ``tiling`` comes between them.

``samples_cached`` is ``None`` until the cache has been checked, then it does
not change. Over whole slides that need tiling, the slides are tiled before the
cache is checked, so ``samples_cached`` stays ``None`` during most of
``tiling``. With ``rois=``, a slide of the manifest that has no ROI in ``rois``
has nothing to encode, so it is counted in ``samples_cached``, even with the
cache off. For a slide encoder, a sample is cached when its slide feature is.
``samples_done`` counts the samples not cached that have completed the current
phase, and starts again from 0 in each phase. A slide whose tile features are
already cached counts as done in ``embedding`` from the start. ``tiles_done`` and
``tiles_total`` count tiles over every pending sample and every GPU, and an ROI
counts as one tile. They are set only during ``embedding``, and they are
``None`` for pre-cropped images.

.. autoclass:: soma.extract.ExtractionProgress

Delivery:

- Within a phase, ``fn`` is called at most twice a second. The first call of
  each phase and ``finished`` are never held back. Nothing is sent when nothing
  changed.
- ``fn`` is called in your process, never in a GPU worker, and one call at a
  time. It may be called from another thread.
- The extraction waits for ``fn`` to return, so a slow ``fn`` slows the
  extraction down.
- If ``fn`` raises an ``Exception``, the extraction goes on. soma logs the first
  error as a warning with its traceback and keeps calling ``fn``.

``Pipeline(config, on_extraction_progress=fn)`` passes ``fn`` to every
``soma.extract`` call the run makes. A composite encoder extracts once per
member, so ``fn`` sees one cycle for each member, and ``encoder`` tells them
apart. Like ``callback_factory``, ``fn`` is not part of the config, the plan or
the experiment identity. The run extracts in your process, also with
``devices``, so ``fn`` does not have to pickle.

Evaluation settings and attention heatmaps
------------------------------------------

Both live in the ``evaluation`` section. See :doc:`evaluation` for metric
contracts and :doc:`outputs` for the saved attention scores and overlays:

.. code-block:: python

   from soma.config import EvaluationConfig

   evaluation = EvaluationConfig(
       metrics=["auroc", "balanced_accuracy", "f1"],
       subgroups=["center", "grade"],
       attention_heatmaps={"cmap": "coolwarm", "alpha": 0.5},
   )

   result = Pipeline(replace(abmil, evaluation=evaluation), source=features).run()

Watch a run while it trains
---------------------------

``Pipeline(config, source=..., callback_factory=...)`` attaches runtime observers
to each fold it trains. ``run()`` calls ``callback_factory(context)`` once per
fold, before it seeds the fold, and appends the Trainer callbacks it returns after
the config's callbacks. ``context`` is a :class:`~soma.pipeline.FoldContext`.
Like ``source``, the factory is not part of the config, the plan or the
experiment identity:

.. code-block:: python

   class TuneLoss:
       def __init__(self, context):
           self.fold = context.fold

       def on_epoch_end(self, trainer, learner):
           if trainer.summary is not None:  # None on an epoch without a tune evaluation
               print(self.fold, trainer.epoch, trainer.summary["tune/loss"])


   result = Pipeline(abmil, source=features, callback_factory=lambda context: [TuneLoss(context)]).run()

An observer only reads: it must not stop the run, change the learner or the
optimizer, or draw from the global random state. An exception from the factory or
from an observer fails the run, and ``run.yaml`` records it. :ref:`runtime-observers`
gives the fields an observer may read, the seed convention, the resume behaviour
and the failure policy.

.. autoclass:: soma.pipeline.FoldContext

Train the folds side by side
----------------------------

``Pipeline(config, devices=[...])`` trains the folds of a run with several folds
side by side, one new process per fold, on the devices you list. The run extracts
the features first, in your process, and writes the summary when every fold is
done. Each fold writes its output to ``fold_<k>/worker.log``. Without ``devices``,
the folds train one after another, in your process:

.. code-block:: python

   class TuneLoss:  # at module level: a fold's process imports it by name
       ...


   def tune_loss(context):
       return [TuneLoss(context)]


   if __name__ == "__main__":
       result = Pipeline(config, callback_factory=tune_loss, devices=["cuda:0", "cuda:1"]).run()

Each process receives the config, ``source`` and ``callback_factory`` pickled, so
they must pickle: a lambda or a nested function does not. Each process also imports
your script again, so put the call under ``if __name__ == "__main__":``. The folds
train in other processes, so ``result.fold_results`` is empty; read the folds from
the run directory. See :ref:`parallel-folds` for resume, failures and the run
layout.

Dense features over given images
--------------------------------

Dense extraction is an extraction setting, not a manifest kind: ``dense`` asks
for token grids and ``unit="tile"`` says each row is a pre-cropped image. The
grid recipe is slide2vec's ``DenseOptions`` (read spacing, supervision size,
padding, window, feature kind); batch size and precision are slide2vec's
``ExecutionOptions``:

.. code-block:: python

   from slide2vec import DenseOptions, ExecutionOptions

   import soma
   from soma import ImageManifest
   from soma.config import CacheOptions

   grids = soma.extract(
       ImageManifest.from_csv("segmentation.csv"),
       encoder="phikon",
       unit="tile",
       dense=DenseOptions(spacing_um=0.5, target_size=224),
       execution=ExecutionOptions(batch_size=64),
       cache=CacheOptions(enabled=True, root_dir="shared/cache"),
       output_dir="output/dense",
   )

   grid = grids.load("roi_001")  # float32: (feature_dim, grid_h, grid_w)
   geometry = grids.geometry("roi_001")

Annotation-sampled whole slides
-------------------------------

A table of whole-slide image and annotation paths becomes an annotation-sampled
grid extraction when the extraction carries an annotation vocabulary (hs2p's
``MaskSamplingConfig``) and a grid runs over whole slides. The grids are keyed
by ROI id; their ``rois`` name each ROI's slide, from which the slide cohort
derives the ROI cohort (each ROI inherits its slide's splits):

.. code-block:: python

   from hs2p import MaskSamplingConfig, SegmentationConfig, TilingConfig
   from slide2vec import DenseOptions, PreprocessingConfig

   import soma
   from soma import AnnotationManifest, Cohort, ImageManifest
   from soma.config import CacheOptions

   grids = soma.extract(
       ImageManifest.from_csv("slides.csv"),
       annotations=AnnotationManifest.from_csv("slides.csv"),
       encoder="phikon",
       dense=DenseOptions(spacing_um=0.5, target_size=512),
       extraction=PreprocessingConfig(
           tiling=TilingConfig(
               requested_spacing_um=0.5, requested_tile_size_px=512, tolerance=0.05, overlap=0.0
           ),
           segmentation=SegmentationConfig(method="hsv"),
           masks=MaskSamplingConfig(
               pixel_mapping={"background": 0, "tumor": 1},
               min_coverage={"tumor": 0.1},
               strategy="joint",
               output_mode="merged",
           ),
       ),
       cache=CacheOptions(enabled=True, root_dir="shared/cache"),
       output_dir="output/annotation-rois",
   )

   rois = Cohort.from_csv("slides.csv", "splits.csv").derived(grids.rois.children)
   label_maps = grids.rois.label_maps(size=(512, 512))  # the stored mask crops

Slides with no sampled ROI have no child, so they leave the ROI cohort;
``output/annotation-rois/extraction_provenance.json`` lists them.

Score and compare saved predictions
-----------------------------------

Each test split's ``predictions_<split>.parquet`` can be scored again, with
other metrics or subgroups, and compared across runs. Given two single-fold
runs over the same cohort:

.. code-block:: python

   from soma import evaluate
   from soma.evaluation import Predictions, compare

   targets = cohort.targets("test")
   abmil = Predictions.from_parquet(abmil_result.run_dir / "predictions_test.parquet")
   clam = Predictions.from_parquet(clam_result.run_dir / "predictions_test.parquet")

   evaluation = evaluate(abmil, targets, metrics=["auroc", "f1"], subgroups=["center"])
   p_values = compare([abmil, clam], targets, "auroc")

``compare`` gives the best set ``1.0`` and every other set the p-value of a
paired permutation test against it. See :doc:`evaluation` for the scoring
rules and :doc:`benchmarking` for leaderboards across many runs.

``soma.components()`` names the component kinds (aggregators, heads,
decoders, encoders, optimizers, ...); ``soma.components("aggregators")`` lists
one kind's registered components, each with its params and their defaults.
See :ref:`registering-components` for adding your own.

Predict new samples with a saved model
--------------------------------------

:func:`soma.learn.predict_loader` builds one loader over the samples to
predict. It has no fold and reads no target, so the samples need no label and
no split. Load a fold's bundle and predict the samples of a new cohort:

.. code-block:: python

   import pandas as pd

   import soma

   bundle = soma.load("runs/.../fold_0/bundle")
   # A sample_id column is enough. Read the ids as text, so 001 stays 001.
   samples = pd.read_csv("new_cohort.csv", dtype={"sample_id": str}, keep_default_na=False)
   # source: the features of the new samples, extracted as the bundle's were
   loader = soma.learn.predict_loader(source, samples, head=bundle.model.task_head)
   predictions = soma.predict(bundle.model, loader)

``records`` (here ``samples``) are a cohort's records or a frame with a
``sample_id`` column. The samples are predicted in their order. The batches are
the ones :func:`soma.learn.loaders` builds for the same samples, without the
targets. So a fold's test samples get the same predictions as from the fold's
test loader.

- The source must serve every sample. The loader refuses a sample without
  features and names it: leave such samples out.
- A patient-level source serves patient ids. Pass one record per patient, such
  as ``cohort.collapse("patient_id").records``.
- The loader is for set-shape models: vectors, bags and hierarchical bags. For
  a segmentation or detection bundle, use :func:`soma.predict_slides`.

.. autofunction:: soma.learn.predict_loader

Predict a cohort with a run's bundles
-------------------------------------

:func:`soma.predict_cohort` does these steps for each bundle of a run, and
writes the predictions to disk. Give it the run directory and the cohort:

.. code-block:: python

   import soma

   predictions = soma.predict_cohort(
       output_dir="predictions/new-cohort",
       bundles="runs/.../<run>",  # a run directory, or a list of bundles
       records="new_cohort.csv",  # sample_id and image_path, as in a run
       # the cache root of the run, to reuse the features it extracted
       features={"cache": {"root_dir": "cache/"}},
   )
   predictions["fold_0"].frame

Each bundle of a run records how its features were extracted: the encoder, the
extraction, the spacing policy and the precision. The function extracts the
features of the samples to predict with this recipe, through the feature
cache, as ``soma predict`` does. ``features`` sets only the cache and the
execution of the extraction, and ``extraction`` only the slide reader
(``{"tiling": {"backend": ...}}``).

A bundle saved by hand, or of a run that was handed its features, records no
recipe. Give the features of the samples, extracted as the bundles' were, as
``source``:

.. code-block:: python

   predictions = soma.predict_cohort(
       output_dir="predictions/new-cohort",
       bundles="runs/.../<run>",
       records="new_cohort.csv",  # a sample_id column is enough
       source=soma.data.CachedSetSource("features/"),
   )

The result maps each bundle's name to its predictions. A bundle's name is its
directory under ``output_dir``: ``fold_<k>`` for the bundles of a
cross-validated run.

- Each bundle writes ``predictions.parquet``, in the format a run writes.
- A sample without features has no row. ``not_predicted.parquet``, beside it,
  lists such samples with the reason.
- With ``splits``, ``subset`` and ``fold``, it predicts one split of the
  cohort. ``fold="bundle"`` gives each bundle the split of its own fold, such
  as the test samples it held out.
- A relaunch skips the bundles that are done. So you can run an interrupted
  call again.
- Before a bundle predicts, the identity of the features is compared with the
  one the bundle records, and a difference is refused.
  ``on_dtype_mismatch="warn"`` predicts from features stored at another dtype,
  with a warning, and ``check_features=False`` skips the check. See
  :ref:`cohort-feature-check`.
- The learner is rebuilt as the run built it, so a custom ``predict_step``
  runs. A learner built by hand that overrides ``predict_step``,
  ``forward_batch``, ``transfer_batch`` or ``head`` is refused, and so is a
  learner with parameters of its own, outside its model. Use
  :func:`soma.learn.predict_loader` and ``soma.predict(learner, loader)`` for
  them.

.. autofunction:: soma.predict_cohort

Segmentation and detection building blocks
------------------------------------------

The verbs ``soma.learn.loaders``, ``soma.fit``, ``soma.predict`` and
``soma.evaluate`` also cover feature grids. :ref:`grid-verbs` walks through a
complete run; these are the parts:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Object
     - Role
   * - :class:`soma.data.GridSource`
     - Cached feature grids, one ``(D, h, w)`` grid per sample
   * - :class:`soma.data.TileImageSource`
     - Pixels of pre-cropped tiles for the live path;
       ``TileImageSource.from_manifest(image_manifest, size=...)``
   * - :class:`soma.data.LabelMapSource`, :class:`soma.data.CachedLabelMapSource`
     - Segmentation targets: label masks, or the ROI mask crops stored by
       annotation sampling
   * - :class:`soma.data.PointSource`
     - Detection targets; ``class_remap`` and ``drop`` fold in the class scheme
   * - :func:`soma.extract.live_encoder`, :class:`soma.extract.FrozenEncoder`
     - A parameter-free frozen encoder stage that re-encodes pixels at every
       step
   * - :class:`soma.models.DenseModel`
     - ``encoder`` (optional) → ``adaptor`` (optional) → decoder → head
   * - :class:`soma.learn.DenseLearner`, :class:`soma.learn.GridBatch`
     - The grid learner and its batch (cached ``features`` or live ``pixels``,
       plus raw ``targets``)
   * - :class:`soma.learn.SegmentationAugment`
     - Joint image and label-mask or point augmentation for the live path
   * - :class:`soma.evaluation.LabelMapPredictions`,
       :class:`soma.evaluation.PointPredictions`
     - What ``soma.predict`` returns for a segmentation or detection head
   * - :func:`soma.evaluation.sweep_threshold`
     - Picks a detection score threshold on tune predictions
   * - :class:`soma.evaluation.SaveOverlays`,
       :class:`soma.evaluation.SaveProbabilities`,
       :class:`soma.evaluation.SaveHeatmaps`
     - ``predict`` callbacks that write overlays, softmax maps and heatmaps
   * - :class:`soma.testing.FakeEncoder`
     - A weight-free encoder stage for tests

Every target source has ``subset(sample_ids)`` to restrict it to one split.

Two tools apply a run's bundles to images larger than one tile:

- :func:`soma.predict_slides` (``soma predict``) predicts over whole slides,
  for segmentation or detection. It streams each slide tile by tile and writes
  one file per slide and bundle (for its memory use, see
  :ref:`whole-slide-cost`). Use it for slides, and to score them with ``soma
  evaluate``. See :doc:`whole-slide-inference`.
- ``SlidingWindowSegmentationPredictor.from_bundles(bundles)``
  (``soma.evaluation.sliding_window``) predicts segmentation over one image held
  in memory, and returns its label map. It slides the fold ensemble over the
  image and blends the softmaxes of overlapping tiles. Use it for a bounded
  image, such as an ROI or a region read from a slide, in a notebook. Load each
  fold's bundle with :func:`soma.load` and pass the list. Like
  :func:`soma.predict_slides`, it reads the image with the read spacing, read
  tolerance and slide reader the bundles record, so it reads the image as
  training did. Pass ``spacing_um=``, ``tolerance=`` or ``backend=`` to read it
  another way.

Both build each bundle's frozen encoder stage with
:func:`soma.pipeline.build.bundle_encoder_stage`. A bundle trained live carries
its stage. A bundle trained on cached grids records the encoder that extracted
them, and the helper builds that stage. ``from_bundles`` takes ``encoder=`` to
use another stage with the same frame.

.. autofunction:: soma.pipeline.build.bundle_encoder_stage

Task-free representation evaluation
-----------------------------------

Evaluate frozen tile embeddings with the fixed CRoMa v1 protocol by leaving out
the ``learner`` and setting ``evaluation.representation``. Save this as a YAML
config and run it with ``soma run config.yaml``:

.. code-block:: yaml

   cohort:
     records: dataset.csv
     splits: splits.csv
   features:
     encoder:
       name: phikon
   evaluation:
     representation:
       confounder_column: medical_center
       split: test
       evaluation_design: all
       m: 5
       alpha: 0.10

Selected dataset rows require non-empty ``label``, ``group_id`` (a metadata column
naming the non-independence group), and ``medical_center`` columns. The selected split must occur in exactly one fold;
cross-validation is unsupported. The cohort must provide enough same- and
other-confounder neighbours for ``m=5``; CRoMa raises if any selected sample
lacks them.

Representation runs return metrics in ``result.summary`` with an empty
``fold_results`` list. They fit no task head, so they write no predictions and no
bundle. Provenance
records the installed CRoMa version and encoder configuration, including output
variant. It does not include checkpoint hashes or an upstream fingerprint, so
these records alone cannot establish byte-identical weights or preprocessing.
See :doc:`croma-robustness-benchmark` for the registered cohorts and metrics.

.. _benchmark-api:

Reproduce a packaged benchmark programmatically
-----------------------------------------------

Every registered :doc:`benchmark <benchmarking>` is a Python object, so the
``soma reproduce`` flow is available from code, with results directly
comparable to the CLI's. The benchmarks live in the :mod:`soma.benchmark`
package, which ``import soma`` does not import: importing it (here through
``from soma.benchmark import get_benchmark``) registers them, after which
``soma.components("benchmarks")`` lists them:

.. code-block:: python

   import statistics

   import soma
   from soma.benchmark import get_benchmark
   from soma.pipeline import Pipeline

   [entry["name"] for entry in soma.components("benchmarks")]  # [..., "eva/bach", "hest/IDC", "ocelot"]
   benchmark = get_benchmark("eva/bach")

   manifest = benchmark.curate("/path/to/eva/bach", "runs/eva-bach/curated")

   measured = []
   for seed in benchmark.canonical_seeds:
       seed_root = f"runs/eva-bach/seed_{seed}"
       config = benchmark.build_config(
           encoder="uni2",                 # the axis a benchmark varies
           dataset_csv=manifest.dataset_csv,
           splits_csv=manifest.splits_csv,
           output_root=seed_root,
           seed=seed,
           # share one feature cache across seeds (extraction is seed-independent)
           overrides={"cache": {"enabled": True, "root_dir": "runs/eva-bach/cache"}},
       )
       result = Pipeline(config).run()
       metrics = benchmark.score(result.run_dir)
       measured.append(metrics[benchmark.primary_metric])

   print(statistics.fmean(measured))

``benchmark.expected(encoder="uni2")`` returns the packaged reference rows to
compare against, and ``benchmark.score(run_dir)`` alone re-scores an existing run
without retraining (the ``--from-run-dir`` fast path).

The one-call equivalent is ``soma.benchmark.run_benchmark``, the importable
orchestration behind ``soma reproduce`` itself: the canonical-seed loop, the
reference-row tolerance status, provenance stamping (git commit, slide2vec/croma
versions), and the results-ledger append used by the CLI. Its keywords
mirror the CLI flags, plus ``results_root`` so an external repository can append
``MeasuredRow`` rows to its own committed ledger instead of the packaged one
(``soma/benchmark/<protocol>/results.csv``):

.. code-block:: python

   from soma.benchmark import run_benchmark

   run_benchmark(
       "eva/bach",
       encoder="uni2",
       raw_root="/path/to/eva/bach",
       output_root="runs/eva-bach",
       record=True,
       # host the results ledger outside the soma checkout:
       # appends to <results_root>/eva.csv with full provenance
       results_root="/path/to/leaderboard-repo/results",
   )

Run an external benchmark specification
---------------------------------------

A project outside soma can own its benchmark protocol as a typed
``soma.benchmark.BenchmarkSpec`` — a config builder, the canonical seed set,
and a scorer — and hand it to ``soma.benchmark.run_benchmark_spec`` for
execution. soma runs every canonical seed with one shared feature cache and
returns the aggregated ``BenchmarkRunResult`` together with the per-seed
evidence roots, without touching the registry, reference tables, or ledger.
The result also carries the dataset, splits and test checksums that every seed
ran against.

By default each seed runs as ``Pipeline(config).run()``. Some protocols cannot
run through a ``Pipeline``: HEST fits a closed-form probe that only
``HestBenchmark.run`` executes. For those, set the spec's optional ``run``
field. soma then calls ``run(config)`` for each seed in place of the
``Pipeline``. The runner must return an object with ``dataset_checksum``,
``splits_checksum`` and ``test_checksum``, as a ``PipelineResult`` does. To
wrap a registered recipe, pass its runner along; ``getattr`` gives ``None``
for a recipe that a ``Pipeline`` runs:

.. code-block:: python

   from soma.benchmark import BenchmarkSpec, get_benchmark, run_benchmark_spec

   recipe = get_benchmark("hest/IDC")
   spec = BenchmarkSpec(
       name="my-leaderboard/hest-IDC",
       canonical_seeds=recipe.canonical_seeds,
       primary_metric=recipe.primary_metric,
       build_config=recipe.build_config,
       score=recipe.score,
       run=getattr(recipe, "run", None),
   )
   result = run_benchmark_spec(
       spec,
       dataset_csv="hest/IDC/curated/dataset.csv",
       splits_csv="hest/IDC/curated/splits.csv",
       encoder="uni2",
       output_root="runs/hest-IDC",
   )

Both ``run_benchmark`` and ``run_benchmark_spec`` take ``devices``, for example
``devices=["cuda:0", "cuda:1"]``, to run the seeds side by side, one process per
device. When a seed trains through a ``Pipeline`` on splits with more than one fold,
they spread each seed's folds instead, and the seeds run one after another. See
:ref:`parallel-seeds` for what this costs and what it asks of your script.

Runnable demonstrations live in ``examples/``
(`examples/README.md <https://github.com/clemsgrs/soma/blob/main/examples/README.md>`_):

* ``examples/external_benchmark_spec.py`` — build and execute a ``BenchmarkSpec``;
* ``examples/fixed_step_training.py`` — fixed optimizer-step training budgets
  (``TrainerConfig(max_steps=N)``);
* ``examples/portable_identity.py`` — manifest identity is portable across
  storage roots.
