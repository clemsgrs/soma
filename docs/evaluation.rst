Evaluation
==========

Scoring is two verbs with one noun between them. :func:`soma.predict` runs a model
over a loader and returns :class:`~soma.evaluation.Predictions`: one row per sample,
with the columns the task head declares. :func:`soma.evaluate` joins those
predictions with the cohort's targets by ``sample_id`` and returns an
:class:`~soma.evaluation.Evaluation`. Targets never travel inside predictions: they
come from :meth:`soma.data.Cohort.targets`, so predictions saved by a run, or made
outside soma, are scored the same way.

:func:`soma.predict` runs the model where its parameters live, or on the ``device`` it
is given (``"auto"``, ``"cpu"``, ``"cuda:1"``). A model with no parameter runs on the
GPU when there is one. A run predicts on its ``trainer.device``.

Score predictions
-----------------

.. code-block:: python

   import soma

   cohort = soma.Cohort.from_csv("dataset.csv", "splits.csv", targets=["label"])
   predictions = soma.Predictions.from_parquet("run/predictions_test.parquet")
   # or, after soma.fit: predictions = soma.predict(result.learner, fold.tests["test"])
   evaluation = soma.evaluate(
       predictions,
       cohort.targets("test"),
       metrics=["auroc", "balanced_accuracy"],
       subgroups=["center"],
   )
   evaluation.to_json("evaluation.json")

``evaluate`` scores exactly the ids it is given. It refuses a prediction
without a target and duplicate ids. For a target without a prediction, the
``unpredicted`` policy decides:

- ``"error"`` (the default) refuses to score. The error names the samples and
  the two ways forward: remove them from the cohort or the splits (or filter the
  targets), or set ``unpredicted="exclude"``.
- ``"exclude"`` scores the predicted samples only.

The metrics always hold three counts: ``num_samples`` (the targets),
``num_predicted`` and ``coverage`` (``num_predicted / num_samples``). A
coverage below 1 means the metrics leave samples out, so two evaluations with
different coverage may not score the same samples.

``soma evaluate`` does the same from the command line, with ``--unpredicted``
(see :doc:`cli`), without a run directory. ``--targets KEY=COLUMN`` reads a
target from a column with another name, as the head's ``targets`` param does
in a run.

``predict`` writes side artefacts through callbacks (see :ref:`custom-callbacks`):
``soma.evaluation.heatmaps.SaveAttention(dir)`` writes each bag's normalised tile
attention to ``<dir>/<sample_id>.npz``.

.. _unpredicted-samples:

Samples without features
------------------------

A slide whose tiling kept no tile has no features, so the model cannot predict
it. The feature manifest records it as ``empty``. With a patient-level encoder,
a patient has no features when none of its slides kept a tile. Neither has a
sample of any other status but ``success``, such as an extraction ``error``. A
run never invents a prediction for such a sample:

- In the train split, the sample is left out of training, and the fold's log
  line counts it. The policy below does not apply to train samples.
- In a tune or test split, the sample is a target without a prediction.
  ``evaluation.unpredicted`` decides what happens. It takes the same values as
  ``soma.evaluate``:

  .. code-block:: yaml

     evaluation:
       unpredicted: exclude   # the default is error

  With ``error``, the run stops at fold setup, after feature extraction and
  before any training. The error names the samples of every fold. With
  ``exclude``, each split is scored over the samples the model predicted. At the
  end of the run, a warning names each split whose coverage is below 1. The
  run-summary panel shows the coverage of the splits in the run summary, and
  ``soma leaderboard`` shows that of the split it ranks on (see
  :ref:`the summary keys <summary-keys>`).
- When no sample of the cohort has features, the run has nothing to train on.
  It stops after feature extraction, whatever the policy, and the error names
  each sample with its reason, such as ``no tiles``.

Next to the predictions of each test split, a slide, patient or tile run writes
``not_predicted_<split>.parquet``: one row per sample the model could not
predict, with ``sample_id`` and ``reason``: ``no tiles`` for an ``empty``
sample, else the feature status, such as ``feature status 'error'``. The file
is written even when it has no row. Segmentation and detection runs have no such file:
their predictions cover every sample of their targets, so they refuse
``unpredicted: exclude``.

:func:`soma.evaluation.compare` takes no policy: every prediction set must
predict every target. To compare sets that miss different samples, filter the
targets and the sets to the ids that every set predicts.

Migration
~~~~~~~~~

Earlier versions filled each sample without features with a constant fitted on
the train split (the class prior, the mean value, or a risk of 0.0), and scored
these rows with the real predictions. This fill is removed, with
``soma.evaluation.Baseline``, the ``is_placeholder`` column of the predictions,
and the ``num_real_samples`` and ``num_placeholder_samples`` metric keys:

- A run with a tune or test sample without features now stops by default.
  Remove the sample from the cohort or the splits, or set
  ``evaluation.unpredicted: exclude``.
- With ``exclude``, the metrics of such a run change: the filled rows no longer
  count. Read ``num_predicted`` where you read ``num_real_samples``.
- Code that filled predictions before :func:`soma.evaluate` passes
  ``unpredicted="exclude"`` instead, or filters the targets.
- A predictions file an earlier version wrote with filled rows is refused: drop
  the rows flagged ``is_placeholder``, then score the rest.

Choose metrics
--------------

``metrics`` is ``"default"`` (the family's defaults, listed in the :doc:`task zoo
<tasks>`), or a list of registry keys, dotted import paths and
``(predictions, targets) -> float`` callables. A callable receives the two frames
aligned by ``sample_id``, with labels already mapped to class indices.
:data:`soma.evaluation.metric_registry` lists each metric's families and direction;
a key outside the predictions' family is refused. In a config,
``evaluation.metrics`` takes the built-in names of the head's family (an empty
list means the defaults); score a metric of your own from Python, or with
``soma evaluate --metrics`` by its dotted path.

:func:`soma.evaluation.compare` runs a paired permutation test of several
prediction sets against the best one.

.. _subgroup-metrics:

Subgroup metrics
----------------

``evaluation.subgroups`` names ``dataset.csv`` columns whose distinct values
receive their own metrics:

.. code-block:: yaml

   evaluation:
     subgroups: [center, grade]

Each distinct value of a column is a group. A run scores the groups after the
fit, on tune and on each test split, and at every evaluated epoch during
training. Subgroups are for the set shape; the grid shape refuses them. The
plan also refuses a column name or a value that contains ``/`` or ``=``, because
the names below cannot hold it: rename it. It also refuses a column with the
name of one of the head's target keys (``label``, ``time``, ``event``, ...),
even if the head reads that target from another column: rename the metadata
column.

After the fit
~~~~~~~~~~~~~

For each column, every group with at least two samples gets the run's metrics
and its sample count, and the column gets the unweighted mean of each metric
over its groups. A significance test then compares each group with the
rest of the split by permuting group membership 1,000 times; it needs at least
10 samples in the group and two in the remainder. Patient-level runs read each
patient's metadata from its first slide. Each fold writes the results to
``subgroup_metrics_<split>.json`` for tune, with or without ``holdout_test``,
and for each test split the run scores:

.. code-block:: json

   {
     "metrics": {"center": {"A": {"auroc": 0.812, "n": 40}, "B": {"auroc": 0.706, "n": 35}}},
     "mean_over": {"center": {"auroc": 0.759, "auroc_groups": 2}},
     "stats": {"center": {"A": {"auroc": 0.214}, "B": {"auroc": 0.221}}}
   }

``stats`` holds the p-values of the significance test. A group whose metric is
NaN, such as an AUROC over one class or a C-index without comparable pairs, is
left out of the mean, and ``<metric>_groups`` counts the groups that are in it.
With no finite group, the mean is NaN.

``summary.json`` holds the same values under the split's name:
``test/center=A/auroc`` for one group and ``test/mean_over_center/auroc`` for the
mean, with ``_mean``, ``_std`` and ``_nan_folds`` over several folds (see
:ref:`the summary keys <summary-keys>`). The sample counts, the ``_groups``
counts and the p-values stay in the file.

During training
~~~~~~~~~~~~~~~

At every evaluated epoch, the trainer also scores each group of the tune split,
and of the train split when ``trainer.eval_train`` is on (see
:ref:`train-pass`). For each column it logs the loss and the metrics of each
group, and their unweighted mean over the column's groups:

- ``tune/<column>=<group>/loss`` and ``tune/<column>=<group>/<metric>``;
- ``tune/mean_over_<column>/loss`` and ``tune/mean_over_<column>/<metric>``, with
  ``<name>_groups`` counting the groups in each mean;
- the same names under ``train/`` with the train pass.

The rules are the same as after the fit: a group needs two samples, and a NaN
group is left out of the mean. These values go to ``training_history.json``
(see :ref:`logged-values`); the progress panel shows only the pooled values and
the monitors. They cover the samples with features, as the scores after the
fit do (see :ref:`unpredicted-samples`).

A tune mean over groups can be the monitor (see :ref:`monitors`), but the value
of one group cannot: a fold's tune split can lack the group.

.. code-block:: yaml

   evaluation:
     subgroups: [center]
   trainer:
     callbacks:
       - {name: checkpoint, params: {monitor: tune/mean_over_center/auroc, mode: max}}
       - {name: early_stopping, params: {monitor: tune/mean_over_center/auroc, mode: max}}

A group's loss is the head's loss over the samples of the group alone, as
``tune/loss`` is the loss over the whole split. For a loss that is a mean over
samples, it is the mean of the group's per-sample losses. For a Cox head, it is
the partial-likelihood loss over the group's own risk sets: each group is a
stratum. The groups' losses then do not average to ``tune/loss``, whose risk
sets span the whole split. The loss of a group without an event is NaN, and the
mean over groups leaves it out.

A learner needs the ``subgroup_summary`` hook to run with subgroups. The ``mil``
learner has it; a custom learner may need to add it (see :ref:`custom-learner`).

Holding out test data
---------------------

Set ``evaluation.holdout_test: true`` to train and report tune results without
test inference or test artifacts. Checkpoint selection and tune evaluation
continue normally. This supports selecting a candidate on tune results before
evaluating it on the held-out test cohort. ``summary.json`` then holds the tune
metrics, subgroups included, under ``tune/``. Without ``holdout_test``, it holds
the test splits only.

Test identities are recorded in ``test_results.json``. Re-scoring an already
recorded test identity is skipped unless ``evaluation.overwrite_test: true``;
resuming unfinished folds is allowed. See :doc:`outputs` for experiment identity.

.. _grid-predictions:

Segmentation and detection predictions
--------------------------------------

For a segmentation or detection head, :func:`soma.predict` runs the head's
``postprocess`` and returns one of two prediction types instead of a table, and
:func:`soma.evaluate` scores it against a target source rather than a targets
frame:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - :class:`~soma.evaluation.LabelMapPredictions`
     - :class:`~soma.evaluation.PointPredictions`
   * - Holds
     - One ``(H, W)`` uint8 label map per sample
     - A frame ``sample_id, x, y, class, score`` in level-0 pixels, plus every
       sample id (a sample with no detection is still scored)
   * - Saved as
     - ``save(dir)``: one PNG per sample and ``index.parquet``;
       ``load(dir)`` reads it back
     - ``to_parquet(path)`` / ``from_parquet(path)``
   * - Scored against
     - :class:`~soma.data.LabelMapSource` or :class:`~soma.data.CachedLabelMapSource`
     - :class:`~soma.data.PointSource`
   * - Metrics
     - ``mean_dice``, ``mean_iou``, ``dataset_global_mean_dice``,
       ``foreground_mean_dice``, ``dice_per_class``
     - ``mean_f1``, ``f1_per_class``, ``precision``, ``recall``,
       ``mean_f1_per_image``

Label maps are scored from per-sample confusion counts. Points are matched to
the annotations per class within the matching distance δ, with Hungarian
assignment by default. A metric given as a ``{name, params}`` leaf can change
the matching: ``matching: greedy`` matches by descending score, and
``match_distance`` overrides δ (in level-0 pixels).

Point predictions keep every peak above the head's ``min_score``. Choosing an
operating point is a separate step: ``with_threshold`` takes one threshold or a
``{class: threshold}`` mapping, and :func:`~soma.evaluation.sweep_threshold`
picks the threshold that maximises a metric on the given targets (one per
class with ``per_class=True``). Sweep on tune and apply the result to test:

.. code-block:: python

   import soma
   from soma.evaluation import PointPredictions, sweep_threshold

   targets = soma.data.PointSource.from_manifest(soma.AnnotationManifest.from_csv("dataset.csv"))
   tune = PointPredictions.from_parquet("run/predictions_tune.parquet")
   test = PointPredictions.from_parquet("run/predictions_test.parquet")

   threshold, _ = sweep_threshold(tune, targets.subset(tune.sample_ids), per_class=True)
   evaluation = soma.evaluate(
       test.with_threshold(threshold),
       targets.subset(test.sample_ids),
       metrics=[{"name": "mean_f1", "params": {"matching": "greedy"}}],
   )

Grid ``predict`` callbacks write side artefacts:
:class:`~soma.evaluation.SaveOverlays` (predictions and supervision drawn over the
tile), :class:`~soma.evaluation.SaveProbabilities` (per-sample float16 softmax,
segmentation) and :class:`~soma.evaluation.SaveHeatmaps` (per-sample float16
heatmaps, detection), for example
``soma.predict(learner, loader, [SaveOverlays("overlays/test", images=images)])``.

Per-sample confusion matrices are recomputable from saved label maps with
:func:`soma.evaluation.confusion_records`.

``soma evaluate`` also accepts a label-map directory or a points parquet. It
scores label maps against the masks in the cohort CSV's ``label_mask_path``
column and points against the files in its ``points_path`` column; both must
already hold class indices. ``--threshold`` keeps the points scoring at least
that value.

``soma evaluate`` also scores the label TIFFs and points files that
``soma predict`` writes over whole slides. See :doc:`whole-slide-inference`
for the rules: pixels that were not predicted, ignore masks, thresholds, and
why slide scores are not comparable to a run's test metrics. For the other
bundles, ``soma evaluate`` scores one bundle's directory of a ``soma predict``
output; see :ref:`cohort-score`.

Reference
---------

.. autoclass:: soma.config.EvaluationConfig

.. autofunction:: soma.evaluation.predict

.. autofunction:: soma.evaluation.evaluate

.. autoclass:: soma.evaluation.Predictions
   :members:

.. autoclass:: soma.evaluation.Evaluation
   :members:

.. autofunction:: soma.evaluation.compare

.. autoclass:: soma.evaluation.LabelMapPredictions
   :members: save, load

.. autoclass:: soma.evaluation.SlideLabelMaps
   :members: sample_ids, classes, backend, mask_backend

.. autoclass:: soma.evaluation.SlidePoints
   :members: sample_ids, classes, class_scheme, match_distance_um, threshold, mask_backend, with_threshold

.. autoclass:: soma.evaluation.PointPredictions
   :members: with_threshold, to_parquet, from_parquet

.. autofunction:: soma.evaluation.sweep_threshold

.. autofunction:: soma.evaluation.confusion_records
