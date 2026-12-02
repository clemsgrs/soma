.. _cohort-prediction:

Predict a new cohort
====================

A slide-level, patient-level, tile-level or MIL run saves one bundle per fold
(see :ref:`model-bundle`). Such a bundle predicts one row per sample: an image,
a slide or a patient. To predict samples that the run did not see, such as an
external test set, two commands do the work:

- ``soma predict CONFIG`` extracts the features of the new samples as the run
  extracted its own, and writes one predictions file per bundle.
- ``soma evaluate <output_dir>/<bundle> --cohort dataset.csv`` scores one
  bundle's predictions against the cohort's targets.

Prediction needs no target. Only scoring needs one. For a segmentation or
detection bundle, see :doc:`whole-slide-inference`.

.. _cohort-predict:

Predict
-------

Write a config with three sections:

.. code-block:: yaml
   :caption: predict.yaml

   predict:
     output_dir: predictions/tcga-test
     bundles: runs/tcga            # a run directory: the bundle of each fold
     batch_size: 1
     num_workers: 0
     devices: [0]                  # one device
     on_dtype_mismatch: error      # or warn
   cohort:
     records: dataset.csv
     splits: splits.csv
     subset: test
     fold: bundle                  # each bundle's own fold, or a fold number
   features:
     cache:
       root_dir: cache/            # the run's cache root: its features are reused
     execution:
       batch_size: 256
       num_workers_per_gpu: 8

Then run it:

.. code-block:: bash

   soma predict predict.yaml

Each bundle records how its run extracted the features: the encoder, the
extraction, the spacing policy and the precision (the feature recipe, see
:ref:`model-bundle`). ``soma predict`` extracts the features of the samples to
predict with this recipe, through the feature cache. With the run's cache
root, the features that the run already extracted are reused, and nothing is
extracted again. All bundles must record the same recipe. A bundle that
records none is refused: predict it in Python with a feature source (see
:ref:`cohort-python`).

Two kinds of recipe come from an older soma:

- A recipe that reads tiles or tile coordinates from archives
  (``read_tiles_from`` or ``read_coordinates_from``) is refused, because soma
  no longer reads such archives (see :ref:`preprocessing-archives-and-paths`).
  Predict the bundle in Python with a feature source.
- A recipe that holds a relative SAM2 path is read from the directory that
  ``soma predict`` is launched from, with a warning that names the path. The
  cache keys now hold the absolute path, so the run's features are not
  reused, and the feature check (see :ref:`cohort-feature-check`) refuses the
  new features for a bundle that records the identity of its features.

Relative paths resolve against the working directory. The keys:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Key
     - Meaning
   * - ``predict.output_dir``
     - Where the plan, the provenance and the predictions go. Required.
   * - ``predict.bundles``
     - The trained bundles: one bundle directory, a list of them, or one run
       directory. A run directory stands for its bundles: ``fold_<k>/bundle``
       for each fold, or ``bundle``. All must have one unit (image, slide or
       patient) and one feature dimension. Required.
   * - ``predict.batch_size``
     - Samples per batch (default 1).
   * - ``predict.num_workers``
     - Worker processes that load the features (default 0).
   * - ``predict.devices``
     - One device, such as ``[0]`` or ``["cpu"]``. By default, the GPU when
       one is visible, else the CPU. The extraction runs as
       ``features.execution`` says.
   * - ``predict.on_dtype_mismatch``
     - ``error`` (default) or ``warn``: what features stored at another dtype
       than the bundles' do. See :ref:`cohort-feature-check`.
   * - ``cohort.records``
     - The samples: a CSV with ``sample_id`` and ``image_path``, and the
       columns the run's extraction read: ``mask_path`` when its segmentation
       method is ``precomputed_mask`` or its ``masks`` are an annotation
       vocabulary, ``coordinates_path`` when the run was given each slide's
       tiles. Otherwise, the masks are not read, and a warning says how many
       slides have one (see
       :ref:`preprocessing-segmentation-masks`). A patient-level bundle also
       needs ``patient_id``. No target is read. Required.
   * - ``cohort.splits``
     - A splits CSV. Without it, every row of ``records`` is predicted.
   * - ``cohort.subset``
     - The split to predict (default ``test``). It needs ``cohort.splits``.
   * - ``cohort.fold``
     - The fold of that split (default 0), or ``bundle``: each bundle predicts
       the split of the fold it was trained on, such as the test samples it
       held out. It needs ``cohort.splits``.
   * - ``features.cache``
     - The feature cache (the ``features.cache`` schema of :doc:`caching`).
       ``root_dir`` defaults to ``<output_dir>/cache``: set it to the run's
       cache root to reuse its features. ``dtype`` is not taken from the
       bundles: set it to the run's ``features.cache.dtype`` when the run set
       one.
   * - ``features.execution``
     - How the extraction runs (the ``features.execution`` schema). Its
       ``precision`` is the bundles', and another value is refused.
   * - ``extraction.tiling.backend``
     - The hs2p reader of the slides, when not the one the run used (a warning
       says so). The reader is part of the cache key, so the feature check
       refuses it for bundles that record the identity of their features.

The bundles decide every other key of ``features`` and ``extraction``. Setting
one of them to another value than the bundles' is refused.

.. _cohort-outputs:

What it writes
--------------

.. code-block:: text

   <output_dir>/
   ├── plan.yaml          the resolved config; soma predict replays it
   ├── provenance.json    the soma, hs2p, slide2vec and torch versions, each
   │                      bundle's name, path and SHA-256 (with cohort.fold:
   │                      bundle, also its fold and fold_assignments), and the
   │                      identity of the features (feature_source)
   ├── extraction/        the record of the extraction (tiling, features)
   ├── fold_0/            one directory per bundle
   │   ├── predictions.parquet     one row per predicted sample
   │   └── not_predicted.parquet   the samples without features, and why
   └── fold_1/

Each bundle's directory is named by the end of its path
(``runs/tcga/fold_0/bundle`` writes to ``fold_0/``).

- ``predictions.parquet`` has the format of a run's
  ``predictions_<split>.parquet``: ``sample_id`` and the columns of the task
  head. A patient-level bundle writes one row per patient, with the patient id
  as ``sample_id``. The rows are in the order of ``splits`` when it is given,
  else of ``records``.
- No prediction is made up. A sample without features has no row, and
  ``not_predicted.parquet`` lists it (``sample_id``, ``reason``). The reason is
  ``no tiles``, ``feature status '<status>'`` or ``not in the source``. The
  file is written even when it has no row. When no sample to predict has
  tiles, ``predictions.parquet`` has no row, and ``not_predicted.parquet``
  lists every sample.

With the run's cache root, ``cohort.fold: bundle`` and ``cohort.subset: test``,
each bundle's ``predictions.parquet`` holds the same bytes as the run's own
``fold_<k>/predictions_test.parquet``.

.. _cohort-resume:

Resume
------

``soma predict`` resolves the config into a plan and writes it to
``<output_dir>/plan.yaml`` before it extracts anything. In the plan, every path
is absolute, a run directory is replaced by the list of its bundles, and the
recipe read from the bundles is spelled out under ``features`` and
``extraction``. ``soma predict <output_dir>/plan.yaml`` replays it.

A bundle is done when its ``predictions.parquet`` exists. A launch predicts
only the bundles that are not done, and extracts only their samples. The
extraction resumes through the cache. So a stopped prediction resumes when you
launch it again.

``provenance.json`` is written just before the first bundle predicts. From then
on, a launch into the same output directory is refused when:

- its plan differs from ``plan.yaml``. The error names the keys that differ.
  ``predict.devices``, ``predict.num_workers``, ``predict.batch_size``,
  ``predict.on_dtype_mismatch`` and ``features.execution`` (but its
  ``precision``) may change;
- a bundle changed, or another feature source is given;
- the records or the splits give a bundle that is done other samples than it
  predicted.

A launch that stopped before ``provenance.json`` was written, such as at the
feature check, predicted nothing. You can launch it again with another config.
Then soma first deletes the tiling and the features that the stopped launch
wrote under ``extraction/``, so the new launch does not read them. The cache
keeps its features. If ``extraction/tiling`` or ``extraction/features`` holds
cache entries, the launch is refused instead: choose another
``predict.output_dir`` or ``features.cache.root_dir``.

.. _cohort-feature-check:

The feature check
-----------------

A bundle predicts well only from the features it was trained on. Before a
bundle predicts, soma checks that the features are those.

A bundle's ``provenance.json`` records the identity of the features its run
read, as ``feature_source`` (see :ref:`model-bundle`). When the run read them
from soma's feature cache, the identity is the record of the cache entry:
``cache_key``, ``artifact_kind``, ``encoder_name``, ``feature_type``, ``dtype``
and ``feature_identity``, the feature identity that slide2vec wrote (the
encoder's code, its output variant, the precision, the tile size, the image
transform; see :ref:`feature-identity`).

soma reads the same record from the cache entry that the features to predict
come from, and compares the two field by field. The slide2vec version that last
verified the feature identity is not compared: when a newer slide2vec extracts
the same features, the cache records the new version and keeps the identity.

A difference is refused before any bundle predicts. The error names each field
that differs, with the recorded and the current value. For example::

   Refusing to predict. The source's features are not the ones bundle(s)
   ['/runs/tcga/fold_0/bundle', '/runs/tcga/fold_1/bundle'] were trained on:
   they differ in feature_identity.encoder_code.fingerprint (recorded
   '3a7c…', current '9f02…').

Features stored at another dtype
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The dtype in which the cache stores the features (``fp16`` or ``fp32``) is
part of the cache key and of slide2vec's feature identity
(``feature_dtype``). Features stored at another dtype differ from the bundle's
by rounding only. ``predict.on_dtype_mismatch`` decides what they do:

- ``error`` (default): they are refused, like any other difference.
- ``warn``: they are predicted from, with a warning, when all that differs
  follows from the dtype: the ``dtype``, the ``feature_dtype`` and the cache
  key. soma rebuilds the cache key of the features at the bundle's dtype, and
  the result must be the key the bundle records. Any other difference is still
  refused.

``soma predict`` does not take ``features.cache.dtype`` from the bundles. When
the run set it (for example ``fp16``), set the same value in the prediction
config, or the check finds another dtype.

Another slide reader
~~~~~~~~~~~~~~~~~~~~

The slide reader (``extraction.tiling.backend``) is part of the cache key. So
features extracted with another reader than the run's have another cache key,
and the check refuses them. The error names both readers.

Nothing to compare
~~~~~~~~~~~~~~~~~~

- A bundle that records an identity, and features that have none, are refused.
  This is the case of a source that does not read a soma feature cache, and of
  features extracted with ``features.cache.enabled: false``.
- A bundle that records no identity is predicted without the check, and one
  warning names such bundles. This is the case of a bundle saved with
  :func:`soma.save`, and of a run that read its features outside a soma cache
  (``soma run --feature-dir``, a ``source``, or ``features.cache.enabled:
  false``).
- When no sample to predict has tiles, the features of a ``soma predict``
  config are not checked: nothing was encoded, so nothing has an identity to
  compare, and nothing is predicted.

The features of a ``soma predict`` config are checked after they are extracted.
When the check refuses them, the extracted features stay in the cache.

Skip the check
~~~~~~~~~~~~~~

In Python, ``soma.predict_cohort(..., check_features=False)`` predicts without
the check. A prediction config has no such key, and refuses
``predict.check_features``.

.. _cohort-score:

Score
-----

``soma evaluate`` scores one bundle's predictions per call. Pass the bundle's
directory, and the split you predicted. With ``cohort.fold: bundle``, each
bundle predicted its own fold: pass that fold with ``--fold``.

.. code-block:: bash

   for fold in 0 1 2 3 4; do
     soma evaluate predictions/tcga-test/fold_$fold --cohort dataset.csv \
       --splits splits.csv --fold $fold --out fold_$fold.json
   done

- The metrics are the ones the bundle records (the run's
  ``evaluation.metrics``). ``--metrics`` names others.
- The targets are read from the cohort columns the run read. The bundle
  records them as ``targets`` (see :ref:`model-bundle`): a run whose head
  read ``label`` from the column ``grade`` (``targets: {label: grade}``) is
  scored against ``grade``. ``--targets KEY=COLUMN`` reads a key from another
  column, and keeps the recorded column of the other keys. Repeat it for each
  key. A key that is not a target of the predictions is refused.
- A bundle written before soma recorded the columns, or saved by hand with
  :func:`soma.save`, records none. Its targets are read from the columns
  named as the keys (``label``, ``value``, or ``time`` and ``event``). When
  the cohort has no such column, the error says to give it with
  ``--targets``.
- soma reads the bundle's unit, metrics and target columns from the bundle
  itself, which it finds through the ``provenance.json`` of the output. The
  bundle must still be at the path that ``provenance.json`` records.
- ``--splits``, ``--split``, ``--fold`` and ``--subgroups`` work as for a
  predictions parquet (see :doc:`cli`).
- A patient-level bundle is scored with one target per patient. Pass the same
  cohort CSV as to ``soma predict``: soma merges each patient's slides, which
  must agree on their targets, and the splits with them.
- A target without a prediction follows ``--unpredicted``. ``error`` (default)
  refuses to score, and names each such sample with the reason that
  ``not_predicted.parquet`` gives. ``exclude`` scores the predicted samples
  only. The metrics hold ``num_samples`` (the targets), ``num_predicted`` and
  ``coverage`` either way.
- The output directory itself is refused: name one bundle's directory.

With the run's cache root and ``cohort.fold: bundle``, each fold's scores are
the run's own test metrics for that fold.

.. _cohort-python:

Python
------

:func:`soma.predict_cohort` takes one keyword per config key:

.. code-block:: python

   import soma

   predictions = soma.predict_cohort(
       output_dir="predictions/tcga-test",
       bundles="runs/tcga",
       records="dataset.csv",
       splits="splits.csv",
       subset="test",
       fold="bundle",
       features={"cache": {"root_dir": "cache/"}},
   )
   predictions["fold_0"].frame

It returns each bundle's predictions by the name of its directory. It can also
predict from features that are already extracted: pass them as ``source``. This
is the way to predict a bundle that records no feature recipe, such as a bundle
saved with :func:`soma.save` or one of a run that was handed its features:

.. code-block:: python

   predictions = soma.predict_cohort(
       output_dir="predictions/new-cohort",
       bundles="runs/tcga",
       records="new_cohort.csv",  # a sample_id column is enough
       source=soma.data.CachedSetSource("features/"),
   )

With ``source``, ``features`` and ``extraction`` are refused, and the feature
check compares the identity of ``source``. A
:class:`~soma.data.CachedSetSource` over a cache entry, or over a run's
``features`` directory, reads the record of its cache. To score in Python, pass
the predictions and the cohort's targets to :func:`soma.evaluate`:

.. code-block:: python

   cohort = soma.Cohort.from_csv("dataset.csv", "splits.csv", targets=["label"])
   evaluation = soma.evaluate(predictions["fold_0"], cohort.targets("test", fold=0), unpredicted="exclude")

For a patient-level bundle, score against ``cohort.collapse("patient_id").targets(...)``.
When the run read its targets from other columns, pass the mapping that the
bundle's ``preprocessing.json`` records as ``targets``.
