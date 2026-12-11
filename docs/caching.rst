Caching
=======

The shared cache reuses tiling and frozen features across compatible runs.
Run-specific bundles, predictions, and metrics live in :doc:`outputs`.

The cache configuration is ``features.cache``, a :class:`soma.config.CacheOptions`.

.. autoclass:: soma.config.CacheOptions

Cache layout
------------

Every cache lives under one root directory. Each kind of cache has its own
subdirectory, and each entry is a directory named by its cache key:
``<root>/<kind>/<key>``. For example:

.. code-block:: text

   <root>/
   ├── tiling/<key>/         tissue masks, tile coordinates and previews
   ├── tile/<key>/           tile features of whole slides
   ├── image/<key>/          features of pre-cropped images
   ├── slide/<key>/          slide embeddings
   ├── patient/<key>/        patient embeddings
   ├── hierarchical/<key>/   region embeddings
   ├── dense_image/<key>/    dense grids of pre-cropped images
   ├── dense/<key>/          dense grids of slide ROIs
   └── roi_sampling/<key>/   ROIs sampled from annotation masks

Set ``features.cache.root_dir`` to choose the root. When it is unset, the root is
``<output_root>/cache``: ``<run.output_dir>/cache`` for a pipeline run, and
``<output_dir>/cache`` for :func:`soma.extract`.

soma writes no cache outside the root, so you can move, copy or delete a cache
as one directory. After a move, soma reuses the features. It tiles the slides
again once, because a tiling entry records the absolute paths of its files.
New runs reuse a moved cache, but finished runs still point at the old path,
so keep the old path (for example as a symlink) while you need those runs.

Several runs and several encoders can share one root. A tiling entry depends only
on the preprocessing settings, so every encoder with the same preprocessing
reuses it.

A cache root and a run's output directory must be different directories, because
both hold a ``tiling/`` directory. soma refuses a run that would mix them.
It also refuses a cache root at or inside a payload directory of the run's
features, such as ``<output_dir>/features/tile_embeddings``, because a cached
extraction deletes those directories.
For the same reason, a cached extraction into ``<output_dir>`` is refused when one
of those directories already holds another cache root.
It is also refused when ``<output_dir>/features`` is a cache entry, for example
through a symlink.

Cache reuse rules
-----------------

Tiling is reused per sample when preprocessing matches. Features also require
matching encoder and execution settings; patient embeddings are reused per
patient. Datasets with overlapping samples can share their payloads while
extracting only the missing samples.

With ``features.extraction.tiling.backend: auto`` or ``mask_backend: auto``, a
tiling is also reused only if each slide and its mask would still be read by the
readers recorded for them. If a reader changed, soma tiles the slides again. To check
this, soma opens every slide and mask, in parallel over
``features.execution.num_preprocessing_workers`` threads, and prints
``… probing slide backends`` with a count. It does this only when the tiling
entry is otherwise complete: a cache miss, an explicit reader, and the run that
has just tiled the slides open no file for this check.

Sample identity includes ``sample_id``, ``image_path``, ``mask_path``, and the
optional ``spacing_at_level_0`` declaration, read from each row of the image
manifest. ``mask_path`` is the tissue or annotation-sampling mask, and it is part
of the identity only when the extraction reads it: under
``segmentation.method: precomputed_mask``, or as the annotation raster of
annotation sampling (see :ref:`preprocessing-segmentation-masks`). Segmentation's
``label_mask_path`` is excluded from ordinary feature identity but participates in
the separate ROI-sampling cache. Delete affected caches before replacing source
files in place.

Annotation sampling caches each slide's ROI origins and mask crops under the
slide's identity, with its ``label_mask_path``. An ROI's grid is keyed by the ROI
id (``<slide>__x<x>_y<y>``) over its slide's image row, so a relaunch over the same
slides reuses both the ROIs and their grids.

On a complete cache hit, soma does not load the foundation encoder, except once
after a slide2vec upgrade (see `Feature identity`_). It still checks the encoder's
code, which needs no encoder. On a miss,
slide2vec extracts and persists features through its public ``Model`` interfaces.
For pooled slide encoders, soma passes the artifacts from ``Model.embed_tiles``
to ``Model.aggregate_tiles``. soma owns cache identity and completeness checks;
slide2vec owns extraction progress and writes to the selected directory.

A sample counts as cached only when an extraction committed its signature to
``cache_metadata.json``. Features found on disk without a committed signature,
for example after an interrupted run, are never signed from the cache manifest.
soma hands them back to slide2vec, which checks them or extracts them again.

.. _cache-shared-by-launches:

Launches that share a cache
---------------------------

Several launches can start on one cache root at the same time, for example one
launch per fold with ``run.folds`` and a shared ``run.run_id``. They wait for each
other instead of extracting the same samples twice.

Each entry holds a lock file, ``entry.lock``, next to its ``cache_metadata.json``.
A launch first reads the entry without the lock. When every sample it needs is
there, it is a cache hit: it takes no lock and creates no lock file. Otherwise it
takes the entry's lock, reads the entry again, and extracts only what is still
missing. A launch that finds the lock taken waits until it is free. It then finds
the samples the other launch extracted, and extracts only the rest. If the other
launch died, it extracts what that launch left.

Each entry has its own lock. A launch holds the tiling entry's lock while it tiles,
and its feature entry's lock while it extracts. So two launches with different
encoders on the same slides wait for each other only while one of them tiles. A
slide or patient extraction also holds the lock of the tile entry it aggregates
from. Launches that need different samples of one entry take turns: they do not
extract their parts side by side.

A launch that waits logs one line that names the entry and the launch it waits
for: its host, its process id and the time it took the lock. It logs a second line
when it gets the lock::

    Waiting for the tile cache entry <root>/tile/<key>, held by process 4242 on node-1 (since 2026-12-11T09:30:12+01:00).
    Got the tile cache entry <root>/tile/<key>.

There is no timeout: a launch waits as long as the other one extracts. The lock is
an ``flock``, which the system releases when its holder dies, so a killed launch
leaves no lock behind. A directory that holds only ``entry.lock`` is no entry yet.

Launches of one run id also take turns in the run directory (see
:ref:`parallel-folds`).

The lock has limits:

- Where the file system refuses ``flock``, soma logs a warning and goes on without
  the lock. The launches then race: they can extract the same samples, and one
  launch can drop what another one recorded in ``cache_metadata.json``.
- On a network share mounted with the ``soft`` option, for example a CIFS share, a
  network cut can make the server drop a lock while its holder still runs. The
  launches then race in the same way, and soma does not detect it.
- The lock has been tested on a local disk only. Whether it holds between
  machines on a network share is still to be checked
  (`#822 <https://github.com/clemsgrs/soma/issues/822>`_).

Where the lock cannot be trusted, run one extraction first, alone. The launches
that follow then find every sample in the cache, and take no lock.

Pre-cropped images
------------------

For a tile-level run (one image per row, a tile encoder without an aggregator),
soma passes every image that needs work to one
``Model.embed_images`` call, whatever the dataset size:

1. soma resolves the cache. An image counts as cached when its signature is
   committed and both ``<sample_id>.pt`` and ``<sample_id>.meta.json`` exist.
   One directory listing decides this; soma reads no sidecar on a cache hit.
2. soma removes the committed signatures of the other images from
   ``cache_metadata.json``. After a failure, these images stay unsigned until
   an extraction succeeds, even if a later run requests another source path for
   them or only a subset of the dataset.
3. slide2vec reuses an image whose payload and sidecar record its source path
   and the current feature identity. It encodes every other image. soma passes
   ``on_image_mismatch="reencode"``, so an image recorded for another source
   path is replaced.
4. soma writes the feature dimension, the signatures and, for a new cache, the
   feature identity in one final update of ``cache_metadata.json``.

If the run stops, the next run resumes inside slide2vec: completed images are
not encoded again. ``cache_metadata.json`` is always replaced atomically, so a
failed write leaves the previous record readable.

Validation
----------

- By default, feature cache validation checks metadata identity and payload
  existence. Dense grids also validate their per-sample sidecar metadata
  (feature dimension, grid shape, target/encoded geometry, and — for
  ``cls_attention`` grids — the attention selection) before reuse, without
  loading the tensor payload. Set
  ``features.cache.validate_payloads: true`` to load cached tensors and verify rank,
  feature dimension, and dense grid shape before accepting a cache hit. This
  catches corrupt or wrong-shaped payloads, but it adds I/O proportional to the
  number of cached feature files.
- Cache metadata stores a normalized ``feature_type``:

  - ``tile``: 1-D embeddings of pre-cropped images (tile-level runs)
  - ``bag``: 2-D WSI tile-bag embeddings
  - ``slide``: 1-D slide-level embeddings
  - ``patient``: 1-D patient-level embeddings
  - ``hierarchical``: 3-D hierarchical embeddings
  - ``dense_grid``: 3-D dense segmentation/detection grids with shape stored in sidecars

Extraction geometry
-------------------

Feature caches record the requested tile size, the size read from the slide,
and the effective encoder input size. Only effective input size is validated
on reuse: soma can derive it from configuration and the encoder registry without
loading the model.

A mismatch raises ``CacheGeometryMismatch`` with both sizes. Delete the cache
directory to re-extract or choose a different cache root. This prevents reuse of
features whose spatial extent differs from the current encoder input.

Geometry checks cannot detect pixel-processing changes that preserve size. A
change of the encoder's image transform is detected by the feature identity
check below. A change in how slide2vec reads a tile from the slide, such as a
different interpolation kernel, is not detected: delete the affected cache
directories, or select a fresh ``features.cache.root_dir``, when upgrading slide2vec
across such a change.

.. _feature-identity:

Feature identity
----------------

A feature cache key covers the encoder name, the output variant, the precision and
the geometry. It does not cover the encoder's code or its image transform. An edit
to the encoder, or a slide2vec release, can change the features and leave the key
unchanged.

slide2vec records the feature identity of every embedding and grid it writes: the
encoder and its code, the output variant, the precision, the geometry and the image
transform. When soma writes the first features of a cache, pooled or dense, it
copies this identity into ``cache_metadata.json`` together with the slide2vec
version. For example:

.. code-block:: json

   {
     "feature_identity": {
       "slide2vec_version": "7.1.4",
       "identity": {
         "encoder_name": "uni2",
         "encoder_code": {
           "object": "slide2vec.encoders.models.uni.UNI2",
           "fingerprint": "9b7499239d726642d6ab623084cfb5fe66935755ad062176a9193685cf14441b",
           "source": "MahmoodLab/UNI2-h"
         },
         "output_variant": "default",
         "precision": "fp16",
         "feature_dtype": "fp16",
         "transform": {
           "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
           "resize": null,
           "center_crop": null
         }
       }
     }
   }

``encoder_code`` names the encoder's class (``object``) and its ``fingerprint``:
the SHA-256 of the file that defines the class, or the version of the installed
plugin package that holds it. A slide or patient cache records the identity of
the tile cache it is aggregated from, so its record also holds the transform and
the code of the tile encoder (``tile_encoder_code``). soma aggregates only tiles
whose cache records an identity. A dense record also holds the read settings of
one sample; they are not compared.

When a cache already holds features, soma checks the record before it reuses the
cache or adds samples to it. Two checks run.

- **The encoder's code, on every run.** soma compares the recorded
  ``encoder_code`` with the code the encoder registry holds now, and, for a slide
  or patient cache, the recorded ``tile_encoder_code`` with the code of the tile
  encoder. This check reads the registry and hashes one file: it does not load
  the encoder.
- **The whole identity, after a slide2vec upgrade.** When the recorded slide2vec
  version is not the installed one, soma loads the encoder once, on CPU, and
  compares the recorded identity with the one the installed slide2vec produces.
  When no field differs, soma records the installed version, so later runs skip
  this comparison.

When a check finds a difference, the run stops with
``CacheFeatureIdentityMismatch``. The error names the fields, or, for the code,
the encoder, its class and both fingerprints. Set
``features.cache.on_identity_mismatch: reextract`` to delete the cache and
extract it again instead.

A record that lacks a field the check needs, such as ``encoder_code`` in a cache
written before slide2vec 7.1.3, cannot be verified. soma treats it like a
difference: by default the run stops with an error that says the cache predates
the field, and ``reextract`` extracts the cache again.

An encoder whose class has no file, for example a class defined in a notebook
cell, records ``fingerprint: null``. soma reuses its cache and warns once per
encoder that it cannot detect changes to the encoder's code. Define the encoder
in a ``.py`` file.

A cache that holds features but records no feature identity cannot be verified:

- A pooled cache is a miss. soma logs a warning, deletes the cache directory and
  extracts it again.
- A dense cache, written before dense caches recorded an identity, follows
  ``on_identity_mismatch``. By default the run stops with an error that names the
  cache and says it predates the record. Set ``reextract`` to extract it again.
  soma never deletes the grids without this setting.

soma never takes an identity from existing sidecars to approve such a cache. A
cache without features starts a new record.

A run that stops before its first commit leaves a pending record (``identity``
is ``null``). The next run with the same slide2vec version keeps the cache and
hands its unsigned features to slide2vec. If the slide2vec version changed, soma
extracts the cache again. If slide2vec writes features without a feature
identity, soma raises ``MissingFeatureIdentity`` and does not commit them.

``reextract`` deletes the whole cache directory, including the features of
samples that the current dataset does not use. Do not use it while another job
reads the cache.

Some changes stay undetected:

- the encoder's weights, for example new weights at the same path;
- code that the encoder class inherits or imports from other files;
- a transform that changes without a slide2vec upgrade or an edit to the
  encoder's file, for example after an upgrade of ``timm``.

After such a change, delete the affected cache directories, or select a fresh
``features.cache.root_dir``.

.. _tiling-record:

Tiling record
-------------

A feature cache key covers the extraction settings. It does not say which tiles
the features were computed from. The tiling cache can tile a slide again under the
same key, for example when ``tiling.backend: auto`` or ``mask_backend: auto`` now
resolves to another reader. The old features would then be paired with other tiles.

So a feature entry records, for each sample, the tiling its features came from. The
record is in ``cache_metadata.json``, under ``tiling_record_by_id``:

- ``tiles``: a digest of the tile coordinates, in order, and of the read geometry
  (read level, read tile size, read spacing and level-0 tile size);
- ``reader``: the slide reader the tiling resolved to.

Tile, hierarchical, slide and patient entries hold the record. A slide entry and the
tile entry it is aggregated from both hold it. A patient's record combines the
records of its slides. A sample without tiles has a record too.

The mask reader is not in the record. It matters only through the tiles it
selects, and the digest covers them. A sample with a ``coordinates_path`` has no
record: its tiling artifact is already part of its identity.

A sample is stale when its record differs from its current tiling, or when it has
features and no record. Stale samples follow ``features.cache.on_identity_mismatch``:

- ``error`` (the default): the run stops with ``CacheTilingMismatch`` before any
  sample is reused. The message gives the number of stale samples and names some of
  them. For each group, it says what changed: the tile set, the slide reader
  (old → new), or no record.
- ``reextract``: soma extracts only the stale samples again and logs a warning with
  their number. The other samples of the entry are reused.

Two environments that share a cache can resolve ``tiling.backend: auto`` to
different readers. Each one would then refuse, or extract again, the features of the
other. Set an explicit ``tiling.backend`` in each config: the reader is then part of
the cache key, so each environment has its own entries.

Adopt an existing cache
~~~~~~~~~~~~~~~~~~~~~~~

An entry written by an earlier version of soma has no tiling record, so a run
refuses it. ``soma adopt-tilings`` stamps the record of the current tiling on the
samples it can check. It never tiles and never encodes::

    soma adopt-tilings config.yaml

It reads a run config as ``soma run`` does, and adopts the entries of its
extraction. From Python, call :func:`soma.extract.adopt_tilings` with the arguments
of :func:`soma.extract.extract`.

The tiling cache must be a complete hit, so run the command before anything tiles
the slides again. It looks only at samples that have features and no record. It
never changes an existing record. A sample is stamped when two checks pass:

1. Where the feature sidecar records a tile count (tile and hierarchical entries),
   the count equals the number of tiles of the current tiling.
2. The tiling artifacts are not newer than the feature payload.

A sample that fails check 1 is refused: its features came from another tile set. A
sample whose sidecar names another slide reader than its current tiling is refused
too (see below). A slide or patient is refused when a slide it was built from is
refused in the tile entry. It is also refused when the tile entry already records
another tiling for one of its slides, for example when the slide was tiled again
after its tile features were extracted or stamped. A sample that has features while
its current tiling has no tiles is refused as well (a patient, when none of its
slides has tiles): features are computed from at least one tile. A sample that fails
only check 2 is listed: its slide was tiled again after its features were extracted.
A slide or patient is listed too when a slide it was built from is listed in the tile
entry. Add ``--include-retiled`` (``include_retiled=True``) to stamp the listed
samples too. Use it only when you know that the new tiling holds the same tiles as
the old one. For example, adding slides to a cohort tiles every slide again and
rewrites every artifact, with the same tiles for the slides already there.

The command prints, for each entry, how many samples it stamped, listed and refused.
It also names the stale samples: they already record another tiling than the current
one, so the command leaves them as they are. A run still refuses the samples that
were not stamped, and the stale ones: ``on_identity_mismatch: reextract`` extracts
them again.

The reader is checked where a tile or hierarchical sidecar names it, under
``backend``: the sample is refused when the sidecar names another reader than the
current tiling, also with ``--include-retiled``. Slide and patient sidecars name no
reader, so a slide or patient is checked only through the tile entry it was built
from. Where no sidecar names a reader, or it names ``auto``, the reader cannot be
checked. Such a sample is assumed to have been read by its current reader. If the
reader may have changed since the features were extracted, extract the cache again
instead.

Dense cache key
---------------

A dense cache key depends on:

- the encoder name, compute precision and storage dtype;
- the target size, patch size and pad mode;
- the dense input mode and, for sliding-window runs, the window size and overlap;
- the preprocessing settings, including the requested spacing;
- the annotation-sampling settings, for slide-level segmentation;
- the feature kind and the attention selection, for attention grids.

The key does not depend on the default ``input_size`` of the encoder registry.
A dense extraction feeds the encoder the configured target or window, so a
change of the registry default does not change the features. Pooled tile,
slide, patient and hierarchical keys still include the registry ``input_size``.

GPU count is not part of the dense cache key. Multi-GPU sharding can change
grid bytes within slide2vec's tolerance contract, so a dense cache resumed at a
different GPU count is equivalent but not byte-identical.
