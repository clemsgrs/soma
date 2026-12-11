Encoders
========

Select a frozen encoder by name: ``FeaturesConfig(encoder="uni2")`` in Python,
``features.encoder.name`` in YAML. An encoder is a leaf of the ``encoder`` registry: a name
plus its params (``output_variant``, ``allow_non_recommended_settings``).
Precision and batch size are execution settings (slide2vec's
``ExecutionOptions``); :doc:`preprocessing` controls image geometry.

**Encoding methods**

- **Single encoder** — pick one preset from the model zoo below (the common case).
- **Composite (multi-encoder)** — concatenate several presets into one richer
  per-position vector: :doc:`details <encoders/composite>`.

The run's features are configured by :class:`soma.config.FeaturesConfig`, which holds
the encoder leaf (:class:`soma.config.EncoderLeaf`) next to slide2vec's
``PreprocessingConfig``, ``ExecutionOptions`` and ``DenseOptions``.

.. autoclass:: soma.config.FeaturesConfig
   :members:

.. autoclass:: soma.config.EncoderLeaf
   :members:

Model Zoo
---------

Tile encoders are grouped by output dimension. Spacing is in µm/px; multiple
dimensions indicate output variants. ``soma.components("encoders")`` lists the
presets installed in slide2vec's registry, each with its ``level``; ``soma list
encoders --level tile`` prints one level.

Tile-level encoders
~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Preset
     - Model
     - Output dim
     - Spacing
   * - ``lunit``
     - `Lunit ViT-S/8 <https://huggingface.co/1aurent/vit_small_patch8_224.lunit_dino>`_
     - 384
     - ``0.5``
   * - ``prost40m``
     - `Prost40M <https://huggingface.co/waticlems/Prost40M>`_
     - 384
     - ``0.5``
   * - ``rudolfv2-s``
     - `RudolfV 2-S <https://huggingface.co/Aignostics/RudolfV-2-S>`_
     - 384 / 768
     - ``0.25``, ``0.5``, ``1.0``, ``2.0``
   * - ``conch``
     - `CONCH <https://huggingface.co/MahmoodLab/conch>`_
     - 512
     - ``0.5``
   * - ``phikon``
     - `Phikon <https://huggingface.co/owkin/phikon>`_
     - 768
     - ``0.5``
   * - ``conchv15``
     - `CONCHv1.5 <https://huggingface.co/MahmoodLab/TITAN>`_
     - 768
     - ``0.5``
   * - ``hibou-b``
     - `Hibou-B <https://huggingface.co/histai/hibou-b>`_
     - 768
     - ``0.5``
   * - ``h0-mini``
     - `H0-mini <https://huggingface.co/bioptimus/H0-mini>`_
     - 768 / 1536
     - ``0.5``
   * - ``rudolfv2-b``
     - `RudolfV 2-B <https://huggingface.co/Aignostics/RudolfV-2-B>`_
     - 768 / 1536
     - ``0.25``, ``0.5``, ``1.0``, ``2.0``
   * - ``phikonv2``
     - `Phikon-v2 <https://huggingface.co/owkin/phikon-v2>`_
     - 1024
     - ``0.5``
   * - ``hibou-l``
     - `Hibou-L <https://huggingface.co/histai/hibou-L>`_
     - 1024
     - ``0.5``
   * - ``uni``
     - `UNI <https://huggingface.co/MahmoodLab/UNI>`_
     - 1024
     - ``0.5``
   * - ``musk``
     - `MUSK <https://huggingface.co/xiangjx/musk>`_
     - 1024 / 2048
     - ``0.25``, ``0.5``, ``1.0``
   * - ``gpfm``
     - `GPFM <https://huggingface.co/majiabo/GPFM>`_
     - 1024
     - ``0.5``
   * - ``mstar``
     - `mSTAR <https://huggingface.co/Wangyh/mSTAR>`_
     - 1024
     - ``0.5``
   * - ``isight``
     - `iSight <https://huggingface.co/nirschl-lab/iSight>`_
     - 1024
     - ``0.5``
   * - ``phaet``
     - `Phaet <https://huggingface.co/wearewaiv/phaet>`_
     - 1024
     - ``0.5``
   * - ``virchow``
     - `Virchow <https://huggingface.co/paige-ai/Virchow>`_
     - 1280 / 2560
     - ``0.5``
   * - ``virchow2``
     - `Virchow2 <https://huggingface.co/paige-ai/Virchow2>`_
     - 1280 / 2560
     - ``0.25``, ``0.5``, ``1.0``, ``2.0``
   * - ``uni2``
     - `UNI2 <https://huggingface.co/MahmoodLab/UNI2-h>`_
     - 1536
     - ``0.5``
   * - ``gigapath``
     - `GigaPath <https://huggingface.co/prov-gigapath/prov-gigapath>`_
     - 1536
     - ``0.5``
   * - ``h-optimus-0``
     - `H-Optimus-0 <https://huggingface.co/bioptimus/H-optimus-0>`_
     - 1536
     - ``0.5``
   * - ``h-optimus-1``
     - `H-Optimus-1 <https://huggingface.co/bioptimus/H-optimus-1>`_
     - 1536
     - ``0.5``
   * - ``rudolfv2``
     - `RudolfV 2 <https://huggingface.co/Aignostics/RudolfV-2>`_
     - 1536 / 3072
     - ``0.25``, ``0.5``, ``1.0``, ``2.0``
   * - ``mascaret``
     - `Mascaret <https://huggingface.co/wearewaiv/mascaret>`_
     - 1536
     - ``0.5``
   * - ``mettle``
     - `Mettle-1 (Pre-release) <https://huggingface.co/slideflow-labs/mettle-1>`_
     - 1536 / 3072
     - ``0.5``
   * - ``mettle-1.5``
     - `Mettle-1.5 <https://huggingface.co/slideflow-labs/mettle-1.5>`_
     - 1536 (default) / 3072
     - ``0.5``
   * - ``midnight``
     - `Midnight <https://huggingface.co/kaiko-ai/midnight>`_
     - 3072
     - ``0.25``, ``0.5``, ``1.0``, ``2.0``
   * - ``genbio-pathfm``
     - `GenBio-PathFM <https://huggingface.co/genbio-ai/genbio-pathfm>`_
     - 4608
     - ``0.5``

Natural-image controls
~~~~~~~~~~~~~~~~~~~~~~~

Non-pathology baselines that share the tile-encoder interface, for measuring
how much pathology pretraining contributes. Both are spacing agnostic, with
0.5 µm/px as the default; see :doc:`preprocessing` for their tile sizes.

.. list-table::
   :header-rows: 1

   * - Preset
     - Model
     - Output dim
     - Spacing
   * - ``dinov2-vitb14``
     - `DINOv2 ViT-B/14 <https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m>`_
     - 768
     - ``0.5``
   * - ``dinov3-vitb16``
     - `DINOv3 ViT-B/16 <https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m>`_
     - 768
     - ``0.5``

DINOv3 uses ``patch_mean`` pooling by default; select
``encoder.output_variant: cls`` for its class-token output.

Slide-level encoders
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Preset
     - Model
     - Tile encoder
     - Output dim
   * - ``gigapath-slide``
     - `GigaPath <https://huggingface.co/prov-gigapath/prov-gigapath>`_
     - ``gigapath``
     - 768
   * - ``titan``
     - `TITAN <https://huggingface.co/MahmoodLab/TITAN>`_
     - ``conchv15``
     - 768
   * - ``prism``
     - `PRISM <https://huggingface.co/paige-ai/Prism>`_
     - ``virchow`` (``cls_patch_mean``)
     - 1280
   * - ``prism2``
     - `PRISM2 <https://huggingface.co/paige-ai/Prism2>`_
     - ``virchow2`` (``cls``)
     - 2560 (``base``) / 3072 (``diagnostic``)
   * - ``moozy-slide``
     - `MOOZY <https://huggingface.co/AtlasAnalyticsLab/MOOZY>`_
     - ``lunit``
     - 768

A slide-level encoder gives one vector per slide, which goes straight to the task
head: the run takes no aggregator. The ``slide_classification``, ``slide_regression``
and ``slide_survival`` presets train on it (see :ref:`presets`); the other presets
refuse a slide-level encoder and name the one to use. :func:`soma.plan.check` refuses
an aggregator with a slide-level encoder. It also refuses a slide- or patient-level
encoder in a segmentation or detection run, which encodes tiles and needs a tile-level
encoder.

Patient-level encoders
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Preset
     - Model
     - Tile encoder
     - Output dim
   * - ``moozy``
     - `MOOZY <https://huggingface.co/AtlasAnalyticsLab/MOOZY>`_
     - ``lunit``
     - 768

A patient-level encoder gives one vector per patient: set ``cohort.collapse:
patient_id``. No preset covers patient-level encoders yet, so write the config.
soma combines the slides of each patient in the feature cache, so a
patient-level encoder needs the cache on (``features.cache.enabled: true``, the
default). With the cache off, the extraction is refused before any slide is
tiled.

Set ``features.extraction.tiling.requested_spacing_um`` explicitly for encoders with multiple
recommended spacings. For a single recommended spacing, soma can fill it in.
Configuration and runtime validation check the final combination.
