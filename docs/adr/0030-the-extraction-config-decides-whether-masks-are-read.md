# The extraction config, not the cohort file, decides whether masks are read

When soma tiles whole slides for a set-shape run (slide and patient runs, and `soma predict` with their bundles), `extraction.segmentation.method` alone decides whether hs2p tiles the slides with their tissue masks (`mask_path`). `precomputed_mask` tiles every slide with its mask. Any other method (`otsu`, `hsv`, `threshold`, `sam2`) segments each slide itself, and soma does not hand the masks to hs2p.

## Why

hs2p tiles a slide with its mask whenever the slide has a `mask_path`, whatever the method. soma also changed the method to `precomputed_mask` when every slide of the cohort had a mask. So a column of the CSV changed what the model saw:

- A cohort where only some slides had a mask was tiled two ways, under one recorded method.
- A set-shape bundle recorded a method that the config did not name.
- `soma predict` refused cohorts it could predict. A bundle whose recipe named another method than `precomputed_mask` was refused slides that all had a mask, and a relaunch could be refused because of which slides were left to predict.

## Decisions

- **The method decides.** Under `precomputed_mask`, every slide must have a `mask_path`. A slide without one is refused before any slide is tiled, and the error names it. Under another method, soma removes `mask_path` from the rows it hands to hs2p.
- **One warning for masks that are not read.** When the method is not `precomputed_mask` and some slides have a `mask_path`, soma warns once per extraction. The warning gives the number of such slides, and says that `precomputed_mask` tiles with them.
- **The cache keys follow what is read.** A slide's `mask_path` is part of its tiling and feature cache keys only under `precomputed_mask`. Under another method, a slide has the same keys with or without a mask.
- **The recipe records the configured method.** A set-shape bundle's feature recipe holds the method of the config. `soma predict` takes it from the recipe: a `precomputed_mask` recipe, or one with an annotation vocabulary, needs a mask on every slide to predict, and another recipe predicts slides with or without one.
- **Other readers of `mask_path` keep their rules.** Annotation sampling reads each `mask_path` as the annotation raster, whatever the method. With supplied tile coordinates soma tiles nothing, so no mask is read, none is required, and none is warned about. Tile-level extraction never tiles. Whole-slide prediction reads `mask_path` with `predict.restrict_to_mask`.
- **No migration.** Old recipes are read as they are, with no marker. `compute_cache_key` loses its `has_precomputed_masks` flag: the key holds the method that the extraction names.

## Considered and rejected

- **Keep the switch to `precomputed_mask` when every slide has a mask.** The cohort file would still decide what the model sees, and a mixed cohort would still be tiled two ways.
- **Use a mask only for the slides that have one.** This is a third behaviour, with its own recorded method and its own cache keys. Nothing asks for it yet.
- **A config key to override the recorded method at prediction.** Another method than the bundles' makes other features. `soma.predict_cohort(..., source=...)` predicts from features extracted in another way.
- **Change hs2p so that it reads a mask only under `precomputed_mask`.** hs2p's rule is reasonable for a direct caller. soma decides what it hands to hs2p.

## Consequences

- Caches of a cohort where only some slides had a mask are not reused. Their slides were tiled with the masks.
- Caches of a cohort where every slide had a mask are reused once the config sets `precomputed_mask`, the method that soma recorded for them.
- A run with another method over slides that all have a mask now tiles them by segmentation. Its features differ from those of an earlier run with the same config.
- Annotation-sampled runs, where every slide has a mask, recorded and keyed `precomputed_mask` before. They now record and key the configured method, so their caches are reused only once the config sets `precomputed_mask`.
