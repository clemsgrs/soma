# A set-shape bundle carries its feature recipe, and a prediction checks the feature identity

A set-shape bundle (a slide-level, patient-level, tile-level or MIL model) records how its run made the features it was trained on, and the identity of those features. `soma predict` and `soma.predict_cohort` rebuild the features of a new cohort from the recipe, through soma's feature cache. Before a bundle predicts, the identity of the features to predict from is compared with the one the bundle records, and a difference is refused. `soma predict` computes no metric: `soma evaluate` scores one bundle's directory per call.

## Why

A model predicts well only from the features it was trained on. The same encoder name can give other features: another precision, another dtype, another tile size, another slide reader, or an edit to the encoder's code. Such features have the same shape, so the model predicts from them without an error, and the predictions are wrong in a way nothing shows.

Before this, predicting a new cohort with a run's bundles needed hand-written Python. The caller had to extract the features again with the run's settings, and nothing checked that they did.

## Decisions

- **The bundle carries the recipe.** `preprocessing.json` records `features`: the run's encoder, its extraction (in full), its spacing policy and its precision. A prediction takes these from the bundles, so the config gives only `features.cache`, `features.execution` and `extraction.tiling.backend`. Another value for a key the recipe decides is refused. All bundles must record the same recipe.
- **The bundle carries the identity.** `provenance.json` records `feature_source`: the record of the cache entry the run read (`cache_key`, `artifact_kind`, `encoder_name`, `feature_type`, `dtype` and slide2vec's `feature_identity` block). A run that read no soma cache records the source's type alone.
- **The check compares the record, field by field.** It compares the fields the bundle records with the same fields of the source's cache record. The slide2vec version that last verified the identity block is not compared: a newer slide2vec that makes the same features keeps the block. A difference is refused before any bundle predicts, and the error names each field with its recorded and current value, as the cache's own refusal does.
- **One relaxation: the dtype.** `predict.on_dtype_mismatch: warn` predicts from features stored at another dtype, with a warning. It applies only when all that differs follows from the dtype: `dtype`, slide2vec's `feature_dtype`, and the cache key. soma rebuilds the source's cache key at the bundle's dtype, and it must be the bundle's key. Any other difference is still refused. `error` is the default.
- **Nothing to compare.** A bundle that records an identity is refused features that have none (a source outside a soma cache, or features extracted with the cache disabled). A bundle that records none (saved with `soma.save`, or its run read features outside a soma cache) predicts without the check, and one warning names such bundles.
- **Skipping the check is for Python only.** `soma.predict_cohort(..., check_features=False)` skips it. A prediction config refuses `predict.check_features`, so a config file always checks.
- **The same check for both sources.** It runs on the features that `soma predict` rebuilds and on a `source=` given in Python.
- **A refused launch binds nothing.** `provenance.json` is written once the check passes, just before the first bundle predicts. A launch that stopped before it, such as at the check, predicted nothing, so a new launch into the same output directory may change any key. After that, a relaunch may change only the devices, the workers, the batch size, `on_dtype_mismatch` and the execution of the extraction.
- **Predict, then score.** `soma evaluate <output_dir>/<bundle>` scores one bundle's `predictions.parquet`, with the metrics the bundle records by default. It reads each target from the cohort column the run read: `preprocessing.json` records `targets`, every target key with its column (a key the head did not map, with its own name). `--targets KEY=COLUMN` gives the column for a predictions parquet and replaces the recorded one; a bundle that records none reads the column named as the key. A target without a prediction follows the `unpredicted` policy of [ADR 0028](0028-runs-score-real-predictions-only.md); under `error`, each such sample is named with the reason that `not_predicted.parquet` gives. The output directory itself is refused: the caller loops over the bundles.

## Considered and rejected

- **Compare the recipe only.** The recipe does not hold `features.cache.dtype` or the slide reader, and it cannot see an edit to the encoder's code. The cache record holds all three.
- **Take `cache.dtype` from the bundles.** The cache setting is the prediction's, as the cache root is. The check finds another dtype, and its error says which value to set.
- **Check before the extraction.** The check reads the record of the source's cache entry, and the extraction writes it. Checking after the extraction costs one extraction on a refusal, and the features stay in the cache for the next launch.
- **Relax any field under `warn`.** Only a dtype difference has a known, small effect (rounding). The other fields mean other features.
- **A config key to skip the check.** A config is the record of what was run. Leaving the check out of it means a prediction made from a config was always checked.

## Consequences

- A bundle written before the recipe was recorded is refused by `soma predict`. `soma.predict_cohort(source=...)` predicts it, and checks the identity it records, if any.
- A prediction with another slide reader than the run's is refused when the bundle records an identity, because the reader is part of the cache key.
- A prediction whose `features.cache.dtype` is not the run's is refused unless `on_dtype_mismatch: warn`.
- With the run's cache root and `cohort.fold: bundle`, each bundle's predictions are the run's own test predictions for its fold, and `soma evaluate` returns the run's test metrics for that fold.
