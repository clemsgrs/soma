# A feature entry is tied to the tiling its features came from

Each sample of a tile, hierarchical, slide or patient feature entry records the tiling its features were computed from: which pixels were read, and which reader read them. A sample whose record does not match its current tiling, or that has features and no record, is stale. Stale samples follow `cache.on_identity_mismatch`. Entries that have no record are adopted by an explicit command, `soma adopt-tilings`, never at runtime. The layout of an entry does not change.

## Why

A feature cache key covers the extraction settings, and a sample's identity covers its manifest row. Neither says which tiles the features came from. The tiling cache can tile a slide again under the same key: under `auto`, when a slide or its mask now resolves to another reader. The tiling entry then holds new tiles, but the feature entry still hits, so its features are paired with tiles they were not computed from. The slide readers a tiling resolved to were recorded in the feature entry, but they were not compared.

A sample with supplied coordinates was not affected: its tiling artifact is hashed into its identity.

## Decisions

- **The record covers the pixels read and the reader.** For each sample, the record holds a digest of the tile coordinates (`x` and `y`, in order) and of the read geometry (`read_level`, `read_tile_size_px`, `read_spacing_um`, `tile_size_lv0`), and the slide reader the tiling resolved to. It is computed from the tilings soma loads before it resolves the feature cache, so it reads no file.
- **The mask reader, the tissue fractions and the requested readers are not in the record.** The mask reader matters only through the tiles it selects, and the digest covers them. The config fields are in the cache key already.
- **The record is stored beside the signature, not hashed into it.** It is in `cache_metadata.json`, under `tiling_record_by_id`, and it is written in the update that commits a sample. So the refusal can say what changed: the tile set, the slide reader, or no record. A sample without tiles has a record too.
- **Every pooled entry built from a tiling holds it.** A slide entry and the tile entry it is aggregated from both hold the record. A patient's record combines the records of its slides, sorted, as the patient signature combines theirs. Each entry is checked on its own, so a slide entry is refused even when its tile entry already holds the new tiling.
- **Refuse by default.** A changed tiling under the same config comes from the environment, not from an edit to the cohort. Extracting again without a word would spend GPU time nobody asked for, and two environments that share a cache would overwrite each other's features. `reextract` extracts only the stale samples again, and the other samples stay hits. The message names an explicit `tiling.backend` as the way to keep two environments apart under `auto`.
- **Old entries are adopted by an explicit command.** `soma.extract.adopt_tilings` takes the arguments of `soma.extract` and runs the same extraction in a stamp-only mode: it never tiles and never encodes, and it refuses a tiling cache that is not a complete hit. It looks only at samples with a signature and no record, and never changes an existing record. A sample is stamped when the tile count its sidecar records, if any, equals its tiling's, and its tiling artifacts are not newer than its features. A sample tiled again since is listed, and stamped only with `include_retiled`. A sample whose tile or hierarchical sidecar names another slide reader than its tiling's is refused, also with `include_retiled`: slide2vec writes there the reader that read the tiles. `soma adopt-tilings CONFIG` resolves the extraction of a run config as `soma run` does.
- **The flat layout is kept.** An entry holds one `<sample_id>.pt` per sample, and one tiling per sample.

## Considered and rejected

- **Hash the record into the sample signature.** A changed tiling would be an ordinary miss: no message could say what changed, and `error` could not refuse it. Every existing entry would also become a miss.
- **Record the mask reader.** A mask read by another reader into the same tiles gives the same features. Refusing it would extract features again for nothing.
- **Stamp old entries at runtime.** An entry without a record cannot be verified. Stamping it with the current tiling would accept the stale pairs this check exists to catch.
- **Keep the features of several tilings of a sample side by side.** It would change the layout of every entry, and the case it serves, two environments under `auto`, is better served by an explicit `tiling.backend`.
- **Refuse an old entry before the tiling stage runs.** The tiling stage runs first and may already have tiled the slides again. The adoption checks exist for this case: the tiling artifact time is strict by default.

## Consequences

- Every feature entry written before this rule is refused under `error` until it is adopted or extracted again. The message names `soma adopt-tilings`.
- Adoption checks the reader of an old entry where a tile or hierarchical sidecar names it. Slide and patient sidecars name no reader, so a slide or patient is checked only through the tile entry it was built from. Where no sidecar names a reader, or it names `auto`, adoption cannot check it.
- Growing a cohort tiles every slide again and rewrites every artifact. `soma adopt-tilings` lists those slides, and `--include-retiled` stamps them when the new tiling is known to hold the same tiles.
- Dense ROI grids are not covered: a grid is addressed by its slide and coordinates, so only a reader change can affect it.
