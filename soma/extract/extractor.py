"""FeatureExtractor: preprocessing, per-level extraction, and cache management."""

from __future__ import annotations

import contextlib
import csv
import functools
import itertools
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Collection, Iterator, Sequence

from slide2vec import ExecutionOptions, Pipeline, PreprocessingConfig
from slide2vec.encoders.registry import (
    encoder_registry,
    resolve_encoder_level,
    resolve_encoder_output,
    resolve_tile_dependency_output,
)
from slide2vec.encoders.validation import (
    validate_encoder_config as validate_slide2vec_encoder_config,
)
import slide2vec.progress as slide2vec_progress

from soma.extract.cache import (
    FeatureCacheResolution,
    FeatureIdentityCheck,
    TilingCacheResolution,
    TilingCheck,
    tiling_record,
    recorded_identity,
    pooled_extraction_geometry,
    build_tile_artifacts_from_cache_payload,
    invalidate_sample_identities,
    preprocessing_backend_provenance,
    record_empty_sample_ids,
    record_feature_dim,
    record_sample_identity_signatures,
    resolve_feature_cache_root,
    resolve_hierarchical_cache,
    resolve_cache_dtype,
    resolve_patient_cache,
    resolve_slide_cache,
    resolve_tiling_cache,
    resolve_tiling_cache_root,
    resolve_tile_cache,
    resolve_whole_entry,
    write_tiling_cache_payload,
    write_tiling_cache_stub,
)
from soma.extract import progress
from soma.extract.cache.lock import entry_lock
from soma.extract.cache.options import CacheOptions
from soma.extract.cache.tiling_record import (
    SampleTiling,
    TilingAdoption,
    adopt_tiling_records,
    patient_ids,
    patient_tilings,
)
from soma.extract.preprocessing import is_annotation_sampling
from soma.models.encoders import EncoderLeaf
from soma.data import ensure_filename_safe_id
from soma.models.encoders.validation import resolve_encoder_precision, resolve_preprocessing_config
from soma.extract.orchestration import (
    _aggregate_patients,
    _aggregate_tiles,
    _embed_hierarchical_artifacts_with_coordinates,
    _embed_tile_artifacts_with_coordinates,
    _embed_tiles,
    _load_model,
    _release_parent_cuda_state,
    _run_with_coordinates,
)
from soma.extract.reporters import (
    _forward_tiling_progress_ctx,
    _make_extraction_reporter_ctx,
    _suppress_logger_noise_ctx,
)
from soma.extract.slide_aggregation_spawn import spawn_slide_aggregation_workers
from soma.extract.cache._types import FEATURE_PAYLOAD_SUBDIRS, PACKED_FILENAME
from soma.extract.cache.keys import _jsonable
from soma.extract.process_list import _mark_samples_empty
from soma.data import CachedSetSource, ImageManifest
from soma.extract.preprocessing.supplied_coordinates import stage_supplied_coordinates
from soma.extract.slide2vec_adapter import (
    LoadedTiling,
    build_slide_specs,
    execution_options,
    load_tilings,
    tiling_num_tiles,
)


def _validate_runtime(
    *,
    encoder_name: str,
    output_variant: str | None,
    encoder: EncoderLeaf,
    execution: ExecutionOptions,
    preprocessing: PreprocessingConfig,
    tiling_results: Sequence[object],
) -> None:
    if not tiling_results:
        return
    validate_slide2vec_encoder_config(
        encoder_name,
        requested_tile_size_px=int(preprocessing.tiling.requested_tile_size_px),
        requested_spacing_um=float(preprocessing.tiling.requested_spacing_um),
        precision=resolve_encoder_precision(execution.precision, encoder_name=encoder_name),
        output_variant=output_variant,
        allow_non_recommended=bool(encoder.allow_non_recommended_settings),
    )


def _validate_preprocessing_runtime(
    *,
    encoder_name: str,
    encoder: EncoderLeaf,
    execution: ExecutionOptions,
    preprocessing: PreprocessingConfig,
) -> None:
    validate_slide2vec_encoder_config(
        encoder_name,
        requested_tile_size_px=int(preprocessing.tiling.requested_tile_size_px),
        requested_spacing_um=float(preprocessing.tiling.requested_spacing_um),
        precision=resolve_encoder_precision(execution.precision, encoder_name=encoder_name),
        allow_non_recommended=bool(encoder.allow_non_recommended_settings),
    )


def _runtime_output_variant(
    *,
    encoder_name: str,
    level: str,
    resolved_output: dict[str, object],
) -> str | None:
    """Output variant handed to slide2vec at runtime.

    slide2vec treats any non-``None`` ``output_variant`` as an override and rejects it
    for encoders with a fixed output (patient level, or slide level with a single
    variant). Those get ``None``; slide encoders with several variants get the
    resolved one so the requested variant is actually computed, not just recorded.
    """
    if level == "patient":
        return None
    if level == "slide":
        output_variants = encoder_registry.info(encoder_name).get("output_variants")
        if not isinstance(output_variants, dict) or len(output_variants) <= 1:
            return None
    return str(resolved_output["output_variant"])


def _feature_kind_from_rank(feature_rank: int) -> str:
    if int(feature_rank) == 1:
        return "slide"
    if int(feature_rank) == 2:
        return "bag"
    if int(feature_rank) == 3:
        return "hierarchical"
    raise ValueError(f"Unsupported feature rank {feature_rank}")


def _resolve_output_subpath(output_root: Path, path: str | Path, *, field: str) -> Path:
    """Resolve a safe relative output path beneath ``output_root``."""
    relative = Path(path)
    if relative.is_absolute():
        raise ValueError(f"{field} must be relative to output_root, got {path!r}")
    resolved = (output_root / relative).resolve()
    try:
        resolved.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(
            f"{field} must stay within output_root; parent traversal is not allowed: {path!r}"
        ) from exc
    return resolved


def _feature_rank_from_type(feature_type: str) -> int:
    if feature_type == "tile":
        return 1
    if feature_type == "bag":
        return 2
    if feature_type in {"slide", "patient"}:
        return 1
    if feature_type == "hierarchical":
        return 3
    raise ValueError(f"Unsupported feature type {feature_type}")


@contextlib.contextmanager
def _slide2vec_output_dir(cache_resolution: FeatureCacheResolution) -> Iterator[Path]:
    """Where slide2vec writes the features soma commits to ``cache_resolution``.

    slide2vec names its outputs ``<sample_id>.pt``, which is the cache's own layout, so it
    writes straight into the cache. A content-addressed cache names payloads by identity
    instead: slide2vec then writes to a scratch directory inside the cache (so commits
    hard-link rather than copy), which is removed once its features are committed.
    """
    if cache_resolution.identity_key_by_id is None:
        yield cache_resolution.cache_dir
        return
    scratch = Path(tempfile.mkdtemp(prefix=".slide2vec-", dir=cache_resolution.cache_dir))
    try:
        yield scratch
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _feature_rank_from_artifact_type(artifact_type: str) -> int:
    normalized = artifact_type.removesuffix("_embeddings")
    if normalized in {"slide", "patient"}:
        return 1
    if normalized == "tile":
        return 2
    if normalized == "hierarchical":
        return 3
    raise ValueError(f"Unsupported artifact_type {artifact_type}")


def _feature_summary_from_sidecar(feature_dir: Path) -> tuple[int, int] | None:
    sample_ids = sorted(
        path.stem for path in feature_dir.glob("*.pt") if path.name != PACKED_FILENAME
    )
    if not sample_ids:
        return None
    meta_path = feature_dir / f"{sample_ids[0]}.meta.json"
    if not meta_path.is_file():
        return None
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_dim = metadata.get("feature_dim")
    artifact_type = str(metadata.get("artifact_type", ""))
    if feature_dim is None or not artifact_type:
        return None
    return _feature_rank_from_artifact_type(artifact_type), int(feature_dim)


def _empty_sample_ids_from_loaded_tilings(loaded_tilings: Sequence[LoadedTiling]) -> list[str]:
    return [
        str(loaded.slide.sample_id)
        for loaded in loaded_tilings
        if tiling_num_tiles(loaded.tiling_result) == 0
    ]


def _non_empty_loaded_tilings(loaded_tilings: Sequence[LoadedTiling]) -> list[LoadedTiling]:
    return [loaded for loaded in loaded_tilings if tiling_num_tiles(loaded.tiling_result) > 0]


def _tiles_per_tile(preprocessing: PreprocessingConfig) -> int:
    """What the encoder sees per tiling tile: one tile, or a hierarchical region's sub-tiles."""
    multiple = preprocessing.region_tile_multiple
    return 1 if multiple is None else int(multiple) ** 2


def _report_embedded(artifact: object) -> None:
    progress.report("soma.sample.embedded", sample_ids=[str(artifact.sample_id)])


def _report_aggregated(sample_id: str) -> None:
    progress.report("soma.sample.aggregated", sample_id=str(sample_id))


def _report_checked(
    loaded_tilings: Sequence[LoadedTiling],
    *,
    pending: Collection[str],
    embedded: Collection[str] = (),
    tiles_per_tile: int = 1,
) -> bool:
    """Tell the progress hook which rows the cache lacks, which of them have nothing left to
    encode (their tile features are cached, or they have no tile), and each one's tiles.
    Return whether every pending row has nothing left to encode.

    ``tiles_per_tile`` counts what the encoder sees per tiling tile: the region's
    sub-tiles on a hierarchical run, as slide2vec counts them."""
    if not progress.reporting_active():
        return False
    pending = {str(sample_id) for sample_id in pending}
    empty = set(_empty_sample_ids_from_loaded_tilings(loaded_tilings))
    embedded = (set(map(str, embedded)) | empty) & pending
    tiles: dict[str, int] = {}
    for loaded in loaded_tilings:
        sample_id = str(loaded.slide.sample_id)
        if sample_id in pending:
            tiles[sample_id] = tiles.get(sample_id, 0) + tiling_num_tiles(loaded.tiling_result) * tiles_per_tile
    progress.report("soma.checked", pending=sorted(pending), embedded=sorted(embedded), tiles=tiles)
    return embedded == pending


def _resolve_or_populate(
    resolve: Callable[..., FeatureCacheResolution],
    populate: Callable[[FeatureCacheResolution], None],
) -> tuple[FeatureCacheResolution, bool]:
    """Check the entry ``resolve`` resolves; when it lacks samples, write them under its
    lock (ADR 0032). Return its resolution, and whether ``populate`` ran.

    The check takes no lock, so a hit never waits. Otherwise the entry is resolved again
    under its lock, which waits for a launch writing it: a hit then, or ``populate`` the
    resolution and resolve the entry once more.
    """
    cache_resolution = resolve(check_only=True)
    if cache_resolution.complete:
        return cache_resolution, False
    with entry_lock(cache_resolution.cache_dir, kind=cache_resolution.cache_kind):
        cache_resolution = resolve()
        if cache_resolution.complete:
            return cache_resolution, False
        populate(cache_resolution)
        return resolve(complete_state="populated"), True


@dataclass
class _Adoption:
    """The state of an adopt_tilings run: its option, and what it did to each entry."""

    include_retiled: bool
    entries: list[TilingAdoption] = field(default_factory=list)


class _PooledFeatureExtractor:
    """Preprocesses slides and extracts features for every slide of an image manifest."""

    def __init__(
        self,
        images: ImageManifest,
        encoder: EncoderLeaf,
        preprocessing: PreprocessingConfig | None = None,
        *,
        output_root: str | Path,
        execution: ExecutionOptions | None = None,
        cache: CacheOptions = CacheOptions(),
    ) -> None:
        self._images = images
        self._encoder = encoder
        self._preprocessing = preprocessing if preprocessing is not None else PreprocessingConfig()
        self._execution = execution if execution is not None else ExecutionOptions()
        self._cache = cache
        self._output_root = Path(output_root).resolve()
        # Set by adopt_tilings only: the run stamps tiling records instead of extracting.
        self._adoption: _Adoption | None = None

    def adopt_tilings(self, *, include_retiled: bool = False) -> tuple[TilingAdoption, ...]:
        """Run the extraction in a stamp-only mode: on the samples of its feature entries
        that have a signature and no tiling record, stamp the current tiling where their
        features match it (:func:`~soma.extract.cache.tiling_record.adopt_tiling_records`).

        It never tiles and never encodes: a tiling cache that is not a complete hit is
        refused. It returns what it did to each feature entry that exists.
        """
        if not self._cache.enabled:
            raise ValueError("Adopting tilings stamps feature cache entries, but the feature cache is off.")
        self._adoption = _Adoption(include_retiled=bool(include_retiled))
        try:
            self.run(feature_dir="features")
            return tuple(self._adoption.entries)
        finally:
            self._adoption = None

    def _adopt(self, loaded_tilings: Sequence[LoadedTiling], *resolutions: FeatureCacheResolution) -> None:
        """Stamp the current tiling on the entries of ``resolutions`` (adopt_tilings)."""
        assert self._adoption is not None
        tilings = {
            str(loaded.slide.sample_id): SampleTiling(
                num_tiles=tiling_num_tiles(loaded.tiling_result),
                artifacts=tuple(
                    Path(path)
                    for path in (
                        getattr(loaded.tiling_result, "coordinates_npz_path", None),
                        getattr(loaded.tiling_result, "coordinates_meta_path", None),
                    )
                    if path is not None
                ),
            )
            for loaded in loaded_tilings
        }
        # The tile entry comes first; a slide or patient built from its refused or stale
        # samples is refused, and one built from its listed samples is listed.
        refused: Sequence[str] = ()
        listed: Sequence[str] = ()
        for resolution in resolutions:
            patient = resolution.cache_kind == "patient"
            # Stamping writes the entry: under its lock, unless there is no entry.
            exists = resolution.metadata_path.is_file()
            with entry_lock(resolution.cache_dir, kind=resolution.cache_kind) if exists else contextlib.nullcontext():
                adopted = adopt_tiling_records(
                    resolution,
                    patient_tilings(self._images, tilings) if patient else tilings,
                    include_retiled=self._adoption.include_retiled,
                    tiles_refused=patient_ids(self._images, refused) if patient else refused,
                    tiles_listed=patient_ids(self._images, listed) if patient else listed,
                )
            if adopted is not None:
                self._adoption.entries.append(adopted)
                refused, listed = adopted.refused + adopted.stale, adopted.listed

    def _resolved_preprocessing(self) -> PreprocessingConfig:
        encoder_info = encoder_registry.info(self._encoder.name)
        return resolve_preprocessing_config(
            self._preprocessing,
            encoder_name=self._encoder.name,
            model_metadata=encoder_info,
        )

    def _feature_subpath(self, feature_dir: str | Path | None) -> Path:
        if feature_dir is not None:
            return Path(feature_dir)
        encoder_name = ensure_filename_safe_id(
            self._encoder.name,
            field="encoder name",
        )
        return Path("features") / encoder_name

    def _resolved_output(self) -> dict[str, object]:
        encoder_info = encoder_registry.info(self._encoder.name)
        return resolve_encoder_output(
            self._encoder.name,
            requested_output_variant=self._encoder.output_variant,
            metadata=encoder_info,
        )

    def _resolved_dtype(self, *, encoder_name: str | None = None) -> str:
        """Resolve the on-disk feature dtype ('fp16'/'fp32') from cache.dtype + precision.

        The single value soma folds into the cache key AND passes to slide2vec's writer
        (via ExecutionOptions.output_dtype), so the stored dtype always matches the key.
        ``encoder_name`` selects whose compute precision a ``cache.dtype=None`` follows —
        the tile encoder for a tile-dependency cache, the slide/patient encoder for its own.
        """
        name = encoder_name or self._encoder.name
        return resolve_cache_dtype(self._cache.dtype, self._execution, encoder_name=name)

    def preprocess(
        self,
        tiling_dir: str | Path,
        *,
        skip_existing: bool = True,
    ) -> None:
        """Preprocess all slides via slide2vec/hs2p tiling orchestration."""
        tiling_dir = Path(tiling_dir).resolve()
        tiling_dir.mkdir(parents=True, exist_ok=True)
        if self._images.supplies_coordinates:
            level = resolve_encoder_level(self._encoder.name, encoder_registry.info(self._encoder.name))
            if level != "tile":
                raise ValueError(
                    "Supplied coordinates (manifest column 'coordinates_path') support tile "
                    f"encoders only, whose features form the slide bags; '{self._encoder.name}' "
                    f"is a {level}-level encoder."
                )
        cfg = self._resolved_preprocessing()
        _validate_preprocessing_runtime(
            encoder_name=self._encoder.name,
            encoder=self._encoder,
            execution=self._execution,
            preprocessing=cfg,
        )
        if self._images.supplies_coordinates:
            # The user tiled the slides: list their artifacts where hs2p's would be, and
            # key the run on the copies it embeds.
            self._images = stage_supplied_coordinates(self._images, tiling_dir, cfg)
            return
        process_list_path = tiling_dir / "process_list.csv"
        if not self._cache.enabled:
            if skip_existing and process_list_path.is_file():
                return
            preprocessing = cfg
            execution = execution_options(
                self._execution,
                encoder_name=self._encoder.name,
                output_dir=tiling_dir,
                num_gpus=self._execution.num_gpus,
                save_tile_embeddings=False,
            )
            pipeline = Pipeline(
                _load_model(
                    self._encoder.name,
                    output_variant=None,
                    allow_non_recommended_settings=self._encoder.allow_non_recommended_settings,
                ),
                preprocessing,
                execution=execution,
            )
            with _suppress_logger_noise_ctx("cucim"):
                with _forward_tiling_progress_ctx():
                    pipeline.run(slides=build_slide_specs(self._images), tiling_only=True)
            return

        cache_root = resolve_tiling_cache_root(
            self._cache,
            tiling_dir=tiling_dir,
            output_root=self._output_root,
        )
        resolve = functools.partial(
            resolve_tiling_cache,
            cache_root=cache_root,
            images=self._images,
            preprocessing=cfg,
            encoder_name=self._encoder.name,
            requested_preprocessing=_jsonable(self._preprocessing),
        )
        num_probe_workers = self._execution.resolved_num_preprocessing_workers()
        cache_resolution = resolve(num_probe_workers=num_probe_workers, check_only=True)
        if cache_resolution.complete:
            write_tiling_cache_stub(tiling_dir, cache_resolution=cache_resolution)
            return
        if self._adoption is not None:
            raise ValueError(
                f"The tiling cache at {cache_resolution.cache_dir} is not a complete hit "
                f"({cache_resolution.reason}), and adopting tilings never tiles: run the "
                "extraction instead."
            )
        with entry_lock(cache_resolution.cache_dir, kind="tiling"):
            cache_resolution = resolve(num_probe_workers=num_probe_workers)
            if cache_resolution.complete:
                write_tiling_cache_stub(tiling_dir, cache_resolution=cache_resolution)
                return
            self._tile_into_cache(cfg, tiling_dir, cache_resolution, resolve)

    def _tile_into_cache(
        self,
        cfg: PreprocessingConfig,
        tiling_dir: Path,
        cache_resolution: TilingCacheResolution,
        resolve: Callable[..., TilingCacheResolution],
    ) -> None:
        """Tile the slides into ``tiling_dir``, then publish them in the tiling entry of
        ``cache_resolution``, whose lock the caller holds."""
        process_list_path = tiling_dir / "process_list.csv"
        preprocessing = cfg
        execution = execution_options(
            self._execution,
            encoder_name=self._encoder.name,
            output_dir=tiling_dir,
            num_gpus=self._execution.num_gpus,
            save_tile_embeddings=False,
        )
        pipeline = Pipeline(
            _load_model(
                self._encoder.name,
                output_variant=None,
                allow_non_recommended_settings=self._encoder.allow_non_recommended_settings,
            ),
            preprocessing,
            execution=execution,
        )
        with _suppress_logger_noise_ctx("cucim"):
            with _forward_tiling_progress_ctx():
                pipeline.run(slides=build_slide_specs(self._images), tiling_only=True)
        if process_list_path.is_file():
            write_tiling_cache_payload(
                live_dir=tiling_dir,
                cache_resolution=cache_resolution,
            )
            refreshed = resolve(complete_state="populated", check_backends=False)
            if refreshed.complete:
                write_tiling_cache_stub(tiling_dir, cache_resolution=refreshed)

    def extract(
        self,
        feature_dir: str | Path | None = None,
        *,
        tiling_dir: str | Path | None = None,
        num_gpus: int | None = None,
    ) -> CachedSetSource | None:
        """Extract features using slide2vec and adapt outputs for soma.

        When ``feature_dir`` is omitted, it defaults to
        ``<output_root>/features/<encoder-name>``. A supplied ``feature_dir``
        is resolved relative to ``output_root``; absolute paths and parent
        traversal are rejected.
        """
        feature_dir = _resolve_output_subpath(
            self._output_root,
            self._feature_subpath(feature_dir),
            field="feature_dir",
        )
        cache_root = (
            resolve_feature_cache_root(self._cache, feature_dir=feature_dir, output_root=self._output_root)
            if self._cache.enabled
            else None
        )
        feature_dir.mkdir(parents=True, exist_ok=True)
        if tiling_dir is None:
            tiling_dir = feature_dir / "tiling"
            self.preprocess(tiling_dir=tiling_dir, skip_existing=True)
        tiling_dir = Path(tiling_dir).resolve()

        encoder_info = encoder_registry.info(self._encoder.name)
        level = resolve_encoder_level(self._encoder.name, encoder_info)
        resolved_output = self._resolved_output()
        resolved_preprocessing = self._resolved_preprocessing()
        is_hierarchical = resolved_preprocessing.region_tile_multiple is not None

        loaded_tilings = load_tilings(
            images=self._images,
            tiling_dir=tiling_dir,
            requested_seg_downsample=int(resolved_preprocessing.segmentation.downsample),
            annotation_sampling=is_annotation_sampling(resolved_preprocessing.masks),
        )

        if is_hierarchical and level != "tile":
            raise ValueError(
                "Hierarchical preprocessing is only supported for tile-level extraction."
            )

        prepared_tilings: list[object] = [loaded.tiling_result for loaded in loaded_tilings]
        tiling = TilingCheck(
            records=self._tiling_records(loaded_tilings),
            on_mismatch=self._cache.on_identity_mismatch,
            adopting=self._adoption is not None,
        )
        backend_provenance = preprocessing_backend_provenance(
            requested_backend=resolved_preprocessing.tiling.backend,
            loaded_tilings=loaded_tilings,
        )
        resolved_output_variant = str(resolved_output["output_variant"])
        runtime_output_variant = _runtime_output_variant(
            encoder_name=self._encoder.name,
            level=level,
            resolved_output=resolved_output,
        )
        s2v_preprocessing = resolved_preprocessing
        allow_non_recommended_settings = bool(self._encoder.allow_non_recommended_settings)

        _validate_runtime(
            encoder_name=self._encoder.name,
            output_variant=runtime_output_variant,
            encoder=self._encoder,
            execution=self._execution,
            preprocessing=resolved_preprocessing,
            tiling_results=prepared_tilings,
        )

        effective_num_gpus = int(num_gpus) if num_gpus is not None else self._execution.resolved_num_gpus()
        with _suppress_logger_noise_ctx("cucim"):
            with _make_extraction_reporter_ctx(feature_dir):
                if not self._cache.enabled:
                    self._extract_uncached(
                        feature_dir=feature_dir,
                        loaded_tilings=loaded_tilings,
                        prepared_tilings=prepared_tilings,
                        tiling_dir=tiling_dir,
                        preprocessing=s2v_preprocessing,
                        level=level,
                        output_variant=runtime_output_variant,
                        allow_non_recommended_settings=allow_non_recommended_settings,
                        num_gpus=effective_num_gpus,
                        hierarchical=is_hierarchical,
                    )
                    # slide2vec embeds the slides with tiles only, and lists the others tbp.
                    _mark_samples_empty(
                        feature_dir / "process_list.csv", _empty_sample_ids_from_loaded_tilings(loaded_tilings)
                    )
                    store = CachedSetSource(feature_dir)
                else:
                    if is_hierarchical:
                        store = self._extract_hierarchical_cached(
                            feature_dir=feature_dir,
                            cache_root=cache_root,
                            loaded_tilings=loaded_tilings,
                            prepared_tilings=prepared_tilings,
                            tiling_dir=tiling_dir,
                            preprocessing=s2v_preprocessing,
                            resolved_preprocessing=resolved_preprocessing,
                            backend_provenance=backend_provenance,
                            resolved_output_variant=resolved_output_variant,
                            num_gpus=effective_num_gpus,
                            tiling=tiling,
                        )
                    elif level == "tile":
                        store = self._extract_tile_cached(
                            feature_dir=feature_dir,
                            cache_root=cache_root,
                            loaded_tilings=loaded_tilings,
                            prepared_tilings=prepared_tilings,
                            tiling_dir=tiling_dir,
                            preprocessing=s2v_preprocessing,
                            resolved_preprocessing=resolved_preprocessing,
                            backend_provenance=backend_provenance,
                            resolved_output_variant=resolved_output_variant,
                            num_gpus=effective_num_gpus,
                            tiling=tiling,
                        )
                    elif level == "patient":
                        store = self._extract_patient_cached(
                            feature_dir=feature_dir,
                            cache_root=cache_root,
                            encoder_info=encoder_info,
                            loaded_tilings=loaded_tilings,
                            prepared_tilings=prepared_tilings,
                            tiling_dir=tiling_dir,
                            preprocessing=s2v_preprocessing,
                            resolved_preprocessing=resolved_preprocessing,
                            resolved_output=resolved_output,
                            backend_provenance=backend_provenance,
                            resolved_output_variant=resolved_output_variant,
                            runtime_output_variant=runtime_output_variant,
                            num_gpus=effective_num_gpus,
                            tiling=tiling,
                        )
                    else:
                        store = self._extract_slide_cached(
                            feature_dir=feature_dir,
                            cache_root=cache_root,
                            encoder_info=encoder_info,
                            loaded_tilings=loaded_tilings,
                            prepared_tilings=prepared_tilings,
                            tiling_dir=tiling_dir,
                            preprocessing=s2v_preprocessing,
                            resolved_preprocessing=resolved_preprocessing,
                            resolved_output=resolved_output,
                            backend_provenance=backend_provenance,
                            resolved_output_variant=resolved_output_variant,
                            runtime_output_variant=runtime_output_variant,
                            num_gpus=effective_num_gpus,
                            tiling=tiling,
                        )
                if store is None:  # adopt_tilings: the entries are stamped, nothing is extracted
                    return None

                if level != "patient":
                    self._write_feature_manifest(
                        feature_dir=feature_dir,
                        store=store,
                        loaded_tilings=loaded_tilings,
                        encoder_name=self._encoder.name,
                        output_variant=resolved_output_variant,
                    )
                store = CachedSetSource(store.feature_dir)

        return store

    def _write_feature_manifest(
        self,
        *,
        feature_dir: Path,
        store: CachedSetSource,
        loaded_tilings: Sequence[LoadedTiling],
        encoder_name: str,
        output_variant: str,
    ) -> None:
        if store.feature_manifest_path is not None and store.feature_manifest_path.is_file():
            return
        feature_root = store.feature_dir.resolve()
        feature_rank: int | None = None
        feature_dim: int | None = None
        if store.feature_manifest_path is not None and store.feature_manifest_path.is_file():
            with store.feature_manifest_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    rank_value = row.get("feature_rank")
                    dim_value = row.get("feature_dim")
                    if not rank_value or not dim_value:
                        continue
                    feature_rank = int(rank_value)
                    feature_dim = int(dim_value)
                    break
        feature_kind: str | None = None
        if feature_rank is None or feature_dim is None:
            summary = _feature_summary_from_sidecar(feature_root)
            if summary is None and _non_empty_loaded_tilings(loaded_tilings):
                raise ValueError(
                    "Could not determine feature rank and dimensionality from the current "
                    "manifest or artifact sidecars"
                )
            # No slide has tiles: nothing was embedded, so the rank and dimension are unknown.
            feature_rank, feature_dim = summary if summary is not None else (None, None)
        if feature_rank is not None:
            feature_kind = _feature_kind_from_rank(feature_rank)

        rows = []
        for loaded in loaded_tilings:
            num_tiles = tiling_num_tiles(loaded.tiling_result)
            feature_status = "empty" if num_tiles == 0 else "success"
            feature_path = ""
            if feature_status == "success":
                feature_path = str((feature_root / f"{loaded.slide.sample_id}.pt").resolve())
            annotation = str(getattr(loaded.tiling_result, "annotation", "tissue") or "tissue")
            rows.append(
                {
                    "sample_id": loaded.slide.sample_id,
                    "annotation": annotation,
                    "feature_status": feature_status,
                    "feature_path": feature_path,
                    "num_tiles": num_tiles,
                    "feature_rank": feature_rank,
                    "feature_dim": feature_dim,
                    "encoder_name": encoder_name,
                    "output_variant": output_variant,
                    "feature_kind": feature_kind,
                }
            )

        manifest_path = feature_dir / "process_list.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "sample_id",
                    "annotation",
                    "feature_status",
                    "feature_path",
                    "num_tiles",
                    "feature_rank",
                    "feature_dim",
                    "encoder_name",
                    "output_variant",
                    "feature_kind",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

    def _write_cache_marker(
        self,
        feature_dir: Path,
        *,
        cache_resolution: FeatureCacheResolution,
    ) -> None:
        """Leave a short marker in the requested feature directory when cache is used."""
        marker_path = feature_dir / "README.txt"
        if marker_path.exists():
            return
        cache_dir = cache_resolution.cache_dir.resolve()
        marker_path.write_text(
            (
                "This directory is a cache-backed feature location placeholder.\n"
                f"Actual embedding payloads are stored under: {cache_dir}\n"
                "Set features.cache.root_dir to control the cache location.\n"
            ),
            encoding="utf-8",
        )

    def _write_cached_process_list(
        self,
        feature_dir: Path,
        *,
        cache_resolution: FeatureCacheResolution,
        missing: Collection[str] = (),
    ) -> None:
        """Write a manifest of ``cache_resolution``'s samples pointing to their shared payloads.

        A sample of ``missing`` is listed ``tbp``, so a reader does not serve its payload.
        """
        metadata = cache_resolution.metadata
        sample_ids = cache_resolution.cache_ids
        empty_sample_ids = cache_resolution.empty_sample_ids
        artifact_kind = {
            "tile": "tile_embeddings",
            "slide": "slide_embeddings",
            "hierarchical": "hierarchical_embeddings",
            "patient": "patient_embeddings",
        }[cache_resolution.cache_kind]
        cache_dir = cache_resolution.cache_dir.resolve()
        feature_type = str(metadata["feature_type"])
        feature_rank = _feature_rank_from_type(feature_type)
        feature_dim = metadata.get("feature_dim")
        output_variant = metadata.get("execution", {}).get("output_variant")
        feature_kind = feature_type
        fieldnames = [
            "sample_id",
            "annotation",
            "feature_status",
            "feature_path",
            "artifact_kind",
            "cache_kind",
            "cache_key",
            "cache_dir",
            "encoder_name",
            "output_variant",
            "feature_kind",
            "feature_rank",
            "feature_dim",
        ]
        rows = []
        for sample_id in sample_ids:
            feature_status = "empty" if sample_id in empty_sample_ids else "success"
            if sample_id in missing:
                feature_status = "tbp"
            feature_path = ""
            if feature_status == "success":
                feature_path = str(cache_resolution.feature_path_for_id(sample_id).resolve())
            rows.append(
                {
                    "sample_id": sample_id,
                    "annotation": "tissue",
                    "feature_status": feature_status,
                    "feature_path": feature_path,
                    "artifact_kind": artifact_kind,
                    "cache_kind": cache_resolution.cache_kind,
                    "cache_key": metadata["cache_key"],
                    "cache_dir": str(cache_dir),
                    "encoder_name": metadata["encoder_name"],
                    "output_variant": output_variant,
                    "feature_kind": feature_kind,
                    "feature_rank": feature_rank,
                    "feature_dim": feature_dim,
                }
            )
        feature_dir.mkdir(parents=True, exist_ok=True)
        with (feature_dir / "process_list.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _write_cache_entry_process_list(self, cache_resolution: FeatureCacheResolution) -> None:
        """Rewrite the entry's own manifest from what the entry holds, whichever run extracted it.

        slide2vec leaves the run's tiling list there. It names every slide tiled with the
        entry's settings, from any dataset, but marks only the slides this run embedded.
        """
        entry = resolve_whole_entry(cache_resolution)
        missing = set(entry.missing_sample_ids())
        self._write_cached_process_list(entry.cache_dir, cache_resolution=entry, missing=missing)

    def _materialize_feature_dir_from_cache(
        self,
        feature_dir: Path,
        *,
        cache_resolution: FeatureCacheResolution,
    ) -> None:
        """Keep the run-local feature dir as a lightweight pointer to the shared cache.

        Deletes every payload an earlier extraction left there, the artifact
        subdirectories of an uncached one included: a reader serves a local payload over
        the cache's, so one left would be served under this cache entry's identity. A
        symlinked subdirectory is unlinked; what it points to is kept.
        """
        feature_dir.mkdir(parents=True, exist_ok=True)
        for existing in itertools.chain(
            feature_dir.glob("*.pt"),
            feature_dir.glob("*.meta.json"),
            feature_dir.glob("*.npz"),
        ):
            existing.unlink()
        for subdir in FEATURE_PAYLOAD_SUBDIRS:
            path = feature_dir / subdir
            if path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)

    @staticmethod
    def _filter_tilings_for_ids(
        loaded_tilings: list[LoadedTiling],
        wanted_ids: set[str],
        empty_ids: set[str],
    ) -> list[LoadedTiling]:
        return [
            loaded
            for loaded in loaded_tilings
            if loaded.slide.sample_id in wanted_ids and loaded.slide.sample_id not in empty_ids
        ]

    def _extract_uncached(
        self,
        *,
        feature_dir: Path,
        loaded_tilings: list[LoadedTiling],
        prepared_tilings: list[object],
        tiling_dir: Path,
        preprocessing: PreprocessingConfig,
        level: str,
        output_variant: str,
        allow_non_recommended_settings: bool,
        num_gpus: int | None,
        hierarchical: bool = False,
    ) -> None:
        execution = execution_options(
            self._execution,
            encoder_name=self._encoder.name,
            output_dir=feature_dir,
            num_gpus=num_gpus,
            save_tile_embeddings=(level == "tile" or self._execution.save_tile_embeddings or hierarchical),
            output_dtype=self._resolved_dtype(),
        )
        embeddable_tilings = _non_empty_loaded_tilings(loaded_tilings)
        slides = [loaded.slide for loaded in embeddable_tilings]
        embedding_tiling_results = [loaded.tiling_result for loaded in embeddable_tilings]
        model_name = self._encoder.name
        _report_checked(
            loaded_tilings,
            pending=self._images.sample_ids,
            tiles_per_tile=_tiles_per_tile(preprocessing),
        )

        if hierarchical:
            _embed_hierarchical_artifacts_with_coordinates(
                model_name=model_name,
                output_variant=output_variant,
                allow_non_recommended_settings=allow_non_recommended_settings,
                preprocessing=preprocessing,
                execution=execution,
                tiling_dir=tiling_dir,
                slides=slides,
            )
            return

        if level == "tile":
            _embed_tile_artifacts_with_coordinates(
                model_name=model_name,
                output_variant=output_variant,
                allow_non_recommended_settings=allow_non_recommended_settings,
                preprocessing=preprocessing,
                execution=execution,
                tiling_dir=tiling_dir,
                slides=slides,
            )
            return

        if num_gpus is not None and num_gpus > 1:
            _run_with_coordinates(
                model_name=model_name,
                output_variant=output_variant,
                allow_non_recommended_settings=allow_non_recommended_settings,
                preprocessing=preprocessing,
                execution=execution,
                tiling_dir=tiling_dir,
                slides=slides,
            )
            return

        tile_dir_context = (
            contextlib.nullcontext(None)
            if self._execution.save_tile_embeddings
            else tempfile.TemporaryDirectory(prefix="soma-tiles-")
        )
        with tile_dir_context as tmp_dir:
            tile_execution = execution
            if tmp_dir is not None:
                tile_execution = execution_options(
                    self._execution,
                    encoder_name=self._encoder.name,
                    output_dir=Path(tmp_dir),
                    num_gpus=num_gpus,
                    save_tile_embeddings=True,
                    output_dtype=self._resolved_dtype(),
                )
            tile_artifacts = _embed_tiles(
                model_name=model_name,
                output_variant=output_variant,
                allow_non_recommended_settings=allow_non_recommended_settings,
                slides=slides,
                tiling_results=embedding_tiling_results,
                preprocessing=preprocessing,
                execution=tile_execution,
                on_slide_persisted=_report_embedded if progress.reporting_active() else None,
            )
            progress.report(
                "soma.aggregation.started", aggregated=_empty_sample_ids_from_loaded_tilings(loaded_tilings)
            )
            _aggregate_tiles(
                model_name=model_name,
                output_variant=output_variant,
                allow_non_recommended_settings=allow_non_recommended_settings,
                tile_artifacts=tile_artifacts,
                preprocessing=preprocessing,
                execution=execution,
                on_aggregated=_report_aggregated if progress.reporting_active() else None,
            )


    def _extraction_geometry(
        self,
        *,
        resolved_preprocessing: PreprocessingConfig,
        loaded_tilings: list[LoadedTiling] | None = None,
    ) -> dict[str, object] | None:
        """The geometry record for this pooled run (ADR 0008), or None if undeclarable.

        The per-slide read sizes come from the tilings that were just loaded — the same
        objects extraction is about to encode — so the record describes what this run
        actually read, not what a config implies.
        """
        read_by_id: dict[str, int] | None = None
        if loaded_tilings:
            read_by_id = {}
            for loaded in loaded_tilings:
                tiles = getattr(getattr(loaded, "tiling_result", None), "tiles", None)
                read_size = getattr(tiles, "read_tile_size_px", None)
                if read_size is not None:
                    read_by_id[str(loaded.slide.sample_id)] = int(read_size)
        return pooled_extraction_geometry(
            encoder_name=self._encoder.name,
            requested_tile_size_px=resolved_preprocessing.tiling.requested_tile_size_px,
            allow_non_recommended_settings=self._encoder.allow_non_recommended_settings,
            read_tile_size_px_by_id=read_by_id or None,
        )

    def _tiling_records(self, loaded_tilings: Sequence[LoadedTiling]) -> dict[str, dict[str, str]]:
        """The tiling record of each sample soma tiled, from the tilings just loaded. A
        sample with supplied coordinates records none: its artifact is in its identity."""
        return {
            str(loaded.slide.sample_id): tiling_record(loaded.tiling_result, reader=str(loaded.backend))
            for loaded in loaded_tilings
            if self._images[str(loaded.slide.sample_id)].coordinates_path is None
        }

    def _feature_identity_check(
        self,
        *,
        encoder_name: str,
        output_variant: str | None,
        preprocessing: PreprocessingConfig,
    ) -> FeatureIdentityCheck:
        """Verify a cache against the identity slide2vec would give its features now.

        ``encoder_name`` and ``output_variant`` are the ones the cache is populated
        with. For a slide or patient encoder, slide2vec compares the transform of the
        registered tile encoder, which the aggregated features went through.
        """

        def differing(recorded: dict[str, object]) -> dict[str, tuple[object, object]]:
            model = _load_model(
                encoder_name,
                output_variant=output_variant,
                allow_non_recommended_settings=bool(self._encoder.allow_non_recommended_settings),
            )
            return model.pooled_identity_differences(
                recorded,
                preprocessing=preprocessing,
                execution=execution_options(
                    self._execution,
                    encoder_name=encoder_name,
                    output_dir=self._output_root,
                    num_gpus=self._execution.num_gpus,
                    save_tile_embeddings=False,
                    output_dtype=self._resolved_dtype(encoder_name=encoder_name),
                ),
            )

        return FeatureIdentityCheck(
            encoder=encoder_name,
            differing=differing,
            on_mismatch=self._cache.on_identity_mismatch,
        )

    def _extract_tile_cached(
        self,
        *,
        feature_dir: Path,
        cache_root: Path,
        loaded_tilings: list[LoadedTiling],
        prepared_tilings: list[object],
        tiling_dir: Path,
        preprocessing: PreprocessingConfig,
        resolved_preprocessing: PreprocessingConfig,
        backend_provenance: dict[str, object],
        resolved_output_variant: str,
        num_gpus: int | None,
        tiling: TilingCheck,
    ) -> CachedSetSource | None:
        feature_identity = self._feature_identity_check(
            encoder_name=self._encoder.name,
            output_variant=resolved_output_variant,
            preprocessing=preprocessing,
        )
        resolve = functools.partial(
            resolve_tile_cache,
            cache_root=cache_root,
            images=self._images,
            tile_encoder_name=self._encoder.name,
            preprocessing=resolved_preprocessing,
            execution=self._execution,
            output_variant=resolved_output_variant,
            dtype=self._resolved_dtype(),
            backend_provenance=backend_provenance,
            validate_payloads=self._cache.validate_payloads,
            extraction_geometry=self._extraction_geometry(
                resolved_preprocessing=resolved_preprocessing,
                loaded_tilings=loaded_tilings,
            ),
            feature_identity=feature_identity,
            tiling=tiling,
        )
        if self._adoption is not None:
            self._adopt(loaded_tilings, resolve())
            return None

        def populate(cache_resolution: FeatureCacheResolution) -> None:
            if progress.reporting_active():
                _report_checked(loaded_tilings, pending=cache_resolution.missing_sample_ids())
            self._populate_tile_cache(
                cache_resolution=cache_resolution,
                loaded_tilings=loaded_tilings,
                prepared_tilings=prepared_tilings,
                tiling_dir=tiling_dir,
                preprocessing=preprocessing,
                encoder_name=self._encoder.name,
                output_variant=resolved_output_variant,
                num_gpus=num_gpus,
            )

        cache_resolution, populated = _resolve_or_populate(resolve, populate)
        if not populated:
            _report_checked(loaded_tilings, pending=())
        self._write_cache_marker(feature_dir, cache_resolution=cache_resolution)
        self._write_cached_process_list(feature_dir, cache_resolution=cache_resolution)
        self._materialize_feature_dir_from_cache(feature_dir, cache_resolution=cache_resolution)
        return CachedSetSource(feature_dir)

    def _extract_hierarchical_cached(
        self,
        *,
        feature_dir: Path,
        cache_root: Path,
        loaded_tilings: list[LoadedTiling],
        prepared_tilings: list[object],
        tiling_dir: Path,
        preprocessing: PreprocessingConfig,
        resolved_preprocessing: PreprocessingConfig,
        backend_provenance: dict[str, object],
        resolved_output_variant: str,
        num_gpus: int | None,
        tiling: TilingCheck,
    ) -> CachedSetSource | None:
        feature_identity = self._feature_identity_check(
            encoder_name=self._encoder.name,
            output_variant=resolved_output_variant,
            preprocessing=preprocessing,
        )
        resolve = functools.partial(
            resolve_hierarchical_cache,
            cache_root=cache_root,
            images=self._images,
            tile_encoder_name=self._encoder.name,
            preprocessing=resolved_preprocessing,
            execution=self._execution,
            output_variant=resolved_output_variant,
            dtype=self._resolved_dtype(),
            backend_provenance=backend_provenance,
            validate_payloads=self._cache.validate_payloads,
            extraction_geometry=self._extraction_geometry(
                resolved_preprocessing=resolved_preprocessing,
                loaded_tilings=loaded_tilings,
            ),
            feature_identity=feature_identity,
            tiling=tiling,
        )
        if self._adoption is not None:
            self._adopt(loaded_tilings, resolve())
            return None

        def populate(cache_resolution: FeatureCacheResolution) -> None:
            if progress.reporting_active():
                _report_checked(
                    loaded_tilings,
                    pending=cache_resolution.missing_sample_ids(),
                    tiles_per_tile=_tiles_per_tile(preprocessing),
                )
            self._populate_hierarchical_cache(
                cache_resolution=cache_resolution,
                loaded_tilings=loaded_tilings,
                prepared_tilings=prepared_tilings,
                tiling_dir=tiling_dir,
                preprocessing=preprocessing,
                encoder_name=self._encoder.name,
                output_variant=resolved_output_variant,
                num_gpus=num_gpus,
            )

        cache_resolution, populated = _resolve_or_populate(resolve, populate)
        if not populated:
            _report_checked(loaded_tilings, pending=())
        self._write_cache_marker(feature_dir, cache_resolution=cache_resolution)
        self._write_cached_process_list(feature_dir, cache_resolution=cache_resolution)
        self._materialize_feature_dir_from_cache(feature_dir, cache_resolution=cache_resolution)
        return CachedSetSource(feature_dir)

    def _extract_slide_cached(
        self,
        *,
        feature_dir: Path,
        cache_root: Path,
        encoder_info: dict,
        loaded_tilings: list[LoadedTiling],
        prepared_tilings: list[object],
        tiling_dir: Path,
        preprocessing: PreprocessingConfig,
        resolved_preprocessing: PreprocessingConfig,
        resolved_output: dict[str, object],
        backend_provenance: dict[str, object],
        resolved_output_variant: str,
        runtime_output_variant: str | None,
        num_gpus: int | None,
        tiling: TilingCheck,
    ) -> CachedSetSource | None:
        tile_encoder_name = str(encoder_info["tile_encoder"])
        tile_dependency_output = resolve_tile_dependency_output(
            self._encoder.name,
            metadata=encoder_info,
        )
        tile_output_variant = str(tile_dependency_output["output_variant"])
        tile_identity = self._feature_identity_check(
            encoder_name=tile_encoder_name,
            output_variant=tile_output_variant,
            preprocessing=preprocessing,
        )
        slide_identity = self._feature_identity_check(
            encoder_name=self._encoder.name,
            output_variant=runtime_output_variant,
            preprocessing=preprocessing,
        )
        tile_resolve = functools.partial(
            resolve_tile_cache,
            cache_root=cache_root,
            images=self._images,
            tile_encoder_name=tile_encoder_name,
            preprocessing=resolved_preprocessing,
            execution=self._execution,
            output_variant=str(tile_dependency_output["output_variant"]),
            dtype=self._resolved_dtype(encoder_name=tile_encoder_name),
            backend_provenance=backend_provenance,
            validate_payloads=self._cache.validate_payloads,
            feature_identity=tile_identity,
            tiling=tiling,
        )
        slide_resolve = functools.partial(
            resolve_slide_cache,
            cache_root=cache_root,
            images=self._images,
            slide_encoder_name=self._encoder.name,
            tile_encoder_name=tile_encoder_name,
            tile_preprocessing=resolved_preprocessing,
            tile_execution=self._execution,
            tile_output_variant=str(tile_dependency_output["output_variant"]),
            execution=self._execution,
            output_variant=resolved_output_variant,
            dtype=self._resolved_dtype(),
            backend_provenance=backend_provenance,
            validate_payloads=self._cache.validate_payloads,
            feature_identity=slide_identity,
            tiling=tiling,
        )
        if self._adoption is not None:
            self._adopt(loaded_tilings, tile_resolve(), slide_resolve())
            return None
        tile_cache, slide_cache = tile_resolve(check_only=True), slide_resolve(check_only=True)
        if not (tile_cache.complete and slide_cache.complete):
            with self._locked_with_tiles(slide_cache, tile_cache):
                tile_cache, slide_cache = tile_resolve(), slide_resolve()
                if not (tile_cache.complete and slide_cache.complete):
                    slide_cache = self._fill_slide_cache(
                        tile_cache,
                        slide_cache,
                        tile_resolve=tile_resolve,
                        slide_resolve=slide_resolve,
                        loaded_tilings=loaded_tilings,
                        prepared_tilings=prepared_tilings,
                        tiling_dir=tiling_dir,
                        preprocessing=preprocessing,
                        tile_encoder_name=tile_encoder_name,
                        tile_output_variant=tile_output_variant,
                        runtime_output_variant=runtime_output_variant,
                        num_gpus=num_gpus,
                    )
                    return self._serve_from_cache(feature_dir, slide_cache)
        _report_checked(loaded_tilings, pending=())
        return self._serve_from_cache(feature_dir, slide_cache)

    @contextlib.contextmanager
    def _locked_with_tiles(
        self, cache_resolution: FeatureCacheResolution, tile_cache: FeatureCacheResolution
    ) -> Iterator[None]:
        """Hold the lock of a slide or patient entry, then of the tile entry it is
        aggregated from: filling it writes to both (ADR 0032). No launch takes them in the
        other order."""
        with entry_lock(cache_resolution.cache_dir, kind=cache_resolution.cache_kind):
            with entry_lock(tile_cache.cache_dir, kind=tile_cache.cache_kind):
                yield

    def _serve_from_cache(self, feature_dir: Path, cache_resolution: FeatureCacheResolution) -> CachedSetSource:
        """Point the run's ``feature_dir`` at the cache entry of ``cache_resolution``."""
        self._write_cache_marker(feature_dir, cache_resolution=cache_resolution)
        self._write_cached_process_list(feature_dir, cache_resolution=cache_resolution)
        self._materialize_feature_dir_from_cache(feature_dir, cache_resolution=cache_resolution)
        return CachedSetSource(feature_dir)

    def _fill_slide_cache(
        self,
        tile_cache: FeatureCacheResolution,
        slide_cache: FeatureCacheResolution,
        *,
        tile_resolve: Callable[..., FeatureCacheResolution],
        slide_resolve: Callable[..., FeatureCacheResolution],
        loaded_tilings: list[LoadedTiling],
        prepared_tilings: list[object],
        tiling_dir: Path,
        preprocessing: PreprocessingConfig,
        tile_encoder_name: str,
        tile_output_variant: str,
        runtime_output_variant: str | None,
        num_gpus: int | None,
    ) -> FeatureCacheResolution:
        """Extract what the tile and slide entries lack, under their locks; return the
        slide entry, resolved again."""
        if progress.reporting_active():
            # The slide cache is the final one; a pending slide whose tile features are
            # cached is not embedded again.
            slide_pending = set(slide_cache.missing_sample_ids())
            if _report_checked(
                loaded_tilings,
                pending=slide_pending,
                embedded=slide_pending - set(tile_cache.missing_sample_ids()),
            ):
                # The first pass has nothing to encode for a pending slide. A tile-cache
                # repair below is for slides that are not pending.
                progress.report("soma.embedding.started")

        # Always-aggregate: ensure the tile-dependency cache is complete first,
        # then aggregate from it. This reuses the incremental, crash-safe tile
        # pipeline and keeps slide extraction memory-bounded — mirrors the
        # patient path (_extract_patient_cached). The same tile_cache resolution
        # object is populated then re-resolved and read, so there is no second,
        # independent cache key that could mismatch.
        if not tile_cache.complete:
            self._populate_tile_cache(
                cache_resolution=tile_cache,
                loaded_tilings=loaded_tilings,
                prepared_tilings=prepared_tilings,
                tiling_dir=tiling_dir,
                preprocessing=preprocessing,
                encoder_name=tile_encoder_name,
                output_variant=tile_output_variant,
                num_gpus=num_gpus,
            )
            tile_cache = tile_resolve(complete_state="populated")

        self._populate_slide_cache(
            tile_cache=tile_cache,
            slide_cache=slide_cache,
            loaded_tilings=loaded_tilings,
            preprocessing=preprocessing,
            model_name=self._encoder.name,
            output_variant=runtime_output_variant,
            num_gpus=num_gpus,
        )
        return slide_resolve(complete_state="populated")

    def _extract_patient_cached(
        self,
        *,
        feature_dir: Path,
        cache_root: Path,
        encoder_info: dict,
        loaded_tilings: list[LoadedTiling],
        prepared_tilings: list[object],
        tiling_dir: Path,
        preprocessing: PreprocessingConfig,
        resolved_preprocessing: PreprocessingConfig,
        resolved_output: dict[str, object],
        backend_provenance: dict[str, object],
        resolved_output_variant: str,
        runtime_output_variant: str | None,
        num_gpus: int | None,
        tiling: TilingCheck,
    ) -> CachedSetSource | None:
        tile_encoder_name = str(encoder_info["tile_encoder"])
        tile_dependency_output = resolve_tile_dependency_output(
            self._encoder.name,
            metadata=encoder_info,
        )
        tile_output_variant = str(tile_dependency_output["output_variant"])
        tile_identity = self._feature_identity_check(
            encoder_name=tile_encoder_name,
            output_variant=tile_output_variant,
            preprocessing=preprocessing,
        )
        patient_identity = self._feature_identity_check(
            encoder_name=self._encoder.name,
            output_variant=runtime_output_variant,
            preprocessing=preprocessing,
        )
        tile_resolve = functools.partial(
            resolve_tile_cache,
            cache_root=cache_root,
            images=self._images,
            tile_encoder_name=tile_encoder_name,
            preprocessing=resolved_preprocessing,
            execution=self._execution,
            output_variant=tile_output_variant,
            dtype=self._resolved_dtype(encoder_name=tile_encoder_name),
            backend_provenance=backend_provenance,
            validate_payloads=self._cache.validate_payloads,
            feature_identity=tile_identity,
            tiling=tiling,
        )
        patient_resolve = functools.partial(
            resolve_patient_cache,
            cache_root=cache_root,
            images=self._images,
            patient_encoder_name=self._encoder.name,
            tile_encoder_name=tile_encoder_name,
            tile_preprocessing=resolved_preprocessing,
            tile_execution=self._execution,
            tile_output_variant=tile_output_variant,
            execution=self._execution,
            output_variant=resolved_output_variant,
            dtype=self._resolved_dtype(),
            backend_provenance=backend_provenance,
            validate_payloads=self._cache.validate_payloads,
            feature_identity=patient_identity,
            tiling=tiling,
        )
        if self._adoption is not None:
            self._adopt(loaded_tilings, tile_resolve(), patient_resolve())
            return None
        tile_cache, patient_cache = tile_resolve(check_only=True), patient_resolve(check_only=True)
        if not (tile_cache.complete and patient_cache.complete):
            with self._locked_with_tiles(patient_cache, tile_cache):
                tile_cache, patient_cache = tile_resolve(), patient_resolve()
                if not (tile_cache.complete and patient_cache.complete):
                    self._fill_patient_cache(
                        tile_cache,
                        patient_cache,
                        tile_resolve=tile_resolve,
                        loaded_tilings=loaded_tilings,
                        prepared_tilings=prepared_tilings,
                        tiling_dir=tiling_dir,
                        preprocessing=preprocessing,
                        tile_encoder_name=tile_encoder_name,
                        tile_output_variant=tile_output_variant,
                        runtime_output_variant=runtime_output_variant,
                        num_gpus=num_gpus,
                    )
                    return self._serve_from_cache(feature_dir, patient_resolve(complete_state="populated"))
        _report_checked(loaded_tilings, pending=())
        return self._serve_from_cache(feature_dir, patient_cache)

    def _fill_patient_cache(
        self,
        tile_cache: FeatureCacheResolution,
        patient_cache: FeatureCacheResolution,
        *,
        tile_resolve: Callable[..., FeatureCacheResolution],
        loaded_tilings: list[LoadedTiling],
        prepared_tilings: list[object],
        tiling_dir: Path,
        preprocessing: PreprocessingConfig,
        tile_encoder_name: str,
        tile_output_variant: str,
        runtime_output_variant: str | None,
        num_gpus: int | None,
    ) -> None:
        """Extract what the tile and patient entries lack, under their locks."""
        patient_id_map = self._patient_id_map_for_patient_encoder()
        if progress.reporting_active():
            # A row is pending when its patient is not in the patient cache.
            missing_patients = set(patient_cache.missing_sample_ids())
            patient_pending = {
                sample_id for sample_id, patient_id in patient_id_map.items() if patient_id in missing_patients
            }
            if _report_checked(
                loaded_tilings,
                pending=patient_pending,
                embedded=patient_pending - set(tile_cache.missing_sample_ids()),
            ):
                # The first pass has nothing to encode for a pending row. A tile-cache
                # repair below is for rows that are not pending.
                progress.report("soma.embedding.started")

        self._populate_tile_cache(
            cache_resolution=tile_cache,
            loaded_tilings=loaded_tilings,
            prepared_tilings=prepared_tilings,
            tiling_dir=tiling_dir,
            preprocessing=preprocessing,
            encoder_name=tile_encoder_name,
            output_variant=tile_output_variant,
            num_gpus=num_gpus,
        )
        self._populate_patient_cache(
            patient_cache=patient_cache,
            tile_cache=tile_resolve(complete_state="populated"),
            loaded_tilings=loaded_tilings,
            patient_id_map=patient_id_map,
            model_name=self._encoder.name,
            output_variant=runtime_output_variant,
            num_gpus=num_gpus,
        )

    def _populate_patient_cache(
        self,
        *,
        patient_cache: FeatureCacheResolution,
        tile_cache: FeatureCacheResolution,
        loaded_tilings: Sequence[LoadedTiling],
        patient_id_map: dict[str, str],
        model_name: str,
        output_variant: str | None,
        num_gpus: int | None,
    ) -> None:
        """Compute patient embeddings from cached tile features and write them to the patient cache.

        Two-phase: tile features → slide embeddings (via encode_slide) → patient embeddings
        (via encode_patient, grouped by patient_id).
        """
        missing_sample_ids = set(tile_cache.missing_sample_ids())
        empty_sample_ids = set(tile_cache.empty_sample_ids)
        unavailable_sample_ids = missing_sample_ids | empty_sample_ids
        selected_loaded = [
            loaded for loaded in loaded_tilings
            if loaded.slide.sample_id not in unavailable_sample_ids
        ]
        patient_to_loaded_ids: dict[str, set[str]] = {}
        for loaded in loaded_tilings:
            sample_id = loaded.slide.sample_id
            if sample_id in patient_id_map:
                patient_to_loaded_ids.setdefault(patient_id_map[sample_id], set()).add(sample_id)
        empty_patient_ids = sorted(
            patient_id
            for patient_id, sample_ids in patient_to_loaded_ids.items()
            if sample_ids and sample_ids.issubset(empty_sample_ids)
        )
        if empty_patient_ids:
            record_empty_sample_ids(patient_cache, empty_patient_ids)
        progress.report("soma.aggregation.started", aggregated=sorted(empty_sample_ids))
        if not selected_loaded:
            return
        # As in _populate_tile_cache: every patient of these slides is written again, and
        # is unsigned until its embedding is committed, once every patient is encoded.
        patient_cache = invalidate_sample_identities(
            patient_cache, sorted({patient_id_map[loaded.slide.sample_id] for loaded in selected_loaded})
        )
        slide_exec = execution_options(
            self._execution,
            encoder_name=model_name,
            output_dir=patient_cache.cache_dir,
            num_gpus=num_gpus,
            save_tile_embeddings=False,
            output_dtype=self._resolved_dtype(encoder_name=model_name),
        )
        patient_exec = execution_options(
            self._execution,
            encoder_name=model_name,
            output_dir=patient_cache.cache_dir,
            num_gpus=num_gpus,
            save_tile_embeddings=False,
            output_dtype=self._resolved_dtype(encoder_name=model_name),
        )
        # The scratch ``.meta.json`` sidecars are consumed by _aggregate_patients,
        # so the temp dir must outlive that call (not just the build step).
        with tempfile.TemporaryDirectory(prefix="soma-patient-agg-") as tile_meta_tmp:
            tile_artifacts = build_tile_artifacts_from_cache_payload(
                features_dir=tile_cache.features_dir,
                loaded_tilings=selected_loaded,
                work_dir=Path(tile_meta_tmp),
                feature_path_by_sample_id={
                    loaded.slide.sample_id: tile_cache.feature_path_for_id(loaded.slide.sample_id)
                    for loaded in selected_loaded
                },
                feature_identity=recorded_identity(tile_cache.metadata),
            )
            patient_artifacts = _aggregate_patients(
                model_name=model_name,
                output_variant=output_variant,
                allow_non_recommended_settings=self._encoder.allow_non_recommended_settings,
                tile_artifacts=tile_artifacts,
                patient_id_map=patient_id_map,
                preprocessing=None,
                slide_execution=slide_exec,
                patient_execution=patient_exec,
                on_aggregated=_report_aggregated if progress.reporting_active() else None,
            )
        feature_dim = self._write_artifacts_to_cache_resolution(
            artifacts=patient_artifacts,
            cache_resolution=patient_cache,
            id_attr="patient_id",
        )
        if feature_dim is not None:
            record_feature_dim(patient_cache, feature_dim)

    def _patient_id_map_for_patient_encoder(self) -> dict[str, str]:
        missing = [entry.sample_id for entry in self._images if entry.patient_id is None]
        if missing:
            raise ValueError(
                f"Encoder '{self._encoder.name}' is a patient-level encoder, so every "
                f"manifest row must have a patient_id; missing for {missing[:20]}."
            )
        return {entry.sample_id: str(entry.patient_id) for entry in self._images}

    def _write_artifacts_to_cache_resolution(
        self,
        *,
        artifacts: Sequence[object],
        cache_resolution: FeatureCacheResolution,
        id_attr: str = "sample_id",
    ) -> int | None:
        feature_dim: int | None = None
        written_ids: set[str] = set()
        cache_stem_by_id = getattr(cache_resolution, "cache_stem_by_id", None)
        for artifact in artifacts:
            cache_id = str(getattr(artifact, id_attr))
            if cache_stem_by_id is not None and cache_id not in cache_stem_by_id:
                continue
            source = Path(artifact.path)
            destination = cache_resolution.feature_path_for_id(cache_id)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.resolve() != destination.resolve():
                pairs = [(source, destination)]
                if cache_resolution.identity_key_by_id is not None:
                    # A content-addressed payload keeps slide2vec's sidecar under its own
                    # name: the cache reads the feature identity from it.
                    pairs.append(
                        (
                            Path(artifact.metadata_path),
                            destination.with_name(f"{destination.stem}.meta.json"),
                        )
                    )
                for pair_source, pair_destination in pairs:
                    if pair_destination.exists():
                        pair_destination.unlink()
                    try:
                        os.link(pair_source, pair_destination)
                    except OSError:
                        shutil.copyfile(pair_source, pair_destination)
            if feature_dim is None:
                dim = getattr(artifact, "feature_dim", None)
                if dim is not None:
                    feature_dim = int(dim)
            written_ids.add(cache_id)
        if written_ids:
            record_sample_identity_signatures(cache_resolution, sorted(written_ids))
        return feature_dim

    def _artifact_cache_committer(
        self, cache_resolution: FeatureCacheResolution,
    ) -> Callable[[Sequence[object]], None]:
        """Sign persisted artifacts and record the first known feature dimension."""
        feature_dim: int | None = None

        def commit(artifacts: Sequence[object]) -> None:
            nonlocal feature_dim
            dim = self._write_artifacts_to_cache_resolution(
                artifacts=artifacts, cache_resolution=cache_resolution,
            )
            if feature_dim is None and dim is not None:
                record_feature_dim(cache_resolution, dim)
                feature_dim = dim

        return commit

    def _populate_tile_cache(
        self,
        *,
        cache_resolution,
        loaded_tilings: Sequence[LoadedTiling],
        prepared_tilings: Sequence[object],
        tiling_dir: Path,
        preprocessing: PreprocessingConfig,
        encoder_name: str,
        output_variant: str,
        num_gpus: int | None,
    ) -> None:
        missing = cache_resolution.missing_sample_ids()
        if not missing:
            return
        empty_sample_ids = _empty_sample_ids_from_loaded_tilings(loaded_tilings)
        wanted = set(missing)
        selected_loaded = self._filter_tilings_for_ids(
            list(loaded_tilings),
            wanted_ids=wanted,
            empty_ids=set(empty_sample_ids),
        )
        try:
            if selected_loaded:
                # Nothing may vouch for these samples while slide2vec may replace their
                # features: a failure from here on leaves them unsigned, so no later run
                # serves what slide2vec left under their names.
                cache_resolution = invalidate_sample_identities(
                    cache_resolution, [loaded.slide.sample_id for loaded in selected_loaded]
                )
                with _slide2vec_output_dir(cache_resolution) as output_dir:
                    execution = execution_options(
                        self._execution,
                        encoder_name=encoder_name,
                        output_dir=output_dir,
                        num_gpus=num_gpus,
                        save_tile_embeddings=True,
                        output_dtype=self._resolved_dtype(encoder_name=encoder_name),
                    )
                    commit = self._artifact_cache_committer(cache_resolution)

                    artifacts = _embed_tile_artifacts_with_coordinates(
                        model_name=encoder_name,
                        output_variant=output_variant,
                        allow_non_recommended_settings=self._encoder.allow_non_recommended_settings,
                        preprocessing=preprocessing,
                        execution=execution,
                        tiling_dir=tiling_dir,
                        slides=[loaded.slide for loaded in selected_loaded],
                        on_slide_persisted=lambda artifact: commit([artifact]),
                    )
                    # Reconcile returned artifacts in case upstream omitted a callback.
                    commit(artifacts)
            if empty_sample_ids:
                record_empty_sample_ids(cache_resolution, empty_sample_ids)
        finally:
            # A content-addressed entry has no manifest: slide2vec wrote to a scratch dir.
            if cache_resolution.identity_key_by_id is None:
                self._write_cache_entry_process_list(cache_resolution)

    def _populate_hierarchical_cache(
        self,
        *,
        cache_resolution,
        loaded_tilings: Sequence[LoadedTiling],
        prepared_tilings: Sequence[object],
        tiling_dir: Path,
        preprocessing: PreprocessingConfig,
        encoder_name: str,
        output_variant: str,
        num_gpus: int | None,
    ) -> None:
        missing = cache_resolution.missing_sample_ids()
        if not missing:
            return
        empty_sample_ids = _empty_sample_ids_from_loaded_tilings(loaded_tilings)
        wanted = set(missing)
        selected_loaded = self._filter_tilings_for_ids(
            list(loaded_tilings),
            wanted_ids=wanted,
            empty_ids=set(empty_sample_ids),
        )
        try:
            if selected_loaded:
                # As in _populate_tile_cache: unsigned until their features are committed.
                cache_resolution = invalidate_sample_identities(
                    cache_resolution, [loaded.slide.sample_id for loaded in selected_loaded]
                )
                execution = execution_options(
                    self._execution,
                    encoder_name=encoder_name,
                    output_dir=cache_resolution.cache_dir,
                    num_gpus=num_gpus,
                    save_tile_embeddings=True,
                    output_dtype=self._resolved_dtype(encoder_name=encoder_name),
                )
                commit = self._artifact_cache_committer(cache_resolution)

                artifacts = _embed_hierarchical_artifacts_with_coordinates(
                    model_name=encoder_name,
                    output_variant=output_variant,
                    allow_non_recommended_settings=self._encoder.allow_non_recommended_settings,
                    preprocessing=preprocessing,
                    execution=execution,
                    tiling_dir=tiling_dir,
                    slides=[loaded.slide for loaded in selected_loaded],
                    on_slide_persisted=lambda artifact: commit([artifact]),
                )
                # Reconcile returned artifacts in case upstream omitted a callback.
                commit(artifacts)
            if empty_sample_ids:
                record_empty_sample_ids(cache_resolution, empty_sample_ids)
        finally:
            self._write_cache_entry_process_list(cache_resolution)

    def _populate_slide_cache(
        self,
        *,
        tile_cache,
        slide_cache,
        loaded_tilings: Sequence[LoadedTiling],
        preprocessing: PreprocessingConfig,
        model_name: str,
        output_variant: str | None,
        num_gpus: int | None,
    ) -> None:
        tile_missing = set(tile_cache.missing_sample_ids())
        slide_missing = set(slide_cache.missing_sample_ids())
        # Invariant: the tile-dependency cache is fully populated before this
        # method runs (see _extract_slide_cached). Slide extraction is therefore
        # always pure aggregation from cached tile features — never a direct
        # embed. This keeps host memory bounded and the run crash-safe. This is a
        # runtime, state-dependent invariant (a slide can tile but fail to
        # embed), so raise rather than assert (asserts are stripped under -O).
        if tile_missing:
            raise RuntimeError(
                "_populate_slide_cache requires a complete tile dependency cache, "
                f"but {len(tile_missing)} sample(s) are still missing tile features: "
                f"{', '.join(sorted(tile_missing)[:10])}"
                f"{' …' if len(tile_missing) > 10 else ''}. "
                "The tile cache must be populated before slide aggregation."
            )
        empty_sample_ids = set(_empty_sample_ids_from_loaded_tilings(loaded_tilings))
        selected_loaded = self._filter_tilings_for_ids(loaded_tilings, slide_missing, empty_sample_ids)
        if slide_missing:
            # The second pass, over the tile features the first one cached.
            progress.report("soma.aggregation.started", aggregated=sorted(empty_sample_ids & slide_missing))
        if selected_loaded:
            # As in _populate_tile_cache: unsigned until their embeddings are committed,
            # which happens per shard or only once every slide is aggregated.
            slide_cache = invalidate_sample_identities(
                slide_cache, [loaded.slide.sample_id for loaded in selected_loaded]
            )
            slide_execution = execution_options(
                self._execution,
                encoder_name=model_name,
                output_dir=slide_cache.cache_dir,
                num_gpus=num_gpus,
                save_tile_embeddings=False,
                output_dtype=self._resolved_dtype(encoder_name=model_name),
            )
            slide_feature_dim: int | None = None
            if slide_execution.resolved_num_gpus() > 1 and len(selected_loaded) > 1:
                num_workers = min(slide_execution.resolved_num_gpus(), len(selected_loaded))
                shard_payloads: list[list[dict[str, str]]] = [[] for _ in range(num_workers)]
                for idx, loaded in enumerate(selected_loaded):
                    shard_payloads[idx % num_workers].append(
                        {
                            "sample_id": str(loaded.slide.sample_id),
                            "feature_path": str(tile_cache.feature_path_for_id(loaded.slide.sample_id)),
                            "image_path": str(loaded.slide.image_path),
                            "mask_path": (
                                str(loaded.slide.mask_path) if loaded.slide.mask_path is not None else ""
                            ),
                            "coordinates_npz_path": str(
                                getattr(loaded.tiling_result, "coordinates_npz_path")
                            ),
                            "coordinates_meta_path": str(
                                getattr(loaded.tiling_result, "coordinates_meta_path")
                            ),
                        }
                    )
                total_slides = len(selected_loaded)
                slide2vec_progress.emit_progress(
                    "embedding.started",
                    slide_count=total_slides,
                )

                def _on_aggregation_progress(processed: int, total: int) -> None:
                    slide2vec_progress.emit_progress(
                        "embedding.progress",
                        slide_count=total,
                        slides_completed=processed,
                    )

                # Commit each worker's slides as it finishes (per-shard), so a
                # crash partway through preserves shards that already completed
                # instead of forcing the whole aggregation step to rerun.
                def _commit_shard(shard_ids: list[str], shard_dim: int | None) -> None:
                    if shard_dim is not None:
                        record_feature_dim(slide_cache, shard_dim)
                    record_sample_identity_signatures(slide_cache, sorted(shard_ids))

                written_ids, slide_feature_dim = spawn_slide_aggregation_workers(
                    num_workers=num_workers,
                    model_name=model_name,
                    output_variant=output_variant,
                    allow_non_recommended_settings=self._encoder.allow_non_recommended_settings,
                    execution_precision=slide_execution.precision,
                    execution_batch_size=slide_execution.batch_size,
                    execution_num_workers_per_gpu=slide_execution.resolved_num_workers_per_gpu(),
                    execution_output_dtype=slide_execution.output_dtype,
                    execution_prefetch_factor=slide_execution.prefetch_factor,
                    output_dir=slide_cache.cache_dir,
                    shard_payloads_by_rank=shard_payloads,
                    tile_feature_identity=recorded_identity(tile_cache.metadata),
                    on_progress=_on_aggregation_progress,
                    on_shard_complete=_commit_shard,
                )
                slide2vec_progress.emit_progress(
                    "embedding.finished",
                    slide_count=total_slides,
                    slides_completed=len(written_ids),
                    tile_artifacts=0,
                    slide_artifacts=len(written_ids),
                )
            else:
                with tempfile.TemporaryDirectory(prefix="soma-slide-agg-") as tile_meta_tmp:
                    tile_artifacts = build_tile_artifacts_from_cache_payload(
                        features_dir=tile_cache.features_dir,
                        loaded_tilings=selected_loaded,
                        work_dir=Path(tile_meta_tmp),
                        feature_path_by_sample_id={
                            loaded.slide.sample_id: tile_cache.feature_path_for_id(loaded.slide.sample_id)
                            for loaded in selected_loaded
                        },
                        feature_identity=recorded_identity(tile_cache.metadata),
                    )
                    slide_artifacts = _aggregate_tiles(
                        model_name=model_name,
                        output_variant=output_variant,
                        allow_non_recommended_settings=self._encoder.allow_non_recommended_settings,
                        tile_artifacts=tile_artifacts,
                        preprocessing=None,
                        execution=slide_execution,
                        on_aggregated=_report_aggregated if progress.reporting_active() else None,
                    )
                slide_feature_dim = self._write_artifacts_to_cache_resolution(
                    artifacts=slide_artifacts,
                    cache_resolution=slide_cache,
                )
            if slide_feature_dim is not None:
                record_feature_dim(slide_cache, slide_feature_dim)
        if empty_sample_ids:
            record_empty_sample_ids(tile_cache, sorted(empty_sample_ids))
            record_empty_sample_ids(slide_cache, sorted(empty_sample_ids))

    def run(
        self,
        feature_dir: str | Path | None = None,
        *,
        skip_existing: bool = True,
        num_gpus: int | None = None,
    ) -> CachedSetSource | None:
        feature_subpath = self._feature_subpath(feature_dir)
        resolved_feature_dir = _resolve_output_subpath(
            self._output_root,
            feature_subpath,
            field="feature_dir",
        )
        if self._cache.enabled:
            # extract() checks this too, but only after the tiling below.
            resolve_feature_cache_root(self._cache, feature_dir=resolved_feature_dir, output_root=self._output_root)
        tiling_dir = resolved_feature_dir.parent / "tiling"
        self.preprocess(tiling_dir=tiling_dir, skip_existing=skip_existing)
        return self.extract(
            feature_dir=feature_subpath,
            tiling_dir=tiling_dir,
            num_gpus=num_gpus,
        )
