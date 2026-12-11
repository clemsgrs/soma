"""Feature cache resolution: metadata builders, validation, resolvers, and recording."""

from __future__ import annotations

import logging
import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import torch
from slide2vec.artifacts import load_array

logger = logging.getLogger(__name__)

from soma.extract.cache._types import (
    CACHE_METADATA_NAME,
    MANIFEST_NAME,
    PACKED_FILENAME,
    SCHEMA_VERSION,
    _FEATURE_TYPE_TO_RANK,
    _features_subdir_for_kind,
    _list_feature_filenames,
    _required_sidecar_suffix,
    CacheValidationResult,
    FeatureCacheResolution,
)
from soma.extract.cache.feature_identity import (
    FEATURE_IDENTITY_METADATA_KEY,
    FeatureIdentityCheck,
    pending_identity_record,
    record_committed_identity,
    stale_features_reason,
)
from soma.extract.cache.geometry import (
    GEOMETRY_METADATA_KEY,
    validate_recorded_geometry,
)
from soma.extract.cache.tiling_record import (
    TILING_RECORD_METADATA_KEY,
    TilingCheck,
    checked_metadata,
    patient_tiling_check,
    record_tilings,
)
from soma.extract.cache.lock import ENTRY_LOCK_NAME
from soma.extract.cache.io import (
    _CacheValidationProgress,
    _emit_cache_resolve_log,
    _emit_cache_state_log,
    _format_cache_metadata_mismatch,
    _load_metadata,
    _write_manifest,
    _write_metadata,
)
from soma.extract.cache.keys import (
    _patient_stems_for_kind,
    _resolve_encoder_precision,
    _sample_stems_for_kind,
    build_dense_cache_key,
    build_hierarchical_cache_key,
    build_patient_cache_key,
    build_slide_cache_key,
    build_tile_cache_key,
    dataset_manifest_rows,
    dense_signature,
    execution_signature,
    preprocessing_signature,
)
from slide2vec import DenseImageOptions, DenseOptions, ExecutionOptions, PreprocessingConfig
from soma.data.manifests import ImageManifest

# Joins every slide-manifest ROI grid's cache identity. ROI masks are read at the spacing
# slide2vec recorded for the grid (``effective_spacing_um``), which it records since 5.7;
# grids cached under an identity without this marker may predate that, so they count as
# missing. slide2vec then re-encodes only the ones whose sidecar lacks its current read
# plan and skips the rest, so an up-to-date cache pays one encoder load, once.
ROI_GRID_CONTRACT = "recorded-read-spacing"


def _cache_dir(cache_root: Path, cache_kind: str, key: str) -> Path:
    return cache_root / cache_kind / key


def _build_tile_cache_metadata(
    *,
    tile_encoder_name: str,
    preprocessing: PreprocessingConfig | None,
    execution: ExecutionOptions | None,
    output_variant: str | None = None,
    feature_type: str = "bag",
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
    extraction_geometry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if feature_type not in _FEATURE_TYPE_TO_RANK:
        raise ValueError(f"Unsupported feature_type '{feature_type}' for tile cache metadata")
    key = build_tile_cache_key(
        tile_encoder_name=tile_encoder_name,
        preprocessing=preprocessing,
        execution=execution,
        output_variant=output_variant,
        feature_type=feature_type,
        dtype=dtype,
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "tile",
        "cache_key": key,
        "encoder_name": tile_encoder_name,
        "encoder_level": "tile",
        "execution": execution_signature(
            execution,
            encoder_name=tile_encoder_name,
            preprocessing=preprocessing,
            output_variant=output_variant,
        ),
        "feature_type": str(feature_type),
        "dtype": str(dtype),
        "feature_dim": None,
        "sample_identity_signature_by_id": {},
    }
    if preprocessing is not None:
        metadata["preprocessing"] = preprocessing_signature(preprocessing)
    if extraction_geometry is not None:
        metadata[GEOMETRY_METADATA_KEY] = extraction_geometry
    if backend_provenance is not None:
        metadata.update(backend_provenance)
    return metadata


def _build_slide_cache_metadata(
    *,
    slide_encoder_name: str,
    tile_encoder_name: str,
    tile_dependency_signature: dict[str, Any],
    execution: ExecutionOptions | None,
    output_variant: str | None = None,
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    key = build_slide_cache_key(
        slide_encoder_name=slide_encoder_name,
        tile_dependency_signature=tile_dependency_signature,
        execution=execution,
        output_variant=output_variant,
        dtype=dtype,
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "slide",
        "cache_key": key,
        "encoder_name": slide_encoder_name,
        "encoder_level": "slide",
        "tile_encoder": tile_encoder_name,
        "tile_dependency_signature": dict(tile_dependency_signature),
        "execution": execution_signature(
            execution,
            encoder_name=slide_encoder_name,
            preprocessing=None,
            output_variant=output_variant,
        ),
        "feature_type": "slide",
        "dtype": str(dtype),
        "feature_dim": None,
        "sample_identity_signature_by_id": {},
    }
    if backend_provenance is not None:
        metadata.update(backend_provenance)
    return metadata


def _build_patient_cache_metadata(
    *,
    patient_encoder_name: str,
    tile_encoder_name: str,
    tile_dependency_signature: dict[str, Any],
    execution: ExecutionOptions | None,
    output_variant: str | None = None,
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    key = build_patient_cache_key(
        patient_encoder_name=patient_encoder_name,
        tile_dependency_signature=tile_dependency_signature,
        execution=execution,
        output_variant=output_variant,
        dtype=dtype,
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "patient",
        "cache_key": key,
        "encoder_name": patient_encoder_name,
        "encoder_level": "patient",
        "tile_encoder": tile_encoder_name,
        "tile_dependency_signature": dict(tile_dependency_signature),
        "execution": execution_signature(
            execution,
            encoder_name=patient_encoder_name,
            preprocessing=None,
            output_variant=output_variant,
        ),
        "feature_type": "patient",
        "dtype": str(dtype),
        "feature_dim": None,
        "sample_identity_signature_by_id": {},
    }
    if backend_provenance is not None:
        metadata.update(backend_provenance)
    return metadata


def _build_hierarchical_cache_metadata(
    *,
    tile_encoder_name: str,
    preprocessing: PreprocessingConfig,
    execution: ExecutionOptions | None,
    output_variant: str | None = None,
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
    extraction_geometry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    key = build_hierarchical_cache_key(
        tile_encoder_name=tile_encoder_name,
        preprocessing=preprocessing,
        execution=execution,
        output_variant=output_variant,
        dtype=dtype,
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "hierarchical",
        "cache_key": key,
        "encoder_name": tile_encoder_name,
        "encoder_level": "tile",
        "preprocessing": preprocessing_signature(preprocessing),
        "execution": execution_signature(
            execution,
            encoder_name=tile_encoder_name,
            preprocessing=preprocessing,
            output_variant=output_variant,
        ),
        "feature_type": "hierarchical",
        "dtype": str(dtype),
        "feature_dim": None,
        "sample_identity_signature_by_id": {},
    }
    if extraction_geometry is not None:
        metadata[GEOMETRY_METADATA_KEY] = extraction_geometry
    if backend_provenance is not None:
        metadata.update(backend_provenance)
    return metadata


def _build_dense_cache_metadata(
    *,
    tile_encoder_name: str,
    patch_size: tuple[int, int],
    dense: DenseOptions | DenseImageOptions,
    execution: ExecutionOptions | None,
    channel_dim: int = 0,
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
    sampling_signature: dict[str, Any] | None = None,
    extraction_geometry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Imported lazily so the cache layer has no load-time dependency on soma.extract.dense
    # (soma.extract.dense.store imports soma.extract.cache; a top-level import here would cycle).
    from soma.data.geometry import compute_dense_geometry, normalize_hw

    key = build_dense_cache_key(
        tile_encoder_name=tile_encoder_name,
        patch_size=patch_size,
        dense=dense,
        execution=execution,
        dtype=dtype,
        sampling_signature=sampling_signature,
    )
    geometry = compute_dense_geometry(
        target_size=normalize_hw(dense.target_size, name="target_size"), patch_size=patch_size
    )
    feature_kind = str(dense.feature_kind)
    attention = feature_kind != "patch_features"
    signature = dense_signature(dense)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "dense",
        "cache_key": key,
        "encoder_name": tile_encoder_name,
        "encoder_level": "tile",
        # The same fields the key hashes, so the recorded blocks and the key agree.
        "precision": _resolve_encoder_precision(execution, encoder_name=tile_encoder_name),
        "dense": signature,
        "feature_type": "dense_grid",
        "dtype": str(dtype),
        "feature_kind": feature_kind,
        "attention_blocks": [int(b) for b in dense.attention_blocks] if attention else None,
        "attention_include_registers": bool(dense.attention_include_registers) if attention else None,
        "feature_dim": None,
        "channel_dim": int(channel_dim),
        "dense_input_mode": "whole" if dense.window_size is None else "sliding_window",
        "window_size": None if dense.window_size is None else int(dense.window_size),
        "overlap": float(dense.overlap),
        "target_size": [int(geometry.target_size[0]), int(geometry.target_size[1])],
        "patch_size": [int(geometry.patch_size[0]), int(geometry.patch_size[1])],
        "encoded_size": [int(geometry.encoded_size[0]), int(geometry.encoded_size[1])],
        "grid_shape": [int(geometry.grid_shape[0]), int(geometry.grid_shape[1])],
        "pad_mode": str(dense.pad_mode),
        "sample_identity_signature_by_id": {},
    }
    if sampling_signature is not None:
        metadata["sampling"] = sampling_signature
    if extraction_geometry is not None:
        metadata[GEOMETRY_METADATA_KEY] = extraction_geometry
    if backend_provenance is not None:
        metadata.update(backend_provenance)
    return metadata


def dense_static_identity(*, cache_kind: str, cache_key: str) -> dict[str, Any]:
    """The part of a dense sample identity that is the same for every sample of a cache."""
    static_identity: dict[str, Any] = {"cache_key": str(cache_key)}
    if cache_kind == "dense":
        static_identity["roi_grid_contract"] = ROI_GRID_CONTRACT
    return static_identity


def _comparable_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    comparable = dict(metadata)
    comparable.pop("feature_dim", None)
    comparable.pop("empty_sample_ids", None)
    comparable.pop("sample_identity_signature_by_id", None)
    # Per sample, like the signatures, and checked on its own terms (checked_metadata).
    comparable.pop(TILING_RECORD_METADATA_KEY, None)
    # dtype is recorded for symmetry/provenance but excluded from the equality check: the
    # cache key already folds the dtype (guarded so fp32 keys stay byte-stable), so a dir's
    # dtype is fixed by its key. Excluding it lets older caches (whose metadata predates
    # the dtype field) still validate without a spurious "missing=[dtype=...]" mismatch.
    comparable.pop("dtype", None)
    # The geometry record is validated on its own terms (validate_recorded_geometry), with
    # a hard error naming both sizes, rather than folded into the generic "metadata
    # mismatch" comparison — and its per-slide read sizes are provenance that must not make
    # a cache look mismatched at all.
    comparable.pop(GEOMETRY_METADATA_KEY, None)
    # The feature identity is known only once slide2vec has written a sample, and is
    # verified on its own terms when the cache is resolved.
    comparable.pop(FEATURE_IDENTITY_METADATA_KEY, None)
    return comparable


# slide2vec's dense geometry sidecars: ROI grids over a slide, and grids over a
# pre-cropped image. soma reads these natively rather than rewriting them into a schema
# of its own (ADR 0007), so the validator recognises upstream's ``artifact_type`` values.
_DENSE_SIDECAR_ARTIFACT_TYPES = frozenset({"dense_embeddings", "dense_image_embeddings"})


def _normalized_dense_field(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_normalized_dense_field(item) for item in value]
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, int):
        return int(value)
    return value


def _validate_dense_sidecar_metadata(
    *,
    sidecar_path: Path,
    metadata: dict[str, Any],
    cache_id: str,
) -> str | None:
    try:
        sidecar = _load_metadata(sidecar_path)
    except Exception:
        logger.debug("Could not read dense sidecar at %s", sidecar_path, exc_info=True)
        return f"dense sidecar for {cache_id} could not be read"

    artifact_type = sidecar.get("artifact_type", sidecar.get("feature_type"))
    if artifact_type not in _DENSE_SIDECAR_ARTIFACT_TYPES:
        return (
            f"dense sidecar artifact_type mismatch for {cache_id}: "
            f"expected one of {sorted(_DENSE_SIDECAR_ARTIFACT_TYPES)}, found {artifact_type!r}"
        )

    for field in ("source_spacing_um", "effective_spacing_um"):
        if field not in sidecar or sidecar[field] is None:
            return f"dense sidecar missing {field} for {cache_id}"
        value = sidecar[field]
        if isinstance(value, bool):
            return f"dense sidecar invalid {field} for {cache_id}: {value!r}"
        try:
            spacing = float(value)
        except (TypeError, ValueError):
            return f"dense sidecar invalid {field} for {cache_id}: {value!r}"
        if not math.isfinite(spacing) or spacing <= 0.0:
            return f"dense sidecar invalid {field} for {cache_id}: {value!r}"

    # The sidecar is slide2vec's, so the validated fields are the ones slide2vec writes.
    # ``channel_dim`` and ``dense_input_mode`` are deliberately absent from it and are not
    # checked here: grids are channel-first by contract, and the input mode is a restatement
    # of ``window_size is None`` (ADR 0007) — validating a derived field would only be able
    # to catch soma disagreeing with itself.
    expected_fields = {
        "grid_shape": metadata.get("grid_shape"),
        "target_size": metadata.get("target_size"),
        "encoded_size": metadata.get("encoded_size"),
        "patch_size": metadata.get("patch_size"),
        "pad_mode": metadata.get("pad_mode"),
        "window_size": metadata.get("window_size"),
        "overlap": metadata.get("overlap"),
        "feature_kind": metadata.get("feature_kind"),
    }
    # The attention fields describe the channel layout of a ``cls_attention`` grid and mean
    # nothing for patch tokens. soma's cache metadata records that by storing ``None``;
    # slide2vec's sidecar records the same by storing the inert defaults it was handed. The
    # two spellings of "not applicable" are not a mismatch, so compare them only when the
    # run is actually attention-based.
    if str(metadata.get("feature_kind")) != "patch_features":
        expected_fields["attention_blocks"] = metadata.get("attention_blocks")
        expected_fields["attention_include_registers"] = metadata.get("attention_include_registers")
    if metadata.get("feature_dim") is not None:
        expected_fields["feature_dim"] = metadata.get("feature_dim")
    for field, expected in expected_fields.items():
        expected = _normalized_dense_field(expected)
        observed = _normalized_dense_field(sidecar.get(field))
        if expected != observed:
            return (
                f"dense sidecar {field} mismatch for {cache_id}: "
                f"expected {expected!r}, found {observed!r}"
            )
    return None


def _validate_feature_cache_contents(
    *,
    features_dir: Path,
    metadata: dict[str, Any],
    cache_ids: Sequence[str],
    cache_stem_by_id: dict[str, str],
    validate_payloads: bool = False,
    payload_stem_by_id: dict[str, str] | None = None,
    identity_key_by_id: dict[str, str] | None = None,
    cache_kind: str | None = None,
) -> tuple[CacheValidationResult, int, int]:
    feature_type = str(metadata.get("feature_type", ""))
    if feature_type not in _FEATURE_TYPE_TO_RANK:
        return CacheValidationResult(complete=False, reason="unsupported feature_type metadata"), 0, 0
    empty_sample_ids = {str(s) for s in metadata.get("empty_sample_ids", [])}
    cached_signature_by_id = {
        str(cache_id): str(signature)
        for cache_id, signature in metadata.get("sample_identity_signature_by_id", {}).items()
    }
    expected_rank = _FEATURE_TYPE_TO_RANK[feature_type]
    expected_feature_dim = metadata.get("feature_dim")
    # Dense grids carry their shape in a per-sample sidecar, which CachedGridSource
    # requires to read them; a pre-cropped image's provenance sidecar is what slide2vec
    # publishes last. The .pt-existence check alone would call such an entry complete,
    # so require the sidecar too.
    sidecar_suffix = _required_sidecar_suffix(cache_kind, feature_type)
    # One directory listing answers the <id>.pt and <id>.meta.json existence
    # questions for every id; the hot loop below performs no per-id stat.
    existing_filenames = _list_feature_filenames(features_dir)
    expected = 0
    present = 0
    reason: str | None = None
    total = len(cache_ids)
    checked = 0
    progress = _CacheValidationProgress(cache_label="feature", total=total)
    progress.start()
    try:
        for cache_id in cache_ids:
            cache_id = str(cache_id)
            checked += 1
            progress.update(checked)
            payload_stem = str(cache_id) if payload_stem_by_id is None else str(payload_stem_by_id[cache_id])
            path = features_dir / f"{payload_stem}.pt"
            feature_present = f"{payload_stem}.pt" in existing_filenames
            identity_key = cache_id if identity_key_by_id is None else str(identity_key_by_id[cache_id])
            is_empty = identity_key in empty_sample_ids
            expected_signature = str(cache_stem_by_id[cache_id])
            cached_signature = cached_signature_by_id.get(identity_key)
            if cached_signature != expected_signature:
                if reason is None:
                    issue = "missing cache identity" if cached_signature is None else "cache identity mismatch"
                    reason = f"{issue} for {cache_id}"
                # The counts report against the requested scope: a sample without a
                # trusted identity is expected and not present, even when a feature
                # file with its name exists. Empty samples stay out of both counts.
                if not is_empty:
                    expected += 1
                continue
            if is_empty:
                if feature_present:
                    return (
                        CacheValidationResult(complete=False, reason=f"unexpected feature for empty sample {cache_id}"),
                        present,
                        expected,
                    )
                continue
            expected += 1
            if not feature_present:
                if reason is None:
                    reason = f"missing feature for {cache_id}"
                continue
            sidecar_path: Path | None = None
            if sidecar_suffix is not None:
                # Existence is decided cheaply from the listing and always enforced:
                # a half-written sample (a ``.pt`` whose sidecar never landed) must
                # be treated as missing, never silently skipped into a load failure.
                if f"{payload_stem}{sidecar_suffix}" not in existing_filenames:
                    if reason is None:
                        reason = f"missing sidecar for {cache_id}"
                    continue
                if feature_type == "dense_grid":
                    sidecar_path = features_dir / f"{payload_stem}{sidecar_suffix}"
            if validate_payloads:
                # Sidecar *content* validation (the JSON read + shape cross-check)
                # is the one cost a listing cannot remove, so it joins the gated
                # deep-validation block. It runs before the (also-gated) tensor
                # load and short-circuits on mismatch, so a bad sidecar never pays
                # for a deserialize.
                if sidecar_path is not None:
                    sidecar_reason = _validate_dense_sidecar_metadata(
                        sidecar_path=sidecar_path,
                        metadata=metadata,
                        cache_id=cache_id,
                    )
                    if sidecar_reason is not None:
                        if reason is None:
                            reason = sidecar_reason
                        continue
                try:
                    payload = load_array(path)
                    tensor = payload if torch.is_tensor(payload) else torch.as_tensor(payload)
                except Exception as exc:
                    # A corrupt cached payload must not pass silently — surface
                    # it as a WARNING with the path so the user can fix or
                    # delete it. Returning ``complete=False`` lets the caller
                    # re-extract that sample.
                    logger.warning(
                        "Cached feature payload at %s is unreadable (%s: %s); "
                        "treating as missing.",
                        path,
                        type(exc).__name__,
                        exc,
                    )
                    if reason is None:
                        reason = f"invalid feature payload for {cache_id}"
                    continue
                if tensor.ndim != expected_rank:
                    if reason is None:
                        reason = (
                            f"feature rank mismatch for {cache_id}: "
                            f"expected {expected_rank}, found {tensor.ndim}"
                        )
                    continue
                if feature_type == "dense_grid":
                    # (channels, grid_h, grid_w): the feature dim is the channel
                    # axis (0 by convention), NOT the last axis (which is grid_w).
                    channel_dim = int(metadata.get("channel_dim", 0))
                    feature_dim = int(tensor.shape[channel_dim])
                else:
                    feature_dim = int(tensor.shape[0] if tensor.ndim == 1 else tensor.shape[-1])
                if expected_feature_dim is not None and int(expected_feature_dim) != feature_dim:
                    if reason is None:
                        reason = (
                            f"feature dim mismatch for {cache_id}: "
                            f"expected {int(expected_feature_dim)}, found {feature_dim}"
                        )
                    continue
                if feature_type == "dense_grid":
                    # Rank 3 alone can't catch a wrong grid (it equals hierarchical),
                    # so verify the spatial axes against the recorded grid_shape. Free:
                    # the tensor is already loaded above (only under validate_payloads).
                    expected_grid = metadata.get("grid_shape")
                    if expected_grid is not None:
                        grid_axes = [
                            int(size)
                            for axis, size in enumerate(tensor.shape)
                            if axis != int(metadata.get("channel_dim", 0))
                        ]
                        if grid_axes != [int(v) for v in expected_grid]:
                            if reason is None:
                                reason = (
                                    f"grid shape mismatch for {cache_id}: expected "
                                    f"{[int(v) for v in expected_grid]}, found {grid_axes}"
                                )
                            continue
            present += 1
        complete = reason is None
        return CacheValidationResult(complete=complete, reason=reason), present, expected
    finally:
        progress.finish()


def _refresh_feature_cache_resolution(
    resolution: FeatureCacheResolution,
    metadata: dict[str, Any],
    *,
    validate_payloads: bool = False,
) -> FeatureCacheResolution:
    validation, _present, _expected = _validate_feature_cache_contents(
        features_dir=resolution.features_dir,
        metadata=metadata,
        cache_ids=resolution.cache_ids,
        cache_stem_by_id=resolution.cache_stem_by_id,
        validate_payloads=validate_payloads,
        payload_stem_by_id=resolution.payload_stem_by_id,
        identity_key_by_id=resolution.identity_key_by_id,
        cache_kind=resolution.cache_kind,
    )
    return replace(
        resolution,
        reused=validation.complete,
        complete=validation.complete,
        metadata=metadata,
        validation=validation,
    )


def _resolve_cache(
    *,
    cache_root: Path,
    cache_kind: str,
    key: str,
    images: ImageManifest,
    metadata: dict[str, Any],
    cache_ids: Sequence[str],
    cache_stem_by_id: dict[str, str],
    manifest_rows: list[dict[str, object]] | None = None,
    initial_reason: str | None = None,
    complete_state: str = "hit",
    validate_payloads: bool = False,
    payload_stem_by_id: dict[str, str] | None = None,
    feature_identity: FeatureIdentityCheck | None = None,
    tiling: TilingCheck | None = None,
    check_only: bool = False,
) -> FeatureCacheResolution:
    """The entry ``key`` of ``cache_kind`` for ``cache_ids``, and whether it is complete.

    ``check_only`` reads the entry's state and writes nothing: no directory, no record,
    no deletion. It returns a complete resolution only for a hit that needs no write.
    Every other state, a missing entry included, comes back incomplete, without a
    warning or a mismatch error: the caller takes the entry's lock and resolves it again
    without ``check_only``, which settles it (ADR 0032).
    """
    cache_dir = _cache_dir(cache_root, cache_kind, key)
    tiling_records = None if tiling is None else dict(tiling.records)
    features_dir = cache_dir / _features_subdir_for_kind(cache_kind)
    metadata_path = cache_dir / CACHE_METADATA_NAME
    identity_key_by_id: dict[str, str] | None = None
    if cache_kind == "tile" and images.supplies_coordinates:
        # Supplied tile sets are content-addressed: each sample's payload is named after
        # its full identity, tile set included, so runs over different tile sets of one
        # slide keep their own features side by side and each reuses its own. (Only tile
        # encoders accept supplied coordinates.)
        identity_key_by_id = {
            str(cache_id): f"{cache_id}.{cache_stem_by_id[cache_id]}" for cache_id in cache_ids
        }
        payload_stem_by_id = identity_key_by_id
    manifest_path = cache_dir / MANIFEST_NAME
    adopting = tiling is not None and tiling.adopting

    def resolution(metadata: dict[str, Any], validation: CacheValidationResult) -> FeatureCacheResolution:
        return FeatureCacheResolution(
            key=key,
            cache_dir=cache_dir,
            metadata_path=metadata_path,
            manifest_path=manifest_path,
            reused=validation.complete,
            complete=validation.complete,
            metadata=metadata,
            cache_kind=cache_kind,
            features_dir=features_dir,
            cache_ids=tuple(str(cache_id) for cache_id in cache_ids),
            cache_stem_by_id={str(cache_id): str(stem) for cache_id, stem in cache_stem_by_id.items()},
            validation=validation,
            payload_stem_by_id=payload_stem_by_id,
            identity_key_by_id=identity_key_by_id,
            tiling_records=tiling_records,
        )

    if (adopting or check_only) and not metadata_path.is_file():
        # Nothing to adopt, and adoption writes no entry; a check writes nothing. A
        # directory that holds only the entry's lock file is no entry either.
        return resolution({}, CacheValidationResult(complete=False, reason="no entry"))
    if not check_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
        features_dir.mkdir(parents=True, exist_ok=True)
    _emit_cache_resolve_log(
        cache_label="feature",
        cache_dir=cache_dir,
        key=key,
        scope_name="artifacts",
        scope_count=len(cache_ids),
    )

    if metadata_path.is_file():
        # Only signatures committed by an extraction vouch for a sample: an unsigned
        # payload stays unresolved until its extraction path validates or rewrites it.
        existing = _load_metadata(metadata_path)
        validate_recorded_geometry(
            cache_dir=cache_dir,
            existing=existing,
            expected=metadata.get(GEOMETRY_METADATA_KEY),
        )
        mismatch_message = _format_cache_metadata_mismatch(
            cache_label="Feature cache",
            cache_dir=cache_dir,
            existing=_comparable_metadata(existing),
            expected=_comparable_metadata(metadata),
        )
        if mismatch_message:
            raise ValueError(mismatch_message)
        # Before any sample is counted as a hit or handed to slide2vec as missing: a
        # cache must never be reused, or completed, under another feature identity.
        stale_reason = None
        if feature_identity is not None:
            stale_reason = stale_features_reason(
                cache_kind=cache_kind,
                cache_dir=cache_dir,
                features_dir=features_dir,
                metadata_path=metadata_path,
                existing=existing,
                check=feature_identity,
                check_only=check_only,
            )
        if stale_reason is not None and check_only:
            return resolution(existing, CacheValidationResult(complete=False, reason=stale_reason))
        if stale_reason is not None and adopting:
            raise ValueError(
                f"Feature cache at {cache_dir} cannot be reused ({stale_reason}), so there is "
                "nothing to adopt: run the extraction to build it again."
            )
        if stale_reason is not None:
            # No feature in the cache can be kept, whatever samples this run asks for:
            # empty it, and initialize it below like a cache that never existed. Its lock
            # file stays: the caller holds it, and waiters have it open.
            for path in list(cache_dir.iterdir()):
                if path.name == ENTRY_LOCK_NAME:
                    continue
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            features_dir.mkdir(parents=True)
            initial_reason = stale_reason

    if metadata_path.is_file():
        if tiling is not None and not adopting:
            existing = checked_metadata(
                existing,
                cache_dir=cache_dir,
                cache_kind=cache_kind,
                cache_ids=cache_ids,
                cache_stem_by_id=cache_stem_by_id,
                identity_key=lambda cache_id: (
                    cache_id if identity_key_by_id is None else identity_key_by_id[cache_id]
                ),
                check=tiling,
                quiet=check_only,
            )
        validation, present, expected = _validate_feature_cache_contents(
            features_dir=features_dir,
            metadata=existing,
            cache_ids=cache_ids,
            cache_stem_by_id=cache_stem_by_id,
            validate_payloads=validate_payloads,
            payload_stem_by_id=payload_stem_by_id,
            identity_key_by_id=identity_key_by_id,
            cache_kind=cache_kind,
        )
        if check_only and not validation.complete:
            # The resolution under the lock reports the state.
            return resolution(existing, validation)
        partial = not validation.complete and present > 0 and expected > 0
        reason = validation.reason
        if partial:
            missing = expected - present
            feature_word = "feature file" if present == 1 else "feature files"
            missing_word = "sample" if missing == 1 else "samples"
            reason = (
                f"{present}/{expected} {feature_word} already materialized on disk; "
                f"embedding the {missing} missing {missing_word}"
            )
            if validation.reason is not None:
                reason = f"{reason}; first issue: {validation.reason}"
        elif not validation.complete and expected > 0:
            missing = expected - present
            if missing > 0:
                feature_word = "feature file" if missing == 1 else "feature files"
                reason = f"{missing}/{expected} {feature_word} missing"
                if validation.reason is not None:
                    reason = f"{reason}; first issue: {validation.reason}"
        _emit_cache_state_log(
            cache_label="feature",
            cache_dir=cache_dir,
            complete=validation.complete,
            partial=partial,
            complete_state=complete_state,
            reason=reason,
        )
        return resolution(existing, validation)

    if manifest_rows is not None:
        _write_manifest(manifest_path, manifest_rows)
    identity_record = pending_identity_record(cache_kind)
    if identity_record is not None:
        metadata = {**metadata, FEATURE_IDENTITY_METADATA_KEY: identity_record}
    _write_metadata(metadata_path, metadata)
    _emit_cache_state_log(
        cache_label="feature",
        cache_dir=cache_dir,
        complete=False,
        reason=initial_reason,
    )
    return resolution(metadata, CacheValidationResult(complete=False, reason=initial_reason))


def resolve_tile_cache(
    *,
    cache_root: Path,
    images: ImageManifest,
    tile_encoder_name: str,
    preprocessing: PreprocessingConfig | None,
    execution: ExecutionOptions | None,
    output_variant: str | None = None,
    feature_type: str = "bag",
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
    complete_state: str = "hit",
    validate_payloads: bool = False,
    cache_kind: str = "tile",
    extraction_geometry: dict[str, Any] | None = None,
    feature_identity: FeatureIdentityCheck | None = None,
    tiling: TilingCheck | None = None,
    check_only: bool = False,
) -> FeatureCacheResolution:
    metadata = _build_tile_cache_metadata(
        tile_encoder_name=tile_encoder_name,
        preprocessing=preprocessing,
        execution=execution,
        output_variant=output_variant,
        feature_type=feature_type,
        dtype=dtype,
        backend_provenance=backend_provenance,
        extraction_geometry=extraction_geometry,
    )
    cache_stem_by_id = _sample_stems_for_kind(
        images=images,
        cache_kind=cache_kind,
        static_identity_payload={"cache_key": metadata["cache_key"]},
    )
    return _resolve_cache(
        cache_root=cache_root,
        cache_kind=cache_kind,
        key=metadata["cache_key"],
        images=images,
        metadata=metadata,
        cache_ids=tuple(sorted(images.sample_ids)),
        cache_stem_by_id=cache_stem_by_id,
        manifest_rows=dataset_manifest_rows(images),
        initial_reason="initializing",
        complete_state=complete_state,
        validate_payloads=validate_payloads,
        feature_identity=feature_identity,
        tiling=tiling,
        check_only=check_only,
    )


def resolve_image_cache(
    *,
    cache_root: Path,
    images: ImageManifest,
    tile_encoder_name: str,
    execution: ExecutionOptions | None,
    output_variant: str | None = None,
    dtype: str = "fp32",
    complete_state: str = "hit",
    validate_payloads: bool = False,
    feature_identity: FeatureIdentityCheck | None = None,
    check_only: bool = False,
) -> FeatureCacheResolution:
    """Resolve the cache for given-geometry images (pre-cropped patch datasets).

    One 1-D embedding per image, so the payload rank matches ``feature_type="tile"``; the
    ``image`` cache *kind* is what routes ``features_dir`` at ``image_embeddings/``, the
    directory :meth:`slide2vec.Model.embed_images` writes into. There is no
    ``preprocessing`` argument by construction: the Given regime has no tiling and no
    requested geometry to key on — the encoder's shipped transform is the contract, and it
    is already pinned by the encoder name and output variant that are in the key.
    """
    return resolve_tile_cache(
        cache_root=cache_root,
        images=images,
        tile_encoder_name=tile_encoder_name,
        preprocessing=None,
        execution=execution,
        output_variant=output_variant,
        feature_type="tile",
        dtype=dtype,
        complete_state=complete_state,
        validate_payloads=validate_payloads,
        cache_kind="image",
        feature_identity=feature_identity,
        check_only=check_only,
    )


def resolve_slide_cache(
    *,
    cache_root: Path,
    images: ImageManifest,
    slide_encoder_name: str,
    tile_encoder_name: str,
    tile_preprocessing: PreprocessingConfig,
    tile_execution: ExecutionOptions | None,
    tile_output_variant: str | None = None,
    execution: ExecutionOptions | None,
    output_variant: str | None = None,
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
    complete_state: str = "hit",
    validate_payloads: bool = False,
    feature_identity: FeatureIdentityCheck | None = None,
    tiling: TilingCheck | None = None,
    check_only: bool = False,
) -> FeatureCacheResolution:
    tile_dependency_signature = {
        "tile_encoder_name": str(tile_encoder_name),
        "tile_preprocessing": preprocessing_signature(tile_preprocessing),
        "tile_execution": execution_signature(
            tile_execution,
            encoder_name=tile_encoder_name,
            preprocessing=tile_preprocessing,
            output_variant=tile_output_variant,
        ),
    }
    metadata = _build_slide_cache_metadata(
        slide_encoder_name=slide_encoder_name,
        tile_encoder_name=tile_encoder_name,
        tile_dependency_signature=tile_dependency_signature,
        execution=execution,
        output_variant=output_variant,
        dtype=dtype,
        backend_provenance=backend_provenance,
    )
    cache_stem_by_id = _sample_stems_for_kind(
        images=images,
        cache_kind="slide",
        static_identity_payload={"cache_key": metadata["cache_key"]},
    )
    return _resolve_cache(
        cache_root=cache_root,
        cache_kind="slide",
        key=metadata["cache_key"],
        images=images,
        metadata=metadata,
        cache_ids=tuple(sorted(images.sample_ids)),
        cache_stem_by_id=cache_stem_by_id,
        manifest_rows=dataset_manifest_rows(images),
        initial_reason="initializing",
        complete_state=complete_state,
        validate_payloads=validate_payloads,
        feature_identity=feature_identity,
        tiling=tiling,
        check_only=check_only,
    )


def resolve_patient_cache(
    *,
    cache_root: Path,
    images: ImageManifest,
    patient_encoder_name: str,
    tile_encoder_name: str,
    tile_preprocessing: PreprocessingConfig,
    tile_execution: ExecutionOptions | None,
    tile_output_variant: str | None = None,
    execution: ExecutionOptions | None,
    output_variant: str | None = None,
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
    complete_state: str = "hit",
    validate_payloads: bool = False,
    feature_identity: FeatureIdentityCheck | None = None,
    tiling: TilingCheck | None = None,
    check_only: bool = False,
) -> FeatureCacheResolution:
    tile_dependency_signature = {
        "tile_encoder_name": str(tile_encoder_name),
        "tile_preprocessing": preprocessing_signature(tile_preprocessing),
        "tile_execution": execution_signature(
            tile_execution,
            encoder_name=tile_encoder_name,
            preprocessing=tile_preprocessing,
            output_variant=tile_output_variant,
        ),
    }
    metadata = _build_patient_cache_metadata(
        patient_encoder_name=patient_encoder_name,
        tile_encoder_name=tile_encoder_name,
        tile_dependency_signature=tile_dependency_signature,
        execution=execution,
        output_variant=output_variant,
        dtype=dtype,
        backend_provenance=backend_provenance,
    )
    cache_stem_by_id = _patient_stems_for_kind(
        images=images,
        cache_kind="patient",
        static_identity_payload={"cache_key": metadata["cache_key"]},
    )
    return _resolve_cache(
        cache_root=cache_root,
        cache_kind="patient",
        key=metadata["cache_key"],
        images=images,
        metadata=metadata,
        cache_ids=tuple(sorted(cache_stem_by_id.keys())),
        cache_stem_by_id=cache_stem_by_id,
        manifest_rows=dataset_manifest_rows(images),
        initial_reason="initializing",
        complete_state=complete_state,
        validate_payloads=validate_payloads,
        feature_identity=feature_identity,
        tiling=patient_tiling_check(images, tiling) if tiling is not None else None,
        check_only=check_only,
    )


def resolve_hierarchical_cache(
    *,
    cache_root: Path,
    images: ImageManifest,
    tile_encoder_name: str,
    preprocessing: PreprocessingConfig,
    execution: ExecutionOptions | None,
    output_variant: str | None = None,
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
    complete_state: str = "hit",
    validate_payloads: bool = False,
    extraction_geometry: dict[str, Any] | None = None,
    feature_identity: FeatureIdentityCheck | None = None,
    tiling: TilingCheck | None = None,
    check_only: bool = False,
) -> FeatureCacheResolution:
    metadata = _build_hierarchical_cache_metadata(
        tile_encoder_name=tile_encoder_name,
        preprocessing=preprocessing,
        execution=execution,
        output_variant=output_variant,
        dtype=dtype,
        backend_provenance=backend_provenance,
        extraction_geometry=extraction_geometry,
    )
    cache_stem_by_id = _sample_stems_for_kind(
        images=images,
        cache_kind="hierarchical",
        static_identity_payload={"cache_key": metadata["cache_key"]},
    )
    return _resolve_cache(
        cache_root=cache_root,
        cache_kind="hierarchical",
        key=metadata["cache_key"],
        images=images,
        metadata=metadata,
        cache_ids=tuple(sorted(images.sample_ids)),
        cache_stem_by_id=cache_stem_by_id,
        manifest_rows=dataset_manifest_rows(images),
        initial_reason="initializing",
        complete_state=complete_state,
        validate_payloads=validate_payloads,
        feature_identity=feature_identity,
        tiling=tiling,
        check_only=check_only,
    )


def resolve_dense_cache(
    *,
    cache_root: Path,
    images: ImageManifest,
    tile_encoder_name: str,
    patch_size: tuple[int, int],
    dense: DenseOptions | DenseImageOptions,
    execution: ExecutionOptions | None,
    channel_dim: int = 0,
    dtype: str = "fp32",
    backend_provenance: dict[str, Any] | None = None,
    sampling_signature: dict[str, Any] | None = None,
    complete_state: str = "hit",
    validate_payloads: bool = False,
    payload_stem_by_id: dict[str, str] | None = None,
    extraction_geometry: dict[str, Any] | None = None,
    cache_kind: str = "dense",
    feature_identity: FeatureIdentityCheck | None = None,
    check_only: bool = False,
) -> FeatureCacheResolution:
    metadata = _build_dense_cache_metadata(
        tile_encoder_name=tile_encoder_name,
        patch_size=patch_size,
        dense=dense,
        execution=execution,
        channel_dim=channel_dim,
        dtype=dtype,
        backend_provenance=backend_provenance,
        sampling_signature=sampling_signature,
        extraction_geometry=extraction_geometry,
    )
    cache_stem_by_id = _sample_stems_for_kind(
        images=images,
        cache_kind=cache_kind,
        static_identity_payload=dense_static_identity(
            cache_kind=cache_kind, cache_key=metadata["cache_key"]
        ),
    )
    return _resolve_cache(
        cache_root=cache_root,
        cache_kind=cache_kind,
        key=metadata["cache_key"],
        images=images,
        metadata=metadata,
        cache_ids=tuple(sorted(images.sample_ids)),
        cache_stem_by_id=cache_stem_by_id,
        manifest_rows=dataset_manifest_rows(images),
        initial_reason="initializing",
        complete_state=complete_state,
        validate_payloads=validate_payloads,
        payload_stem_by_id=payload_stem_by_id,
        feature_identity=feature_identity,
        check_only=check_only,
    )


def record_feature_dim(
    resolution: FeatureCacheResolution,
    feature_dim: int,
    *,
    validate_payloads: bool = False,
) -> FeatureCacheResolution:
    metadata = (
        _load_metadata(resolution.metadata_path)
        if resolution.metadata_path.is_file()
        else dict(resolution.metadata)
    )
    metadata["feature_dim"] = int(feature_dim)
    _write_metadata(resolution.metadata_path, metadata)
    return _refresh_feature_cache_resolution(
        resolution,
        metadata,
        validate_payloads=validate_payloads,
    )


def record_empty_sample_ids(
    resolution: FeatureCacheResolution,
    empty_sample_ids: Sequence[str],
    *,
    validate_payloads: bool = False,
) -> FeatureCacheResolution:
    metadata = (
        _load_metadata(resolution.metadata_path)
        if resolution.metadata_path.is_file()
        else dict(resolution.metadata)
    )
    empty_ids: set[str] = {str(s) for s in metadata.get("empty_sample_ids", [])}
    signature_map = {
        str(cache_id): str(signature)
        for cache_id, signature in metadata.get("sample_identity_signature_by_id", {}).items()
    }
    marked: list[str] = []
    for sample_id in empty_sample_ids:
        sample_id = str(sample_id)
        if sample_id in resolution.cache_stem_by_id:
            identity_key = resolution.identity_key(sample_id)
            empty_ids.add(identity_key)
            signature_map[identity_key] = str(resolution.cache_stem_by_id[sample_id])
            marked.append(sample_id)
            # Features under its name came from a tiling that had tiles: an earlier one.
            payload = resolution.feature_path_for_id(sample_id)
            if payload.is_file():
                payload.unlink()
                payload.with_name(f"{payload.stem}.meta.json").unlink(missing_ok=True)
                (resolution.features_dir / PACKED_FILENAME).unlink(missing_ok=True)
    metadata["empty_sample_ids"] = sorted(empty_ids)
    metadata["sample_identity_signature_by_id"] = signature_map
    # A sample without tiles has a tiling too: tiles found there later make it stale.
    record_tilings(metadata, resolution, marked)
    _write_metadata(resolution.metadata_path, metadata)
    return _refresh_feature_cache_resolution(
        resolution,
        metadata,
        validate_payloads=validate_payloads,
    )


def record_sample_identity_signatures(
    resolution: FeatureCacheResolution,
    cache_ids: Sequence[str],
    *,
    validate_payloads: bool = False,
) -> FeatureCacheResolution:
    """Sign samples whose features slide2vec just wrote into the cache."""
    if getattr(resolution, "metadata_path", None) is None:
        return resolution
    return _commit_samples(resolution, cache_ids, validate_payloads=validate_payloads)


def commit_extracted_samples(
    resolution: FeatureCacheResolution,
    cache_ids: Sequence[str],
    *,
    feature_dim: int,
    validate_payloads: bool = False,
) -> FeatureCacheResolution:
    """Publish one finished extraction in a single ``cache_metadata.json`` update.

    The feature dimension, the signatures of ``cache_ids`` and, for a pending record,
    the feature identity of the first committed sample are written together, then the
    resolution is refreshed once. A failure before the write leaves the previous record
    in place, so samples invalidated before the extraction stay unsigned.
    """
    return _commit_samples(
        resolution, cache_ids, feature_dim=feature_dim, validate_payloads=validate_payloads
    )


def invalidate_sample_identities(
    resolution: FeatureCacheResolution,
    cache_ids: Sequence[str],
) -> FeatureCacheResolution:
    """Remove the recorded signatures of samples about to be handed to slide2vec.

    Their features may be replaced before the extraction commits, so until then nothing
    may vouch for what is on disk under their names: a sample stays unsigned after a
    failure, whatever a later run asks for. Signatures of other samples are kept. Nothing
    is written when none of ``cache_ids`` is signed.
    """
    metadata = (
        _load_metadata(resolution.metadata_path)
        if resolution.metadata_path.is_file()
        else dict(resolution.metadata)
    )
    signature_map = dict(metadata.get("sample_identity_signature_by_id", {}))
    stale_keys = {resolution.identity_key(str(cache_id)) for cache_id in cache_ids}
    if not stale_keys & set(signature_map):
        return resolution
    metadata["sample_identity_signature_by_id"] = {
        key: signature for key, signature in signature_map.items() if key not in stale_keys
    }
    _write_metadata(resolution.metadata_path, metadata)
    return replace(resolution, metadata=metadata)


def resolve_whole_entry(resolution: FeatureCacheResolution) -> FeatureCacheResolution:
    """``resolution``'s entry, resolved for every sample it holds a record or a payload for.

    A resolution covers one run's samples, but several datasets share an entry: its key
    ignores the dataset. The metadata is read again from disk, so the commits of the run
    that just ended count. Each sample is resolved against the signature it is recorded
    under, so it is held when an extraction committed it and its payload is on disk; a
    payload no extraction committed is missing. Flat layout only: one ``<sample_id>.pt``
    per sample, as tile, slide, patient and hierarchical entries store them.
    """
    if resolution.payload_stem_by_id is not None or resolution.identity_key_by_id is not None:
        raise ValueError(f"resolve_whole_entry needs a flat entry, not {resolution.cache_dir}")
    metadata = _load_metadata(resolution.metadata_path)
    signatures = {
        str(cache_id): str(signature)
        for cache_id, signature in metadata.get("sample_identity_signature_by_id", {}).items()
    }
    payload_ids = {
        name.removesuffix(".pt")
        for name in _list_feature_filenames(resolution.features_dir)
        if name.endswith(".pt") and "/" not in name and name != PACKED_FILENAME
    }
    cache_ids = tuple(sorted(set(signatures) | payload_ids))
    whole = replace(
        resolution,
        cache_ids=cache_ids,
        # An uncommitted payload has no signature to match.
        cache_stem_by_id={cache_id: signatures.get(cache_id, "") for cache_id in cache_ids},
    )
    return _refresh_feature_cache_resolution(whole, metadata)


def _commit_samples(
    resolution: FeatureCacheResolution,
    cache_ids: Sequence[str],
    *,
    feature_dim: int | None = None,
    validate_payloads: bool = False,
) -> FeatureCacheResolution:
    metadata = (
        _load_metadata(resolution.metadata_path)
        if resolution.metadata_path.is_file()
        else dict(resolution.metadata)
    )
    if feature_dim is not None:
        metadata["feature_dim"] = int(feature_dim)
    # The first features of a cache complete its pending identity record.
    record_committed_identity(metadata, resolution, cache_ids)
    committed = [str(cache_id) for cache_id in cache_ids if str(cache_id) in resolution.cache_stem_by_id]
    record_tilings(metadata, resolution, committed)
    signature_map = {
        str(cache_id): str(signature)
        for cache_id, signature in metadata.get("sample_identity_signature_by_id", {}).items()
    }
    empty_ids = {str(s) for s in metadata.get("empty_sample_ids", [])}
    for cache_id in cache_ids:
        cache_id = str(cache_id)
        if cache_id in resolution.cache_stem_by_id:
            identity_key = resolution.identity_key(cache_id)
            signature_map[identity_key] = str(resolution.cache_stem_by_id[cache_id])
            # Features were just committed under this identity: an empty marker left
            # by an earlier identity of the sample no longer holds.
            empty_ids.discard(identity_key)
    if "empty_sample_ids" in metadata:
        metadata["empty_sample_ids"] = sorted(empty_ids)
    metadata["sample_identity_signature_by_id"] = signature_map
    # A pack of the cache's features may hold what these samples had before.
    (resolution.features_dir / PACKED_FILENAME).unlink(missing_ok=True)
    _write_metadata(resolution.metadata_path, metadata)
    return _refresh_feature_cache_resolution(
        resolution,
        metadata,
        validate_payloads=validate_payloads,
    )
