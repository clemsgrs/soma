"""Tiling cache: resolution, payload writing, and stub creation."""

from __future__ import annotations

import csv
import io
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

from slide2vec.utils.tiling_io import load_tiling_process_df

from soma._internal.atomic_io import atomic_write_text
from soma.extract.cache._types import (
    CACHE_METADATA_NAME,
    MANIFEST_NAME,
    PROCESS_LIST_NAME,
    SCHEMA_VERSION,
    CacheValidationResult,
    TilingCacheResolution,
)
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
    _sample_stems_for_tiling,
    build_tiling_cache_key,
    dataset_manifest_rows,
    preprocessing_signature,
    probe_resolved_backends,
)
from slide2vec import PreprocessingConfig
from soma.data.manifests import ImageManifest


def _optional_path(value: Any) -> Path | None:
    value_str = _optional_str(value)
    return None if value_str is None else Path(value_str)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    value_str = str(value)
    if not value_str or value_str.lower() == "nan":
        return None
    return value_str


def _build_tiling_cache_metadata(
    *,
    preprocessing: PreprocessingConfig,
    encoder_name: str | None = None,
    requested_preprocessing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "cache_kind": "tiling",
        "cache_key": build_tiling_cache_key(
            preprocessing=preprocessing,
        ),
        "preprocessing": preprocessing_signature(preprocessing),
        "requested_backend": str(preprocessing.tiling.backend),
    }
    if encoder_name is not None:
        metadata["resolved_by_encoder_name"] = str(encoder_name)
    if requested_preprocessing is not None:
        metadata["requested_preprocessing"] = requested_preprocessing
    return metadata


def _tiling_cache_dir(cache_root: Path, key: str) -> Path:
    return cache_root / key


def _canonical_artifact_destination(
    *,
    artifact_stem: str,
    column_name: str,
    artifacts_dir: Path,
    previews_dir: Path,
) -> Path:
    if column_name == "mask_preview_path":
        return previews_dir / "mask" / f"{artifact_stem}.jpg"
    if column_name == "tiling_preview_path":
        return previews_dir / "tiling" / f"{artifact_stem}.jpg"
    if column_name == "coordinates_npz_path":
        return artifacts_dir / f"{artifact_stem}.coordinates.npz"
    if column_name == "coordinates_meta_path":
        return artifacts_dir / f"{artifact_stem}.coordinates.meta.json"
    if column_name == "tiles_tar_path":
        # Fixed, so a reused archive maps onto itself. hs2p writes ``<sample_id>.tiles.tar``,
        # and entries cached before already hold it under this name.
        return artifacts_dir / f"{artifact_stem}.tiles_tar.tiles.tar"
    raise ValueError(f"no cached artifact name for column {column_name!r}")


def _is_same_file(source: Path, destination: Path) -> bool:
    """Whether ``source`` already is ``destination``, through a symlink or a relative path
    too: a resumed run lists the cached artifacts it reused, in place."""
    try:
        return source.samefile(destination)
    except FileNotFoundError:
        return False


def _clear_directory_for_stub(tiling_dir: Path) -> None:
    tiling_dir.mkdir(parents=True, exist_ok=True)
    for path in list(tiling_dir.iterdir()):
        if path.name in {PROCESS_LIST_NAME, "README.txt"}:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def _write_tiling_stub_marker(*, tiling_dir: Path, cache_dir: Path) -> None:
    (tiling_dir / "README.txt").write_text(
        (
            "This directory is a cache-backed tiling location placeholder.\n"
            f"Actual tiling payloads are stored under: {cache_dir.resolve()}\n"
            "Set features.cache.root_dir to control the shared cache location.\n"
        ),
        encoding="utf-8",
    )


def _validate_tiling_cache_contents(
    *,
    images: ImageManifest,
    process_list_path: Path,
    artifacts_dir: Path,
    previews_dir: Path,
    cache_ids: Sequence[str],
    cache_stem_by_id: dict[str, str],
    preprocessing: PreprocessingConfig,
    check_backends: bool,
    num_probe_workers: int,
) -> CacheValidationResult:
    total = len(cache_ids)
    checked = 0
    if not process_list_path.is_file():
        return CacheValidationResult(complete=False, reason="missing process_list.csv")
    try:
        process_df = load_tiling_process_df(process_list_path)
    except Exception:
        logger.debug("Could not load process_list.csv at %s", process_list_path, exc_info=True)
        return CacheValidationResult(complete=False, reason="process_list.csv could not be loaded")
    rows = process_df.to_dict("records")
    rows_by_stem: dict[str, dict[str, Any]] = {}
    for row in rows:
        stem = row.get("sample_cache_stem")
        if stem is None or str(stem).strip() == "" or str(stem).lower() == "nan":
            stem = row.get("sample_id")
        if stem is None:
            continue
        rows_by_stem[str(stem)] = row

    row_by_id: dict[str, dict[str, Any]] = {}
    progress = _CacheValidationProgress(cache_label="tiling", total=total)
    progress.start()
    try:
        for sample_id in cache_ids:
            checked += 1
            progress.update(checked)
            sample_id = str(sample_id)
            sample = images[sample_id]
            row = rows_by_stem.get(str(cache_stem_by_id[sample_id]))
            if row is None:
                row = rows_by_stem.get(sample_id)
            if row is None or row.get("tiling_status") != "success":
                return CacheValidationResult(complete=False, reason=f"invalid tiling row for {sample_id}")
            for column_name in (
                "coordinates_npz_path",
                "coordinates_meta_path",
                "tiles_tar_path",
                "mask_preview_path",
                "tiling_preview_path",
            ):
                candidate = _optional_path(row.get(column_name))
                if candidate is None:
                    continue
                if not candidate.is_file():
                    return CacheValidationResult(complete=False, reason=f"missing artifact for {sample_id}")
                resolved_candidate = candidate.resolve()
                expected_root = previews_dir if column_name in {"mask_preview_path", "tiling_preview_path"} else artifacts_dir
                if not resolved_candidate.is_relative_to(expected_root.resolve()):
                    return CacheValidationResult(
                        complete=False,
                        reason=f"artifact path escapes cache entry for {sample_id}",
                    )
            row_image_path = row.get("image_path")
            if row_image_path is not None and str(row_image_path) != str(sample.image_path):
                return CacheValidationResult(complete=False, reason=f"image path mismatch for {sample_id}")
            row_mask_path = row.get("mask_path")
            expected_mask_path = "" if sample.mask_path is None else str(sample.mask_path)
            if row_mask_path is not None:
                row_mask_str = str(row_mask_path)
                if row_mask_str.lower() == "nan":
                    row_mask_str = ""
                if row_mask_str != expected_mask_path:
                    return CacheValidationResult(complete=False, reason=f"mask path mismatch for {sample_id}")
            expected_requested_tile_size_px = (
                preprocessing.requested_region_size_px
                if preprocessing.requested_region_size_px is not None
                else preprocessing.tiling.requested_tile_size_px
            )
            row_tile_size = row.get("requested_tile_size_px")
            if row_tile_size is not None and str(row_tile_size).strip() not in {"", "nan", "NaN"}:
                if int(float(row_tile_size)) != int(expected_requested_tile_size_px):
                    return CacheValidationResult(complete=False, reason=f"tile size mismatch for {sample_id}")
            row_spacing = row.get("requested_spacing_um")
            if row_spacing is not None and str(row_spacing).strip() not in {"", "nan", "NaN"}:
                if float(row_spacing) != float(preprocessing.tiling.requested_spacing_um):
                    return CacheValidationResult(complete=False, reason=f"spacing mismatch for {sample_id}")
            row_by_id[sample_id] = row
    finally:
        progress.finish()
    if check_backends:
        return _validate_tiling_backends(
            images=images,
            row_by_id=row_by_id,
            preprocessing=preprocessing,
            num_probe_workers=num_probe_workers,
        )
    return CacheValidationResult(complete=True)


def _validate_tiling_backends(
    *,
    images: ImageManifest,
    row_by_id: dict[str, dict[str, Any]],
    preprocessing: PreprocessingConfig,
    num_probe_workers: int,
) -> CacheValidationResult:
    """Whether each row was read by the slide and mask readers its sample resolves to now.

    Under ``auto``, this is what stops a tiling one reader made from being reused where
    ``auto`` now picks another. It opens every slide and mask, so it runs only on an
    entry that every other check accepts.
    """
    resolved_by_id = probe_resolved_backends(
        images=images,
        requested_backend=preprocessing.tiling.backend,
        requested_mask_backend=preprocessing.tiling.mask_backend,
        num_workers=num_probe_workers,
    )
    for sample_id, row in row_by_id.items():
        resolved = resolved_by_id[sample_id]
        if _optional_str(row.get("backend")) != resolved.slide_backend:
            return CacheValidationResult(complete=False, reason=f"backend mismatch for {sample_id}")
        if resolved.mask_backend is not None and _optional_str(row.get("mask_backend")) != resolved.mask_backend:
            return CacheValidationResult(complete=False, reason=f"mask backend mismatch for {sample_id}")
    return CacheValidationResult(complete=True)


def resolve_tiling_cache(
    *,
    cache_root: Path,
    images: ImageManifest,
    preprocessing: PreprocessingConfig,
    encoder_name: str | None = None,
    requested_preprocessing: dict[str, Any] | None = None,
    complete_state: str = "hit",
    check_backends: bool = True,
    num_probe_workers: int = 1,
    check_only: bool = False,
) -> TilingCacheResolution:
    """The tiling cache entry of ``images`` under ``preprocessing``, and whether it is
    complete.

    ``check_backends`` compares each row's slide and mask readers with the ones its sample
    resolves to now, which opens every file under ``auto`` (on ``num_probe_workers``
    threads). It runs only on an entry that every other check accepts. Pass ``False``
    right after tiling: hs2p has just written the rows in this environment.

    ``check_only`` reads the entry's state and writes nothing. A missing or incomplete
    entry comes back incomplete, unreported: the caller takes the entry's lock and
    resolves it again without ``check_only`` (ADR 0032).
    """
    metadata = _build_tiling_cache_metadata(
        preprocessing=preprocessing,
        encoder_name=encoder_name,
        requested_preprocessing=requested_preprocessing,
    )
    cache_ids = tuple(sorted(images.sample_ids))
    cache_stem_by_id = _sample_stems_for_tiling(
        images=images,
        cache_key=str(metadata["cache_key"]),
    )
    key = str(metadata["cache_key"])
    cache_dir = _tiling_cache_dir(cache_root, key)
    metadata_path = cache_dir / CACHE_METADATA_NAME
    manifest_path = cache_dir / MANIFEST_NAME
    process_list_path = cache_dir / PROCESS_LIST_NAME
    artifacts_dir = cache_dir / "artifacts"
    previews_dir = cache_dir / "previews"

    def resolution(metadata: dict[str, Any], *, complete: bool, reason: str | None) -> TilingCacheResolution:
        return TilingCacheResolution(
            key=str(metadata.get("cache_key", key)),
            cache_dir=cache_dir,
            metadata_path=metadata_path,
            manifest_path=manifest_path,
            reused=complete,
            complete=complete,
            metadata=metadata,
            process_list_path=process_list_path,
            artifacts_dir=artifacts_dir,
            cache_ids=cache_ids,
            cache_stem_by_id=cache_stem_by_id,
            reason=reason,
        )

    if check_only and not metadata_path.is_file():
        # A directory that holds only the entry's lock file is no entry either.
        return resolution(metadata, complete=False, reason="no entry")
    if not check_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        previews_dir.mkdir(parents=True, exist_ok=True)
    _emit_cache_resolve_log(
        cache_label="tiling",
        cache_dir=cache_dir,
        key=str(metadata["cache_key"]),
        scope_name="samples",
        scope_count=len(cache_ids),
    )

    if metadata_path.is_file():
        existing = _load_metadata(metadata_path)
        mismatch_message = _format_cache_metadata_mismatch(
            cache_label="Tiling cache",
            cache_dir=cache_dir,
            existing=existing,
            expected=metadata,
        )
        if mismatch_message:
            raise ValueError(mismatch_message)
        validation = _validate_tiling_cache_contents(
            images=images,
            process_list_path=process_list_path,
            artifacts_dir=artifacts_dir,
            previews_dir=previews_dir,
            cache_ids=cache_ids,
            cache_stem_by_id=cache_stem_by_id,
            preprocessing=preprocessing,
            check_backends=check_backends,
            num_probe_workers=num_probe_workers,
        )
        if not (check_only and not validation.complete):
            # A check's miss is reported by the resolution under the lock.
            _emit_cache_state_log(
                cache_label="tiling",
                cache_dir=cache_dir,
                complete=validation.complete,
                complete_state=complete_state,
                reason=validation.reason,
            )
        return resolution(existing, complete=validation.complete, reason=validation.reason)

    _write_manifest(manifest_path, dataset_manifest_rows(images))
    _write_metadata(metadata_path, metadata)
    _emit_cache_state_log(
        cache_label="tiling",
        cache_dir=cache_dir,
        complete=False,
        complete_state=complete_state,
        reason="initializing",
    )
    return resolution(metadata, complete=False, reason="initializing")


def write_tiling_cache_payload(
    *,
    live_dir: Path,
    cache_resolution: TilingCacheResolution,
) -> None:
    process_df = load_tiling_process_df(live_dir / PROCESS_LIST_NAME)
    fieldnames = list(process_df.columns)
    if "sample_cache_stem" not in fieldnames:
        try:
            sample_idx = fieldnames.index("sample_id")
            fieldnames.insert(sample_idx + 1, "sample_cache_stem")
        except ValueError:
            fieldnames.insert(0, "sample_cache_stem")

    rows_by_stem: dict[str, dict[str, Any]] = {}
    if cache_resolution.process_list_path.is_file():
        with cache_resolution.process_list_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                stem = row.get("sample_cache_stem")
                if stem is None or str(stem).strip() == "" or str(stem).lower() == "nan":
                    stem = row.get("sample_id")
                if stem is None:
                    continue
                rows_by_stem[str(stem)] = dict(row)

    for row in process_df.to_dict("records"):
        rewritten = dict(row)
        sample_id = str(row["sample_id"])
        sample_cache_stem = cache_resolution.cache_stem_by_id.get(sample_id)
        if sample_cache_stem is None:
            continue
        rewritten["sample_cache_stem"] = sample_cache_stem
        for column_name in (
            "coordinates_npz_path",
            "coordinates_meta_path",
            "tiles_tar_path",
            "mask_preview_path",
            "tiling_preview_path",
        ):
            source_path = _optional_path(row.get(column_name))
            if source_path is None:
                rewritten[column_name] = None
                continue
            destination = _canonical_artifact_destination(
                artifact_stem=sample_cache_stem,
                column_name=column_name,
                artifacts_dir=cache_resolution.artifacts_dir,
                previews_dir=cache_resolution.previews_dir,
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not _is_same_file(source_path, destination):
                # A launch that reads the entry without its lock never sees a torn file.
                staging = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
                shutil.copyfile(source_path, staging)
                os.replace(staging, destination)
            rewritten[column_name] = str(destination.resolve())
        rows_by_stem[sample_cache_stem] = rewritten

    extra_columns: list[str] = []
    for row in rows_by_stem.values():
        for key in row:
            if key not in fieldnames and key not in extra_columns:
                extra_columns.append(key)
    resolved_fieldnames = [*fieldnames, *extra_columns]
    rows = [rows_by_stem[key] for key in sorted(rows_by_stem)]
    # The process list lists a sample once its artifacts are in place, in one replace.
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=resolved_fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(cache_resolution.process_list_path, text.getvalue(), newline="")


def write_tiling_cache_stub(
    tiling_dir: Path | str,
    *,
    cache_resolution: TilingCacheResolution,
) -> None:
    tiling_dir = Path(tiling_dir).resolve()
    _clear_directory_for_stub(tiling_dir)
    shutil.copyfile(cache_resolution.process_list_path, tiling_dir / PROCESS_LIST_NAME)
    _write_tiling_stub_marker(tiling_dir=tiling_dir, cache_dir=cache_resolution.cache_dir)
