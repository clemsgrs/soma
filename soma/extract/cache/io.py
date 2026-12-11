"""Cache I/O utilities: path resolution, artifact writing, manifest/metadata helpers."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Sequence

import torch
import slide2vec.progress as slide2vec_progress
from slide2vec.artifacts import TileEmbeddingArtifact

from soma._internal.atomic_io import atomic_write_json, atomic_write_text
from soma.extract.cache._types import (
    CACHE_METADATA_NAME,
    FEATURE_PAYLOAD_SUBDIRS,
    MANIFEST_NAME,
    PROCESS_LIST_NAME,
)
from soma.extract.cache.options import CacheOptions


def resolve_cache_root(
    cache_config: CacheOptions,
    *,
    feature_dir: Path | str,
    output_root: Path | str | None = None,
) -> Path:
    """Return the cache root: every cache kind lives under it as ``<root>/<kind>/<key>``.

    ``cache_config.root_dir`` when set, else ``<output_root>/cache``, else
    ``<feature_dir parent>/cache``.
    """
    if cache_config.root_dir is not None:
        return Path(cache_config.root_dir)
    if output_root is not None:
        return Path(output_root) / "cache"
    return Path(feature_dir).parent / "cache"


def resolve_tiling_cache_root(
    cache_config: CacheOptions,
    *,
    tiling_dir: Path | str,
    output_root: Path | str | None = None,
) -> Path:
    """Return ``<cache root>/tiling``, the directory that holds the tiling cache entries.

    The tiling cache and a run's live ``tiling_dir`` share the name ``tiling``, so one
    directory can be both, and a cache hit clears ``tiling_dir`` to hold its stub, which
    would delete the cached tiling. Raises ``ValueError`` before any tiling when:

    - the tiling cache is ``tiling_dir`` or inside it;
    - ``tiling_dir`` already holds a tiling cache entry (``<key>/cache_metadata.json``):
      it is the tiling cache of another cache root;
    - the tiling cache holds a ``process_list.csv`` at its top level: it is the live
      tiling dir of another run.
    """
    tiling_dir = Path(tiling_dir)
    tiling_cache_root = (
        resolve_cache_root(
            cache_config,
            feature_dir=tiling_dir.parent / "features",
            output_root=output_root,
        )
        / "tiling"
    )
    if tiling_cache_root.resolve().is_relative_to(tiling_dir.resolve()):
        raise ValueError(
            f"The tiling cache '{tiling_cache_root}' is, or is inside, the run's tiling "
            f"directory '{tiling_dir}'. soma clears that directory on a cache hit, so the "
            f"cached tiling would be deleted. Choose another features.cache.root_dir, for example "
            f"'{tiling_dir.parent / 'cache'}'."
        )
    if any(tiling_dir.glob(f"*/{CACHE_METADATA_NAME}")):
        raise ValueError(
            f"The run's tiling directory '{tiling_dir}' holds tiling cache entries, so "
            f"'{tiling_dir.parent}' is a cache root. soma clears that directory, so the cached "
            f"tiling would be deleted. A cache root cannot be a run's output directory: choose "
            f"another output directory, or another features.cache.root_dir for the runs that "
            f"cache there."
        )
    if (tiling_cache_root / PROCESS_LIST_NAME).is_file():
        raise ValueError(
            f"The tiling cache '{tiling_cache_root}' holds a {PROCESS_LIST_NAME}, so it is the "
            f"tiling directory of a run. That run clears it, so the cached tiling would be "
            f"deleted. A run's output directory cannot be a cache root: choose another "
            f"features.cache.root_dir, for example '{tiling_dir.parent / 'cache'}'."
        )
    return tiling_cache_root


def resolve_feature_cache_root(
    cache_config: CacheOptions,
    *,
    feature_dir: Path | str,
    output_root: Path | str | None = None,
) -> Path:
    """Return the cache root of a cached extraction into ``feature_dir``.

    That extraction deletes the payload subdirectories of ``feature_dir``
    (``FEATURE_PAYLOAD_SUBDIRS``) and only unlinks a symlinked one, so a cache inside one
    would be deleted with every entry it holds. Raises ``ValueError`` before any tiling
    when:

    - ``feature_dir`` is itself a cache entry (a ``cache_metadata.json`` at its top
      level), for example through a link: its payloads would be deleted. A cache root at
      ``feature_dir`` holds its entries deeper and is allowed;
    - the cache root is a payload directory or inside one (it may hold no entry yet);
    - a payload directory that is not a symlink holds a cache entry (a
      ``cache_metadata.json`` at any depth): another cache root is there.

    Callers pass the resolved ``feature_dir``, so a link to it is already followed.
    """
    feature_dir = Path(feature_dir)
    cache_root = resolve_cache_root(cache_config, feature_dir=feature_dir, output_root=output_root)
    if (feature_dir / CACHE_METADATA_NAME).is_file():
        raise ValueError(
            f"'{feature_dir}', the run's feature directory, is a cache entry (it holds a "
            f"{CACHE_METADATA_NAME}). soma deletes its payload directories when it fills the "
            f"features from the cache, so the entry would lose its features. Choose another "
            f"output_dir."
        )
    for subdir in FEATURE_PAYLOAD_SUBDIRS:
        payload_dir = feature_dir / subdir
        if cache_root.resolve().is_relative_to(payload_dir.resolve()):
            default_root = resolve_cache_root(CacheOptions(), feature_dir=feature_dir, output_root=output_root)
            raise ValueError(
                f"The cache root '{cache_root}' is, or is inside, '{payload_dir}', a payload "
                f"directory of the run's features. soma deletes that directory when it fills "
                f"the features from the cache, so the cache would be deleted. Choose another "
                f"features.cache.root_dir, for example '{default_root}', or another output_dir."
            )
        if (
            not payload_dir.is_symlink()
            and payload_dir.is_dir()
            and next(payload_dir.rglob(CACHE_METADATA_NAME), None) is not None
        ):
            raise ValueError(
                f"'{payload_dir}', a payload directory of the run's features, holds a feature "
                f"cache (a {CACHE_METADATA_NAME} under it). soma deletes that directory when it "
                f"fills the features from the cache, so that cache would be deleted. Move that "
                f"cache elsewhere, or choose another output_dir."
            )
    return cache_root


def resolve_feature_payload_dir(path: Path | str) -> Path:
    """Resolve the directory containing feature .pt files.

    Handles soma cache dirs (cache_metadata.json + features/),
    slide2vec artifact dirs (slide_embeddings/, hierarchical_embeddings/, tile_embeddings/,
    image_embeddings/), and plain directories.
    """
    root = Path(path)
    for subdir in FEATURE_PAYLOAD_SUBDIRS:
        candidate = root / subdir
        if candidate.is_dir():
            return candidate
    return root


def _feature_dim_from_tensor(tensor: torch.Tensor) -> int:
    return int(tensor.shape[0] if tensor.ndim == 1 else tensor.shape[-1])


def _materialize_pt_artifact(*, artifact_path: Path, output_path: Path) -> torch.Tensor:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if artifact_path.resolve() != output_path.resolve():
        if output_path.exists():
            output_path.unlink()
        try:
            os.link(artifact_path, output_path)
        except OSError:
            shutil.copyfile(artifact_path, output_path)
            with contextlib.suppress(OSError):
                artifact_path.unlink()
    return torch.load(output_path, weights_only=True, map_location="cpu")


def write_feature_payload(
    *,
    feature_dir: Path,
    sample_id: str,
    tensor: torch.Tensor,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a sample-level feature tensor directly into a cache feature directory."""
    feature_dir.mkdir(parents=True, exist_ok=True)
    output_path = feature_dir / f"{sample_id}.pt"
    with tempfile.NamedTemporaryFile(prefix=f".{sample_id}.", suffix=".pt", dir=feature_dir, delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)
    try:
        torch.save(tensor.detach().cpu(), tmp_path)
        os.replace(tmp_path, output_path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp_path.unlink()
    if metadata is not None:
        metadata_path = feature_dir / f"{sample_id}.meta.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return output_path


def write_cache_payload(
    artifacts: Sequence[object],
    *,
    feature_dir: Path,
    id_attr: str = "sample_id",
) -> int | None:
    """Write slide2vec artifacts to a soma cache directory as .pt files.

    Args:
        id_attr: Attribute on each artifact used as the filename stem. Defaults to
            ``"sample_id"``; pass ``"patient_id"`` for PatientEmbeddingArtifact.
    """
    feature_dir.mkdir(parents=True, exist_ok=True)
    feature_dim: int | None = None
    for artifact in artifacts:
        artifact_path = Path(artifact.path)
        artifact_id = getattr(artifact, id_attr)
        output_path = feature_dir / f"{artifact_id}.pt"
        if artifact_path.suffix != ".pt" or not artifact_path.is_file():
            raise ValueError(f"Expected a .pt artifact for cache materialization, got: {artifact_path}")
        tensor = _materialize_pt_artifact(
            artifact_path=artifact_path,
            output_path=output_path,
        )
        feature_dim = _feature_dim_from_tensor(tensor)
    return feature_dim


def tile_artifact_metadata(
    *,
    sample_id: str,
    feature_dim: int,
    num_tiles: int,
    image_path: object,
    mask_path: object,
    coordinates_npz_path: object,
    coordinates_meta_path: object,
    feature_identity: dict[str, Any] | None,
) -> dict[str, Any]:
    """Sidecar of a tile artifact rebuilt from a cached payload, for slide aggregation.

    ``feature_identity`` is the identity the tile cache records for its features. It is
    handed to slide2vec as the artifact's ``compatibility`` block, so slide2vec records
    the tile geometry and transform in the slide embeddings it aggregates. A populated
    tile cache always records one: a cache without it is extracted again when resolved.
    """
    metadata: dict[str, Any] = {
        "sample_id": sample_id,
        "artifact_type": "tile_embeddings",
        "format": "pt",
        "feature_dim": feature_dim,
        "num_tiles": num_tiles,
        "image_path": str(image_path),
        "mask_path": str(mask_path),
        "coordinates_npz_path": str(coordinates_npz_path),
        "coordinates_meta_path": str(coordinates_meta_path),
    }
    if feature_identity is not None:
        metadata["compatibility"] = feature_identity
    return metadata


def build_tile_artifacts_from_cache_payload(
    *,
    features_dir: Path,
    loaded_tilings: Sequence[object],
    work_dir: Path,
    feature_path_by_sample_id: dict[str, Path] | None = None,
    feature_identity: dict[str, Any] | None = None,
) -> list[TileEmbeddingArtifact]:
    """Reconstruct TileEmbeddingArtifact objects from cached .pt files.

    ``feature_identity`` is the identity the tile cache records (see
    :func:`tile_artifact_metadata`).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[TileEmbeddingArtifact] = []
    for loaded in loaded_tilings:
        sample_id = str(loaded.slide.sample_id)
        if feature_path_by_sample_id is not None:
            feature_path = feature_path_by_sample_id[sample_id]
        else:
            feature_path = features_dir / f"{sample_id}.pt"
        tensor = torch.load(feature_path, weights_only=True, map_location="cpu")
        metadata_path = work_dir / f"{sample_id}.meta.json"
        metadata = tile_artifact_metadata(
            sample_id=sample_id,
            feature_dim=_feature_dim_from_tensor(tensor),
            num_tiles=int(tensor.shape[0]),
            image_path=loaded.slide.image_path,
            mask_path=loaded.slide.mask_path if loaded.slide.mask_path is not None else "",
            coordinates_npz_path=getattr(loaded.tiling_result, "coordinates_npz_path", ""),
            coordinates_meta_path=getattr(loaded.tiling_result, "coordinates_meta_path", ""),
            feature_identity=feature_identity,
        )
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        artifacts.append(
            TileEmbeddingArtifact(
                sample_id=sample_id,
                path=feature_path,
                metadata_path=metadata_path,
                format="pt",
                feature_dim=_feature_dim_from_tensor(tensor),
                num_tiles=int(tensor.shape[0]),
            )
        )
    return artifacts


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    """Replace ``manifest.csv`` atomically: a reader sees the old or the new rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(
        text,
        fieldnames=[
            "sample_id",
            "image_path",
            "mask_path",
            "spacing_at_level_0",
        ],
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    atomic_write_text(path, text.getvalue(), newline="")


def _write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    """Replace ``cache_metadata.json`` atomically: a reader sees the old or the new record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, metadata, indent=2, sort_keys=True)


def _load_metadata(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _format_cache_metadata_mismatch(
    *,
    cache_label: str,
    cache_dir: Path,
    existing: dict[str, Any],
    expected: dict[str, Any],
    ignore_keys: set[str] | frozenset[str] = frozenset(),
) -> str:
    base_ignore_keys = {
        "backend",
        "backend_by_sample_id",
        "resolved_by_encoder_name",
        "requested_preprocessing",
    }
    effective_ignore_keys = base_ignore_keys | set(ignore_keys)
    comparable_existing = {
        key: value for key, value in existing.items() if key not in effective_ignore_keys
    }
    comparable_expected = {
        key: value for key, value in expected.items() if key not in effective_ignore_keys
    }
    if comparable_existing == comparable_expected:
        return ""

    all_keys = sorted(set(comparable_existing) | set(comparable_expected))
    missing_keys: list[str] = []
    extra_keys: list[str] = []
    changed_keys: list[str] = []
    for key in all_keys:
        if key not in comparable_existing:
            missing_keys.append(f"{key}={comparable_expected[key]!r}")
        elif key not in comparable_expected:
            extra_keys.append(f"{key}={comparable_existing[key]!r}")
        elif comparable_existing[key] != comparable_expected[key]:
            changed_keys.append(
                f"{key}: existing={comparable_existing[key]!r}, expected={comparable_expected[key]!r}"
            )

    sections: list[str] = []
    if missing_keys:
        sections.append(f"missing=[{', '.join(missing_keys)}]")
    if extra_keys:
        sections.append(f"extra=[{', '.join(extra_keys)}]")
    if changed_keys:
        sections.append(f"changed=[{'; '.join(changed_keys)}]")
    details = "; ".join(sections)
    return f"{cache_label} metadata mismatch for {cache_dir}: {details}"


def _emit_cache_state_log(
    *,
    cache_label: str,
    cache_dir: Path,
    complete: bool,
    partial: bool = False,
    complete_state: str = "hit",
    reason: str | None = None,
) -> None:
    cache_path = str(cache_dir.resolve())
    reporter = slide2vec_progress.get_progress_reporter()
    rich_viz = hasattr(reporter, "console") and hasattr(reporter, "progress")
    if complete:
        status = complete_state
        if rich_viz:
            status = f"\x1b[1;32m{complete_state}\x1b[0m"
        message = f"✓ {cache_label} cache {status}: {cache_path}"
    else:
        if partial:
            status = "partial"
            if rich_viz:
                status = "\x1b[1;33mpartial\x1b[0m"
            message = f"~ {cache_label} cache {status}: {cache_path}"
        else:
            status = "miss"
            if rich_viz:
                status = "\x1b[1;31mmiss\x1b[0m"
            message = f"✗ {cache_label} cache {status}: {cache_path}"
        if reason is not None:
            message = f"{message} ({reason})"
    slide2vec_progress.emit_progress_log(message)


def _emit_cache_resolve_log(
    *,
    cache_label: str,
    cache_dir: Path,
    key: str,
    scope_name: str,
    scope_count: int,
) -> None:
    slide2vec_progress.emit_progress_log(
        f"… resolving {cache_label} cache ({scope_name}={int(scope_count)}, key={str(key)[:16]}): {cache_dir.resolve()}"
    )


class _CountProgress:
    """A counter over ``total`` items. Under a Rich reporter it is a ``task`` bar; else it
    prints ``… <running>: k/N`` at the start, every 100 items and at the end, then
    ``✓ <done>: k/N``."""

    def __init__(self, *, total: int, task: str, running: str, done: str) -> None:
        self._total = max(0, int(total))
        self._task, self._running, self._done = task, running, done
        self._reporter = slide2vec_progress.get_progress_reporter()
        self._progress = getattr(self._reporter, "progress", None)
        self._task_id: int | None = None
        self._rich = hasattr(self._reporter, "console") and hasattr(self._progress, "add_task")

    def start(self) -> None:
        if self._total <= 0:
            return
        if self._rich:
            ensure_started = getattr(self._reporter, "_ensure_progress_started", None)
            if callable(ensure_started):
                ensure_started()
            else:
                self._progress.start()
            self._task_id = self._progress.add_task(self._task, total=self._total)
            return
        slide2vec_progress.emit_progress_log(f"… {self._running}: 0/{self._total}")

    def update(self, completed: int) -> None:
        if self._total <= 0:
            return
        completed = max(0, min(int(completed), self._total))
        if self._rich:
            if self._task_id is not None:
                self._progress.update(self._task_id, completed=completed)
            return
        if completed % 100 == 0 or completed == self._total:
            slide2vec_progress.emit_progress_log(f"… {self._running}: {completed}/{self._total}")

    def finish(self, completed: int) -> None:
        if self._total <= 0:
            return
        completed = max(0, min(int(completed), self._total))
        if self._rich:
            if self._task_id is not None:
                self._progress.remove_task(self._task_id)
                self._task_id = None
            return
        slide2vec_progress.emit_progress_log(f"✓ {self._done}: {completed}/{self._total}")


class _CacheValidationProgress:
    """Rich progress helper for cache validation. No-op when no Rich reporter is active."""

    def __init__(self, *, cache_label: str, total: int) -> None:
        self._cache_label = cache_label
        self._total = max(0, int(total))
        self._reporter = slide2vec_progress.get_progress_reporter()
        self._progress = getattr(self._reporter, "progress", None)
        self._task_id: int | None = None

    def start(self) -> None:
        if self._total <= 0 or self._progress is None:
            return
        ensure_started = getattr(self._reporter, "_ensure_progress_started", None)
        if callable(ensure_started):
            ensure_started()
        self._task_id = self._progress.add_task(
            f"Validating {self._cache_label} cache entries",
            total=self._total,
        )

    def update(self, checked: int) -> None:
        if self._task_id is None:
            return
        checked = max(0, min(int(checked), self._total))
        self._progress.update(self._task_id, completed=checked)

    def finish(self) -> None:
        if self._task_id is None:
            return
        self._progress.remove_task(self._task_id)
        self._task_id = None
