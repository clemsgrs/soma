"""The tiling a feature entry records for each sample, and its check when the entry is reused.

A feature cache key holds the extraction config, and a sample's identity its manifest
fields. Neither says which tiles a sample's features were computed from. The tiling
cache can tile a slide again under the same key: under ``auto``, when the slide or mask
now resolves to another reader. The features in the entry would then be paired with
other tiles.

So each sample of a tile, hierarchical, slide or patient entry records its tiling in
``cache_metadata.json``, under ``tiling_record_by_id``, next to its signature:

* ``tiles``: a digest of the tile coordinates (``x`` and ``y``, in order) and of the
  read geometry (``read_level``, ``read_tile_size_px``, ``read_spacing_um``,
  ``tile_size_lv0``);
* ``reader``: the slide reader the tiling resolved to.

A sample whose record differs from its current tiling, or that has a signature and no
record, is stale. Samples with supplied coordinates record nothing: the artifact is
hashed into their identity. An entry written before entries recorded their tiling is
adopted only by an explicit command (:func:`adopt_tiling_records`, which
``soma.extract.adopt_tilings`` runs), never at runtime (ADR 0031).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Sequence

import numpy as np

from soma.extract.cache._types import FeatureCacheResolution
from soma.extract.cache.feature_identity import CacheFeatureIdentityMismatch
from soma.extract.cache.io import _load_metadata, _write_metadata

logger = logging.getLogger(__name__)

TILING_RECORD_METADATA_KEY = "tiling_record_by_id"
#: How many sample ids a message names for each kind of change.
_NAMED = 5


class CacheTilingMismatch(CacheFeatureIdentityMismatch):
    """A feature entry holds samples whose tiling changed since their features were
    extracted, or that record no tiling."""


@dataclass(frozen=True)
class TilingCheck:
    """How the tiling records of a feature entry are checked when it is resolved.

    ``records`` holds the current record of each sample soma tiled, by cache id.
    ``on_mismatch`` is ``cache.on_identity_mismatch``: ``error`` or ``reextract``.
    ``adopting`` resolves the entry for :func:`adopt_tiling_records` instead: an absent
    entry is not created, an entry that cannot be reused is refused rather than deleted,
    and the records are not checked.
    """

    records: Mapping[str, dict[str, str]]
    on_mismatch: str = "error"
    adopting: bool = False


@dataclass(frozen=True)
class SampleTiling:
    """What adoption checks a sample's features against: the number of tiles of its
    current tiling, and the tiling's artifact files."""

    num_tiles: int
    artifacts: tuple[Path, ...]


@dataclass(frozen=True)
class TilingAdoption:
    """What :func:`soma.extract.adopt_tilings` did to one feature entry.

    Only samples with a signature and no tiling record are looked at. ``stamped`` now
    record their current tiling. ``listed`` passed the checks, but their tiling is newer
    than their features, or, in a slide or patient entry, they were built from tile
    features that were listed: they are stamped only with ``include_retiled``. ``refused``
    have features known to come from another tiling: computed from another number of
    tiles, read by another reader than their tiling's (as their sidecar names it), or
    present while their tiling has no tiles; or, in a slide or patient entry, built from
    tile features that were refused or are stale. They are never stamped. ``stale`` are
    not among them: they have a signature and a record that differs from their current
    tiling. Their record is left as it is (a run refuses them), and a slide or patient
    built from them is refused.
    """

    kind: str
    cache_dir: Path
    stamped: tuple[str, ...]
    listed: tuple[str, ...]
    refused: tuple[str, ...]
    stale: tuple[str, ...]


#: The sidecar field that holds the number of tiles a sample's features were computed
#: from, for the entry kinds whose sidecars record one. These sidecars also name the
#: reader that read the tiles, under ``backend``.
_SIDECAR_TILE_COUNT = {"tile": "num_tiles", "hierarchical": "num_regions"}


def tiling_record(tiling_result: Any, *, reader: str) -> dict[str, str]:
    """The record of one tiling: the digest of its tiles and read geometry, and its reader."""
    x = np.ascontiguousarray(np.asarray(tiling_result.x), dtype="<i8")
    y = np.ascontiguousarray(np.asarray(tiling_result.y), dtype="<i8")
    geometry = {
        "num_tiles": int(x.shape[0]),
        "read_level": int(tiling_result.read_level),
        "read_tile_size_px": int(tiling_result.read_tile_size_px),
        "read_spacing_um": float(tiling_result.read_spacing_um),
        "tile_size_lv0": int(tiling_result.tile_size_lv0),
    }
    digest = hashlib.sha256(json.dumps(geometry, sort_keys=True).encode("utf-8"))
    digest.update(x.tobytes())
    digest.update(y.tobytes())
    return {"tiles": digest.hexdigest()[:16], "reader": str(reader)}


def patient_tiling_check(images: Any, check: TilingCheck) -> TilingCheck:
    """``check`` for a patient entry: the record of each patient combines the records of
    its slides, sorted, as its signature combines theirs.

    ``tiles`` digests the slides' tile digests; ``reader`` is their one reader, or each
    slide's reader joined by ``+`` in the same order when they differ. A patient none of
    whose slides soma tiled records nothing.
    """
    combined = {}
    for patient_id, records in _by_patient(images, check.records).items():
        ordered = sorted(records, key=lambda record: (record["tiles"], record["reader"]))
        tiles = json.dumps([record["tiles"] for record in ordered])
        readers = [record["reader"] for record in ordered]
        combined[patient_id] = {
            "tiles": hashlib.sha256(tiles.encode("utf-8")).hexdigest()[:16],
            "reader": readers[0] if len(set(readers)) == 1 else "+".join(readers),
        }
    return TilingCheck(records=combined, on_mismatch=check.on_mismatch, adopting=check.adopting)


def patient_tilings(images: Any, tilings: Mapping[str, SampleTiling]) -> dict[str, SampleTiling]:
    """The tilings of each patient's slides together: their tiles and artifacts."""
    return {
        patient_id: SampleTiling(
            num_tiles=sum(tiling.num_tiles for tiling in slides),
            artifacts=tuple(path for tiling in slides for path in tiling.artifacts),
        )
        for patient_id, slides in _by_patient(images, tilings).items()
    }


def patient_ids(images: Any, sample_ids: Collection[str]) -> set[str]:
    """The patients of ``sample_ids``."""
    return set(_by_patient(images, {sample_id: sample_id for sample_id in sample_ids}))


def _by_patient(images: Any, by_sample: Mapping[str, Any]) -> dict[str, list[Any]]:
    """The values of ``by_sample`` grouped by the patient of their sample."""
    grouped: dict[str, list[Any]] = {}
    for sample in images:
        value = by_sample.get(str(sample.sample_id))
        if sample.patient_id is not None and value is not None:
            grouped.setdefault(str(sample.patient_id), []).append(value)
    return grouped


def adopt_tiling_records(
    resolution: FeatureCacheResolution,
    tilings: Mapping[str, SampleTiling],
    *,
    include_retiled: bool = False,
    tiles_refused: Collection[str] = (),
    tiles_listed: Collection[str] = (),
) -> TilingAdoption | None:
    """Stamp the current tiling record on the samples of an entry that have a signature
    and no record, where their features can be tied to it; None for an absent entry.

    A sample is stamped when (1) where its sidecar records a tile count (a sample
    recorded without tiles counts 0), the count equals its tiling's, and (2) its tiling's
    artifacts are not newer than its features. A sample is refused when it fails (1),
    when its tile or hierarchical sidecar names another reader than its tiling's (a
    missing reader or ``auto`` cannot be checked), when it has features and its tiling
    has no tiles, and when it is a slide or patient of ``tiles_refused`` (its embedding
    was built from tile features the tile entry refused, or found stale). A sample failing (2) only is listed, and so is a slide or patient of
    ``tiles_listed`` (built from tile features the tile entry listed); both are stamped
    with ``include_retiled``. A signed sample whose record differs from its current
    tiling is stale. An existing record is never changed. Every stamp is written in one
    metadata update.
    """
    if resolution.tiling_records is None or not resolution.metadata_path.is_file():
        return None
    metadata = _load_metadata(resolution.metadata_path)
    signatures = metadata.get("sample_identity_signature_by_id", {})
    recorded = dict(metadata.get(TILING_RECORD_METADATA_KEY, {}))
    empty = {str(key) for key in metadata.get("empty_sample_ids", [])}
    stamped: list[str] = []
    listed: list[str] = []
    refused: list[str] = []
    stale: list[str] = []
    for cache_id in resolution.cache_ids:
        record = resolution.tiling_records.get(cache_id)
        if record is None:
            continue
        key = resolution.identity_key(cache_id)
        signed = str(signatures.get(key)) == str(resolution.cache_stem_by_id[cache_id])
        if key in recorded:
            if signed and recorded[key] != record:
                stale.append(cache_id)
            continue
        if not signed:
            continue  # not signed under its identity: extracted again anyway
        tiling = tilings[cache_id]
        payload = resolution.feature_path_for_id(cache_id)
        if key in empty:
            other_tiling, retiled = tiling.num_tiles != 0, False
        elif not payload.is_file():
            # Nothing to check: left without a record, so a run refuses it, and
            # reextract builds it again.
            continue
        else:
            other_tiling = _from_another_tiling(payload, resolution.cache_kind, tiling, record)
            artifact_times = [path.stat().st_mtime_ns for path in tiling.artifacts if path.is_file()]
            retiled = max(artifact_times, default=0) > payload.stat().st_mtime_ns
        if other_tiling or cache_id in tiles_refused:
            refused.append(cache_id)
        elif (retiled or cache_id in tiles_listed) and not include_retiled:
            listed.append(cache_id)
        else:
            stamped.append(cache_id)
            recorded[key] = record
    if stamped:
        metadata[TILING_RECORD_METADATA_KEY] = recorded
        _write_metadata(resolution.metadata_path, metadata)
    return TilingAdoption(
        kind=resolution.cache_kind,
        cache_dir=resolution.cache_dir,
        stamped=tuple(stamped),
        listed=tuple(listed),
        refused=tuple(refused),
        stale=tuple(stale),
    )


def _from_another_tiling(
    payload: Path, cache_kind: str, tiling: SampleTiling, record: Mapping[str, str]
) -> bool:
    """Whether the features in ``payload``, of a sample not recorded empty, are known to
    come from another tiling than ``tiling``, read by the reader of ``record``.

    They are when the tiling has no tiles: a payload is computed from at least one tile.
    In a tile or hierarchical entry, they are also when the sidecar records another tile
    count, or names another reader (slide2vec writes the reader that read the tiles,
    under ``backend``). A sidecar, count or reader that is missing, and a reader that is
    ``auto``, cannot be checked.
    """
    if tiling.num_tiles == 0:
        return True
    count_field = _SIDECAR_TILE_COUNT.get(cache_kind)
    if count_field is None:  # slide and patient sidecars record no tile count and no reader
        return False
    sidecar = _sidecar(payload)
    count = sidecar.get(count_field)
    if count is not None and int(count) != tiling.num_tiles:
        return True
    readers = {_reader(sidecar.get("backend")), _reader(record.get("reader"))}
    return None not in readers and len(readers) == 2


def _sidecar(payload: Path) -> dict[str, Any]:
    """The sidecar of ``payload``; empty when there is none."""
    path = payload.with_name(f"{payload.stem}.meta.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _reader(value: Any) -> str | None:
    """``value`` as a concrete reader name; None when it names none, or ``auto``."""
    reader = value.strip().lower() if isinstance(value, str) else ""
    return None if reader in ("", "auto") else reader


def checked_metadata(
    existing: dict[str, Any],
    *,
    cache_dir: Path,
    cache_kind: str,
    cache_ids: Sequence[str],
    cache_stem_by_id: Mapping[str, str],
    identity_key: Callable[[str], str],
    check: TilingCheck,
    quiet: bool = False,
) -> dict[str, Any]:
    """``existing``, the entry's metadata, once its tiling records are checked.

    A sample is stale when it is signed under its current identity and its record differs
    from its current tiling, or it has no record. Under ``error``, stale samples raise
    :class:`CacheTilingMismatch` before any sample is counted as a hit. Under
    ``reextract``, they are returned unsigned, so they are extracted again; the record on
    disk is left as it is until their new features are committed. ``quiet`` returns them
    unsigned either way, without a warning: a check before the entry's lock is taken.
    """
    signatures = existing.get("sample_identity_signature_by_id", {})
    recorded = existing.get(TILING_RECORD_METADATA_KEY, {})
    stale: dict[str, tuple[dict[str, str] | None, dict[str, str]]] = {}
    for cache_id in cache_ids:
        current = check.records.get(str(cache_id))
        if current is None:
            continue
        key = identity_key(str(cache_id))
        if str(signatures.get(key)) != str(cache_stem_by_id[str(cache_id)]):
            continue  # not signed under its identity: a miss anyway
        if recorded.get(key) != current:
            stale[str(cache_id)] = (recorded.get(key), current)
    if not stale:
        return existing
    stale_keys = {identity_key(cache_id) for cache_id in stale}
    unsigned = {
        **existing,
        "sample_identity_signature_by_id": {key: value for key, value in signatures.items() if key not in stale_keys},
    }
    if quiet:
        return unsigned
    counted = _count(len(stale), "patient" if cache_kind == "patient" else "sample")
    summary = (
        f"Feature cache at {cache_dir} holds {counted} whose tiling changed since their "
        f"features were extracted, so their features would be paired with tiles they were "
        f"not computed from: {_changes(stale)}."
    )
    if check.on_mismatch == "reextract":
        logger.warning("%s Extracting %s again (cache.on_identity_mismatch).", summary, counted)
        return unsigned
    raise CacheTilingMismatch(
        f"{summary} Set cache.on_identity_mismatch: reextract to extract them again. An "
        "entry written before feature entries recorded their tiling has no record: soma "
        "adopt-tilings CONFIG (soma.extract.adopt_tilings) stamps the samples whose features "
        "match their current tiling. Under tiling.backend: auto, set an explicit "
        "tiling.backend to keep apart two environments that share the cache."
    )


def record_tilings(
    metadata: dict[str, Any], resolution: FeatureCacheResolution, cache_ids: Sequence[str]
) -> None:
    """Record in ``metadata`` the current tiling of each of ``cache_ids`` that has one, in
    the update that signs them."""
    if resolution.tiling_records is None:
        return
    recorded = dict(metadata.get(TILING_RECORD_METADATA_KEY, {}))
    for cache_id in cache_ids:
        record = resolution.tiling_records.get(str(cache_id))
        if record is not None:
            recorded[resolution.identity_key(str(cache_id))] = record
    metadata[TILING_RECORD_METADATA_KEY] = recorded


def _changes(stale: Mapping[str, tuple[dict[str, str] | None, dict[str, str]]]) -> str:
    """What changed for each group of stale samples: the tile set, the slide reader, or
    no record."""
    groups: dict[str, list[str]] = {}
    for cache_id, (old, new) in sorted(stale.items()):
        if old is None:
            label = "no tiling record"
        elif old.get("tiles") != new["tiles"]:
            label = "tile set changed"
        else:
            label = f"slide reader {old.get('reader')} → {new['reader']}"
        groups.setdefault(label, []).append(cache_id)
    return "; ".join(f"{label}: {_names(ids)}" for label, ids in groups.items())


def _names(ids: Sequence[str]) -> str:
    named = ", ".join(ids[:_NAMED])
    return named if len(ids) <= _NAMED else f"{named} and {len(ids) - _NAMED} more"


def _count(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"
