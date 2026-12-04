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
hashed into their identity.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from soma.extract.cache._types import FeatureCacheResolution
from soma.extract.cache.feature_identity import CacheFeatureIdentityMismatch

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
    """

    records: Mapping[str, dict[str, str]]
    on_mismatch: str = "error"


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
    by_patient: dict[str, list[dict[str, str]]] = {}
    for sample in images:
        record = check.records.get(str(sample.sample_id))
        if sample.patient_id is not None and record is not None:
            by_patient.setdefault(str(sample.patient_id), []).append(record)
    combined = {}
    for patient_id, records in by_patient.items():
        ordered = sorted(records, key=lambda record: (record["tiles"], record["reader"]))
        tiles = json.dumps([record["tiles"] for record in ordered])
        readers = [record["reader"] for record in ordered]
        combined[patient_id] = {
            "tiles": hashlib.sha256(tiles.encode("utf-8")).hexdigest()[:16],
            "reader": readers[0] if len(set(readers)) == 1 else "+".join(readers),
        }
    return TilingCheck(records=combined, on_mismatch=check.on_mismatch)


def checked_metadata(
    existing: dict[str, Any],
    *,
    cache_dir: Path,
    cache_kind: str,
    cache_ids: Sequence[str],
    cache_stem_by_id: Mapping[str, str],
    identity_key: Callable[[str], str],
    check: TilingCheck,
) -> dict[str, Any]:
    """``existing``, the entry's metadata, once its tiling records are checked.

    A sample is stale when it is signed under its current identity and its record differs
    from its current tiling, or it has no record. Under ``error``, stale samples raise
    :class:`CacheTilingMismatch` before any sample is counted as a hit. Under
    ``reextract``, they are returned unsigned, so they are extracted again; the record on
    disk is left as it is until their new features are committed.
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
    counted = _count(len(stale), "patient" if cache_kind == "patient" else "sample")
    summary = (
        f"Feature cache at {cache_dir} holds {counted} whose tiling changed since their "
        f"features were extracted, so their features would be paired with tiles they were "
        f"not computed from: {_changes(stale)}."
    )
    if check.on_mismatch == "reextract":
        logger.warning("%s Extracting %s again (cache.on_identity_mismatch).", summary, counted)
        stale_keys = {identity_key(cache_id) for cache_id in stale}
        return {
            **existing,
            "sample_identity_signature_by_id": {
                key: value for key, value in signatures.items() if key not in stale_keys
            },
        }
    raise CacheTilingMismatch(
        f"{summary} Set cache.on_identity_mismatch: reextract to extract them again. Under "
        "tiling.backend: auto, set an explicit tiling.backend to keep apart two environments "
        "that share the cache."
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
