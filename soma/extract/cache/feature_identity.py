"""The feature identity a feature cache records, and its verification when the cache is reused.

A cache key covers the encoder name, output variant, precision and geometry, but not the
encoder's code or image transform. slide2vec records the full feature identity, code and
transform included, in each sidecar's ``compatibility`` block. soma copies that block into
``cache_metadata.json`` with the slide2vec version, so a later run can tell whether the
installed slide2vec and encoder would still extract the same features.

The record lives under ``feature_identity`` and is in one of two states:

* pending (``identity`` is null): the cache was created, and no feature is committed yet;
* recorded: ``identity`` is the block slide2vec wrote with the first committed features,
  and ``slide2vec_version`` the version it was last verified with.

A recorded cache is checked twice. The encoder's code, read from the registry, is compared
on every hit. The whole identity, which needs the encoder loaded, is compared when the
cache was last verified with another slide2vec version.

A cache whose record is absent cannot be verified. A pooled cache that holds features is
then a miss: it is deleted and extracted again. A dense cache that holds grids is refused,
as a cache whose identity differs. A cache that holds no features starts a pending record.
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import slide2vec
from slide2vec.encoders import encoder_code, encoder_registry

from soma._internal.main_module import launch_name
from soma.extract.cache._types import FeatureCacheResolution
from soma.extract.cache.io import _load_metadata, _write_metadata

logger = logging.getLogger(__name__)

FEATURE_IDENTITY_METADATA_KEY = "feature_identity"

# Cache kinds whose payloads are pooled embeddings, and the dense kinds (token grids).
_POOLED_CACHE_KINDS = frozenset({"tile", "image", "slide", "patient", "hierarchical"})
_DENSE_CACHE_KINDS = frozenset({"dense", "dense_image"})


class CacheFeatureIdentityMismatch(ValueError):
    """A cache was extracted with a different feature identity than the current one."""


@dataclass(frozen=True)
class FeatureIdentityCheck:
    """How a cache's recorded feature identity is verified when it is resolved.

    ``encoder`` is the registered encoder whose features the cache holds. Its code is
    compared on every resolution, from the registry alone. ``differing`` compares a
    recorded identity with the one the installed slide2vec would produce for this run,
    and returns ``{field: (recorded, current)}`` for the fields that differ. It loads the
    encoder to read its transform, so it is called only when the cache was last verified
    with another slide2vec version.
    """

    encoder: str
    differing: Callable[[dict[str, Any]], dict[str, tuple[Any, Any]]]
    # ``cache.on_identity_mismatch``: 'error' or 'reextract'.
    on_mismatch: str = "error"


def pending_identity_record(cache_kind: str) -> dict[str, Any] | None:
    """The record a new cache starts with, or None for a kind that records no identity."""
    if cache_kind not in _POOLED_CACHE_KINDS | _DENSE_CACHE_KINDS:
        return None
    return {"slide2vec_version": slide2vec.__version__, "identity": None}


def recorded_identity(metadata: dict[str, Any]) -> dict[str, Any] | None:
    """The feature identity a cache records for its features, if it records one."""
    return (metadata.get(FEATURE_IDENTITY_METADATA_KEY) or {}).get("identity")


class MissingFeatureIdentity(ValueError):
    """slide2vec wrote features without the feature identity a pooled cache records."""


def record_committed_identity(
    metadata: dict[str, Any],
    resolution: FeatureCacheResolution,
    cache_ids: Sequence[str],
) -> None:
    """Complete a pending record with the identity of the features being committed.

    The identity is the ``compatibility`` block slide2vec wrote in the sidecar of the
    first committed sample: every sample of one extraction shares it. Features whose
    sidecar holds no identity cannot be verified later, so they are not committed:
    :class:`MissingFeatureIdentity` is raised and the record stays pending.
    """
    record = metadata.get(FEATURE_IDENTITY_METADATA_KEY)
    if record is None or record.get("identity") is not None:
        return
    committed = [cache_id for cache_id in cache_ids if str(cache_id) in resolution.cache_stem_by_id]
    if not committed:
        return
    payload_path = resolution.feature_path_for_id(committed[0])
    sidecar_path = payload_path.with_name(f"{payload_path.stem}.meta.json")
    identity = _sidecar_identity(sidecar_path)
    if not identity:
        raise MissingFeatureIdentity(
            f"slide2vec wrote no feature identity ('compatibility') for {committed[0]} "
            f"in {sidecar_path}, so soma cannot verify the features of the cache at "
            f"{resolution.cache_dir} and does not commit them."
        )
    metadata[FEATURE_IDENTITY_METADATA_KEY] = {
        "slide2vec_version": slide2vec.__version__,
        "identity": identity,
    }


def stale_features_reason(
    *,
    cache_kind: str,
    cache_dir: Path,
    features_dir: Path,
    metadata_path: Path,
    existing: dict[str, Any],
    check: FeatureIdentityCheck,
    check_only: bool = False,
) -> str | None:
    """Verify the recorded identity of an existing cache against the current one.

    Returns None when the features in the cache can be reused, and otherwise the reason
    why the whole cache must be extracted again. Raises
    :class:`CacheFeatureIdentityMismatch` when the recorded identity differs from the
    current one, or cannot be verified, and ``check`` does not ask to extract again.

    ``check_only`` writes nothing, warns of nothing and raises nothing: a cache whose
    record needs a write, or that the check would refuse or extract again, returns a
    reason. A record last verified with another slide2vec version returns one too,
    before the comparison loads the encoder.
    """
    installed = slide2vec.__version__
    record = existing.get(FEATURE_IDENTITY_METADATA_KEY)
    if record is not None and record.get("identity") is None:
        # An extraction stopped before its first commit. Its unsigned outputs are handed
        # back to slide2vec, which validates their provenance or encodes them again, and
        # the next commit completes the record. What another version wrote is not kept.
        if record.get("slide2vec_version") != installed:
            return f"extraction was interrupted under slide2vec {record.get('slide2vec_version')}"
        return None
    if record is None:
        if check_only:
            return "no recorded feature identity"
        # ROI grids sit one directory down, under their slide.
        if not any(features_dir.rglob("*.pt")):
            # Nothing to verify: an empty cache starts a record like a new one.
            _write_record(metadata_path, existing, {"slide2vec_version": installed, "identity": None})
            return None
        if cache_kind in _DENSE_CACHE_KINDS:
            # Grids are costly to extract again: the user decides, as for a mismatch.
            message = (
                f"Dense feature cache at {cache_dir} holds grids but records no feature "
                "identity: the cache predates the record, so soma cannot verify that the "
                "cached grids match the current ones."
            )
            return _refuse(message, check=check, reason="no recorded feature identity")
        logger.warning(
            "Feature cache at %s holds features but records no feature identity, so soma "
            "cannot verify that slide2vec %s would extract the same features. Extracting "
            "the cache again.",
            cache_dir,
            installed,
        )
        return "no recorded feature identity"
    # Both sides name the launched script's code as the launch does (``_launch_code``).
    identity = _launch_identity(record["identity"])
    # Every hit: the encoder's code is read from the registry, without building it.
    code_reason = _changed_code_reason(cache_dir=cache_dir, identity=identity, check=check, quiet=check_only)
    if code_reason is not None:
        return code_reason
    verified_version = record.get("slide2vec_version")
    if verified_version == installed:
        return None
    if check_only:
        return f"last verified with slide2vec {verified_version}"
    differing = check.differing(identity)
    if not differing:
        # Verified against the installed slide2vec: record that, so the next hit skips
        # the comparison. The identity stays the one slide2vec wrote with the features.
        _write_record(metadata_path, existing, {**record, "slide2vec_version": installed})
        return None
    missing = [field for field, (old, _) in differing.items() if old is slide2vec.MISSING_FIELD]
    if len(missing) == len(differing):
        return _refuse(_predates_message(cache_dir, missing), check=check, reason="unverifiable feature identity")
    differing = {field: values for field, values in differing.items() if field not in missing}
    details = "; ".join(
        f"{leaf} (recorded {old!r}, current {new!r})"
        for field, (old, new) in sorted(differing.items())
        for leaf, old, new in _leaf_differences(field, old, new)
    )
    message = (
        f"Feature cache at {cache_dir} was last verified with slide2vec {verified_version}, "
        f"and slide2vec {installed} now extracts different features: {details}. Reusing "
        "or completing the cache would mix the two."
    )
    return _refuse(message, check=check, reason="feature identity changed")


def _refuse(message: str, *, check: FeatureIdentityCheck, reason: str, quiet: bool = False) -> str:
    """Follow ``cache.on_identity_mismatch`` for a cache whose features cannot be reused:
    return ``reason`` (extract the cache again) under ``reextract``, raise otherwise.
    ``quiet`` returns ``reason`` either way, without a warning."""
    if quiet:
        return reason
    if check.on_mismatch == "reextract":
        logger.warning("%s Extracting the cache again (cache.on_identity_mismatch).", message)
        return reason
    raise CacheFeatureIdentityMismatch(
        f"{message} Delete the cache directory, choose another cache.root_dir, or set "
        "cache.on_identity_mismatch: reextract to extract it again."
    )


def _current_code(encoder: str) -> list[tuple[str, str, str, dict[str, Any]]]:
    """``(field, encoder, label, code)`` for each code field of ``encoder``'s identity.

    Every encoder records its own code (``encoder_code``). A slide or patient encoder
    also records the code of its registered tile encoder (``tile_encoder_code``), whose
    features it aggregates. Read from the registry: no encoder is built.
    """
    current = [("encoder_code", encoder, f"encoder '{encoder}'", _launch_code(encoder_code(encoder)))]
    info = encoder_registry.info(encoder)
    if info.get("level", "tile") != "tile":
        tile_encoder = str(info["tile_encoder"])
        current.append(
            (
                "tile_encoder_code",
                tile_encoder,
                f"tile encoder '{tile_encoder}' of encoder '{encoder}'",
                _launch_code(encoder_code(tile_encoder)),
            )
        )
    return current


def _launch_code(code: dict[str, Any]) -> dict[str, Any]:
    """An encoder's code block, with its ``object`` named as the launch process names it.

    A class defined in the launched script is ``__main__.<class>`` in the launch and
    ``__mp_main__.<class>`` in a spawned worker. Either process can write a cache's
    record: the launch extracts, and soma's multi-GPU slide aggregation runs slide2vec in
    spawned workers. So the recorded and the current code are both read this way, and
    each process reads what the other wrote. The fingerprint of the script still tells
    an edit apart.
    """
    name = code.get("object")
    return {**code, "object": launch_name(name)} if isinstance(name, str) else code


#: The fields of a feature identity that hold an encoder's code block.
_CODE_FIELDS = ("encoder_code", "tile_encoder_code")


def _launch_identity(identity: dict[str, Any]) -> dict[str, Any]:
    """A copy of a recorded ``identity`` whose code blocks go through :func:`_launch_code`.

    Only the comparison reads it: the record keeps what slide2vec wrote.
    """
    return {
        field: _launch_code(value) if field in _CODE_FIELDS and isinstance(value, dict) else value
        for field, value in identity.items()
    }


def _changed_code_reason(
    *, cache_dir: Path, identity: dict[str, Any], check: FeatureIdentityCheck, quiet: bool = False
) -> str | None:
    """Compare the encoder code a cache records with the code registered now.

    Returns None when they match, and otherwise follows ``cache.on_identity_mismatch``
    (``quiet``: returns the reason, see :func:`_refuse`).
    """
    current = _current_code(check.encoder)
    for field, _, label, code in current:
        if field in identity and identity[field] != code:
            message = (
                f"Feature cache at {cache_dir} holds features extracted with other code for "
                f"{label}: recorded {_describe_code(identity[field])}, current "
                f"{_describe_code(code)}. Reusing or completing the cache would mix "
                "features of the two."
            )
            return _refuse(message, check=check, reason="encoder code changed", quiet=quiet)
    missing = [field for field, _, _, _ in current if field not in identity]
    if missing:
        return _refuse(
            _predates_message(cache_dir, missing), check=check, reason="unverifiable encoder code", quiet=quiet
        )
    for _, name, _, code in current:
        if code.get("fingerprint") is None and name not in _UNFINGERPRINTED_WARNED:
            _UNFINGERPRINTED_WARNED.add(name)
            warnings.warn(
                f"encoder '{name}' ({code.get('object')}) has no source file: soma cannot "
                "detect changes to its code in the feature cache. Define the encoder in a "
                ".py file.",
                UserWarning,
                stacklevel=2,
            )
    return None


#: The encoders without a fingerprint soma has warned about, once per process.
_UNFINGERPRINTED_WARNED: set[str] = set()


def _predates_message(cache_dir: Path, fields: list[str]) -> str:
    """Why a cache whose record lacks required ``fields`` cannot be verified."""
    those = "that field" if len(fields) == 1 else "those fields"
    return (
        f"Feature cache at {cache_dir} records no {', '.join(sorted(fields))} in its feature "
        f"identity: the cache predates {those}, so soma cannot verify that the cached "
        "features match the current ones."
    )


def _describe_code(code: Any) -> str:
    """``module.Class (fingerprint 1a2b3c4d5e6f)``, a SHA-256 shortened to 12 characters."""
    if not isinstance(code, dict):
        return repr(code)
    fingerprint = code.get("fingerprint")
    shown = "none" if fingerprint is None else str(fingerprint)
    return f"{code.get('object')} (fingerprint {shown[:12] if len(shown) == 64 else shown})"


def _write_record(metadata_path: Path, existing: dict[str, Any], record: dict[str, Any]) -> None:
    """Set the identity record in ``existing`` and on disk, keeping what else is on disk.

    The file is read again because the comparison that precedes a write loads an
    encoder, long enough for another job to commit samples to the same cache.
    """
    on_disk = _load_metadata(metadata_path)
    for metadata in (existing, on_disk):
        metadata[FEATURE_IDENTITY_METADATA_KEY] = record
    _write_metadata(metadata_path, on_disk)


def _sidecar_identity(sidecar_path: Path) -> dict[str, Any] | None:
    """The ``compatibility`` block slide2vec wrote in a feature sidecar, if any."""
    try:
        identity = json.loads(sidecar_path.read_text(encoding="utf-8")).get("compatibility")
    except (OSError, ValueError):
        logger.debug("Could not read feature sidecar at %s", sidecar_path, exc_info=True)
        return None
    return identity if isinstance(identity, dict) else None


def identity_differences(recorded: dict[str, Any], current: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    """``(dotted field, recorded, current)`` for each leaf where two recorded feature
    identities differ, each field under ``feature_identity``. Both encoder code blocks are
    read as the launch names them (:func:`_launch_code`), as a cache hit compares them."""
    return list(
        _leaf_differences(FEATURE_IDENTITY_METADATA_KEY, _launch_identity(recorded), _launch_identity(current))
    )


def _leaf_differences(field: str, recorded: Any, current: Any) -> Iterator[tuple[str, Any, Any]]:
    """Yield ``(dotted field, recorded, current)`` for each differing leaf of a field."""
    if isinstance(recorded, dict) and isinstance(current, dict):
        for key in sorted(recorded.keys() | current.keys()):
            if recorded.get(key) != current.get(key):
                yield from _leaf_differences(f"{field}.{key}", recorded.get(key), current.get(key))
    else:
        yield field, recorded, current
