"""Resolve what an extraction tiles with: the tiling reconciled with the dense read
geometry, and the slide rows a pooled extraction tiles, with or without their masks."""

from __future__ import annotations

import warnings
from dataclasses import replace

from hs2p import TilingConfig
from slide2vec import DenseOptions, PreprocessingConfig

from soma.data.manifests import ImageManifest
from soma.extract.preprocessing import is_annotation_sampling


def reconcile_dense_tiling(preprocessing: PreprocessingConfig, dense: DenseOptions | None) -> PreprocessingConfig:
    """``preprocessing`` with a tiling that names ``dense``'s read geometry.

    A grid run samples ROIs and crops their masks at the tiling, and reads and encodes
    them at ``dense``, so both must agree on the spacing, tile size, tolerance and
    backend. An unset tiling takes them from ``dense``; a set one that disagrees is
    refused. Without ``dense``, ``preprocessing`` is returned as held.
    """
    if dense is None:
        return preprocessing
    geometry = (float(dense.spacing_um), int(dense.target_size), float(dense.tolerance), dense.backend)
    tiling = preprocessing.tiling
    if tiling is None:
        spacing_um, tile_size_px, tolerance, backend = geometry
        return replace(
            preprocessing,
            tiling=TilingConfig(
                requested_spacing_um=spacing_um,
                requested_tile_size_px=tile_size_px,
                tolerance=tolerance,
                overlap=0.0,
                backend=backend,
            ),
        )
    held = (
        float(tiling.requested_spacing_um),
        int(tiling.requested_tile_size_px),
        float(tiling.tolerance),
        tiling.backend,
    )
    if held != geometry:
        raise ValueError(
            "The tiling and the dense options disagree on the read geometry (spacing µm/px, "
            f"tile size px, tolerance, backend): tiling {held}, dense {geometry}. A grid run "
            "samples ROIs at the tiling and reads them at the dense options; leave the "
            "tiling unset or make them agree."
        )
    return preprocessing


def images_to_tile(preprocessing: PreprocessingConfig, images: ImageManifest) -> ImageManifest:
    """The rows of ``images`` a pooled extraction over whole slides tiles with
    ``preprocessing``: the segmentation method alone decides whether hs2p reads the
    slides' masks (``mask_path``).

    ``precomputed_mask`` tiles every slide with its mask: ``images`` is returned as held,
    and a slide without a ``mask_path`` is refused, by name. Any other method segments
    each slide itself: the rows are returned without their ``mask_path``, so hs2p never
    reads the masks and the cache keys do not depend on them. When some slides have one,
    one warning says how many.

    Under annotation sampling (an annotation vocabulary in ``preprocessing.masks``) each
    ``mask_path`` is the annotation raster that selects the tiles: ``images`` is returned
    as held, whatever the method. With supplied tile coordinates soma tiles nothing, so no
    method reads a mask: none is required and none is warned about, and the cache keys
    follow the same rule.
    """
    if is_annotation_sampling(preprocessing.masks):
        return images
    tiled = not images.supplies_coordinates
    if preprocessing.segmentation.method == "precomputed_mask":
        bare = [entry.sample_id for entry in images if entry.mask_path is None]
        if bare and tiled:
            raise ValueError(
                "segmentation.method precomputed_mask tiles each slide with its tissue mask, but "
                f"{len(bare)} slide(s) have no mask_path: {bare[:20]}{' ...' if len(bare) > 20 else ''}. "
                "Add their mask_path, or set another segmentation.method to segment every slide."
            )
        return images
    masked = sum(entry.mask_path is not None for entry in images)
    if not masked:
        return images
    if tiled:
        warnings.warn(
            f"{masked} slide(s) have a mask_path that is not read: segmentation.method "
            f"{preprocessing.segmentation.method!r} segments each slide itself. Set "
            "segmentation.method: precomputed_mask to tile the slides with their masks.",
            UserWarning,
            stacklevel=4,
        )
    return ImageManifest([replace(entry, mask_path=None) for entry in images])


__all__ = ["images_to_tile", "reconcile_dense_tiling"]
