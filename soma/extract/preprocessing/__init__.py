from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from hs2p import SegmentationConfig
from slide2vec import PreprocessingConfig

from soma.extract.preprocessing.hierarchy import derive_preprocessing_for_aggregator
from hs2p.wsi import (
    overlay_mask_on_slide,
    save_overlay_preview,
    write_coordinate_preview,
)

__all__ = [
    "ARCHIVE_SETTINGS",
    "REQUESTED_BACKENDS",
    "SAM2_PATH_KEYS",
    "derive_preprocessing_for_aggregator",
    "held_extraction",
    "is_annotation_sampling",
    "overlay_mask_on_slide",
    "save_overlay_preview",
    "without_requested_backends",
    "write_coordinate_preview",
]

#: slide2vec's ``PreprocessingConfig`` settings that read the tile or coordinate archives
#: of an earlier extraction. soma refuses them: nothing checks an archive against its slide.
ARCHIVE_SETTINGS = ("read_tiles_from", "read_coordinates_from")
#: The ``segmentation`` paths soma stores absolute, so a recorded or keyed extraction names
#: the same files from any directory.
SAM2_PATH_KEYS = ("sam2_checkpoint_path", "sam2_config_path")
#: hs2p's record of the readers a ``TilingConfig`` names in ``backend`` and
#: ``mask_backend``. hs2p fills it from them and tiles with it.
REQUESTED_BACKENDS = ("requested_backend", "requested_mask_backend")


def without_requested_backends(tiling: Mapping[str, Any]) -> dict[str, Any]:
    """``tiling``, an hs2p ``TilingConfig`` in dict form, without hs2p's record of its
    readers (:data:`REQUESTED_BACKENDS`).

    The record is never an input of soma's. A config does not write it, and a tiling read
    from a config or a ``plan.yaml`` drops it, so hs2p fills it from ``backend`` and
    ``mask_backend``. Kept, it would name the old readers once ``backend`` is edited.
    """
    return {key: value for key, value in tiling.items() if key not in REQUESTED_BACKENDS}


def held_extraction(extraction: PreprocessingConfig, *, where: str = "extraction") -> PreprocessingConfig:
    """``extraction`` as soma holds it, once it is given: in a run config, to
    :func:`soma.extract`, or in a prediction config. ``where`` names it in the error.

    The SAM2 checkpoint and config paths (:data:`SAM2_PATH_KEYS`) are made absolute
    against the working directory, so the extraction that is recorded and keyed names the
    same files from any directory. The key holds the path, not the file's content.

    Raises:
        ValueError: When it sets ``read_tiles_from`` or ``read_coordinates_from``. The
            message names the replacements: soma's tiling cache, and the
            ``coordinates_path`` column for tile coordinates of one's own.
    """
    given = [name for name in ARCHIVE_SETTINGS if getattr(extraction, name) is not None]
    if given:
        named = " and ".join(f"{where}.{name}" for name in given)
        raise ValueError(
            f"{named} {'is' if len(given) == 1 else 'are'} refused: soma does not read tiles or tile "
            "coordinates that another extraction stored in archives, because nothing checks that an "
            "archive belongs to its slide. soma's tiling cache replaces read_coordinates_from: a run "
            "reuses the tiling of an earlier run with the same settings. To give your own tile "
            "coordinates, name the hs2p tiling artifact of each slide in the coordinates_path column "
            f"of the records. Remove {named}."
        )
    segmentation = extraction.segmentation
    if not isinstance(segmentation, SegmentationConfig):
        # Not a section soma can read (null, a word, a number): left as given, for the
        # caller's checks to report.
        return extraction
    paths = {key: getattr(segmentation, key) for key in SAM2_PATH_KEYS if getattr(segmentation, key) is not None}
    if not paths:
        return extraction
    absolute = {key: Path(path).expanduser().resolve() for key, path in paths.items()}
    return replace(extraction, segmentation=replace(segmentation, **absolute))


def is_annotation_sampling(masks: Any) -> bool:
    """Whether an hs2p ``MaskSamplingConfig`` samples annotations rather than binary
    tissue (hs2p's own test)."""
    from hs2p.configs.resolvers import is_binary_tissue_tiling

    return not is_binary_tissue_tiling(masks)
