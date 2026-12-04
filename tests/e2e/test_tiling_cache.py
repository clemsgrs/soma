"""``soma.extract`` run again in the same output directory on the tiling cache, with one
slide added to the cohort: the run's tiling directory then points into the cache entry."""

from __future__ import annotations

import os
from pathlib import Path

from hs2p import FilterConfig
from slide2vec import ExecutionOptions

import soma
from soma.config import CacheOptions
from soma.data import ImageManifest
from soma.testing import synthetic_cohort
from tests.e2e.harness import CPU_EXECUTION
from tests.e2e.synthetic import SPACING_UM
from tests.extraction_configs import extraction, tissue_masks

TILE_PX = 32
#: A past instant (2020-01-01 UTC) stamped on the cached tiling files before the second
#: run, so a rewrite shows whatever the file system's timestamp resolution.
STAMP_NS = 1_577_836_800 * 10**9


def _extract(images: ImageManifest, root: Path, encoder_name: str, *, resume: bool) -> None:
    soma.extract(
        images,
        encoder=encoder_name,
        cache=CacheOptions(enabled=True, root_dir=root / "cache"),
        extraction=extraction(
            SPACING_UM,
            TILE_PX,
            method="otsu",
            seg_downsample=16,
            masks=tissue_masks(0.5),
            tiling_fields={"backend": "openslide"},
            filter=FilterConfig(ref_tile_size=TILE_PX, a_t=1),
            resume=resume,
        ),
        execution=ExecutionOptions(**{**CPU_EXECUTION, "batch_size": 16}),
        output_dir=root / "run",
    )


def _cohort(root: Path) -> tuple[ImageManifest, ImageManifest]:
    """Four synthetic slides, and the first three of them."""
    records, _splits = synthetic_cohort(root / "cohort", n=4)
    images = ImageManifest.from_csv(records)
    return ImageManifest([images[sample_id] for sample_id in images.sample_ids[:3]]), images


def _slides_read(opened_files: list[tuple[Path, str]], images: ImageManifest) -> list[str]:
    """The samples whose slide a reader opened."""
    by_path = {Path(images[sample_id].image_path).resolve(): sample_id for sample_id in images.sample_ids}
    return sorted({by_path[path] for path, _reader in opened_files if path in by_path})


def _cached_tiling_files(cache_root: Path) -> list[Path]:
    """Every coordinate and preview file of the tiling cache entries."""
    entries = cache_root / "tiling"
    paths = [*entries.glob("*/artifacts/**/*"), *entries.glob("*/previews/**/*")]
    return sorted(path for path in paths if path.is_file())


def _cached_coordinates(cache_root: Path) -> int:
    return len(list((cache_root / "tiling").glob("*/artifacts/*.coordinates.npz")))


def _cached_process_list(cache_root: Path) -> Path:
    """The process list of the one tiling cache entry: a miss writes it, a hit only reads it."""
    (process_list,) = (cache_root / "tiling").glob("*/process_list.csv")
    return process_list


def test_a_resumed_extraction_tiles_only_the_added_slide(
    tmp_path, encoder_name, encoded_images, opened_files, new_artifact
):
    """Three slides, then the same three and one more with ``resume`` on, then all four
    again. The second run reuses the cached tilings in place: it reads only the added slide
    and rewrites no cached file. The third run is a full cache hit: it leaves the cache
    entry's process list as it was."""
    artifact = new_artifact("tiling_cache_resume_added_slide")
    first, images = _cohort(tmp_path)
    (added,) = sorted(set(images.sample_ids) - set(first.sample_ids))
    cache_root = tmp_path / "cache"

    _extract(first, tmp_path, encoder_name, resume=True)
    artifact.check_equal("first/cached_coordinates", _cached_coordinates(cache_root), len(first))
    cached = _cached_tiling_files(cache_root)
    for path in cached:
        os.utime(path, ns=(STAMP_NS, STAMP_NS))

    opened_files.clear()
    _extract(images, tmp_path, encoder_name, resume=True)
    artifact.check_equal("added/slides_read", _slides_read(opened_files, images), [added])
    artifact.check_equal("added/cached_coordinates", _cached_coordinates(cache_root), len(images))
    rewritten = [path.relative_to(cache_root).as_posix() for path in cached if path.stat().st_mtime_ns != STAMP_NS]
    artifact.check_equal("added/cached_files_rewritten", rewritten, [])
    artifact.facts["cached_files_of_the_first_run"] = len(cached)

    # With resume on, a miss reads no slide either (hs2p resumes all four rows), so only
    # an untouched cache process list tells a hit apart.
    process_list = _cached_process_list(cache_root)
    os.utime(process_list, ns=(STAMP_NS, STAMP_NS))
    opened_files.clear()
    encoded_images.clear()
    _extract(images, tmp_path, encoder_name, resume=True)
    artifact.check_equal("warm/slides_read", _slides_read(opened_files, images), [])
    artifact.check_equal("warm/tiles_encoded", sum(encoded_images), 0)
    artifact.check_equal("warm/cache_entry_rewritten", process_list.stat().st_mtime_ns != STAMP_NS, False)
    artifact.assert_passed()


def test_an_extraction_without_resume_tiles_every_slide_again(
    tmp_path, encoder_name, encoded_images, opened_files, new_artifact
):
    """The same three runs with ``resume`` off: the second run tiles every slide again,
    and the third is a full cache hit."""
    artifact = new_artifact("tiling_cache_rerun_added_slide")
    first, images = _cohort(tmp_path)
    cache_root = tmp_path / "cache"

    _extract(first, tmp_path, encoder_name, resume=False)
    opened_files.clear()
    _extract(images, tmp_path, encoder_name, resume=False)
    artifact.check_equal("added/slides_read", _slides_read(opened_files, images), sorted(images.sample_ids))
    artifact.check_equal("added/cached_coordinates", _cached_coordinates(cache_root), len(images))

    opened_files.clear()
    encoded_images.clear()
    _extract(images, tmp_path, encoder_name, resume=False)
    artifact.check_equal("warm/slides_read", _slides_read(opened_files, images), [])
    artifact.check_equal("warm/tiles_encoded", sum(encoded_images), 0)
    artifact.assert_passed()
