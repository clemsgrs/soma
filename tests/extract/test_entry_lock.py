"""The lock a launch holds while it writes a cache entry, seen from one process.

Each entry's lock file (``entry.lock``) sits next to its ``cache_metadata.json``. Two
launches that meet on an entry are in ``tests/e2e/test_concurrent_launches.py``; these
scenarios check what one launch sees: a file system that refuses the lock, an entry
directory that holds the lock file only, and an entry extracted again from scratch.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import shutil
from pathlib import Path

import pytest
import torch
from slide2vec import ExecutionOptions
from slide2vec.encoders.registry import encoder_registry

import soma
from soma.config import CacheOptions
from soma.data import ImageManifest
from soma.extract.cache import CACHE_METADATA_NAME, ENTRY_LOCK_NAME, FEATURE_IDENTITY_METADATA_KEY
from soma.testing import synthetic_cohort
from tests.extraction_configs import extraction, tissue_masks


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)


@pytest.fixture
def encoded(monkeypatch) -> list[int]:
    """The size of each batch of tiles the ``fake`` encoder encodes."""
    seen: list[int] = []
    fake = encoder_registry.require("fake")
    original = fake.encode_tiles

    def counting(self, batch):
        seen.append(int(batch.shape[0]))
        return original(self, batch)

    monkeypatch.setattr(fake, "encode_tiles", counting)
    return seen


@pytest.fixture(scope="module")
def images(tmp_path_factory) -> ImageManifest:
    records, _ = synthetic_cohort(tmp_path_factory.mktemp("cohort"), n=4)
    return ImageManifest.from_csv(records)


def _options(root: Path) -> dict:
    """``soma.extract`` over whole slides on the CPU, in 32 px tiles, one batch per slide."""
    return {
        "encoder": "fake",
        "extraction": extraction(
            0.5, 32, method="otsu", seg_downsample=16, masks=tissue_masks(0.5), tiling_fields={"backend": "openslide"}
        ),
        "execution": ExecutionOptions(
            num_gpus=1, num_workers_per_gpu=0, num_preprocessing_workers=0, precision="fp32", batch_size=256
        ),
        "cache": CacheOptions(root_dir=root / "cache"),
        "output_dir": root / "out",
    }


def _entry(root: Path, kind: str) -> Path:
    (entry,) = (root / "cache" / kind).iterdir()
    return entry


def _keep_only_the_lock(entry: Path) -> None:
    for path in entry.iterdir():
        if path.name == ENTRY_LOCK_NAME:
            continue
        shutil.rmtree(path) if path.is_dir() else path.unlink()


def test_a_file_system_that_refuses_locks_gives_a_warning_and_extracts_without_them(
    tmp_path, images, encoded, monkeypatch, caplog
):
    def refuse(fd, operation):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", refuse)
    with caplog.at_level("WARNING", logger="soma"):
        source = soma.extract(images, **_options(tmp_path))
        again = soma.extract(images, **_options(tmp_path))

    refused = [r.getMessage() for r in caplog.records if "going on without the lock" in r.getMessage()]
    assert [message.split()[3] for message in refused] == [
        str(_entry(tmp_path, "tiling") / ENTRY_LOCK_NAME),
        str(_entry(tmp_path, "tile") / ENTRY_LOCK_NAME),
    ]
    assert all("No locks available" in message for message in refused)
    assert sorted(source.sample_ids) == sorted(again.sample_ids) == ["slide00", "slide01", "slide02", "slide03"]
    # The second launch was a cache hit: it took no lock, so it logged no more warnings.
    assert len(encoded) == 4


def test_an_entry_directory_that_holds_only_its_lock_file_is_no_entry(tmp_path, images, encoded):
    soma.extract(images, **_options(tmp_path))
    tile_entry, tiling_entry = _entry(tmp_path, "tile"), _entry(tmp_path, "tiling")
    _keep_only_the_lock(tile_entry)

    # Adoption ties existing entries only: the tile entry is not one.
    assert soma.extract.adopt_tilings(images, **_options(tmp_path)) == ()
    assert [path.name for path in tile_entry.iterdir()] == [ENTRY_LOCK_NAME]

    _keep_only_the_lock(tiling_entry)
    source = soma.extract(images, **_options(tmp_path))

    assert sorted(source.sample_ids) == ["slide00", "slide01", "slide02", "slide03"]
    assert len(encoded) == 8
    assert (tiling_entry / CACHE_METADATA_NAME).is_file() and (tile_entry / CACHE_METADATA_NAME).is_file()


def test_an_entry_extracted_again_from_scratch_keeps_the_lock_file_its_waiters_hold(tmp_path, images, encoded):
    """An entry that records no feature identity is extracted again from scratch. Its lock
    file stays: a launch waiting on it holds that file open, and must still shut out any
    launch that comes later."""
    soma.extract(images, **_options(tmp_path))
    entry = _entry(tmp_path, "tile")
    metadata = json.loads((entry / CACHE_METADATA_NAME).read_text())
    del metadata[FEATURE_IDENTITY_METADATA_KEY]
    (entry / CACHE_METADATA_NAME).write_text(json.dumps(metadata))
    held = os.open(entry / ENTRY_LOCK_NAME, os.O_RDONLY)
    try:
        soma.extract(images, **_options(tmp_path))
        assert os.path.samestat(os.fstat(held), os.stat(entry / ENTRY_LOCK_NAME))
    finally:
        os.close(held)
    assert len(encoded) == 8
