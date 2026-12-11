"""Independent launches started side by side on one cold cache root, each in a process of
its own: a launch that finds an entry another launch is writing waits for it, then reuses
what that launch wrote."""

from __future__ import annotations

import re
import socket
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from hs2p import FilterConfig
from slide2vec import DenseOptions, ExecutionOptions

import soma
from soma.config import CacheOptions
from soma.data import ImageManifest
from soma.extract.cache import ENTRY_LOCK_NAME
from soma.testing import synthetic_cohort
from tests.e2e.harness import CPU_EXECUTION
from tests.e2e.launches import TWIN_ENCODER, Launch, Pause, start_launch
from tests.e2e.synthetic import SPACING_UM, make_dense_dataset, make_tile_cv_splits, make_tile_dataset
from tests.extraction_configs import extraction, tissue_masks
from tests.pipeline.spawn_pipelines import tile_cv_config

TILE_PX = 32
SAMPLES = ["slide00", "slide01", "slide02", "slide03"]


@pytest.fixture
def launches():
    """Start launches; kill any still running when the scenario ends."""
    started: list[Launch] = []

    def start(*args, **kwargs) -> Launch:
        launch = start_launch(*args, **kwargs)
        started.append(launch)
        return launch

    yield start
    for launch in started:
        if launch.process.is_alive():
            launch.kill()


def _slides(root: Path, n: int = 4) -> Path:
    records, _splits = synthetic_cohort(root / "cohort", n=n)
    return records


def _slide_extraction(records: Path, cache_root: Path, output_dir: Path, encoder: str = "fake") -> dict:
    """``soma.extract``'s arguments over whole slides: 32 px tiles, one batch per slide."""
    return {
        "images": str(records),
        "encoder": encoder,
        "cache": CacheOptions(enabled=True, root_dir=cache_root),
        "extraction": extraction(
            SPACING_UM,
            TILE_PX,
            method="otsu",
            seg_downsample=16,
            masks=tissue_masks(0.5),
            tiling_fields={"backend": "openslide"},
            filter=FilterConfig(ref_tile_size=TILE_PX, a_t=1),
        ),
        "execution": ExecutionOptions(**{**CPU_EXECUTION, "batch_size": 256}),
        "output_dir": output_dir,
    }


def _check_waiting_line(artifact, name: str, line: str, *, entry: Path, holder: Launch, started: datetime) -> None:
    """The waiter's line names the entry, and the holder's host, process id and start time."""
    (since,) = re.findall(r"since (\S+?)\)?\.?$", line) or (None,)
    artifact.check_equal(f"{name}/names_the_entry", str(entry) in line, True)
    artifact.check_equal(f"{name}/names_the_holder_host", socket.gethostname() in line, True)
    artifact.check_equal(f"{name}/names_the_holder_process", f"process {holder.pid}" in line, True)
    artifact.check_equal(
        f"{name}/names_the_holder_start_time",
        since is not None and started <= datetime.fromisoformat(since) <= datetime.now().astimezone(),
        True,
    )


def _logged(launch: Launch, text: str) -> bool:
    return any(text in line for line in launch.log())


def test_a_launch_that_finds_a_tile_entry_being_written_waits_then_reuses_it(tmp_path, launches, new_artifact):
    """The holder pauses on its first encoder call, holding the tile entry. The waiter
    tiles nothing (the holder has tiled), logs that it waits for the entry, and once the
    holder is done it reuses the entry: it encodes nothing."""
    artifact = new_artifact("concurrent_tile_entry")
    records = _slides(tmp_path)
    started = datetime.now().astimezone().replace(microsecond=0)
    holder = launches(
        "holder", tmp_path, extract=_slide_extraction(records, tmp_path / "cache", tmp_path / "a"), pause=Pause("encoding")
    )
    holder.wait_paused()
    waiter = launches("waiter", tmp_path, extract=_slide_extraction(records, tmp_path / "cache", tmp_path / "b"))
    line = waiter.wait_logged("Waiting for")
    holder.resume()
    held, waited = holder.join(), waiter.join()

    (entry,) = (tmp_path / "cache" / "tile").iterdir()
    artifact.check_equal("waiter/waits_for_the_tile_entry", line.split(" cache entry ")[0], "INFO soma.lock: Waiting for the tile")
    _check_waiting_line(artifact, "waiter/waiting_line", line, entry=entry, holder=holder, started=started)
    artifact.check_equal("waiter/got_the_entry", _logged(waiter, f"Got the tile cache entry {entry}."), True)
    artifact.check_equal("holder/batches_encoded", len(held["encoded"]), 4)
    artifact.check_equal("waiter/batches_encoded", len(waited["encoded"]), 0)
    artifact.check_equal("waiter/phases", waited["phases"], ["checking_cache", "finished"])
    artifact.check_equal("waiter/samples", waited["samples"], SAMPLES)
    artifact.assert_passed()


def test_a_launch_that_finds_a_tiling_entry_being_written_waits_then_reuses_it(tmp_path, launches, new_artifact):
    """The holder pauses as its tiling starts, holding the tiling entry. The waiter logs
    that it waits for that entry; once the holder is done, it tiles nothing. Either launch
    may then win the tile entry, so only the total encoded is fixed: the four slides once."""
    artifact = new_artifact("concurrent_tiling_entry")
    records = _slides(tmp_path)
    started = datetime.now().astimezone().replace(microsecond=0)
    holder = launches(
        "holder", tmp_path, extract=_slide_extraction(records, tmp_path / "cache", tmp_path / "a"), pause=Pause("tiling")
    )
    holder.wait_paused()
    waiter = launches("waiter", tmp_path, extract=_slide_extraction(records, tmp_path / "cache", tmp_path / "b"))
    line = waiter.wait_logged("Waiting for the tiling cache entry")
    holder.resume()
    held, waited = holder.join(), waiter.join()

    (entry,) = (tmp_path / "cache" / "tiling").iterdir()
    _check_waiting_line(artifact, "waiter/waiting_line", line, entry=entry, holder=holder, started=started)
    artifact.check_equal("holder/tiled", "tiling" in held["phases"], True)
    artifact.check_equal("waiter/tiled", "tiling" in waited["phases"], False)
    artifact.check_equal("launches/batches_encoded", len(held["encoded"]) + len(waited["encoded"]), 4)
    artifact.assert_passed()


def test_a_launch_that_finds_a_dense_entry_being_written_waits_then_reuses_it(tmp_path, launches, new_artifact):
    """Dense grids over pre-cropped images: the holder pauses on its first encoder call,
    holding the dense entry; the waiter waits for it, then encodes nothing."""
    artifact = new_artifact("concurrent_dense_entry")
    dataset_csv, _splits = make_dense_dataset(tmp_path / "data", "segmentation", n=4)

    def dense_extraction(output_dir: Path) -> dict:
        return {
            "images": str(dataset_csv),
            "encoder": "fake",
            "unit": "tile",
            "dense": DenseOptions(spacing_um=SPACING_UM, target_size=96),
            "cache": CacheOptions(enabled=True, root_dir=tmp_path / "cache"),
            "execution": ExecutionOptions(**{**CPU_EXECUTION, "batch_size": 256}),
            "output_dir": output_dir,
        }

    started = datetime.now().astimezone().replace(microsecond=0)
    holder = launches("holder", tmp_path, extract=dense_extraction(tmp_path / "a"), pause=Pause("encoding"))
    holder.wait_paused()
    waiter = launches("waiter", tmp_path, extract=dense_extraction(tmp_path / "b"))
    line = waiter.wait_logged("Waiting for the dense_image cache entry")
    holder.resume()
    held, waited = holder.join(), waiter.join()

    (entry,) = (tmp_path / "cache" / "dense_image").iterdir()
    _check_waiting_line(artifact, "waiter/waiting_line", line, entry=entry, holder=holder, started=started)
    artifact.check_equal("holder/images_encoded", sum(held["encoded"]), 4)
    artifact.check_equal("waiter/batches_encoded", len(waited["encoded"]), 0)
    artifact.check_equal("waiter/phases", waited["phases"], ["checking_cache", "finished"])
    artifact.assert_passed()


def test_a_launch_whose_holder_is_killed_extracts_only_the_slides_the_holder_left(tmp_path, launches, new_artifact):
    """The holder pauses on its second encoder call (one batch per slide), so the first
    slide is extracted. The waiter waits for the tile entry; the holder is killed there.
    The system releases its lock, so the waiter gets it and encodes the three other slides
    only."""
    artifact = new_artifact("concurrent_killed_holder")
    records = _slides(tmp_path)
    holder = launches(
        "holder",
        tmp_path,
        extract=_slide_extraction(records, tmp_path / "cache", tmp_path / "a"),
        pause=Pause("encoding", nth=2),
    )
    holder.wait_paused()
    waiter = launches("waiter", tmp_path, extract=_slide_extraction(records, tmp_path / "cache", tmp_path / "b"))
    waiter.wait_logged("Waiting for the tile cache entry")
    holder.kill()
    waited = waiter.join()

    artifact.check_equal("holder/killed", holder.process.exitcode != 0, True)
    artifact.check_equal("waiter/got_the_entry", _logged(waiter, "Got the tile cache entry"), True)
    artifact.check_equal("waiter/batches_encoded", len(waited["encoded"]), 3)
    artifact.check_equal("waiter/samples", waited["samples"], SAMPLES)
    artifact.assert_passed()


def test_a_launch_whose_slides_are_cached_creates_and_takes_no_lock(tmp_path, launches, new_artifact):
    """Four slides are extracted, and their entries' lock files deleted. Extracting them
    again creates no lock file. Then the holder extracts the four and two more slides, and
    pauses on its first encoder call, holding the tile entry: a launch over the four
    cached slides ends meanwhile, without waiting and without encoding."""
    artifact = new_artifact("concurrent_cached_slides_take_no_lock")
    records = _slides(tmp_path, n=6)
    cached = tmp_path / "cached.csv"
    pd.read_csv(records).head(4).to_csv(cached, index=False)
    cache_root = tmp_path / "cache"

    def extract_here(output_dir: Path) -> None:
        arguments = _slide_extraction(cached, cache_root, output_dir)
        soma.extract(ImageManifest.from_csv(arguments.pop("images")), **arguments)

    extract_here(tmp_path / "cold")
    locks = sorted(cache_root.rglob(ENTRY_LOCK_NAME))
    artifact.check_equal("cold/entries_locked", [lock.parent.parent.name for lock in locks], ["tile", "tiling"])
    for lock in locks:
        lock.unlink()
    extract_here(tmp_path / "warm")
    artifact.check_equal("warm/lock_files_created", len(list(cache_root.rglob(ENTRY_LOCK_NAME))), 0)

    holder = launches(
        "holder", tmp_path, extract=_slide_extraction(records, cache_root, tmp_path / "a"), pause=Pause("encoding")
    )
    holder.wait_paused()
    reader = launches("reader", tmp_path, extract=_slide_extraction(cached, cache_root, tmp_path / "b"))
    read = reader.join()
    artifact.check_equal("reader/ended_while_the_holder_holds_the_entry", holder.process.is_alive(), True)
    holder.resume()
    held = holder.join()

    artifact.check_equal("reader/waited", _logged(reader, "Waiting for"), False)
    artifact.check_equal("reader/batches_encoded", len(read["encoded"]), 0)
    artifact.check_equal("reader/phases", read["phases"], ["checking_cache", "finished"])
    artifact.check_equal("holder/batches_encoded", len(held["encoded"]), 2)
    artifact.assert_passed()


def test_two_launches_with_different_encoders_tile_once_and_extract_side_by_side(tmp_path, launches, new_artifact):
    """The holder (``fake``) tiles the slides, then pauses on its first encoder call,
    holding its tile entry. A launch with another encoder over the same slides reuses that
    tiling and extracts its own features while the holder is paused."""
    artifact = new_artifact("concurrent_different_encoders")
    records = _slides(tmp_path)
    cache_root = tmp_path / "cache"
    holder = launches(
        "holder", tmp_path, extract=_slide_extraction(records, cache_root, tmp_path / "a"), pause=Pause("encoding")
    )
    holder.wait_paused()
    twin = launches(
        "twin", tmp_path, extract=_slide_extraction(records, cache_root, tmp_path / "b", encoder=TWIN_ENCODER)
    )
    twinned = twin.join()
    artifact.check_equal("twin/ended_while_the_holder_holds_its_entry", holder.process.is_alive(), True)
    holder.resume()
    held = holder.join()

    artifact.check_equal("cache/tiling_entries", len(list((cache_root / "tiling").iterdir())), 1)
    artifact.check_equal("cache/tile_entries", len(list((cache_root / "tile").iterdir())), 2)
    artifact.check_equal("holder/tiled", "tiling" in held["phases"], True)
    artifact.check_equal("twin/tiled", "tiling" in twinned["phases"], False)
    artifact.check_equal("twin/waited", _logged(twin, "Waiting for"), False)
    artifact.check_equal("holder/batches_encoded", len(held["encoded"]), 4)
    artifact.check_equal("twin/batches_encoded", len(twinned["encoded"]), 4)
    artifact.assert_passed()


def test_two_fold_launches_of_one_run_prepare_its_directory_in_turn(tmp_path, launches, new_artifact):
    """Two launches of one ``run.run_id``, with ``run.folds: [0]`` and ``[1]``, extract
    into the same run directory. The first pauses on its first encoder call while it
    prepares the run directory; the second waits for that directory, not for the cache
    entry, and then reuses the features."""
    artifact = new_artifact("concurrent_fold_launches")
    dataset_csv, _splits_csv = make_tile_dataset(tmp_path / "tiles", n=16)
    cv_csv = make_tile_cv_splits(dataset_csv, 3)
    configs = {}
    for fold in (0, 1):
        config = tile_cv_config(dataset_csv, cv_csv, tmp_path / "out", run_id="shared", folds=(fold,))
        configs[fold] = tmp_path / f"fold{fold}.yaml"
        config.to_yaml(configs[fold])

    started = datetime.now().astimezone().replace(microsecond=0)
    first = launches("first", tmp_path, pipeline={"config": configs[0]}, pause=Pause("encoding"))
    first.wait_paused()
    second = launches("second", tmp_path, pipeline={"config": configs[1]})
    line = second.wait_logged("Waiting for")
    first.resume()
    firsts, seconds = first.join(), second.join()

    (run_dir,) = (tmp_path / "out").glob("**/runs/shared")
    artifact.check_equal(
        "second/waits_for_the_run_directory", f"Waiting for the preparation of the run directory {run_dir}," in line, True
    )
    _check_waiting_line(artifact, "second/waiting_line", line, entry=run_dir, holder=first, started=started)
    artifact.check_equal("first/encoded", len(firsts["encoded"]) > 0, True)
    artifact.check_equal("second/batches_encoded", len(seconds["encoded"]), 0)
    artifact.check_equal("run/fold_0_trained", (run_dir / "fold_0" / "metrics.json").is_file(), True)
    artifact.check_equal("run/fold_1_trained", (run_dir / "fold_1" / "metrics.json").is_file(), True)
    artifact.check_equal("run/prepare_lock_kept", (run_dir / ".fold_prepare.lock").is_file(), True)
    artifact.assert_passed()
