"""A feature cache entry shared by several datasets describes every slide it holds.

Feature cache keys ignore the dataset, so datasets extracted with the same settings fill
one entry. The entry's own ``process_list.csv`` is what ``CachedSetSource(<entry dir>)``
and any check of the entry read: a slide whose features the entry holds must be listed
``success`` there, whichever dataset extracted it (issue #766).

A dataset that gives one of the entry's sample ids another image extracts that sample
again, over the features the entry holds. Until the new features are committed, nothing
may vouch for what is on disk under that id: if the extraction fails, the next run of
the first dataset extracts the sample again instead of reusing it (issue #768).

An output directory can be shared too: a cached extraction into one where an extraction
without the cache wrote its features serves the cache entry's features, not the ones
left there (issue #806).

These scenarios run real tiling and extraction of synthetic slides with the weight-free
``fake`` encoders.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
from slide2vec import ExecutionOptions
from slide2vec.encoders.base import PatientEncoder
from slide2vec.encoders.registry import encoder_registry

import soma
from soma.config import CacheOptions
from soma.data import CachedSetSource, ImageManifest
from soma.testing import synthetic_cohort
from tests.extraction_configs import extraction

SLIDES = ("slide00", "slide01", "slide02", "slide03")
#: Every synthetic slide has 144 tiles, so one batch holds one slide.
BATCH_SIZE = 256
#: The encoder whose extraction fills each cache kind.
ENCODERS = {"tile": "fake", "hierarchical": "fake", "slide": "fake-slide", "patient": "fake-patient"}


class _FakePatientEncoder(PatientEncoder):
    """``fake-patient``: a patient's embedding is the mean of its slides' ``fake-slide`` ones."""

    def __init__(self, **kwargs) -> None:
        self._device = torch.device("cpu")

    @property
    def encode_dim(self) -> int:
        return 3

    @property
    def device(self) -> torch.device:
        return self._device

    def to(self, device):
        self._device = torch.device(device)
        return self

    def encode_slide(self, tile_features, coordinates=None, *, tile_size_lv0=None):
        return tile_features.float().mean(dim=0)

    def encode_patient(self, slide_embeddings):
        return slide_embeddings.float().mean(dim=0)


if ENCODERS["patient"] not in encoder_registry:
    encoder_registry.register(
        ENCODERS["patient"],
        _FakePatientEncoder,
        metadata={
            "level": "patient",
            "tile_encoder": ENCODERS["tile"],
            "tile_encoder_output_variant": "default",
            "output_variants": {"default": {"encode_dim": 3}},
            "default_output_variant": "default",
            "supported_spacing_um": [0.5],
            "default_spacing_um": 0.5,
            "precision": "fp32",
            "source": "",
        },
    )


@pytest.fixture(scope="module")
def cohort(tmp_path_factory) -> pd.DataFrame:
    records, _ = synthetic_cohort(tmp_path_factory.mktemp("cohort"), n=len(SLIDES))
    return pd.read_csv(records)


def _dataset(
    cohort: pd.DataFrame, root: Path, name: str, sample_ids, images: dict[str, str] | None = None
) -> ImageManifest:
    """The cohort's ``sample_ids``; ``images`` gives a sample another slide's image."""
    rows = cohort[cohort["sample_id"].isin(sample_ids)].copy()
    image_path = dict(zip(cohort["sample_id"], cohort["image_path"]))
    for sample_id, other in (images or {}).items():
        rows.loc[rows["sample_id"] == sample_id, "image_path"] = image_path[other]
    path = root / f"{name}.csv"
    rows.to_csv(path, index=False)
    return ImageManifest.from_csv(path)


def _extract(
    dataset: ImageManifest, root: Path, run: str, kind: str = "tile", on_progress=None, cache: bool = True
):
    """Extract ``kind`` features into the cache shared by every run under ``root``, or,
    without ``cache``, into the run's output directory alone."""
    return soma.extract(
        dataset,
        encoder=ENCODERS[kind],
        extraction=extraction(0.5, 32, region_tile_multiple=2 if kind == "hierarchical" else None),
        execution=ExecutionOptions(
            num_gpus=1, num_workers_per_gpu=0, num_preprocessing_workers=0, batch_size=BATCH_SIZE
        ),
        cache=CacheOptions(enabled=cache, root_dir=root / "cache"),
        output_dir=root / run,
        on_progress=on_progress,
    )


def _entry(root: Path, kind: str = "tile") -> Path:
    (entry,) = (root / "cache" / kind).iterdir()
    return entry


def _entry_statuses(root: Path, kind: str = "tile") -> dict[str, str]:
    process_list = pd.read_csv(_entry(root, kind) / "process_list.csv")
    return dict(zip(process_list["sample_id"], process_list["feature_status"]))


@pytest.mark.parametrize("kind", ["tile", "hierarchical"])
@pytest.mark.parametrize(
    "first, second",
    [
        pytest.param(SLIDES[:2], SLIDES[2:], id="different-slides"),
        pytest.param(SLIDES[:2], SLIDES[1:3], id="one-slide-in-both"),
    ],
)
def test_an_entry_shared_by_two_datasets_lists_every_slide_it_holds_as_success(
    tmp_path, cohort, first, second, kind
):
    _extract(_dataset(cohort, tmp_path, "first", first), tmp_path, "first", kind)
    _extract(_dataset(cohort, tmp_path, "second", second), tmp_path, "second", kind)

    held = sorted({*first, *second})
    assert _entry_statuses(tmp_path, kind) == {sample_id: "success" for sample_id in held}
    assert sorted(CachedSetSource(_entry(tmp_path, kind)).sample_ids) == held


@pytest.mark.parametrize("encoded_slides", [0, 1], ids=["fails-at-first-slide", "fails-at-second-slide"])
def test_after_a_failed_run_the_entry_lists_every_slide_it_holds_and_the_rerun_all(
    tmp_path, cohort, monkeypatch, encoded_slides
):
    _extract(_dataset(cohort, tmp_path, "first", SLIDES[:2]), tmp_path, "first")
    second = _dataset(cohort, tmp_path, "second", SLIDES[2:])
    encoder = encoder_registry.require("fake")
    encode = encoder.encode_tiles
    batches = 0

    def fail_later(self, batch):
        nonlocal batches
        batches += 1
        if batches > encoded_slides:
            raise RuntimeError("interrupted")
        return encode(self, batch)

    with monkeypatch.context() as patch:
        patch.setattr(encoder, "encode_tiles", fail_later)
        with pytest.raises(Exception, match="interrupted"):
            _extract(second, tmp_path, "second")

    # slide2vec embeds the slides in its own order: read which ones the failed run wrote.
    held = sorted(path.stem for path in (_entry(tmp_path) / "tile_embeddings").glob("*.pt"))
    assert len(held) == 2 + encoded_slides and set(SLIDES[:2]) <= set(held)
    assert _entry_statuses(tmp_path) == {sample_id: "success" for sample_id in held}
    assert sorted(CachedSetSource(_entry(tmp_path)).sample_ids) == held

    _extract(second, tmp_path, "second")

    assert _entry_statuses(tmp_path) == {sample_id: "success" for sample_id in SLIDES}
    assert sorted(CachedSetSource(_entry(tmp_path)).sample_ids) == list(SLIDES)


def _interrupted(*args, **kwargs):
    raise RuntimeError("interrupted")


def _interrupt_while_encoding(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(encoder_registry.require("fake"), "encode_tiles", _interrupted)


def _interrupt_before_the_commit(patch: pytest.MonkeyPatch) -> None:
    # slide2vec has written the sample's features; soma has not signed them yet.
    patch.setattr("soma.extract.extractor.record_sample_identity_signatures", _interrupted)


@pytest.mark.parametrize("kind", ["tile", "hierarchical"])
@pytest.mark.parametrize(
    "interrupt",
    [_interrupt_while_encoding, _interrupt_before_the_commit],
    ids=["while-encoding", "before-the-commit"],
)
def test_a_sample_another_dataset_failed_to_re_extract_is_listed_tbp_and_extracted_again(
    tmp_path, cohort, kind, interrupt
):
    first = _dataset(cohort, tmp_path, "first", SLIDES[:2])
    extracted = _extract(first, tmp_path, "first", kind).load("slide01").clone()
    # The second dataset names slide02's image slide01, and fails while extracting it.
    second = _dataset(cohort, tmp_path, "second", SLIDES[:2], images={"slide01": "slide02"})
    with pytest.MonkeyPatch.context() as patch:
        interrupt(patch)
        with pytest.raises(RuntimeError, match="interrupted"):
            _extract(second, tmp_path, "second", kind)

    assert _entry_statuses(tmp_path, kind) == {"slide00": "success", "slide01": "tbp"}

    snapshots = []
    rerun = _extract(first, tmp_path, "first", kind, on_progress=snapshots.append)

    # slide01 is extracted again, from its own image.
    assert snapshots[-1].samples_cached == 1
    assert torch.equal(rerun.load("slide01"), extracted)


@pytest.mark.parametrize(
    "kind, left_by",
    [
        pytest.param("tile", "tile", id="tile"),
        pytest.param("hierarchical", "hierarchical", id="hierarchical"),
        pytest.param("slide", "slide", id="slide"),
        # An uncached extraction of a patient encoder writes no patient features: the slide
        # encoder's, under the slide ids, are what one leaves in a patient extraction's way.
        pytest.param("patient", "slide", id="patient-over-slide-features"),
    ],
)
@pytest.mark.parametrize("entry", ["filled-by-the-call", "already-held"])
def test_a_cached_extraction_serves_the_cache_entry_over_what_an_uncached_one_left_in_its_output_dir(
    tmp_path, cohort, kind, left_by, entry
):
    """An extraction without the cache wrote other slides' features under the same sample
    ids into ``out``. The cached extraction into ``out``, and any source opened on its
    feature directory afterwards, serve the features the same call serves from a fresh
    output directory: the cache entry's."""
    slides = _dataset(cohort, tmp_path, "slides", SLIDES[:2])
    other_slides = _dataset(
        cohort, tmp_path, "other", SLIDES[:2], images={"slide00": "slide02", "slide01": "slide03"}
    )
    if entry == "already-held":
        fresh = _extract(slides, tmp_path, "fresh", kind)
    uncached = _extract(other_slides, tmp_path, "out", left_by, cache=False)
    left = {sample_id: uncached.load(sample_id).clone() for sample_id in uncached.sample_ids}
    assert left

    served = _extract(slides, tmp_path, "out", kind)

    if entry == "filled-by-the-call":
        fresh = _extract(slides, tmp_path, "fresh", kind)
    expected = {sample_id: fresh.load(sample_id) for sample_id in fresh.sample_ids}
    assert not any(
        torch.equal(left[sample_id], features) for sample_id, features in expected.items() if sample_id in left
    )
    for source in (served, CachedSetSource(tmp_path / "out" / "features")):
        assert sorted(source.sample_ids) == sorted(expected)
        for sample_id, features in expected.items():
            assert torch.equal(source.load(sample_id), features), sample_id


def test_a_cached_extraction_unlinks_a_symlinked_payload_dir_and_keeps_what_it_points_to(tmp_path, cohort):
    """The ``tile_embeddings/`` an uncached extraction wrote into ``out`` was moved and
    linked back. The cached extraction into ``out`` removes the link, not the files behind
    it, and serves the cache entry's features."""
    slides = _dataset(cohort, tmp_path, "slides", SLIDES[:2])
    other_slides = _dataset(
        cohort, tmp_path, "other", SLIDES[:2], images={"slide00": "slide02", "slide01": "slide03"}
    )
    _extract(other_slides, tmp_path, "out", cache=False)
    payload_dir = tmp_path / "out" / "features" / "tile_embeddings"
    moved = tmp_path / "moved"
    payload_dir.rename(moved)
    payload_dir.symlink_to(moved, target_is_directory=True)
    kept = sorted(path.name for path in moved.iterdir())
    assert kept

    served = _extract(slides, tmp_path, "out")

    fresh = _extract(slides, tmp_path, "fresh")
    for source in (served, CachedSetSource(tmp_path / "out" / "features")):
        assert sorted(source.sample_ids) == sorted(fresh.sample_ids)
        for sample_id in fresh.sample_ids:
            assert torch.equal(source.load(sample_id), fresh.load(sample_id)), sample_id
    assert sorted(path.name for path in moved.iterdir()) == kept


def _fail_after_the_first_call(patch: pytest.MonkeyPatch, encoder: str, method: str) -> None:
    cls = encoder_registry.require(encoder)
    original = getattr(cls, method)
    calls = 0

    def fail_later(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("interrupted")
        return original(self, *args, **kwargs)

    patch.setattr(cls, method, fail_later)


@pytest.mark.parametrize("kind, encode", [("slide", "encode_slide"), ("patient", "encode_patient")])
def test_samples_another_dataset_failed_to_aggregate_are_aggregated_again(
    tmp_path, cohort, kind, encode
):
    first = _dataset(cohort, tmp_path, "first", SLIDES[:2])
    source = _extract(first, tmp_path, "first", kind)
    extracted = {sample_id: source.load(sample_id).clone() for sample_id in source.sample_ids}
    # The second dataset swaps the two slides' images. Its aggregation fails at the second
    # embedding, after slide2vec wrote the first one over the first dataset's.
    swapped = _dataset(
        cohort, tmp_path, "second", SLIDES[:2], images={"slide00": "slide01", "slide01": "slide00"}
    )
    with pytest.MonkeyPatch.context() as patch:
        _fail_after_the_first_call(patch, ENCODERS[kind], encode)
        with pytest.raises(RuntimeError, match="interrupted"):
            _extract(swapped, tmp_path, "second", kind)

    snapshots = []
    rerun = _extract(first, tmp_path, "first", kind, on_progress=snapshots.append)

    # Every embedding is aggregated again, from the first dataset's slides.
    assert snapshots[-1].samples_cached == 0
    assert sorted(rerun.sample_ids) == sorted(extracted)
    for sample_id, features in extracted.items():
        assert torch.equal(rerun.load(sample_id), features), sample_id
