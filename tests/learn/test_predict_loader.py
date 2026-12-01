"""``soma.learn.predict_loader``: one loader over the samples to predict, with no fold
and no targets. Its batches are the fold loaders' batches of :func:`soma.learn.loaders`,
without the targets; that ``soma.predict`` over it gives a fold's own predictions is
the ``verbs_journey`` scenario (``tests/e2e/test_evaluate.py``)."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest
import torch

from soma.data import Cohort, GridGeometry, SampleRecord, from_arrays
from soma.learn import loaders, predict_loader
from soma.models.heads.classification import BinaryClassificationHead
from soma.models.heads.segmentation import SegmentationHead

D = 4
IDS = [f"s{i}" for i in range(8)]
SPLITS = ["train"] * 3 + ["tune"] * 2 + ["test"] * 3


def _features(rank: int, index: int, generator: torch.Generator) -> torch.Tensor:
    # Bags of different lengths, so the batches are padded.
    size = 2 + index % 3
    shape = {1: (D,), 2: (size, D), 3: (size, 3, D)}[rank]
    return torch.randn(*shape, generator=generator)


def _cohort_and_source(rank: int):
    frame = pd.DataFrame({"sample_id": IDS, "label": [0, 1] * 4})
    splits = pd.DataFrame({"sample_id": IDS, "split": SPLITS})
    cohort = Cohort.from_frames(frame, splits, targets=["label"])
    generator = torch.Generator().manual_seed(rank)
    source = from_arrays({sid: _features(rank, i, generator) for i, sid in enumerate(IDS)})
    return cohort, source


def _head() -> BinaryClassificationHead:
    return BinaryClassificationHead(input_dim=D, num_classes=2, label_map={0: 0, 1: 1})


def _same(left, right) -> bool:
    if torch.is_tensor(left):
        return torch.is_tensor(right) and left.dtype == right.dtype and torch.equal(left, right)
    return left == right


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_its_batches_are_the_fold_test_loader_batches_without_the_targets(rank: int):
    cohort, source = _cohort_and_source(rank)
    head = _head()
    test_records = [cohort.record(sid) for sid in cohort.folds[0].tests["test"]]

    expected = list(loaders(source, cohort, head=head, batch_size=2).tests["test"])
    batches = list(predict_loader(source, test_records, head=head, batch_size=2))

    assert len(batches) == len(expected) == 2
    for batch, fold_batch in zip(batches, expected):
        assert type(batch) is type(fold_batch)
        assert fold_batch.targets and batch.targets == {}
        for field in dataclasses.fields(fold_batch):
            if field.name != "targets":
                assert _same(getattr(batch, field.name), getattr(fold_batch, field.name)), field.name


def test_it_reads_no_target_and_needs_no_split(monkeypatch):
    _, source = _cohort_and_source(2)
    head = _head()

    def no_target(record):
        raise AssertionError(f"extract_targets was called for {record.sample_id}")

    monkeypatch.setattr(head, "extract_targets", no_target)
    order = IDS[::-1]
    without_splits = Cohort([SampleRecord(sid) for sid in order], [])
    frame = pd.DataFrame({"sample_id": order})

    for records in (without_splits.records, frame):
        batches = list(predict_loader(source, records, head=head, batch_size=3))
        assert [sid for batch in batches for sid in batch.sample_ids] == order
        assert all(batch.targets == {} for batch in batches)


def test_a_patient_level_source_predicts_the_patients():
    generator = torch.Generator().manual_seed(0)
    source = from_arrays({pid: torch.randn(D, generator=generator) for pid in ("p0", "p1")})
    slides = [
        SampleRecord("s0", patient_id="p0"),
        SampleRecord("s1", patient_id="p0"),
        SampleRecord("s2", patient_id="p1"),
    ]

    with pytest.raises(ValueError, match=r"\['s0', 's1', 's2'\].*patient ids.*collapse"):
        predict_loader(source, slides, head=_head())

    patients = Cohort(slides, []).collapse("patient_id").records
    (batch,) = predict_loader(source, patients, head=_head(), batch_size=4)
    assert batch.sample_ids == ("p0", "p1")
    assert torch.equal(batch.features, torch.stack([source.load("p0"), source.load("p1")]))


def test_a_sample_the_source_does_not_serve_is_refused_by_name():
    _, source = _cohort_and_source(2)

    with pytest.raises(ValueError, match=r"1 sample\(s\).*\['ghost'\].*leave") as error:
        predict_loader(source, pd.DataFrame({"sample_id": ["s0", "ghost", "s1"]}), head=_head())
    assert "patient" not in str(error.value)


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (pd.DataFrame({"sample_id": ["s0", "s1", "s0"]}), r"[Dd]uplicate.*\['s0'\]"),
        ([SampleRecord("s0"), SampleRecord("s1"), SampleRecord("s0")], r"[Dd]uplicate.*\['s0'\]"),
        (pd.DataFrame({"sample_id": [1, "1"]}), r"Duplicate.*\['1'\]"),
        (pd.DataFrame({"slide": ["s0"]}), "sample_id"),
    ],
)
def test_records_must_name_each_sample_once(records, message):
    _, source = _cohort_and_source(2)

    with pytest.raises(ValueError, match=message):
        predict_loader(source, records, head=_head())


def test_records_with_an_unsafe_sample_id_are_refused():
    # The id can become a file name (SaveAttention writes <dir>/<sample_id>.npz), so a
    # hand-built record gets the frame's filename-safe check, even when the source serves it.
    source = from_arrays({"../x": torch.zeros(2, D)})

    with pytest.raises(ValueError, match="Unsafe sample_id"):
        predict_loader(source, [SampleRecord("../x")], head=_head())


def test_records_are_sample_records_or_a_frame():
    _, source = _cohort_and_source(2)

    with pytest.raises(TypeError, match="SampleRecord.*frame"):
        predict_loader(source, ["s0", "s1"], head=_head())


class _Grids:
    """A grid source: it declares geometry, not rank."""

    sample_ids = ["s0"]
    feature_dim = D

    def load(self, sample_id: str) -> torch.Tensor:
        return torch.zeros(D, 4, 4)

    def geometry(self, sample_id: str) -> GridGeometry:
        return GridGeometry.from_sizes(target_size=32, patch_size=8)

    def spacing(self, sample_id: str) -> float:
        return 0.5


def test_the_grid_shape_is_refused_with_a_pointer_to_predict_slides():
    _, source = _cohort_and_source(2)
    records = [SampleRecord("s0")]

    with pytest.raises(ValueError, match="grid source.*soma.predict_slides"):
        predict_loader(_Grids(), records, head=_head())

    grid_head = SegmentationHead(num_classes=2, geometry=GridGeometry.from_sizes(target_size=32, patch_size=8))
    with pytest.raises(ValueError, match="grid head.*soma.predict_slides"):
        predict_loader(source, records, head=grid_head)
