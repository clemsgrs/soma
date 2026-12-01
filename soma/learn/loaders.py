"""``loaders``: one fold's train / tune / test loaders over a source and a cohort.
``predict_loader``: one loader over the samples to predict, with no fold and no targets."""

from __future__ import annotations

import functools
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from soma.data import Cohort, SampleRecord, require_coverage
from soma.data.validation import ensure_filename_safe_id, validate_sample_ids
from soma.learn.bag_dataset import BagDataset, HierarchicalBagDataset
from soma.learn.collate import bag_collate_fn, hierarchical_bag_collate_fn
from soma.learn.sample_dataset import SampleDataset, sample_collate_fn

__all__ = ["Loaders", "loaders", "predict_loader"]

_BY_RANK = {
    1: (SampleDataset, sample_collate_fn),
    2: (BagDataset, bag_collate_fn),
    3: (HierarchicalBagDataset, hierarchical_bag_collate_fn),
}


@dataclass(frozen=True)
class Loaders:
    """One fold's loaders: ``train`` shuffles, ``tune`` and each of ``tests`` keep split order."""

    train: DataLoader
    tune: DataLoader | None
    tests: dict[str, DataLoader]


def _is_grid_source(source) -> bool:
    return not hasattr(source, "rank") and hasattr(source, "geometry")


def _set_loader_factory(
    source,
    *,
    target_fn: Callable[[SampleRecord], dict[str, Any]],
    target_dtypes: dict[str, torch.dtype],
    batch_size: int,
    num_workers: int,
    loader_kwargs: dict[str, Any],
) -> Callable[..., DataLoader]:
    """``make(records, shuffle=...)``: a loader over ``records`` with the dataset and the
    collate of the source's rank. :func:`loaders` and :func:`predict_loader` both build
    their loaders with it, so their batches are built the same way."""
    try:
        dataset_cls, collate = _BY_RANK[int(source.rank)]
    except (AttributeError, KeyError):
        raise ValueError(
            f"a set source declares rank 1, 2 or 3 (got {getattr(source, 'rank', None)!r}); "
            "a grid source declares geometry"
        ) from None
    collate_fn = functools.partial(collate, target_dtypes=target_dtypes)

    def make(records: Sequence[SampleRecord], *, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset_cls(list(records), source, target_fn),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn,
            **loader_kwargs,
        )

    return make


def loaders(
    source,
    cohort: Cohort,
    *,
    head: Any,
    fold: int = 0,
    batch_size: int = 1,
    num_workers: int = 0,
    targets=None,
    augment: Callable | None = None,
    preprocess: Callable | None = None,
    sampler=None,
    images=None,
    **loader_kwargs: Any,
) -> Loaders:
    """Build fold ``fold``'s loaders for :func:`soma.fit` and :func:`soma.predict`.

    The source picks the shape. A set source (it declares ``rank``) yields vectors,
    padded bags or hierarchical bags, with the targets ``head.extract_targets`` reads off
    the cohort's records. A grid source (it declares ``geometry``) yields
    :class:`~soma.learn.grid.GridBatch` es: cached feature grids from a
    :class:`~soma.data.GridSource`, or pixels from an :class:`~soma.data.ImageSource`
    for a model with an encoder stage. Every sample of the fold must be served by
    ``source``. ``tune`` is ``None`` when the fold has no tune split. To predict samples
    outside a fold, use :func:`predict_loader`.

    Grid-only arguments:
        targets: The :class:`~soma.data.TargetSource` serving each sample's label map or
            points; it must match the head's ``target_kind``. Required for the grid.
        augment: ``(pixels, target) -> (pixels, target)`` applied to the **train** split
            only (e.g. :class:`~soma.learn.SegmentationAugment`). Refused for cached grids.
            Point targets reach it in the pixel frame and return to level-0.
        preprocess: The encoder stage's itemwise CPU preprocessor
            (``FrozenEncoder.preprocessor()``), run after augmentation inside the loader
            workers. Without it the batch carries raw uint8 pixels and the stage
            preprocesses them itself.
        sampler: A batch sampler over the train split's indices (in split order), used
            as the train loader's ``batch_sampler`` (e.g. the ROI batch sampler).
        images: An :class:`~soma.data.ImageSource` whose uint8 pixels ride along with
            cached grids as an image-prior decoder's side input.

    Extra keyword arguments go to every ``DataLoader``.
    """
    if not 0 <= fold < cohort.num_folds:
        raise ValueError(f"fold {fold} out of range; the cohort has {cohort.num_folds} fold(s)")
    if _is_grid_source(source):
        from soma.learn.grid import grid_loaders

        split = cohort.folds[fold]
        return grid_loaders(
            source,
            head=head,
            train=split.train,
            tune=split.tune,
            tests=split.tests,
            batch_size=batch_size,
            num_workers=num_workers,
            targets=targets,
            augment=augment,
            preprocess=preprocess,
            sampler=sampler,
            images=images,
            loader_kwargs=loader_kwargs,
        )
    grid_only = {
        "targets": targets,
        "augment": augment,
        "preprocess": preprocess,
        "sampler": sampler,
        "images": images,
    }
    passed = sorted(name for name, value in grid_only.items() if value is not None)
    if passed:
        raise ValueError(f"{passed} apply to a grid source; a set source takes none of them")
    make = _set_loader_factory(
        source,
        target_fn=head.extract_targets,
        target_dtypes=head.target_dtypes,
        batch_size=batch_size,
        num_workers=num_workers,
        loader_kwargs=loader_kwargs,
    )
    split = cohort.folds[fold]
    require_coverage(source, split.all_sample_ids)

    def records(ids) -> list[SampleRecord]:
        return [cohort.record(sample_id) for sample_id in ids]

    return Loaders(
        train=make(records(split.train), shuffle=True),
        tune=make(records(split.tune), shuffle=False) if split.tune else None,
        tests={name: make(records(ids), shuffle=False) for name, ids in split.tests.items()},
    )


def _no_targets(record: SampleRecord) -> dict[str, Any]:
    """The targets a prediction reads: none."""
    return {}


def _records_to_predict(records: Sequence[SampleRecord] | pd.DataFrame) -> list[SampleRecord]:
    """``records`` as a list of :class:`~soma.data.SampleRecord`, each sample once."""
    if isinstance(records, pd.DataFrame):
        validate_sample_ids(records, what="records")
        patients = records["patient_id"] if "patient_id" in records.columns else [None] * len(records)
        listed = [
            SampleRecord(str(sample_id), patient_id=None if pd.isna(patient_id) else str(patient_id))
            for sample_id, patient_id in zip(records["sample_id"], patients)
        ]
    else:
        listed = list(records) if isinstance(records, Iterable) and not isinstance(records, str) else None
        if listed is None or not all(isinstance(record, SampleRecord) for record in listed):
            raise TypeError(
                "records are a cohort's records (SampleRecord objects, such as cohort.records) or a "
                f"frame with a sample_id column; got {type(records).__name__}"
            )
        for record in listed:
            ensure_filename_safe_id(record.sample_id)
    counts = Counter(record.sample_id for record in listed)
    duplicates = sorted(sample_id for sample_id, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate sample_id values in records: {duplicates}")
    return listed


def _require_served(source, records: Sequence[SampleRecord]) -> None:
    """Refuse the records whose sample the source does not serve, naming them."""
    served = set(source.sample_ids)
    missing = [record for record in records if record.sample_id not in served]
    if not missing:
        return
    ids = [record.sample_id for record in missing]
    message = (
        f"The source serves no features for {len(ids)} sample(s) to predict: {ids}. "
        "predict_loader predicts every record it is given: leave these samples out of the records."
    )
    if all(record.patient_id is not None and record.patient_id in served for record in missing):
        message += (
            " The source serves their patient ids: a patient-level source predicts patients, "
            "so pass one record per patient, such as cohort.collapse('patient_id').records."
        )
    raise ValueError(message)


def predict_loader(
    source,
    records: Sequence[SampleRecord] | pd.DataFrame,
    *,
    head: Any,
    batch_size: int = 1,
    num_workers: int = 0,
    **loader_kwargs: Any,
) -> DataLoader:
    """Build one loader over the samples to predict, for :func:`soma.predict`.

    It has no fold and reads no target: ``head.extract_targets`` is not called. Its
    batches are those of the fold loaders of :func:`loaders` for the source's rank
    (vectors, padded bags or hierarchical bags), with an empty ``targets``, so
    ``soma.predict(model, predict_loader(...))`` gives the same predictions as a fold's
    test loader over the same samples.

    Args:
        source: A set source (it declares ``rank``). It must serve every sample of
            ``records``: leave out the samples it does not serve.
        records: The samples to predict, in the order they are predicted: a cohort's
            records (:class:`~soma.data.SampleRecord` objects) or a frame with a
            ``sample_id`` column. Only the ids are read, so the records need no target
            column and the cohort needs no split. The ids are the ones the source serves.
            For a slide-level source, the sample ids are enough. A patient-level source
            serves patient ids: pass one record per patient, such as
            ``cohort.collapse("patient_id").records``.
        head: The model's task head. It must be a set head; its targets are not read.
        batch_size: Samples per batch.
        num_workers: ``DataLoader`` worker processes.

    Extra keyword arguments go to the ``DataLoader``.

    Raises:
        ValueError: For a grid source or a grid head (predict whole slides with
            :func:`soma.predict_slides`), a sample the source does not serve, a
            sample listed twice, or a sample id that is not a bare file name.
        TypeError: When ``records`` are neither records nor a frame.
    """
    if _is_grid_source(source):
        raise ValueError(
            "predict_loader takes a set source (one that declares rank), not a grid source "
            "(one that declares geometry). Predict whole slides with a grid bundle through "
            "soma.predict_slides."
        )
    target_kind = getattr(head, "target_kind", None)
    if target_kind is not None:
        raise ValueError(
            f"predict_loader builds set-shape batches, but the head is a grid head (target_kind "
            f"{target_kind!r}). Predict whole slides with a grid bundle through soma.predict_slides."
        )
    make = _set_loader_factory(
        source,
        target_fn=_no_targets,
        target_dtypes={},
        batch_size=batch_size,
        num_workers=num_workers,
        loader_kwargs=loader_kwargs,
    )
    to_predict = _records_to_predict(records)
    _require_served(source, to_predict)
    return make(to_predict, shuffle=False)
