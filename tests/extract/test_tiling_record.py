"""A feature entry is tied to the tiling its features came from.

Each sample of a tile, hierarchical, slide or patient entry records which pixels were
read (a digest of its tile coordinates and read geometry) and which slide reader read
them. A tiling made again under the same cache key can hold other tiles, or have been
read by another reader: the features in the entry would then be paired with tiles they
were not computed from. Such a sample is stale, and follows
``cache.on_identity_mismatch``.

These scenarios tile and extract synthetic slides with the weight-free encoders. Each
slide is tiled with a tissue mask under ``precomputed_mask``: rewriting a mask in place
and deleting the tiling entry tiles the slide again under the same key, with another
tile set.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import hs2p.wsi.reader as hs2p_reader
import numpy as np
import pandas as pd
import pytest
import torch
from slide2vec import ExecutionOptions
from slide2vec.encoders.registry import encoder_registry

import soma
from soma.config import CacheOptions
from soma.data import ImageManifest
from soma.extract.cache import CACHE_METADATA_NAME, TILING_RECORD_METADATA_KEY, CacheTilingMismatch
from soma.testing import synthetic_cohort
from tests.e2e.synthetic import write_coordinates_artifact
from tests.extraction_configs import extraction, tissue_masks
from tests.patient_encoders import FAKE_PATIENT_ENCODER
from tests.whole_slides import TIFFFILE, write_mask

#: The side of a synthetic slide, in pixels.
SIDE = 384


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
def slides(tmp_path_factory) -> pd.DataFrame:
    """Four synthetic slides (a tissue disc on a light background); two per patient."""
    records, _ = synthetic_cohort(tmp_path_factory.mktemp("cohort"), n=4)
    return pd.read_csv(records)[["sample_id", "image_path", "patient_id"]]


def _write_tissue(path: Path, *, rows: tuple[int, int] = (0, SIDE)) -> Path:
    """A tissue mask of the slide's side: tissue (1) in ``rows``, background elsewhere."""
    raster = np.zeros((SIDE, SIDE), dtype=np.uint8)
    raster[rows[0] : rows[1]] = 1
    return write_mask(path, raster)


def _cohort(root: Path, slides: pd.DataFrame, sample_ids=None) -> ImageManifest:
    """The slides of ``sample_ids`` (all by default), each with a tissue mask over the
    whole slide, written under ``root / "masks"``."""
    rows = slides if sample_ids is None else slides[slides["sample_id"].isin(sample_ids)]
    rows = rows.reset_index(drop=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    rows["mask_path"] = [str(_write_tissue(root / "masks" / f"{sid}.tif")) for sid in rows["sample_id"]]
    return ImageManifest.from_frame(rows)


def _extract(
    images: ImageManifest,
    root: Path,
    *,
    encoder: str = "fake",
    on_identity_mismatch: str = "error",
    method: str = "precomputed_mask",
    tiling_fields: dict | None = None,
    **fields,
):
    """``soma.extract`` of ``images`` on the CPU into the cache under ``root``, each slide
    tiled with its tissue mask (unless ``method`` says otherwise) in 32 px tiles at
    0.5 µm/px, read with tifffile unless ``tiling_fields`` names other readers."""
    return soma.extract(
        images,
        **_options(
            root,
            encoder=encoder,
            on_identity_mismatch=on_identity_mismatch,
            method=method,
            tiling_fields=tiling_fields,
            **fields,
        ),
    )


def _options(
    root: Path,
    *,
    encoder: str = "fake",
    on_identity_mismatch: str = "error",
    method: str = "precomputed_mask",
    tiling_fields: dict | None = None,
    **fields,
) -> dict:
    """The keywords of ``soma.extract`` that :func:`_extract` passes."""
    return {
        "encoder": encoder,
        "extraction": extraction(
            0.5,
            32,
            method=method,
            masks=tissue_masks(0.5),
            tiling_fields=tiling_fields or TIFFFILE,
            **fields,
        ),
        "execution": ExecutionOptions(
            num_gpus=1, num_workers_per_gpu=0, num_preprocessing_workers=0, precision="fp32", batch_size=256
        ),
        "cache": CacheOptions(root_dir=root / "cache", on_identity_mismatch=on_identity_mismatch),
        "output_dir": root / "out",
    }


def _adopt(images: ImageManifest, root: Path, *, include_retiled: bool = False, **options):
    """``soma.extract.adopt_tilings`` with the keywords :func:`_extract` passes, by entry kind."""
    adopted = soma.extract.adopt_tilings(images, **_options(root, **options), include_retiled=include_retiled)
    return {entry.kind: entry for entry in adopted}


def _retile(root: Path, images: ImageManifest, sample_id: str, *, rows: tuple[int, int]) -> None:
    """Give ``sample_id`` another tile set under the same key: its mask is rewritten in
    place with tissue in ``rows`` only, and the tiling entry is deleted, so the next run
    tiles every slide again."""
    _write_tissue(Path(images[sample_id].mask_path), rows=rows)
    shutil.rmtree(root / "cache" / "tiling")


def _tile_origins(root: Path) -> dict[str, tuple[list[int], list[int]]]:
    """Each sample's tile origins in the tiling entry: ``(x, y)``."""
    tiles = {}
    for meta in (root / "cache" / "tiling").glob("*/artifacts/*.coordinates.meta.json"):
        sample_id = json.loads(meta.read_text())["provenance"]["sample_id"]
        coordinates = np.load(meta.with_name(meta.name.replace(".meta.json", ".npz")))
        tiles[sample_id] = (coordinates["x"].tolist(), coordinates["y"].tolist())
    return tiles


def _as_written_before_tiling_records(root: Path, *, kind: str | None = None) -> None:
    """Remove the tiling records of the feature entries under ``root`` (only of the
    entries of ``kind``, if given), as entries written before they recorded them."""
    for path in (root / "cache").glob(f"*/*/{CACHE_METADATA_NAME}"):
        if kind is not None and not (path.parent / f"{kind}_embeddings").is_dir():
            continue
        metadata = json.loads(path.read_text())
        metadata.pop(TILING_RECORD_METADATA_KEY, None)
        path.write_text(json.dumps(metadata))


def _mask_readers(root: Path) -> dict[str, str]:
    """The mask reader each sample's tiling in the tiling entry records."""
    readers = {}
    for meta in (root / "cache" / "tiling").glob("*/artifacts/*.coordinates.meta.json"):
        provenance = json.loads(meta.read_text())["provenance"]
        readers[provenance["sample_id"]] = provenance["mask_backend"]
    return readers


def _auto_resolves_to(monkeypatch, reader: str) -> None:
    """Make hs2p's ``auto`` resolve every slide and mask to ``reader``, as another
    environment would (another reader installed, or another hs2p)."""
    monkeypatch.setattr(hs2p_reader, "AUTO_BACKEND_ORDER", (reader,))


#: Slides read under ``auto``; masks read by tifffile.
AUTO_SLIDES = {"backend": "auto", "mask_backend": "tifffile"}
#: Slides read by tifffile; masks read under ``auto``.
AUTO_MASKS = {"backend": "tifffile", "mask_backend": "auto"}


#: The extraction settings of each pooled entry kind a tile encoder fills.
KINDS = {"tile": {}, "hierarchical": {"region_tile_multiple": 2}}


@pytest.mark.parametrize("kind", KINDS)
def test_a_sample_tiled_again_with_another_tile_set_is_refused(tmp_path, slides, kind):
    """slide01 is tiled again with tissue in the other half of the slide: another tile
    set with as many tiles, so only the coordinates tell the two apart."""
    images = _cohort(tmp_path, slides)
    _write_tissue(Path(images["slide01"].mask_path), rows=(0, SIDE // 2))
    _extract(images, tmp_path, **KINDS[kind])
    before = _tile_origins(tmp_path)["slide01"]
    _retile(tmp_path, images, "slide01", rows=(SIDE // 2, SIDE))

    with pytest.raises(CacheTilingMismatch) as refused:
        _extract(images, tmp_path, **KINDS[kind])

    after = _tile_origins(tmp_path)["slide01"]
    assert after != before and len(after[0]) == len(before[0])
    message = str(refused.value)
    assert "1 sample" in message
    assert "tile set changed: slide01" in message
    for other in ("slide00", "slide02", "slide03"):
        assert other not in message


def test_a_sample_read_by_another_slide_reader_is_refused_with_both_readers_named(
    tmp_path, slides, monkeypatch
):
    """Under ``auto``, the tiling is made again when a slide resolves to another reader.
    The tiles are the same, but the features were computed from other reads."""
    images = _cohort(tmp_path, slides, ["slide00", "slide01"])
    _auto_resolves_to(monkeypatch, "cucim")
    _extract(images, tmp_path, tiling_fields=AUTO_SLIDES)
    tiles_before = _tile_origins(tmp_path)

    _auto_resolves_to(monkeypatch, "asap")
    with pytest.raises(CacheTilingMismatch) as refused:
        _extract(images, tmp_path, tiling_fields=AUTO_SLIDES)

    assert _tile_origins(tmp_path) == tiles_before  # tiled again, with the same tiles
    message = str(refused.value)
    assert "2 samples" in message
    assert "slide reader cucim → asap: slide00, slide01" in message
    assert "tile set" not in message


def test_a_mask_read_by_another_reader_with_the_same_tiles_is_a_hit(tmp_path, slides, monkeypatch, encoded):
    """The mask reader matters only through the tiles it selects, which the record covers."""
    images = _cohort(tmp_path, slides, ["slide00", "slide01"])
    _auto_resolves_to(monkeypatch, "cucim")
    _extract(images, tmp_path, tiling_fields=AUTO_MASKS)
    tiles_before = _tile_origins(tmp_path)
    encoded.clear()

    _auto_resolves_to(monkeypatch, "asap")
    source = _extract(images, tmp_path, tiling_fields=AUTO_MASKS)

    assert _mask_readers(tmp_path) == {"slide00": "asap", "slide01": "asap"}  # tiled again
    assert _tile_origins(tmp_path) == tiles_before
    assert encoded == []
    assert sorted(source.sample_ids) == ["slide00", "slide01"]


def test_reextract_extracts_the_stale_samples_only(tmp_path, slides, encoded, caplog):
    images = _cohort(tmp_path, slides)
    _extract(images, tmp_path)
    _retile(tmp_path, images, "slide01", rows=(0, SIDE // 2))
    encoded.clear()

    with caplog.at_level("WARNING"):
        source = _extract(images, tmp_path, on_identity_mismatch="reextract")

    assert sum(encoded) == len(_tile_origins(tmp_path)["slide01"][0])
    assert source.load("slide01").shape[0] == sum(encoded)
    assert sorted(source.sample_ids) == ["slide00", "slide01", "slide02", "slide03"]
    (warning,) = [record.getMessage() for record in caplog.records if "tiling changed" in record.getMessage()]
    assert "1 sample whose tiling changed" in warning and "tile set changed: slide01" in warning
    encoded.clear()
    _extract(images, tmp_path)  # every sample records its current tiling: a full hit
    assert encoded == []


def test_a_failed_reextraction_leaves_the_stale_samples_unsigned(tmp_path, slides, encoded, monkeypatch):
    images = _cohort(tmp_path, slides)
    _extract(images, tmp_path)
    _retile(tmp_path, images, "slide01", rows=(0, SIDE // 2))
    fake = encoder_registry.require("fake")
    with monkeypatch.context() as patch:
        patch.setattr(fake, "encode_tiles", lambda self, batch: (_ for _ in ()).throw(RuntimeError("interrupted")))
        with pytest.raises(Exception, match="interrupted"):
            _extract(images, tmp_path, on_identity_mismatch="reextract")
    encoded.clear()

    _extract(images, tmp_path)  # not refused: slide01 is unsigned, so a miss

    assert sum(encoded) == len(_tile_origins(tmp_path)["slide01"][0])


@pytest.mark.parametrize("kind", KINDS)
def test_an_entry_written_before_tiling_records_is_refused(tmp_path, slides, kind):
    images = _cohort(tmp_path, slides, ["slide00", "slide01"])
    _extract(images, tmp_path, **KINDS[kind])
    _as_written_before_tiling_records(tmp_path)

    with pytest.raises(CacheTilingMismatch) as refused:
        _extract(images, tmp_path, **KINDS[kind])

    assert "2 samples" in str(refused.value)
    assert "no tiling record: slide00, slide01" in str(refused.value)
    assert "soma adopt-tilings" in str(refused.value)


def test_samples_with_supplied_coordinates_keep_reusing_their_entries(tmp_path, slides, encoded):
    """A supplied artifact is hashed whole into the sample's identity, so its entry is tied
    to its tiles already: it records no tiling, and an entry written before records is a
    hit."""
    rows = slides[slides["sample_id"].isin(["slide00", "slide01"])].reset_index(drop=True)
    rows["coordinates_path"] = [
        str(
            write_coordinates_artifact(
                tmp_path / "coordinates",
                sample_id=row.sample_id,
                image_path=Path(row.image_path),
                x=np.array([0, 32, 64]),
                y=np.zeros(3, dtype=int),
                tile_size_px=32,
                slide_size=SIDE,
            )
        )
        for row in rows.itertuples()
    ]
    images = ImageManifest.from_frame(rows)
    _extract(images, tmp_path, method="otsu")
    _as_written_before_tiling_records(tmp_path)
    encoded.clear()

    source = _extract(images, tmp_path, method="otsu")

    assert encoded == []
    assert source.load("slide00").shape[0] == 3


def test_a_sample_recorded_without_tiles_that_now_has_tiles_is_stale(tmp_path, slides):
    images = _cohort(tmp_path, slides, ["slide00", "slide01"])
    _write_tissue(Path(images["slide01"].mask_path), rows=(0, 0))
    first = _extract(images, tmp_path)
    assert list(first.empty_feature_samples) == ["slide01"]
    _retile(tmp_path, images, "slide01", rows=(0, SIDE))

    with pytest.raises(CacheTilingMismatch, match="tile set changed: slide01"):
        _extract(images, tmp_path)


def test_reextract_records_a_sample_whose_tiles_are_gone_as_without_tiles(tmp_path, slides, encoded, capsys):
    images = _cohort(tmp_path, slides, ["slide00", "slide01"])
    _extract(images, tmp_path)
    _retile(tmp_path, images, "slide01", rows=(0, 0))
    with pytest.raises(CacheTilingMismatch, match="tile set changed: slide01"):
        _extract(images, tmp_path)
    encoded.clear()

    source = _extract(images, tmp_path, on_identity_mismatch="reextract")

    assert encoded == []
    assert list(source.sample_ids) == ["slide00"]
    assert list(source.empty_feature_samples) == ["slide01"]
    capsys.readouterr()
    assert list(_extract(images, tmp_path).empty_feature_samples) == ["slide01"]
    assert "✓ feature cache hit" in capsys.readouterr().out


def _patient_of(slides: pd.DataFrame, sample_id: str) -> str:
    return str(slides.set_index("sample_id").loc[sample_id, "patient_id"])


@pytest.mark.parametrize("encoder", ["fake-slide", FAKE_PATIENT_ENCODER])
def test_a_slide_or_patient_entry_built_from_a_retiled_slide_is_refused(tmp_path, slides, encoder):
    """The slide or patient entry is refused even when the tile entry it is built from
    already holds the new tiling: each entry records the tiling of its own features."""
    images = _cohort(tmp_path, slides)
    _extract(images, tmp_path, encoder=encoder)
    _retile(tmp_path, images, "slide01", rows=(0, SIDE // 2))
    _extract(images, tmp_path, on_identity_mismatch="reextract")  # the tile entry only

    with pytest.raises(CacheTilingMismatch) as refused:
        _extract(images, tmp_path, encoder=encoder)

    if encoder == FAKE_PATIENT_ENCODER:  # a patient with one re-tiled slide is stale
        assert "1 patient whose tiling changed" in str(refused.value)
        assert f"tile set changed: {_patient_of(slides, 'slide01')}" in str(refused.value)
    else:
        assert "1 sample whose tiling changed" in str(refused.value)
        assert "tile set changed: slide01" in str(refused.value)


@pytest.mark.parametrize("encoder", ["fake-slide", FAKE_PATIENT_ENCODER])
def test_reextract_aggregates_the_stale_slides_and_patients_again(tmp_path, slides, encoder, capsys):
    images = _cohort(tmp_path, slides)
    before = _extract(images, tmp_path, encoder=encoder)
    retiled_id = "slide01" if encoder == "fake-slide" else _patient_of(slides, "slide01")
    unchanged = {sid: before.load(sid).clone() for sid in before.sample_ids}
    _retile(tmp_path, images, "slide01", rows=(0, SIDE // 2))

    after = _extract(images, tmp_path, encoder=encoder, on_identity_mismatch="reextract")

    changed = sorted(sid for sid in after.sample_ids if not torch.equal(after.load(sid), unchanged[sid]))
    assert changed == [retiled_id]
    capsys.readouterr()
    _extract(images, tmp_path, encoder=encoder)  # every entry records the current tilings
    assert "✗ feature cache" not in capsys.readouterr().out


#: Each encoder level with its extraction settings, and the entries it fills.
ADOPTED = {
    "tile": ("fake", {}, ["tile"]),
    "hierarchical": ("fake", {"region_tile_multiple": 2}, ["hierarchical"]),
    "slide": ("fake-slide", {}, ["slide", "tile"]),
    "patient": (FAKE_PATIENT_ENCODER, {}, ["patient", "tile"]),
}


def _records(root: Path) -> dict[str, dict]:
    """The tiling records of every feature entry under ``root``, by entry directory."""
    return {
        path.parent.name: json.loads(path.read_text()).get(TILING_RECORD_METADATA_KEY)
        for path in (root / "cache").glob(f"*/*/{CACHE_METADATA_NAME}")
        if path.parent.parent.name != "tiling"
    }


@pytest.mark.parametrize("level", ADOPTED)
def test_adopt_tilings_stamps_entries_written_before_tiling_records(tmp_path, slides, encoded, level):
    encoder, fields, kinds = ADOPTED[level]
    images = _cohort(tmp_path, slides)
    _extract(images, tmp_path, encoder=encoder, **fields)
    _as_written_before_tiling_records(tmp_path)
    encoded.clear()

    adopted = _adopt(images, tmp_path, encoder=encoder, **fields)

    assert encoded == []
    assert sorted(adopted) == kinds
    patients = sorted(slides["patient_id"].unique())
    for kind, entry in adopted.items():
        assert list(entry.stamped) == (patients if kind == "patient" else list(images.sample_ids))
        assert (entry.listed, entry.refused) == ((), ())
    _extract(images, tmp_path, encoder=encoder, **fields)  # not refused, nothing encoded
    assert encoded == []


def test_adopt_tilings_refuses_a_changed_tile_count_and_lists_samples_tiled_since(tmp_path, slides, encoded):
    """Every slide is tiled again after its features were extracted: their artifacts are
    newer than their features. slide01's tiling now has fewer tiles than its features."""
    images = _cohort(tmp_path, slides)
    _extract(images, tmp_path)
    _as_written_before_tiling_records(tmp_path)
    _retile(tmp_path, images, "slide01", rows=(0, SIDE // 2))
    with pytest.raises(CacheTilingMismatch):
        _extract(images, tmp_path)  # tiles the slides again, then refuses the entry
    others = ["slide00", "slide02", "slide03"]

    strict = _adopt(images, tmp_path)["tile"]
    assert (strict.stamped, strict.listed, strict.refused) == ((), tuple(others), ("slide01",))
    retiled = _adopt(images, tmp_path, include_retiled=True)["tile"]
    assert (retiled.stamped, retiled.listed, retiled.refused) == (tuple(others), (), ("slide01",))

    with pytest.raises(CacheTilingMismatch) as refused:
        _extract(images, tmp_path)
    assert "1 sample" in str(refused.value) and "no tiling record: slide01" in str(refused.value)
    encoded.clear()
    _extract(images, tmp_path, on_identity_mismatch="reextract")
    assert sum(encoded) == len(_tile_origins(tmp_path)["slide01"][0])


@pytest.mark.parametrize("encoder", ["fake-slide", FAKE_PATIENT_ENCODER])
def test_adopt_tilings_refuses_a_slide_or_patient_built_from_refused_tile_features(tmp_path, slides, encoder):
    """slide01's tiling now has fewer tiles than its tile features, so its tile sample is
    refused. The slide or patient embedding built from them is refused too, although its
    sidecar records no tile count: stamped, it would stay a hit when ``reextract``
    extracts the tile features again."""
    images = _cohort(tmp_path, slides)
    _extract(images, tmp_path, encoder=encoder)
    _as_written_before_tiling_records(tmp_path)
    _retile(tmp_path, images, "slide01", rows=(0, SIDE // 2))
    with pytest.raises(CacheTilingMismatch):
        _extract(images, tmp_path, encoder=encoder)  # tiles the slides again, then refuses the entry
    kind = "slide" if encoder == "fake-slide" else "patient"
    ids = list(images.sample_ids) if kind == "slide" else sorted(slides["patient_id"].unique())
    refused_id = "slide01" if kind == "slide" else _patient_of(slides, "slide01")

    adopted = _adopt(images, tmp_path, encoder=encoder, include_retiled=True)

    assert adopted["tile"].refused == ("slide01",)
    entry = adopted[kind]
    stamped = tuple(cache_id for cache_id in ids if cache_id != refused_id)
    assert (entry.stamped, entry.listed, entry.refused) == (stamped, (), (refused_id,))
    records = json.loads((entry.cache_dir / CACHE_METADATA_NAME).read_text())[TILING_RECORD_METADATA_KEY]
    assert sorted(records) == sorted(stamped)


@pytest.mark.parametrize("encoder", ["fake-slide", FAKE_PATIENT_ENCODER])
def test_adopt_tilings_refuses_a_slide_or_patient_built_from_tile_features_of_another_tiling(
    tmp_path, slides, encoder
):
    """Only the slide or patient entry has no tiling record. slide01 is then tiled again:
    its tile sample keeps its record, of the old tiling, so adoption leaves it as it is.
    The slide or patient embedding built from those tile features is refused, even with
    ``include_retiled``: stamped, it would stay a hit when ``reextract`` extracts the tile
    features again."""
    images = _cohort(tmp_path, slides)
    _extract(images, tmp_path, encoder=encoder)
    kind = "slide" if encoder == "fake-slide" else "patient"
    _as_written_before_tiling_records(tmp_path, kind=kind)
    tile_records = _records(tmp_path)
    _retile(tmp_path, images, "slide01", rows=(0, SIDE // 2))
    with pytest.raises(CacheTilingMismatch):
        _extract(images, tmp_path, encoder=encoder)  # tiles the slides again, then refuses the entry
    ids = list(images.sample_ids) if kind == "slide" else sorted(slides["patient_id"].unique())
    refused_id = "slide01" if kind == "slide" else _patient_of(slides, "slide01")

    adopted = _adopt(images, tmp_path, encoder=encoder, include_retiled=True)

    tile = adopted["tile"]
    assert (tile.stamped, tile.listed, tile.refused, tile.stale) == ((), (), (), ("slide01",))
    entry = adopted[kind]
    stamped = tuple(cache_id for cache_id in ids if cache_id != refused_id)
    assert (entry.stamped, entry.listed, entry.refused) == (stamped, (), (refused_id,))
    records = _records(tmp_path)
    assert sorted(records.pop(entry.cache_dir.name)) == sorted(stamped)
    assert records == {key: value for key, value in tile_records.items() if key != entry.cache_dir.name}


@pytest.mark.parametrize("encoder", ["fake-slide", FAKE_PATIENT_ENCODER])
def test_adopt_tilings_lists_a_slide_or_patient_built_from_listed_tile_features(tmp_path, slides, encoder):
    """slide01's tile features are older than its tiling, as when they were extracted
    before a re-tile that kept their count, while the slide or patient embedding was built
    after it. The embedding comes from those tile features, so it is listed with them,
    although it is not older than the tiling: stamped, it would stay a hit when
    ``reextract`` extracts the tile features again."""
    images = _cohort(tmp_path, slides)
    _extract(images, tmp_path, encoder=encoder)
    _as_written_before_tiling_records(tmp_path)
    (tile_payload,) = (tmp_path / "cache").rglob("tile_embeddings/slide01.pt")
    older = tile_payload.stat().st_mtime_ns - 3600 * 10**9
    os.utime(tile_payload, ns=(older, older))
    kind = "slide" if encoder == "fake-slide" else "patient"
    listed_id = "slide01" if kind == "slide" else _patient_of(slides, "slide01")

    strict = _adopt(images, tmp_path, encoder=encoder)

    assert strict["tile"].listed == ("slide01",)
    assert (strict[kind].listed, strict[kind].refused) == ((listed_id,), ())
    records = json.loads((strict[kind].cache_dir / CACHE_METADATA_NAME).read_text())[TILING_RECORD_METADATA_KEY]
    assert listed_id not in records
    retiled = _adopt(images, tmp_path, encoder=encoder, include_retiled=True)
    assert (retiled[kind].stamped, retiled[kind].listed, retiled[kind].refused) == ((listed_id,), (), ())


def _tile_sidecars(root: Path) -> list[Path]:
    """The sidecars of the tile or hierarchical feature entry under ``root``, by sample id."""
    return sorted(
        path
        for kind in ("tile", "hierarchical")
        for path in (root / "cache").rglob(f"{kind}_embeddings/*.meta.json")
    )


@pytest.mark.parametrize("level", ADOPTED)
def test_adopt_tilings_refuses_features_whose_sidecar_names_another_reader(tmp_path, slides, monkeypatch, level):
    """The features were read by cuCIM under ``auto``, which now resolves to ASAP: the
    tiling is made again with the same tiles. Tile and hierarchical sidecars name the
    reader that read the features, so they are refused, even with ``include_retiled``. A
    slide or patient built from those tile features is refused with them, although its
    own sidecar names no reader."""
    encoder, fields, kinds = ADOPTED[level]
    images = _cohort(tmp_path, slides, ["slide00", "slide01"])
    _auto_resolves_to(monkeypatch, "cucim")
    _extract(images, tmp_path, encoder=encoder, tiling_fields=AUTO_SLIDES, **fields)
    _as_written_before_tiling_records(tmp_path)
    assert {json.loads(path.read_text()).get("backend") for path in _tile_sidecars(tmp_path)} == {"cucim"}
    _auto_resolves_to(monkeypatch, "asap")
    with pytest.raises(CacheTilingMismatch):  # tiles the slides again, then refuses the entry
        _extract(images, tmp_path, encoder=encoder, tiling_fields=AUTO_SLIDES, **fields)

    adopted = _adopt(images, tmp_path, encoder=encoder, tiling_fields=AUTO_SLIDES, include_retiled=True, **fields)

    assert sorted(adopted) == kinds
    patients = tuple(sorted({_patient_of(slides, sample_id) for sample_id in images.sample_ids}))
    for kind, entry in adopted.items():
        ids = patients if kind == "patient" else ("slide00", "slide01")
        assert (entry.stamped, entry.listed, entry.refused) == ((), (), ids)
    assert set(_records(tmp_path).values()) == {None}


def test_adopt_tilings_stamps_features_whose_sidecar_names_no_reader(tmp_path, slides, monkeypatch):
    """A sidecar that names no reader, or ``auto``, cannot be checked against the reader
    of the current tiling: its sample is stamped as a sample with no reader to check."""
    images = _cohort(tmp_path, slides, ["slide00", "slide01"])
    _auto_resolves_to(monkeypatch, "cucim")
    _extract(images, tmp_path, tiling_fields=AUTO_SLIDES)
    _as_written_before_tiling_records(tmp_path)
    for path, backend in zip(_tile_sidecars(tmp_path), (None, "auto")):
        sidecar = json.loads(path.read_text())
        assert sidecar.pop("backend") == "cucim"
        path.write_text(json.dumps(sidecar if backend is None else {**sidecar, "backend": backend}))
    _auto_resolves_to(monkeypatch, "asap")
    with pytest.raises(CacheTilingMismatch):  # tiles the slides again, then refuses the entry
        _extract(images, tmp_path, tiling_fields=AUTO_SLIDES)

    adopted = _adopt(images, tmp_path, tiling_fields=AUTO_SLIDES, include_retiled=True)["tile"]

    assert (adopted.stamped, adopted.listed, adopted.refused) == (("slide00", "slide01"), (), ())


@pytest.mark.parametrize("encoder", ["fake-slide", FAKE_PATIENT_ENCODER])
def test_adopt_tilings_refuses_a_slide_or_patient_embedding_whose_slides_now_have_no_tiles(
    tmp_path, slides, encoder
):
    """Only the slide or patient entry has no tiling record. slide01 (for a patient, every
    slide of slide01's patient) is then tiled again without tiles, and the tile entry
    records it without tiles: it passes nothing on. The slide or patient embedding was
    built from tiles, so it is refused, even with ``include_retiled``, although its sidecar
    records no tile count."""
    images = _cohort(tmp_path, slides)
    _extract(images, tmp_path, encoder=encoder)
    kind = "slide" if encoder == "fake-slide" else "patient"
    _as_written_before_tiling_records(tmp_path, kind=kind)
    patient = _patient_of(slides, "slide01")
    emptied = ["slide01"] if kind == "slide" else sorted(slides.loc[slides["patient_id"] == patient, "sample_id"])
    for sample_id in emptied:
        _write_tissue(Path(images[sample_id].mask_path), rows=(0, 0))
    shutil.rmtree(tmp_path / "cache" / "tiling")
    tile_features = _extract(images, tmp_path, on_identity_mismatch="reextract")  # the tile entry only
    assert sorted(tile_features.empty_feature_samples) == emptied
    ids = list(images.sample_ids) if kind == "slide" else sorted(slides["patient_id"].unique())
    refused_id = "slide01" if kind == "slide" else patient

    adopted = _adopt(images, tmp_path, encoder=encoder, include_retiled=True)

    tile = adopted["tile"]
    assert (tile.stamped, tile.listed, tile.refused, tile.stale) == ((), (), (), ())
    entry = adopted[kind]
    stamped = tuple(cache_id for cache_id in ids if cache_id != refused_id)
    assert (entry.stamped, entry.listed, entry.refused) == (stamped, (), (refused_id,))


def test_adopt_tilings_refuses_a_tiling_cache_that_is_not_a_complete_hit(tmp_path, slides, encoded):
    images = _cohort(tmp_path, slides, ["slide00", "slide01"])
    _extract(images, tmp_path)
    _as_written_before_tiling_records(tmp_path)
    shutil.rmtree(tmp_path / "cache" / "tiling")
    encoded.clear()

    with pytest.raises(ValueError, match="tiling cache .* is not a complete hit"):
        _adopt(images, tmp_path)

    assert encoded == []
    assert _tile_origins(tmp_path) == {}  # nothing was tiled
    assert _records(tmp_path) == {key: None for key in _records(tmp_path)}


def test_adopt_tilings_leaves_an_existing_record_unchanged(tmp_path, slides):
    images = _cohort(tmp_path, slides, ["slide00", "slide01"])
    _extract(images, tmp_path)
    recorded = _records(tmp_path)
    _retile(tmp_path, images, "slide01", rows=(0, SIDE // 2))
    with pytest.raises(CacheTilingMismatch):
        _extract(images, tmp_path)  # tiles the slides again, then refuses the entry

    adopted = _adopt(images, tmp_path, include_retiled=True)["tile"]

    assert (adopted.stamped, adopted.listed, adopted.refused) == ((), (), ())
    assert _records(tmp_path) == recorded
    with pytest.raises(CacheTilingMismatch, match="tile set changed: slide01"):
        _extract(images, tmp_path)
