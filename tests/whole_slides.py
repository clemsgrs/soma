"""Synthetic whole slides, masks and segmentation and detection bundles for the
whole-slide tests.

The slides are small tiled TIFFs read through hs2p's ``tifffile`` reader (never cuCIM,
which crashes on some synthetic TIFFs), and the bundles carry the weight-free ``fake``
encoder's recipe, so a whole-slide prediction runs on the CPU in seconds.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch

import soma
from soma.data import Cohort
from soma.data.images import RegionImageSource
from soma.data.manifests import ImageEntry
from soma.learn import DenseLearner, FitResult
from soma.models import DenseModel
from soma.models.decoders.base import Decoder
from soma.pipeline.build import build_grid_model, bundle_encoder_stage

SPACING_UM = 0.5
TILE = 32
#: hs2p's readers for the slides and the masks: never cuCIM, which crashes on some
#: synthetic TIFFs.
TIFFFILE = {"backend": "tifffile", "mask_backend": "tifffile"}
#: The recipe of the encoder a bundle's grids came from: ``fake`` pools 8 px patches.
RECIPE = {"encoder": "fake", "target_size": TILE, "spacing_um": SPACING_UM, "precision": "fp32"}


def px_per_cm(spacing_um: float) -> float:
    return 1e4 / spacing_um


def write_slide(path, image: np.ndarray, *, spacing_um: float = SPACING_UM):
    """A single-level tiled RGB TIFF at ``spacing_um``."""
    tifffile.imwrite(
        path,
        image,
        photometric="rgb",
        tile=(16, 16),
        resolution=(px_per_cm(spacing_um), px_per_cm(spacing_um)),
        resolutionunit="CENTIMETER",
    )
    return path


def write_mask(path, mask: np.ndarray, *, spacing_um: float = SPACING_UM):
    """A single-level tiled uint8 raster at ``spacing_um``: a tissue mask (1 = tissue) or
    an annotation raster."""
    tifffile.imwrite(
        path,
        mask.astype(np.uint8),
        tile=(16, 16),
        resolution=(px_per_cm(spacing_um), px_per_cm(spacing_um)),
        resolutionunit="CENTIMETER",
    )
    return path


def write_pyramid(path, read_level: np.ndarray, *, downsample: int, read_spacing_um: float = SPACING_UM):
    """A two-level tiled RGB TIFF: ``read_level`` at ``read_spacing_um`` is level 1, and
    level 0 repeats each of its pixels ``downsample`` times on each axis."""
    level0 = read_level.repeat(downsample, 0).repeat(downsample, 1)
    base_spacing = read_spacing_um / downsample
    with tifffile.TiffWriter(path) as tiff:
        options = {"photometric": "rgb", "tile": (16, 16), "resolutionunit": "CENTIMETER"}
        resolution = px_per_cm(base_spacing)
        tiff.write(level0, subifds=1, resolution=(resolution, resolution), **options)
        resolution = px_per_cm(read_spacing_um)
        tiff.write(read_level, subfiletype=1, resolution=(resolution, resolution), **options)
    return path, level0.shape[:2], base_spacing


def write_large_slide(path, side: int, *, tile: int = 512):
    """A ``side`` x ``side`` px uniform RGB pyramid at 0.5 um/px, written tile by tile,
    with levels down to below 512 px so hs2p reads the mask on a small grid."""
    downsamples = [4**k for k in range(8) if side // 4**k >= 512]
    block = np.full((tile, tile, 3), 200, dtype=np.uint8)
    with tifffile.TiffWriter(path, bigtiff=True) as tiff:
        for k, downsample in enumerate(downsamples):
            size = side // downsample
            resolution = px_per_cm(SPACING_UM * downsample)
            tiles = (block for _ in range((-(-size // tile)) ** 2))
            options = {"subifds": len(downsamples) - 1} if k == 0 else {"subfiletype": 1}
            tiff.write(
                tiles,
                shape=(size, size, 3),
                dtype=np.uint8,
                tile=(tile, tile),
                photometric="rgb",
                compression="zlib",
                resolution=(resolution, resolution),
                resolutionunit="CENTIMETER",
                **options,
            )
    return path


def blocky(height: int, width: int, *, seed: int = 0, block: int = 8) -> np.ndarray:
    """An RGB image of random ``block`` px squares: every patch the encoder pools differs."""
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, 256, size=(-(-height // block), -(-width // block), 3), dtype=np.uint8)
    return np.ascontiguousarray(cells.repeat(block, 0).repeat(block, 1)[:height, :width])


def write_records(path, rows: list[dict]) -> str:
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def save_bundle(
    path, *, seed: int = 0, num_classes: int = 3, decoder=None, head=None, provenance=None, **preprocessing
):
    """A segmentation bundle over the ``fake`` encoder's grids, with random weights.

    ``head`` adds segmentation head params, such as a class scheme (``label_remap``,
    ``pixel_mapping`` and ``class_names``); ``preprocessing`` overrides what the bundle
    records in ``preprocessing.json``, and ``provenance`` adds to its ``provenance.json``
    (such as :func:`fold_provenance`).
    """
    stage = soma.extract.live_encoder(**RECIPE)
    torch.manual_seed(seed)
    head = dict(head or {})
    model = build_grid_model(
        feature_dim=stage.feature_dim,
        decoder=decoder or {"name": "linear", "params": {}},
        head={"name": "segmentation", "params": {"num_classes": num_classes, "geometry": stage.geometry, **head}},
    )
    fit = FitResult(DenseLearner(model), pd.DataFrame(), 0, ("loss", 0.0), None, 0)
    remap = model.head.label_remap
    recorded = {
        "shape": "grid",
        "task_family": "segmentation",
        "num_classes": num_classes,
        "class_names": list(model.head.class_names),
        "ignore_index": int(model.head.ignore_index),
        "label_remap": None if remap is None else remap.tolist(),
        "tile_size": [TILE, TILE],
        "spacing_um": SPACING_UM,
        "encoder": dict(RECIPE),
        **preprocessing,
    }
    return soma.save(fit, path, preprocessing=recorded, provenance=provenance)


def feature_recipe(**changes) -> dict:
    """What a set-shape bundle of a run over whole slides records as its feature recipe
    (``preprocessing.json``'s ``features``): the ``fake`` encoder over 32 px tiles at
    0.5 µm/px read with tifffile, Otsu segmentation, at fp32; ``changes`` replace keys."""
    from soma.config import plain
    from tests.extraction_configs import extraction, tissue_masks

    tiled = extraction(SPACING_UM, TILE, method="otsu", masks=tissue_masks(0.5), tiling_fields=TIFFFILE)
    return {
        "encoder": {"name": "fake", "params": {}},
        "extraction": plain(tiled),
        "spacing_policy": "strict",
        "execution": {"precision": "fp32"},
        "supplied_coordinates": False,
        **changes,
    }


def save_set_bundle(path, *, recipe=None, seed: int = 0, provenance=None):
    """A slide-level binary classification bundle over bags of the ``fake`` encoder's
    3 features (mean pooling, random weights), built from the ``mil`` learner leaf.
    ``recipe`` is the feature recipe it records (:func:`feature_recipe`); without it, it
    records none, as a bundle saved by hand."""
    from soma.learn import MILLearner
    from soma.learn.bundle import record_leaf
    from soma.pipeline.build import build_set_model

    torch.manual_seed(seed)
    model = build_set_model(
        kind="mil",
        feature_dim=3,
        head={"name": "binary_classification", "params": {"num_classes": 2}},
        aggregator={"name": "mean_pool", "params": {}},
    )
    learner = record_leaf(MILLearner(model), "mil", {})
    preprocessing = {"shape": "set", "unit": "slide", "task_family": "classification", "feature_dim": 3}
    if recipe is not None:
        preprocessing["features"] = recipe
    fit = FitResult(learner, pd.DataFrame(), 0, ("loss", 0.0), None, 0)
    return soma.save(fit, path, preprocessing=preprocessing, provenance=provenance)


def fold_provenance(records, splits, fold: int) -> dict:
    """What a run's fold bundle records of its fold, as ``soma run`` writes it: ``fold``,
    ``num_folds`` and the ``fold_assignments`` of that fold of ``splits``."""
    folds = Cohort.from_csv(records, splits, allow_missing_test=True).folds
    return {"fold": fold, "num_folds": len(folds), "fold_assignments": folds[fold].assignments_digest()}


def save_detection_bundle(
    path,
    *,
    decoder,
    num_classes: int = 1,
    match_distance: float = 3.0,
    nms_distance: float | None = None,
    min_score: float = 0.01,
    score_threshold=0.5,
    classes: dict[str, list[int]] | None = None,
    drop: list[int] = (),
    seed: int = 0,
    **preprocessing,
):
    """A detection bundle over the ``fake`` encoder's grids, its head bound to the
    encoder's frame (origin 0, one level-0 pixel per pixel), as a run records it.

    ``match_distance`` and ``nms_distance`` are in µm; ``score_threshold`` is the tune
    threshold the bundle records. ``classes`` and ``drop`` are the run's class scheme;
    without ``classes`` the bundle has ``num_classes`` classes and records the identity
    scheme. ``preprocessing`` overrides what the bundle records in ``preprocessing.json``.
    """
    stage = soma.extract.live_encoder(**RECIPE)
    torch.manual_seed(seed)
    if classes is None:
        classes = {f"class_{index}": [index] for index in range(num_classes)}
    num_classes = len(classes)
    head = {
        "num_classes": num_classes,
        "geometry": stage.geometry,
        "spacing_um": SPACING_UM,
        "match_distance": match_distance,
        "nms_distance": nms_distance,
        "min_score": min_score,
        "class_names": list(classes),
    }
    model = build_grid_model(
        feature_dim=stage.feature_dim, decoder=decoder, head={"name": "detection", "params": head}
    )
    fit = FitResult(DenseLearner(model), pd.DataFrame(), 0, ("loss", 0.0), None, 0)
    recorded = {
        "shape": "grid",
        "task_family": "detection",
        "num_classes": num_classes,
        "class_names": list(model.head.class_names),
        "tile_size": [TILE, TILE],
        "spacing_um": SPACING_UM,
        "encoder": dict(RECIPE),
        "match_distance": match_distance,
        "matching": "hungarian",
        "min_score": min_score,
        "score_threshold": score_threshold,
        "class_scheme": {"classes": {name: list(ids) for name, ids in classes.items()}, "drop": list(drop)},
        **preprocessing,
    }
    return soma.save(fit, path, preprocessing=recorded)


def model_of(bundle_path) -> DenseModel:
    """The bundle's model behind its frozen encoder stage, as ``predict_slides`` runs it."""
    bundle = soma.load(bundle_path)
    stage = bundle_encoder_stage(bundle)
    model = bundle.model
    return DenseModel(model.decoder, model.head, encoder=stage, adaptor=model.adaptor).eval()


def tile_pixels(slide_path, regions: dict[str, tuple[int, int]]) -> RegionImageSource:
    """The ``TILE`` px windows of a slide at ``SPACING_UM``, one per level-0 origin."""
    entries = {tid: ImageEntry(sample_id=tid, image_path=slide_path) for tid in regions}
    return RegionImageSource(entries, regions=regions, size=TILE, spacing_um=SPACING_UM, backend="tifffile")


def read_map(path) -> np.ndarray:
    """The base level of a written label TIFF, read through hs2p."""
    from hs2p.wsi.wsi import WSI

    wsi = WSI(path=path, backend="tifffile")
    width, height = wsi.level_dimensions[0]
    region = np.asarray(wsi.read_region((0, 0), 0, (width, height)))
    return region[..., 0] if region.ndim == 3 else region


def peak_rss_of(child: str, *args: str, timeout: int = 300) -> dict:
    """Run ``child``, a Python script that prints a JSON line last, in a new process that
    imports this checkout's soma, and return that line parsed."""
    import json

    checkout = str(Path(soma.__file__).resolve().parents[1])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [checkout, os.environ.get("PYTHONPATH")])),
        "CUDA_VISIBLE_DEVICES": "",
    }
    done = subprocess.run(
        [sys.executable, "-c", child, *args], capture_output=True, text=True, env=env, timeout=timeout
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


#: The start of a memory child script: ``status(key)`` reads ``/proc/self/status`` in
#: bytes, and ``reset_peak()`` restarts the peak RSS from the current one.
MEMORY_PRELUDE = r"""
import json, re, sys
from pathlib import Path

import soma

def status(key):
    text = Path("/proc/self/status").read_text()
    return int(re.search(rf"^{key}:\s+(\d+) kB", text, re.M).group(1)) * 1024

def reset_peak():
    try:
        Path("/proc/self/clear_refs").write_text("5")  # the peak restarts from here
    except OSError:
        pass  # the peak then includes what came before, which only makes a bound harder
"""


# --- a weight-free detection decoder ----------------------------------------------------- #

#: The logit of a pixel without a peak: its score is far below any ``min_score``.
BACKGROUND_LOGIT = -20.0
#: The colour of a slide block that holds no marker (red is never 254 or 255).
BACKGROUND_RGB = (40, 40, 40)


@dataclass
class MarkerParams:
    """``gain`` scales the logit of every peak the marker decoder puts."""

    gain: float = 1.0


class MarkerDecoder(Decoder):
    """Puts one peak where the slide says, read from the pixels.

    A slide block of 8 px is a marker when its red is 255 (a class 0 peak) or 254 (a
    class 1 peak) and its green below 64 (the white a read past the slide's edge returns
    is not): its green is ``8 * dy + dx``, the peak's pixel in the block, and its blue the
    peak's logit, ``gain * blue / 20``. The ``fake`` encoder's tokens are those block
    colours exactly, so the peaks are known level-0 positions. Every other pixel has the
    background logit.
    """

    def __init__(self, *, input_dim: int, num_classes: int, gain: float = 1.0) -> None:
        super().__init__()
        self._num_classes = int(num_classes)
        self._gain = float(gain)

    @property
    def num_classes(self) -> int:
        return self._num_classes

    def forward(self, X):
        colours = torch.round((X * 0.25 + 0.5) * 255).long()  # the fake encoder's normalisation
        batch, _, rows, cols = X.shape
        logits = torch.full((batch, self._num_classes, rows * 8, cols * 8), BACKGROUND_LOGIT)
        b, r, c = torch.nonzero((colours[:, 0] >= 254) & (colours[:, 1] < 64), as_tuple=True)
        green, blue, kind = colours[b, 1, r, c], colours[b, 2, r, c], 255 - colours[b, 0, r, c]
        logits[b, kind, r * 8 + green // 8, c * 8 + green % 8] = self._gain * blue.float() / 20
        return logits


def marker_slide(height: int, width: int, markers) -> np.ndarray:
    """An RGB image of 8 px blocks: one marker block per ``(x, y, blue)`` or ``(x, y, blue,
    class)``, its peak at pixel ``(x, y)`` with logit ``blue / 20`` in class 0 or 1; every
    other block is the background."""
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[...] = BACKGROUND_RGB
    for x, y, blue, *kind in markers:
        block_x, block_y = x // 8 * 8, y // 8 * 8
        red = 255 - (kind[0] if kind else 0)
        image[block_y : block_y + 8, block_x : block_x + 8] = (red, 8 * (y % 8) + x % 8, blue)
    return image


def score(blue: float, gain: float = 1.0) -> float:
    """The score of a marker peak of logit ``gain * blue / 20``."""
    return float(torch.sigmoid(torch.tensor(gain * blue / 20, dtype=torch.float32)))


# --- a decoder that fails ---------------------------------------------------------------- #


class FailingDecoder(Decoder):
    """Raises a ``ValueError`` on every forward. A bundle names it by its dotted path,
    ``FAILING_DECODER``, so a device worker process imports it too and fails there."""

    MESSAGE = "this decoder fails on every batch"

    def __init__(self, *, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self._num_classes = int(num_classes)

    @property
    def num_classes(self) -> int:
        return self._num_classes

    def forward(self, X):
        raise ValueError(self.MESSAGE)


#: The decoder leaf of a bundle whose model fails: :class:`FailingDecoder` by its dotted path.
FAILING_DECODER = {"name": f"{__name__}.FailingDecoder", "params": {}}
