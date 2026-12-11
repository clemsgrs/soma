"""Whole-slide prediction: a segmentation bundle trained on ROIs, then ``soma predict``
and ``soma evaluate``; a detection bundle trained on ROIs, then ``soma predict`` and
``soma evaluate``.

The segmentation run trains on the dense segmentation ROIs (discs of two colours on
background) over the weight-free ``fake`` encoder's cached grids. ``soma predict`` then
cuts larger slides with the same discs into hs2p's slide grid, runs the bundle over every
tile behind its frozen encoder stage, and writes one label TIFF per slide. ``soma
evaluate`` scores the maps against the slides' annotation rasters.

The slides are predicted again with ``predict.probabilities: all``: each label map gets
one probability map per class beside it, and ``soma evaluate`` scores the directory as
before, also once the probability maps are deleted.

The same slides are predicted again with ``predict.stitch: average``: each map pixel is
the argmax of the Hann-weighted mean softmax of the tiles that cover it. Then they are
predicted with the annotation rasters as their masks, with and without
``predict.restrict_to_mask``: restricted, the map is 0 where the raster is not annotated.

The detection run trains on the dense detection ROIs (small squares of two colours, their
centres the points). ``soma predict`` writes one points parquet per slide, and ``soma
evaluate`` scores the points against the slide's annotated cells. ``predict.stitch:
average`` is refused for the detection bundle before any slide is read.

The runs read their ROIs with OpenSlide, and their bundles record that reader. The
prediction configs name no slide reader, so ``soma predict`` reads the slides with
OpenSlide too.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import tifffile
import yaml

from soma.cli import main as soma_main
from soma.evaluation.detection import match_points
from tests.e2e.harness import CPU_EXECUTION, CPU_LOADER, learner_section, run_soma, sha256, trainer_section
from tests.e2e.synthetic import (
    BACKGROUND,
    CLASS_COLOURS,
    SPACING_UM,
    make_dense_dataset,
    make_segmentation_slides,
    noisy,
    write_tiff,
)

ROI_PX = 96
#: The rows each annotation raster leaves out (255, the bundle's ignore value).
IGNORED_ROWS = 16


def dense_config(tmp_path, encoder_name, kind, *, head, metrics, epochs):
    """A run over the ``kind`` dense ROIs, cached through the ``fake`` encoder."""
    dataset_csv, splits_csv = make_dense_dataset(tmp_path / "data", kind, size=ROI_PX)
    return {
        "run": {"output_dir": str(tmp_path / "runs"), "seed": 0},
        "cohort": {"records": str(dataset_csv), "splits": str(splits_csv)},
        "features": {
            "kind": "cached",
            "encoder": {"name": encoder_name},
            "extraction": {
                "tiling": {
                    "requested_spacing_um": SPACING_UM,
                    "requested_tile_size_px": ROI_PX,
                    "tolerance": 0.05,
                    "overlap": 0.0,
                    "backend": "openslide",
                },
            },
            "execution": {**CPU_EXECUTION, "precision": "fp32", "batch_size": 8},
            "cache": {"enabled": True, "root_dir": str(tmp_path / "cache")},
        },
        "loaders": {"batch_size": 4, **CPU_LOADER},
        "learner": learner_section(
            "dense",
            {"decoder": {"name": "lightweight_conv"}, "head": head},
            learning_rate=3e-3,
            normalization={"method": "zscore"},
        ),
        "trainer": trainer_section(epochs),
        "evaluation": {"metrics": metrics},
    }


def segmentation_config(tmp_path, encoder_name):
    return dense_config(
        tmp_path,
        encoder_name,
        "segmentation",
        head={"name": "segmentation", "params": {"num_classes": 3}},
        metrics=["mean_dice"],
        epochs=20,
    )


def write_disc_slide(root, sample_id, *, height, width, seed):
    """A slide of discs of both classes on background, a mask of tissue everywhere, an
    annotation raster, and the slide's class of each pixel (0 background, 1 and 2 the
    discs). The annotation raster holds the classes, except in its first rows (ignored)."""
    rng = np.random.default_rng(seed)
    image = np.empty((height, width, 3), dtype=np.int16)
    image[:] = BACKGROUND
    truth = np.zeros((height, width), dtype=np.uint8)
    yy, xx = np.ogrid[:height, :width]
    for cls in (1, 2):
        for _ in range(8):
            x, y = int(rng.integers(16, width - 16)), int(rng.integers(16, height - 16))
            disc = (xx - x) ** 2 + (yy - y) ** 2 < int(rng.integers(8, 16)) ** 2
            truth[disc] = cls
            image[disc] = CLASS_COLOURS[cls]
    write_tiff(root / f"{sample_id}.tif", noisy(image, rng, 10))
    annotation = truth.copy()
    annotation[:IGNORED_ROWS] = 255
    resolution = (1e4 / SPACING_UM, 1e4 / SPACING_UM)
    for name, raster in (("mask", np.ones((height, width), dtype=np.uint8)), ("annotation", annotation)):
        tifffile.imwrite(
            root / f"{sample_id}_{name}.tif", raster, tile=(16, 16), resolution=resolution, resolutionunit="CENTIMETER"
        )
    row = {
        "sample_id": sample_id,
        "image_path": f"slides/{sample_id}.tif",
        "mask_path": f"slides/{sample_id}_mask.tif",
        "label_mask_path": f"slides/{sample_id}_annotation.tif",
    }
    return row, truth


def class_counts(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Each class's (pixels predicted and true, predicted, true)."""
    return np.array(
        [[((predicted == c) & (truth == c)).sum(), (predicted == c).sum(), (truth == c).sum()] for c in (0, 1, 2)]
    )


def dice(counts: np.ndarray) -> np.ndarray:
    return 2 * counts[:, 0] / (counts[:, 1] + counts[:, 2])


def mean_dice(predicted: np.ndarray, truth: np.ndarray) -> float:
    return float(dice(class_counts(predicted, truth)).mean())


def readers_of(opened, paths) -> list[str]:
    """The names of the hs2p readers that opened any of ``paths``."""
    wanted = {path.resolve() for path in paths}
    return sorted({reader for path, reader in opened if path in wanted})


def test_predict_writes_a_label_tiff_per_slide_from_a_trained_bundle(
    tmp_path, monkeypatch, encoder_name, encoded_images, opened_files, new_artifact
):
    artifact = new_artifact("predict_segmentation_slides")
    run = run_soma(segmentation_config(tmp_path, encoder_name), tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)

    (tmp_path / "slides").mkdir()
    rows, truths = [], {}
    for k, (height, width) in enumerate(((288, 384), (272, 330))):  # the second is no multiple of the tile
        row, truths[f"slide{k}"] = write_disc_slide(tmp_path / "slides", f"slide{k}", height=height, width=width, seed=k)
        rows.append(row)
    pd.DataFrame(rows).to_csv(tmp_path / "slides.csv", index=False)
    config = {
        "predict": {"output_dir": "predictions", "bundles": str(run.run_dir.relative_to(tmp_path)), "batch_size": 8},
        "cohort": {"records": "slides.csv"},
        # No slide reader: the bundle's. The masks are read with tifffile.
        "extraction": {"tiling": {"overlap": 0.5, "mask_backend": "tifffile"}},
    }
    (tmp_path / "predict.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    monkeypatch.chdir(tmp_path)  # the config's relative paths resolve against the working directory
    slides = [tmp_path / "slides" / f"{row['sample_id']}.tif" for row in rows]
    annotations = [tmp_path / row["label_mask_path"] for row in rows]
    encoded_images.clear()
    opened_files.clear()

    soma_main(["predict", "predict.yaml"])
    tiles_encoded = sum(encoded_images)

    output_dir = tmp_path / "predictions"
    plan = yaml.safe_load((output_dir / "plan.yaml").read_text())
    # The run directory stands for its bundle, and every path is absolute.
    artifact.check_equal("plan/bundles", plan["predict"]["bundles"] == [str(run.run_dir / "bundle")], True)
    artifact.check_equal("plan/records", plan["cohort"]["records"] == str(tmp_path / "slides.csv"), True)
    artifact.check_equal("plan/output_dir", plan["predict"]["output_dir"] == str(output_dir), True)
    artifact.check_equal("plan/tile_size_px", plan["extraction"]["tiling"]["requested_tile_size_px"], ROI_PX)
    artifact.check_equal("plan/spacing_um", plan["extraction"]["tiling"]["requested_spacing_um"], SPACING_UM)
    # The bundle's slide reader is planned, and every slide is read with it.
    artifact.check_equal("plan/backend", plan["extraction"]["tiling"]["backend"], "openslide")
    artifact.check_equal("plan/stitch", plan["predict"]["stitch"], "pick_one")
    artifact.check_equal("predict/slide_readers", readers_of(opened_files, slides), ["openslide"])
    artifact.check_at_least("tiles_encoded", tiles_encoded, 1)
    index = pd.read_parquet(output_dir / "index.parquet")
    artifact.check_equal("index/sample_ids", list(index.sample_id), ["slide0", "slide1"])
    label_maps = {}
    for row in index.itertuples():
        path = output_dir / row.path
        with tifffile.TiffFile(path) as tiff:
            label_map = label_maps[row.sample_id] = tiff.pages[0].asarray()
            metadata = json.loads(tiff.pages[0].description)
        truth = truths[row.sample_id]
        artifact.check_equal(f"{row.sample_id}/shape", list(label_map.shape), list(truth.shape))
        artifact.check_equal(f"{row.sample_id}/not_predicted", int((label_map == 0).sum()), 0)
        artifact.check_at_least(f"{row.sample_id}/mean_dice", mean_dice(label_map.astype(int) - 1, truth), 0.8)
        artifact.check_equal(
            f"{row.sample_id}/values",
            metadata["values"],
            {"0": "not predicted", "1": "class_0", "2": "class_1", "3": "class_2"},
        )
    record = json.loads((output_dir / index.path[0]).with_suffix(".json").read_text())
    artifact.check_equal("record/num_tiles", record["num_tiles"], 6 * 8)
    provenance = json.loads((output_dir / "provenance.json").read_text())
    artifact.check_equal("provenance/bundles", len(provenance["bundles"]), 1)

    # The plan replays: every slide is done, so nothing is encoded and no map changes.
    # (The maps' metadata names the bundle's absolute path, so their digests are not
    # recorded: they differ from one session's temporary directory to the next.)
    maps = {row.sample_id: sha256(output_dir / row.path) for row in index.itertuples()}
    encoded_images.clear()
    soma_main(["predict", "predictions/plan.yaml"])
    artifact.check_equal("replay/tiles_encoded", sum(encoded_images), 0)
    replayed = {row.sample_id: sha256(output_dir / row.path) for row in index.itertuples()}
    artifact.check_equal("replay/maps_unchanged", replayed == maps, True)

    # soma evaluate on the output directory: the maps, streamed against the annotation
    # rasters, score what the arrays give by hand once the ignored rows are left out. The
    # slides and the rasters are read with the readers of plan.yaml.
    opened_files.clear()
    soma_main(
        ["evaluate", "predictions", "--cohort", "slides.csv", "--metrics", "mean_dice",
         "dataset_global_mean_dice", "--out", "evaluation.json"]
    )
    artifact.check_equal("evaluate/slide_readers", readers_of(opened_files, slides), ["openslide"])
    artifact.check_equal("evaluate/annotation_readers", readers_of(opened_files, annotations), ["tifffile"])
    scored = json.loads((tmp_path / "evaluation.json").read_text())
    counts = {
        sid: class_counts(label_maps[sid][IGNORED_ROWS:].astype(int) - 1, truths[sid][IGNORED_ROWS:])
        for sid in truths
    }
    per_slide = float(np.mean([dice(c).mean() for c in counts.values()]))
    pooled = float(dice(sum(counts.values())).mean())
    artifact.check_equal("evaluate/num_samples", scored["num_samples"], 2)
    artifact.check_equal("evaluate/mean_dice", round(scored["metrics"]["mean_dice"], 6), round(per_slide, 6))
    artifact.check_equal(
        "evaluate/dataset_global_mean_dice", round(scored["metrics"]["dataset_global_mean_dice"], 6), round(pooled, 6)
    )
    for row in scored["per_sample"]:
        height, width = truths[row["sample_id"]].shape
        artifact.check_equal(f"evaluate/{row['sample_id']}/annotated_px", row["annotated_px"], (height - IGNORED_ROWS) * width)
        artifact.check_equal(f"evaluate/{row['sample_id']}/not_predicted_fraction", row["not_predicted_fraction"], 0.0)
        artifact.check_equal(
            f"evaluate/{row['sample_id']}/tp_class_1", row["tp_class_1"], int(counts[row["sample_id"]][1, 0])
        )

    # --backend and --mask-backend replace the readers of plan.yaml. Both readers decode
    # the same pixels here, so the scores do not change.
    opened_files.clear()
    soma_main(
        ["evaluate", "predictions", "--cohort", "slides.csv", "--metrics", "mean_dice",
         "dataset_global_mean_dice", "--backend", "tifffile", "--mask-backend", "pil", "--out", "readers.json"]
    )
    artifact.check_equal("evaluate_readers/slide_readers", readers_of(opened_files, slides), ["tifffile"])
    artifact.check_equal("evaluate_readers/annotation_readers", readers_of(opened_files, annotations), ["pil"])
    rescored = json.loads((tmp_path / "readers.json").read_text())
    artifact.check_equal("evaluate_readers/metrics", rescored["metrics"], scored["metrics"])
    artifact.check_equal("evaluate_readers/per_sample", rescored["per_sample"] == scored["per_sample"], True)

    # --num-workers scores the slides in worker processes, with the same scores and rows,
    # in the same order. The file recorder does not reach the spawned workers, so a main
    # process that opens neither a slide nor a raster shows the reads happened in them.
    opened_files.clear()
    soma_main(
        ["evaluate", "predictions", "--cohort", "slides.csv", "--metrics", "mean_dice",
         "dataset_global_mean_dice", "--num-workers", "2", "--out", "workers.json"]
    )
    artifact.check_equal("evaluate_workers/main_process_readers", readers_of(opened_files, slides + annotations), [])
    in_workers = json.loads((tmp_path / "workers.json").read_text())
    artifact.check_equal("evaluate_workers/metrics", in_workers["metrics"], scored["metrics"])
    artifact.check_equal("evaluate_workers/per_sample", in_workers["per_sample"] == scored["per_sample"], True)

    # predict.probabilities: all writes, beside each label map, one probability map per
    # class: the label map's size, tile size, spacing and pyramid, uint8 values p x 255,
    # and metadata that names the class and the label map. The label maps are those of the
    # first run, byte for byte. soma evaluate scores the directory as the first run's, and
    # still does once its probability maps are deleted.
    probing = {**config, "predict": {**config["predict"], "output_dir": "probabilities", "probabilities": "all"}}
    (tmp_path / "probabilities.yaml").write_text(yaml.safe_dump(probing, sort_keys=False))
    soma_main(["predict", "probabilities.yaml"])
    probabilities_dir = tmp_path / "probabilities"
    probed_plan = yaml.safe_load((probabilities_dir / "plan.yaml").read_text())
    artifact.check_equal("probabilities/plan/probabilities", probed_plan["predict"]["probabilities"], "all")
    probed = pd.read_parquet(probabilities_dir / "index.parquet")
    artifact.check_equal("probabilities/index/sample_ids", list(probed.sample_id), ["slide0", "slide1"])
    shared_keys = (
        "sample_id", "ensemble", "read_spacing_um", "tile_size_px", "overlap", "stitch", "restrict_to_mask", "bundles"
    )
    for row in probed.itertuples():
        sid = row.sample_id
        label_path = probabilities_dir / row.path
        artifact.check_equal(f"probabilities/{sid}/label_map_unchanged", sha256(label_path) == sha256(output_dir / row.path), True)
        with tifffile.TiffFile(label_path) as tiff:
            label_page = tiff.pages[0]
            label_layout = (label_page.shape, label_page.tilelength, label_page.tilewidth, label_page.resolution)
            label_levels = [level.shape for level in tiff.series[0].levels]
            label_metadata = json.loads(label_page.description)
        paths = json.loads(row.probability_paths)
        # The bundle's directory is named after the run's, which is new in each session.
        directory, label_file = row.path.split("/")
        expected_paths = {f"class_{k}": f"{directory}/{sid}.class-{k}.tif" for k in range(3)}
        artifact.check_equal(f"probabilities/{sid}/paths", paths == expected_paths, True)
        record = json.loads(label_path.with_suffix(".json").read_text())
        artifact.check_equal(
            f"probabilities/{sid}/record", record["probabilities"], {f"class_{k}": f"{sid}.class-{k}.tif" for k in range(3)}
        )
        stack = []
        for k, (name, relative) in enumerate(paths.items()):
            with tifffile.TiffFile(probabilities_dir / relative) as tiff:
                page = tiff.pages[0]
                layout = (page.shape, page.tilelength, page.tilewidth, page.resolution)
                levels = [level.shape for level in tiff.series[0].levels]
                metadata = json.loads(page.description)
                stack.append(page.asarray())
            artifact.check_equal(f"probabilities/{sid}/class_{k}/dtype", str(stack[-1].dtype), "uint8")
            artifact.check_equal(f"probabilities/{sid}/class_{k}/shape", list(stack[-1].shape), list(truths[sid].shape))
            artifact.check_equal(f"probabilities/{sid}/class_{k}/layout_as_label_map", layout == label_layout, True)
            artifact.check_equal(f"probabilities/{sid}/class_{k}/levels_as_label_map", levels == label_levels, True)
            artifact.check_equal(
                f"probabilities/{sid}/class_{k}/metadata",
                {key: metadata[key] for key in ("kind", "class", "class_index", "scale", "label_map")},
                {"kind": "class_probability", "class": name, "class_index": k, "scale": 255, "label_map": label_file},
            )
            artifact.check_equal(
                f"probabilities/{sid}/class_{k}/metadata_as_label_map",
                {key: metadata[key] for key in shared_keys} == {key: label_metadata[key] for key in shared_keys},
                True,
            )
        # Where one class map holds the highest value, that class is the label map's; the
        # three values of a pixel add up to 255 within 1.5.
        stack = np.stack(stack)
        unique = (stack == stack.max(axis=0)).sum(axis=0) == 1
        agree = stack.argmax(axis=0)[unique] == label_maps[sid][unique].astype(int) - 1
        artifact.check_equal(f"probabilities/{sid}/argmax_is_the_label", bool(agree.all()), True)
        artifact.check_at_least(f"probabilities/{sid}/unique_top_fraction", float(unique.mean()), 0.9)
        artifact.check_at_most(f"probabilities/{sid}/sum_error", float(np.abs(stack.astype(int).sum(axis=0) - 255).max()), 1.5)
    for name, label in (("with_maps", "probabilities"), ("maps_deleted", "probabilities_deleted")):
        if name == "maps_deleted":
            for path in sorted(probabilities_dir.glob("*/*.class-*.tif")):
                path.unlink()
        soma_main(
            ["evaluate", "probabilities", "--cohort", "slides.csv", "--metrics", "mean_dice",
             "dataset_global_mean_dice", "--out", f"{label}.json"]
        )
        rescored = json.loads((tmp_path / f"{label}.json").read_text())
        artifact.check_equal(f"probabilities/evaluate_{name}/metrics", rescored["metrics"], scored["metrics"])
        artifact.check_equal(f"probabilities/evaluate_{name}/per_sample", rescored["per_sample"] == scored["per_sample"], True)
    artifact.check_equal("probabilities/maps_deleted", sorted(probabilities_dir.glob("*/*.class-*.tif")), [])

    # stitch: average over the same tiles: as many tiles are encoded, every pixel is
    # predicted, the maps score as well, and the stitch is recorded in the plan and the maps.
    averaging = {**config, "predict": {**config["predict"], "output_dir": "averaged", "stitch": "average"}}
    (tmp_path / "average.yaml").write_text(yaml.safe_dump(averaging, sort_keys=False))
    encoded_images.clear()
    soma_main(["predict", "average.yaml"])
    averaged_dir = tmp_path / "averaged"
    averaged_plan = yaml.safe_load((averaged_dir / "plan.yaml").read_text())
    artifact.check_equal("average/plan/stitch", averaged_plan["predict"]["stitch"], "average")
    artifact.check_equal("average/tiles_encoded", sum(encoded_images), tiles_encoded)
    averaged = pd.read_parquet(averaged_dir / "index.parquet")
    artifact.check_equal("average/index/sample_ids", list(averaged.sample_id), ["slide0", "slide1"])
    for row in averaged.itertuples():
        with tifffile.TiffFile(averaged_dir / row.path) as tiff:
            label_map = tiff.pages[0].asarray()
            metadata = json.loads(tiff.pages[0].description)
        truth = truths[row.sample_id]
        artifact.check_equal(f"average/{row.sample_id}/shape", list(label_map.shape), list(truth.shape))
        artifact.check_equal(f"average/{row.sample_id}/not_predicted", int((label_map == 0).sum()), 0)
        artifact.check_equal(f"average/{row.sample_id}/not_predicted_fraction", row.not_predicted_fraction, 0.0)
        artifact.check_at_least(f"average/{row.sample_id}/mean_dice", mean_dice(label_map.astype(int) - 1, truth), 0.8)
        artifact.check_equal(f"average/{row.sample_id}/metadata_stitch", metadata["stitch"], "average")
        # The two stitches differ only near the tiles' seams.
        changed = float((label_map != label_maps[row.sample_id]).mean())
        artifact.check_at_most(f"average/{row.sample_id}/changed_fraction", changed, 0.05)

    # split: tiles on two CPU device workers: each slide's tiles are dealt to both in
    # chunks of one batch, and with either stitch the maps, records and index are byte for
    # byte those of one device. This process only stitches: it encodes no tile.
    maps_dir = index.path[0].split("/", 1)[0]
    for stitch, alone in (("pick_one", output_dir), ("average", averaged_dir)):
        name = f"split_{stitch}"
        split = {**config, "predict": {**config["predict"], "output_dir": name, "stitch": stitch, "devices": ["cpu", "cpu"], "split": "tiles"}}
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(split, sort_keys=False))
        encoded_images.clear()
        soma_main(["predict", f"{name}.yaml"])
        split_dir = tmp_path / name
        artifact.check_equal(f"{name}/plan/split", yaml.safe_load((split_dir / "plan.yaml").read_text())["predict"]["split"], "tiles")
        artifact.check_equal(f"{name}/main_process_tiles_encoded", sum(encoded_images), 0)
        artifact.check_equal(f"{name}/files_unchanged", files_of(split_dir / maps_dir) == files_of(alone / maps_dir), True)
        same_index = pd.read_parquet(split_dir / "index.parquet").equals(pd.read_parquet(alone / "index.parquet"))
        artifact.check_equal(f"{name}/index_unchanged", same_index, True)
        logs = {path.name: path.read_text() for path in sorted((split_dir / "logs").iterdir())}
        artifact.check_equal(f"{name}/logs", sorted(logs), ["worker_0.log", "worker_1.log"])
        for sample_id in ("slide0", "slide1"):
            took_part = [f"slide {sample_id}:" in text for text in logs.values()]
            artifact.check_equal(f"{name}/{sample_id}/both_workers", took_part, [True, True])

    # predict.restrict_to_mask with the annotation raster as mask_path: min_coverage 0 keeps
    # every tile the raster's annotated values (0, 1 and 2) touch, here every tile, and the
    # map is 0 where the raster is not annotated (255, its first rows). With and without
    # the flag, the maps are the same in scope, and soma evaluate, which leaves out the
    # rows that are not annotated, gives the same rows and scores.
    pd.DataFrame([{**row, "mask_path": row["label_mask_path"]} for row in rows]).to_csv(
        tmp_path / "annotated.csv", index=False
    )
    annotated = {"pixel_mapping": {"unannotated": [255], "annotated": [0, 1, 2]}, "min_coverage": {"annotated": 0}}
    restricting, scores = {}, {}
    for restrict in (False, True):
        name = f"restricted_{str(restrict).lower()}"
        (tmp_path / f"{name}.yaml").write_text(
            yaml.safe_dump(
                {
                    "predict": {**config["predict"], "output_dir": name, "restrict_to_mask": restrict},
                    "cohort": {"records": "annotated.csv"},
                    "extraction": {**config["extraction"], "masks": annotated},
                },
                sort_keys=False,
            )
        )
        soma_main(["predict", f"{name}.yaml"])
        soma_main(["evaluate", name, "--cohort", "annotated.csv", "--metrics", "mean_dice", "--out", f"{name}.json"])
        restricting[restrict] = pd.read_parquet(tmp_path / name / "index.parquet")
        scores[restrict] = json.loads((tmp_path / f"{name}.json").read_text())
    restricted_plan = yaml.safe_load((tmp_path / "restricted_true" / "plan.yaml").read_text())
    artifact.check_equal("restrict/plan/restrict_to_mask", restricted_plan["predict"]["restrict_to_mask"], True)
    artifact.check_equal("restrict/num_tiles", list(restricting[True].num_tiles), list(index.num_tiles))
    artifact.check_equal("restrict/unrestricted/num_tiles", list(restricting[False].num_tiles), list(index.num_tiles))
    for on, off in zip(restricting[True].itertuples(), restricting[False].itertuples()):
        with tifffile.TiffFile(tmp_path / "restricted_true" / on.path) as tiff:
            restricted = tiff.pages[0].asarray()
            metadata = json.loads(tiff.pages[0].description)
        with tifffile.TiffFile(tmp_path / "restricted_false" / off.path) as tiff:
            unrestricted = tiff.pages[0].asarray()
        sid = on.sample_id
        artifact.check_equal(f"restrict/{sid}/shape", list(restricted.shape), list(truths[sid].shape))
        artifact.check_equal(f"restrict/{sid}/metadata", metadata["restrict_to_mask"], True)
        # Unrestricted, the tiles are the first run's, and so is the map: every pixel predicted.
        artifact.check_equal(f"restrict/{sid}/unrestricted_map", np.array_equal(unrestricted, label_maps[sid]), True)
        artifact.check_equal(f"restrict/{sid}/out_of_scope_px", int(np.count_nonzero(restricted[:IGNORED_ROWS])), 0)
        artifact.check_equal(
            f"restrict/{sid}/in_scope_as_unrestricted",
            np.array_equal(restricted[IGNORED_ROWS:], unrestricted[IGNORED_ROWS:]),
            True,
        )
        # Every in-scope pixel is predicted, so none counts as not predicted.
        artifact.check_equal(f"restrict/{sid}/not_predicted_fraction", on.not_predicted_fraction, 0.0)
    same_rows = scores[True]["per_sample"] == scores[False]["per_sample"]
    artifact.check_equal("restrict/evaluate/per_sample", same_rows, True)
    artifact.check_equal("restrict/evaluate/metrics", scores[True]["metrics"], scores[False]["metrics"])
    artifact.assert_passed()


# --- detection --------------------------------------------------------------------------- #

#: The detection head's matching distance in um; its NMS distance is the same.
MATCH_DISTANCE_UM = 3.0
#: The run's classes: the ROIs' points hold id 0 for the light cells and 1 for the dark.
CLASSES = {"light": [0], "dark": [1]}
#: The id of the one point each ROI's points file also holds, on the background: dropped.
DROPPED = 2
#: The first level-0 column the slide's ignore mask marks not annotated.
IGNORED_FROM_PX = 224


def detection_config(tmp_path, encoder_name):
    config = dense_config(
        tmp_path,
        encoder_name,
        "detection",
        head={
            "name": "detection",
            "params": {"classes": CLASSES, "drop": [DROPPED], "match_distance": MATCH_DISTANCE_UM, "sigma": 1.5},
        },
        metrics=["mean_f1", "f1_per_class"],
        epochs=30,
    )
    for points_path in pd.read_csv(config["cohort"]["records"]).points_path:
        points = pd.read_csv(points_path)
        dropped = pd.DataFrame([{"x": 2, "y": 2, "class": DROPPED}])
        pd.concat([points, dropped], ignore_index=True).to_csv(points_path, index=False)
    return config


def write_cell_slide(root, sample_id, *, height, width, seed):
    """A slide of 11 px cells of both classes on background, one near each node of a
    32 px lattice (some on the seams of a 96 px grid at overlap 0.5), and a mask of tissue
    everywhere. Returns its row and the cells' ``(x, y, class)``, the class from 0."""
    rng = np.random.default_rng(seed)
    image = np.empty((height, width, 3), dtype=np.int16)
    image[:] = BACKGROUND
    cells = []
    for y0 in range(16, height - 15, 32):
        for x0 in range(16, width - 15, 32):
            x, y = (int(v) for v in np.array([x0, y0]) + rng.integers(-6, 7, 2))
            x, y = min(max(x, 6), width - 7), min(max(y, 6), height - 7)
            cls = int(rng.integers(1, 3))
            image[y - 5 : y + 6, x - 5 : x + 6] = CLASS_COLOURS[cls]
            cells.append((x, y, cls - 1))
    write_tiff(root / f"{sample_id}.tif", noisy(image, rng, 10))
    resolution = (1e4 / SPACING_UM, 1e4 / SPACING_UM)
    tifffile.imwrite(
        root / f"{sample_id}_mask.tif",
        np.ones((height, width), dtype=np.uint8),
        tile=(16, 16),
        resolution=resolution,
        resolutionunit="CENTIMETER",
    )
    row = {"sample_id": sample_id, "image_path": f"slides/{sample_id}.tif", "mask_path": f"slides/{sample_id}_mask.tif"}
    return row, np.asarray(cells, dtype=np.float64)


def closest_same_class_px(points: pd.DataFrame) -> float:
    """The smallest distance between two points of one class (inf without a pair)."""
    closest = np.inf
    for _, group in points.groupby("class"):
        xy = group[["x", "y"]].to_numpy()
        if len(xy) > 1:
            distances = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
            closest = min(closest, float(distances[np.triu_indices(len(xy), 1)].min()))
    return closest


def test_predict_writes_a_points_parquet_per_slide_from_a_trained_bundle(
    tmp_path, monkeypatch, encoder_name, encoded_images, opened_files, capsys, new_artifact
):
    artifact = new_artifact("predict_detection_slides")
    run = run_soma(detection_config(tmp_path, encoder_name), tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)

    (tmp_path / "slides").mkdir()
    row, cells = write_cell_slide(tmp_path / "slides", "slide0", height=192, width=288, seed=0)
    pd.DataFrame([row]).to_csv(tmp_path / "slides.csv", index=False)
    config = {
        "predict": {"output_dir": "predictions", "bundles": str(run.run_dir.relative_to(tmp_path)), "batch_size": 8},
        "cohort": {"records": "slides.csv"},
        # A 24 px (12 um) margin, wider than the 3 um NMS distance.
        "extraction": {"tiling": {"overlap": 0.5, "mask_backend": "tifffile"}},
    }
    (tmp_path / "predict.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    monkeypatch.chdir(tmp_path)
    encoded_images.clear()

    soma_main(["predict", "predict.yaml"])

    output_dir = tmp_path / "predictions"
    plan = yaml.safe_load((output_dir / "plan.yaml").read_text())
    artifact.check_equal("plan/bundles", plan["predict"]["bundles"] == [str(run.run_dir / "bundle")], True)
    artifact.check_equal("plan/backend", plan["extraction"]["tiling"]["backend"], "openslide")
    artifact.check_at_least("tiles_encoded", sum(encoded_images), 1)
    index = pd.read_parquet(output_dir / "index.parquet")
    # One parquet per slide, in a folder named after the bundle's run.
    artifact.check_equal("index/paths", list(index.path) == [f"{run.run_dir.name}/slide0.parquet"], True)
    artifact.check_equal("index/num_tiles", int(index.num_tiles[0]), 4 * 6)  # the 48 px lattice over 192 x 288
    path = output_dir / index.path[0]
    points = pd.read_parquet(path)
    artifact.check_equal("parquet/columns", list(points.columns), ["x", "y", "class", "score"])
    artifact.check_equal("index/num_points", int(index.num_points[0]), len(points))
    metadata = json.loads(pq.read_schema(path).metadata[b"soma"])
    preprocessing = json.loads((run.run_dir / "bundle" / "preprocessing.json").read_text())
    recorded = preprocessing["score_threshold"]
    # The bundle records the run's class scheme, and the parquet copies it in class order.
    artifact.check_equal("bundle/class_scheme", preprocessing["class_scheme"], {"classes": CLASSES, "drop": [DROPPED]})
    artifact.check_equal("metadata/kind", metadata["kind"], "slide_points")
    artifact.check_equal("metadata/classes", metadata["classes"], CLASSES)
    artifact.check_equal("metadata/class_order", list(metadata["classes"]), list(CLASSES))
    artifact.check_equal("metadata/drop", metadata["drop"], [DROPPED])
    artifact.check_equal("metadata/match_distance_um", metadata["match_distance_um"], MATCH_DISTANCE_UM)
    artifact.check_equal("metadata/nms_distance_um", metadata["nms_distance_um"], MATCH_DISTANCE_UM)
    artifact.check_equal("metadata/level0_spacing_um", metadata["level0_spacing_um"], SPACING_UM)
    artifact.check_equal("metadata/threshold", metadata["threshold"] == recorded, True)
    # The seam NMS leaves no two points of one class closer than the NMS distance.
    artifact.check_at_least("points/closest_same_class_px", closest_same_class_px(points), MATCH_DISTANCE_UM / SPACING_UM)
    # No threshold is applied to the rows: the parquet keeps the peaks below the bundle's.
    names = list(metadata["classes"])
    thresholds = recorded if isinstance(recorded, dict) else {name: recorded for name in names}
    cut = points["class"].map(lambda c: thresholds[names[c]])
    artifact.check_at_least("points/below_threshold", int((points.score < cut).sum()), 1)
    # The points land on the drawn cells in level-0 pixels: every cell is found by a point
    # of its class, and some score threshold scores the slide well. (The bundle's own
    # threshold, picked on two tune ROIs, is not the check.)
    f1 = {}
    for threshold in [0.0, *sorted(set(points.score))]:
        kept = points[points.score >= threshold]
        tp, fp, fn = match_points(
            kept[["x", "y"]].to_numpy(),
            kept["class"].to_numpy(),
            kept.score.to_numpy(),
            cells[:, :2],
            cells[:, 2].astype(np.int64),
            num_classes=2,
            delta=MATCH_DISTANCE_UM / SPACING_UM,
        ).sum(axis=0)
        f1[threshold] = (int(fn), round(float(2 * tp / (2 * tp + fp + fn)), 6))
    artifact.check_equal("slide0/cells_missed_at_min_score", f1[0.0][0], 0)
    artifact.check_at_least("slide0/best_f1", max(score for _, score in f1.values()), 0.8)

    # The plan replays: the slide is done, so nothing is encoded and the parquet is the same.
    before = sha256(path)
    encoded_images.clear()
    soma_main(["predict", "predictions/plan.yaml"])
    artifact.check_equal("replay/tiles_encoded", sum(encoded_images), 0)
    artifact.check_equal("replay/points_unchanged", sha256(path) == before, True)

    # split: tiles on two CPU device workers: the slide's 24 tiles are dealt to both in
    # chunks of one batch, and the points, record and index are byte for byte those of one
    # device. This process only finds the peaks and stitches them: it encodes no tile.
    split = {**config, "predict": {**config["predict"], "output_dir": "split", "devices": ["cpu", "cpu"], "split": "tiles"}}
    (tmp_path / "split.yaml").write_text(yaml.safe_dump(split, sort_keys=False))
    encoded_images.clear()
    soma_main(["predict", "split.yaml"])
    split_dir = tmp_path / "split"
    artifact.check_equal("split/main_process_tiles_encoded", sum(encoded_images), 0)
    artifact.check_equal("split/files_unchanged", files_of(split_dir / run.run_dir.name) == files_of(path.parent), True)
    same_index = pd.read_parquet(split_dir / "index.parquet").equals(pd.read_parquet(output_dir / "index.parquet"))
    artifact.check_equal("split/index_unchanged", same_index, True)
    took_part = ["slide slide0:" in log.read_text() for log in sorted((split_dir / "logs").iterdir())]
    artifact.check_equal("split/both_workers", took_part, [True, True])

    # soma evaluate on the output directory: the points at the bundle's threshold, against
    # the slide's cells. The annotated points hold the run's ids (0 light, 1 dark) and one
    # dropped point (id 2). The ignore mask, at a quarter of the slide's resolution, marks
    # the columns from x = 224 px not annotated.
    ignore = np.zeros((192 // 4, 288 // 4), dtype=np.uint8)
    ignore[:, IGNORED_FROM_PX // 4 :] = 255
    resolution = (1e4 / (4 * SPACING_UM), 1e4 / (4 * SPACING_UM))
    tifffile.imwrite(
        tmp_path / "slides" / "slide0_ignore.tif", ignore, tile=(16, 16), resolution=resolution, resolutionunit="CENTIMETER"
    )
    annotated = pd.DataFrame(cells, columns=["x", "y", "class"]).astype({"class": int})
    dropped = pd.DataFrame([{"x": 4, "y": 4, "class": DROPPED}])
    pd.concat([annotated, dropped], ignore_index=True).to_csv(tmp_path / "slides" / "slide0_points.csv", index=False)
    annotations = {"sample_id": "slide0", "points_path": "slides/slide0_points.csv", "ignore_mask_path": "slides/slide0_ignore.tif"}
    pd.DataFrame([annotations]).to_csv(tmp_path / "annotations.csv", index=False)

    soma_main(["evaluate", "predictions", "--cohort", "annotations.csv", "--metrics", "mean_f1", "f1_per_class", "--out", "points.json"])

    # By hand: the points at or above the bundle's threshold and the cells left of the
    # ignored columns. The cells sit on a 32 px lattice, at most 6 px off their node, so
    # no point is within 3 um (6 px) of two cells. Per class, a cell is found when a point
    # of its class is that close to it, and every other point is a false positive.
    def by_hand(threshold_of_row) -> np.ndarray:
        kept = points[(points.score >= threshold_of_row) & (np.rint(points.x) < IGNORED_FROM_PX)]
        seen = cells[np.rint(cells[:, 0]) < IGNORED_FROM_PX]
        counts = []
        for c in range(2):
            xy = kept.loc[kept["class"] == c, ["x", "y"]].to_numpy()
            nodes = seen[seen[:, 2] == c, :2]
            distances = np.sqrt(((nodes[:, None] - xy[None]) ** 2).sum(-1))
            found = int((distances <= MATCH_DISTANCE_UM / SPACING_UM).any(axis=1).sum())
            counts.append((found, len(xy) - found, len(nodes) - found))
        return np.asarray(counts)

    def check_scored(prefix: str, scored: dict, counts: np.ndarray) -> None:
        f1 = [2 * tp / (2 * tp + fp + fn) for tp, fp, fn in counts.tolist()]
        artifact.check_equal(f"{prefix}/num_samples", scored["num_samples"], 1)
        for c in range(2):
            artifact.check_equal(f"{prefix}/f1_class_{c}", round(scored["metrics"][f"f1_class_{c}"], 6), round(f1[c], 6))
        artifact.check_equal(f"{prefix}/mean_f1", round(scored["metrics"]["mean_f1"], 6), round(sum(f1) / 2, 6))
        (row,) = scored["per_sample"]
        recorded_counts = [[row[f"{kind}_class_{c}"] for kind in ("tp", "fp", "fn")] for c in range(2)]
        artifact.check_equal(f"{prefix}/counts", recorded_counts, counts.tolist())
        # The annotated area: the mask's 56 x 48 supervised pixels of 2 um x 2 um.
        artifact.check_equal(f"{prefix}/annotated_area_mm2", round(row["annotated_area_mm2"], 9), 56 * 48 * 4 / 1e6)

    check_scored("evaluate", json.loads((tmp_path / "points.json").read_text()), by_hand(cut))
    # --threshold replaces the bundle's: at 0 every peak is scored.
    soma_main(["evaluate", "predictions", "--cohort", "annotations.csv", "--threshold", "0", "--metrics", "mean_f1", "f1_per_class", "--out", "all.json"])
    check_scored("evaluate_threshold", json.loads((tmp_path / "all.json").read_text()), by_hand(0.0))

    # stitch: average is for segmentation only: the plan is refused before any slide is read.
    averaging = {**config, "predict": {**config["predict"], "output_dir": "averaged", "stitch": "average"}}
    (tmp_path / "average.yaml").write_text(yaml.safe_dump(averaging, sort_keys=False))
    opened_files.clear()
    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        soma_main(["predict", "average.yaml"])
    error = capsys.readouterr().err
    artifact.check_equal("average_refused/exit_code", refused.value.code, 2)
    artifact.check_equal(
        "average_refused/message", "predict.stitch: average applies to segmentation only" in error, True
    )
    artifact.check_equal("average_refused/names_detection", "detection bundles" in error, True)
    artifact.check_equal("average_refused/slide_readers", readers_of(opened_files, [tmp_path / "slides" / "slide0.tif"]), [])
    artifact.check_equal("average_refused/output_dir", (tmp_path / "averaged").exists(), False)
    artifact.assert_passed()


# --- rotating cross-validation ------------------------------------------------------------ #

#: The rotating-CV run's whole slides, and the ROIs it samples from them: nine a slide.
FOLD_SLIDE_PX = 192
FOLD_ROI_PX = 64
NUM_FOLDS = 3


def rotating_splits(path, sample_ids) -> dict[int, list[str]]:
    """Three folds over six slides: fold ``k`` tests slides ``2k`` and ``2k + 1``, tunes on
    the next one and trains on the other three. Returns each fold's test slides."""
    rows, tests = [], {}
    for fold in range(NUM_FOLDS):
        tests[fold] = sample_ids[2 * fold : 2 * fold + 2]
        tune = sample_ids[(2 * fold + 2) % len(sample_ids)]
        for sample_id in sample_ids:
            split = "test" if sample_id in tests[fold] else "tune" if sample_id == tune else "train"
            rows.append({"sample_id": sample_id, "split": split, "fold": fold})
    pd.DataFrame(rows).to_csv(path, index=False)
    return tests


def whole_slide_config(tmp_path, encoder_name, slides_csv, splits_csv):
    """Segmentation over ROIs sampled from whole slides by their annotation rasters. The
    slides are read with OpenSlide and the rasters with tifffile."""
    return {
        "run": {"output_dir": str(tmp_path / "runs"), "seed": 0},
        "cohort": {"records": str(slides_csv), "splits": str(splits_csv)},
        "features": {
            "kind": "cached",
            "encoder": {"name": encoder_name},
            "extraction": {
                "tiling": {
                    "requested_spacing_um": SPACING_UM,
                    "requested_tile_size_px": FOLD_ROI_PX,
                    "tolerance": 0.05,
                    "overlap": 0.0,
                    "backend": "openslide",
                    "mask_backend": "tifffile",
                },
                "masks": {
                    "pixel_mapping": {"background": 0, "light": 1, "dark": 2},
                    "min_coverage": {"background": 0.0, "light": 0.0, "dark": 0.0},
                    "output_mode": "merged",
                },
            },
            "dense": {"spacing_um": SPACING_UM, "target_size": FOLD_ROI_PX, "backend": "openslide"},
            "execution": {**CPU_EXECUTION, "batch_size": 8},
            "cache": {"enabled": True, "root_dir": str(tmp_path / "cache")},
        },
        "loaders": {"batch_size": 4, **CPU_LOADER},
        "learner": learner_section(
            "dense",
            {
                "decoder": {"name": "lightweight_conv"},
                "head": {"name": "segmentation", "params": {"classes": {"background": [0], "light": [1], "dark": [2]}}},
            },
            learning_rate=3e-3,
            normalization={"method": "zscore"},
        ),
        "trainer": trainer_section(3),
        "evaluation": {"metrics": ["mean_dice"], "save_overlays": False},
    }


def files_of(directory) -> dict[str, str]:
    return {path.name: sha256(path) for path in sorted(directory.iterdir())}


def test_predict_gives_each_fold_bundle_the_slides_its_fold_held_out(
    tmp_path, monkeypatch, encoder_name, new_artifact
):
    """A 3-fold rotating cross-validation, each fold with its own test slides. One
    ``soma predict`` with ``cohort.fold: bundle`` predicts each fold's bundle on its own
    fold's test slides, and writes the files of three calls with an explicit fold. With
    ``predict.split: tiles`` on two CPU devices, it and calls with several bundles and an
    ensemble write the files of one device."""
    artifact = new_artifact("predict_rotating_cv_folds")
    slides_csv, _ = make_segmentation_slides(tmp_path / "data", size=FOLD_SLIDE_PX)
    slides = pd.read_csv(slides_csv)
    tests = rotating_splits(tmp_path / "splits.csv", list(slides.sample_id))
    run = run_soma(whole_slide_config(tmp_path, encoder_name, slides_csv, tmp_path / "splits.csv"), tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)
    recorded = [json.loads((run.run_dir / f"fold_{k}" / "bundle" / "provenance.json").read_text()) for k in range(NUM_FOLDS)]
    artifact.check_equal("bundles/folds", [(entry["fold"], entry["num_folds"]) for entry in recorded], [(k, NUM_FOLDS) for k in range(NUM_FOLDS)])
    digests = [entry.get("fold_assignments") for entry in recorded]
    artifact.check_equal("bundles/fold_assignments_distinct", len({str(d) for d in digests}), NUM_FOLDS)

    # The slides with a tissue mask everywhere, and their annotation rasters to score.
    rows = []
    for row in slides.itertuples():
        mask = tmp_path / "data" / f"{row.sample_id}_mask.tif"
        tissue = np.ones((FOLD_SLIDE_PX, FOLD_SLIDE_PX), dtype=np.uint8)
        tifffile.imwrite(mask, tissue, tile=(16, 16), resolution=(1e4 / SPACING_UM,) * 2, resolutionunit="CENTIMETER")
        rows.append({**row._asdict(), "mask_path": str(mask)})
    pd.DataFrame(rows).drop(columns="Index").to_csv(tmp_path / "slides.csv", index=False)

    def predict(name, bundles, fold, **settings):
        config = {
            "predict": {"output_dir": name, "bundles": bundles, "batch_size": 8, **settings},
            "cohort": {"records": "slides.csv", "splits": "splits.csv", "fold": fold},
            "extraction": {"tiling": {"mask_backend": "tifffile"}},
        }
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        soma_main(["predict", f"{name}.yaml"])
        return tmp_path / name

    monkeypatch.chdir(tmp_path)
    run_dir = str(run.run_dir.relative_to(tmp_path))
    output_dir = predict("predictions", run_dir, "bundle")

    plan = yaml.safe_load((output_dir / "plan.yaml").read_text())
    artifact.check_equal("plan/fold", plan["cohort"]["fold"], "bundle")
    index = pd.read_parquet(output_dir / "index.parquet")
    # One row per bundle and slide of its fold's test split.
    pairs = [(f"fold_{k}", sample_id) for k in range(NUM_FOLDS) for sample_id in tests[k]]
    artifact.check_equal("index/pairs", list(zip(index.bundle, index.sample_id)), pairs)
    provenance = json.loads((output_dir / "provenance.json").read_text())
    artifact.check_equal(
        "provenance/folds",
        [(entry["name"], entry["fold"], entry["fold_assignments"]) for entry in provenance["bundles"]],
        [(f"fold_{k}", k, digests[k]) for k in range(NUM_FOLDS)],
    )

    # The same files as one call per fold, with an explicit fold.
    for k in range(NUM_FOLDS):
        single = predict(f"fold_{k}_alone", f"{run_dir}/fold_{k}/bundle", k)
        artifact.check_equal(f"fold_{k}/files", files_of(output_dir / f"fold_{k}") == files_of(single / f"fold_{k}"), True)
        artifact.check_equal(f"fold_{k}/files_per_slide", len(files_of(output_dir / f"fold_{k}")), 2 * len(tests[k]))
        alone = pd.read_parquet(single / "index.parquet")
        mine = index[index.bundle == f"fold_{k}"].reset_index(drop=True)
        artifact.check_equal(f"fold_{k}/index", mine.equals(alone), True)

    # split: tiles on two CPU device workers (each slide's 9 tiles in a chunk of 8 and one
    # of 1) writes the files of one device: each fold's bundle on its own fold's slides,
    # and the three bundles on fold 0's test slides, each its own map or one ensemble map.
    on_two = {"devices": ["cpu", "cpu"], "split": "tiles"}
    split = predict("split", run_dir, "bundle", **on_two)
    for k in range(NUM_FOLDS):
        artifact.check_equal(f"split/fold_{k}/files", files_of(split / f"fold_{k}") == files_of(output_dir / f"fold_{k}"), True)
    artifact.check_equal("split/index", pd.read_parquet(split / "index.parquet").equals(index), True)
    for ensemble, maps in ((False, [f"fold_{k}" for k in range(NUM_FOLDS)]), (True, ["ensemble"])):
        name = "ensemble" if ensemble else "each"
        alone = predict(f"{name}_alone", run_dir, 0, ensemble=ensemble)
        split = predict(f"{name}_split", run_dir, 0, ensemble=ensemble, **on_two)
        artifact.check_equal(f"{name}/files_per_map", [len(files_of(alone / m)) for m in maps], [2 * len(tests[0])] * len(maps))
        artifact.check_equal(f"{name}/split_files", [files_of(split / m) == files_of(alone / m) for m in maps], [True] * len(maps))
        same_index = pd.read_parquet(split / "index.parquet").equals(pd.read_parquet(alone / "index.parquet"))
        artifact.check_equal(f"{name}/split_index", same_index, True)

    # Each fold is scored on its own, with its fold.
    for k in range(NUM_FOLDS):
        soma_main(
            ["evaluate", f"predictions/fold_{k}", "--cohort", "slides.csv", "--splits", "splits.csv",
             "--fold", str(k), "--metrics", "mean_dice", "--out", f"fold_{k}.json"]
        )
        scored = json.loads((tmp_path / f"fold_{k}.json").read_text())
        artifact.check_equal(f"evaluate/fold_{k}/sample_ids", [row["sample_id"] for row in scored["per_sample"]], tests[k])
        # The folds score 0.72 to 0.82 after three epochs; a map that finds no disc, about 0.3.
        artifact.check_at_least(f"evaluate/fold_{k}/mean_dice", scored["metrics"]["mean_dice"], 0.5)
    # Another fold's targets are not this bundle's slides: scoring fails.
    try:
        soma_main(["evaluate", "predictions/fold_0", "--cohort", "slides.csv", "--splits", "splits.csv", "--fold", "1"])
        wrong_fold = 0
    except SystemExit as stop:
        wrong_fold = stop.code
    artifact.check_equal("evaluate/wrong_fold_exit_code", wrong_fold, 2)
    artifact.assert_passed()
