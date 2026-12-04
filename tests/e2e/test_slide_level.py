"""Slide-level MIL: synthetic WSIs -> tiling -> extraction -> cache -> train -> evaluate."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml

import soma
from soma.cli import main as soma_main
from soma.extract.cache import TILING_RECORD_METADATA_KEY, CacheTilingMismatch

from tests.e2e.harness import (
    CPU_EXECUTION,
    CPU_LOADER,
    MIL_LEARNER_RECORD,
    PROBE_SCENARIO_LR,
    check_feature_recipe,
    check_feature_source,
    init_config,
    learner_section,
    run_preset,
    run_soma,
    sha256,
    trainer_section,
)
from soma.data import CachedSetSource
from soma.extract.preprocessing.supplied_coordinates import coordinates_meta_path
from tests.e2e.synthetic import (
    BACKGROUND,
    SPACING_UM,
    SlideCohort,
    make_slide_cohort,
    write_coordinates_artifact,
)
from tests.whole_slides import write_mask

TILE_PX = 32
#: The tiling and pooled feature cache keys of the flagship scenario (pinned in slice 6c;
#: moved once in slice 8, when the scenarios took soma.testing's ``fake`` encoder).
PINNED_SLIDE_CACHE_KEYS = ["tile/58101741dabf2c06", "tiling/68b10c82db2f4623"]


@pytest.fixture(scope="module")
def cohort(tmp_path_factory) -> SlideCohort:
    return make_slide_cohort(tmp_path_factory.mktemp("slide-cohort"))


def _config(
    cohort: SlideCohort,
    workdir: Path,
    encoder_name: str,
    *,
    head: dict,
    metrics: list[str],
    cache_root: Path,
    aggregator: str = "abmil",
    splits_csv: Path | None = None,
    epochs: int = 25,
    learning_rate: float = 5e-3,
) -> dict:
    manifest_task = "survival" if head["name"] in ("discrete_survival", "cox_survival") else head["name"]
    return {
        "run": {"output_dir": str(workdir / "runs"), "seed": 0},
        "cohort": {
            "records": str(cohort.manifest(manifest_task)),
            "splits": str(splits_csv or cohort.splits_csv),
        },
        "features": {
            "encoder": {"name": encoder_name},
            "extraction": {
                "tiling": {
                    "requested_spacing_um": SPACING_UM,
                    "requested_tile_size_px": TILE_PX,
                    "tolerance": 0.05,
                    "overlap": 0.0,
                    "backend": "openslide",
                },
                "segmentation": {"method": "otsu", "downsample": 16},
                "filter": {"ref_tile_size": TILE_PX, "a_t": 1},
                "masks": {"pixel_mapping": {"background": 0, "tissue": 1}, "min_coverage": {"tissue": 0.5}},
            },
            "execution": {**CPU_EXECUTION, "precision": "fp32", "batch_size": 256},
            "cache": {"enabled": True, "root_dir": str(cache_root)},
        },
        "loaders": {"batch_size": 1, **CPU_LOADER},
        "learner": learner_section(
            "mil",
            {"aggregator": {"name": aggregator}, "head": head},
            learning_rate=learning_rate,
            normalization={"method": "zscore"},
        ),
        "trainer": trainer_section(epochs),
        "evaluation": {"metrics": metrics},
    }


def test_slide_classification_is_learned_cached_and_repeatable(
    cohort, tmp_path, encoder_name, encoded_images, opened_files, new_artifact
):
    """The flagship journey, run twice from the same config.

    The first run tiles and extracts every slide into the cache root, tiling included,
    and writes nothing beside it. The second must be served entirely from the cache (no
    slide read, so no tiling, and zero images encoded) and reproduce the first run's
    predictions byte for byte.
    """
    artifact = new_artifact("slide_mil_binary_classification")
    config = _config(
        cohort,
        tmp_path,
        encoder_name,
        head={"name": "binary_classification"},
        metrics=["auroc", "balanced_accuracy"],
        cache_root=tmp_path / "cache",
    )

    slides = {(cohort.root / "slides" / f"{sample_id}.tif").resolve() for sample_id in cohort.sample_ids}
    cold = run_soma(config, tmp_path / "config.yaml")
    tiles_encoded_cold = sum(encoded_images)
    slides_read_cold = {path for path, _reader in opened_files if path in slides}
    encoded_images.clear()
    opened_files.clear()
    warm = run_soma(config, tmp_path / "config.yaml")
    slides_read_warm = {path for path, _reader in opened_files if path in slides}

    artifact.record_run("cold", cold)
    artifact.check_training_reduced_loss("cold", cold)
    artifact.facts["tiles_encoded_cold"] = tiles_encoded_cold
    artifact.facts["cache_keys"] = sorted(p.name for p in (tmp_path / "cache").glob("*/*"))
    # Cache keys derive from the features config alone; a config-layout change must not move them.
    cache_keys = sorted(p.relative_to(tmp_path / "cache").as_posix() for p in (tmp_path / "cache").glob("*/*"))
    artifact.check_equal("cold/cache_keys", cache_keys, PINNED_SLIDE_CACHE_KEYS)
    artifact.check_equal(
        "cold/beside_cache_root", sorted(p.name for p in tmp_path.iterdir()), ["cache", "config.yaml", "runs"]
    )
    artifact.check_at_least("cold/test/auroc", cold.summary["test/auroc"], 0.95)
    artifact.check_at_least(
        "cold/test/balanced_accuracy", cold.summary["test/balanced_accuracy"], 0.8
    )
    artifact.check_equal("cold/test/num_samples", cold.summary["test/num_samples"], 8.0)
    artifact.check_at_least("cold/tiles_encoded", tiles_encoded_cold, 1)
    artifact.check_equal("cold/slides_read", len(slides_read_cold), len(slides))
    artifact.check_equal("warm/tiles_encoded", sum(encoded_images), 0)
    # Tiling a slide reads it: a warm run that reads none took its tiling from the cache.
    artifact.check_equal("warm/slides_read", len(slides_read_warm), 0)
    artifact.check_equal(
        "warm/predictions_identical",
        artifact.runs["cold"]["predictions_sha256"],
        {k: sha256(p) for k, p in warm.predictions().items()},
    )
    artifact.check_equal("warm/metrics_identical", warm.summary, cold.summary)
    for name in ("config.yaml", "plan.yaml", "bundle/weights.safetensors", "bundle/model.json", "predictions_test.parquet"):
        artifact.check_equal(f"cold/files/{name}", (cold.run_dir / name).is_file(), True)
    artifact.check_equal("cold/files/no_best_model_pt", (cold.run_dir / "best_model.pt").exists(), False)
    artifact.check_equal("cold/bundle/no_html_report", (cold.run_dir / "report.html").exists(), False)
    # What a later prediction needs to rebuild the features and the learner: the recipe,
    # the identity of the cache entry the features came from, and the learner's leaf.
    check_feature_recipe(artifact, "cold/bundle/feature_recipe", cold, supplied_coordinates=False)
    check_feature_source(
        artifact, "cold/bundle/feature_source", cold.run_dir / "bundle", tmp_path / "cache" / PINNED_SLIDE_CACHE_KEYS[0]
    )
    artifact.check_equal(
        "warm/bundle/feature_source_is_cold",
        json.loads((warm.run_dir / "bundle" / "provenance.json").read_text())["feature_source"]
        == json.loads((cold.run_dir / "bundle" / "provenance.json").read_text())["feature_source"],
        True,
    )
    artifact.check_equal(
        "cold/bundle/learner",
        soma.load(cold.run_dir / "bundle").learner,
        MIL_LEARNER_RECORD,
    )
    artifact.assert_passed()


@pytest.fixture(scope="module")
def shared_cache(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("slide-cache")


@pytest.mark.parametrize(
    ("scenario", "head", "metric", "threshold", "extra"),
    [
        (
            "multiclass_classification",
            {"name": "multiclass_classification"},
            "balanced_accuracy",
            0.75,
            {"epochs": 100},
        ),
        (
            "ordinal_classification",
            {"name": "ordinal_classification"},
            "qwk",
            0.75,
            {"epochs": 150},
        ),
        (
            "regression",
            {"name": "regression"},
            "spearman",
            0.8,
            {"epochs": 100, "learning_rate": 2e-2},
        ),
        ("survival_nll", {"name": "discrete_survival", "params": {"num_bins": 4}}, "c_index", 0.75, {}),
        (
            "survival_cox",
            {"name": "cox_survival", "params": {"cox_window": 6}},
            "c_index",
            0.75,
            {"learning_rate": 5e-3, "epochs": 20},
        ),
    ],
)
def test_slide_task_heads_learn_from_the_same_features(
    scenario,
    head,
    metric,
    threshold,
    extra,
    cohort,
    shared_cache,
    tmp_path,
    encoder_name,
    new_artifact,
):
    """Each task head trains on one cohort; labels differ, the cached features do not."""
    artifact = new_artifact(f"slide_mil_{scenario}")
    config = _config(
        cohort,
        tmp_path,
        encoder_name,
        head=head,
        metrics=[metric, "mae"] if scenario == "regression" else [metric],
        cache_root=shared_cache,
        **extra,
    )
    run = run_soma(config, tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)
    artifact.check_at_least(f"test/{metric}", run.summary[f"test/{metric}"], threshold)
    if scenario == "regression":
        # Targets span 0-10: ranking alone is not enough, the scale must be learned too.
        artifact.check_at_most("test/mae", run.summary["test/mae"], 1.5)
    artifact.assert_passed()


def test_survival_bins_are_derived_from_the_training_split(
    cohort, shared_cache, tmp_path, encoder_name, new_artifact
):
    """``binning: train_quantiles`` on a cohort without a ``bin`` column: the run cuts the
    training split's uncensored times at their quartiles, the bundle carries the cut
    points and ``soma.load`` rebuilds the head with them; the plan's ``bin_edges`` stay
    null."""
    import yaml

    import soma

    artifact = new_artifact("slide_mil_survival_nll_train_quantiles")
    head = {"name": "discrete_survival", "params": {"binning": "train_quantiles", "num_bins": 4}}
    config = _config(cohort, tmp_path, encoder_name, head=head, metrics=["c_index"], cache_root=shared_cache)
    records = pd.read_csv(cohort.manifest("survival")).drop(columns="bin")
    config["cohort"]["records"] = str(tmp_path / "dataset_survival_times.csv")
    records.to_csv(config["cohort"]["records"], index=False)

    run = run_soma(config, tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)
    artifact.check_at_least("test/c_index", run.summary["test/c_index"], 0.75)

    train = set(pd.read_csv(cohort.splits_csv).query("split == 'train'")["sample_id"])
    uncensored = records[records["sample_id"].isin(train) & (records["event"] == 1)]["time"]
    expected = [float(edge) for edge in np.quantile(uncensored, [0.25, 0.5, 0.75], method="linear")]
    artifact.facts["uncensored_training_times"] = len(uncensored)
    model = json.loads((run.run_dir / "bundle" / "model.json").read_text())
    artifact.check_equal("bundle/model.json/bin_edges", model["params"]["head"]["params"].get("bin_edges"), expected)
    artifact.check_equal("bundle/load/bin_edges", soma.load(run.run_dir / "bundle").model.task_head.bin_edges, expected)
    plan_head = yaml.safe_load((run.run_dir / "plan.yaml").read_text())["learner"]["params"]["head"]["params"]
    artifact.check_equal("plan/head/binning", (plan_head["binning"], plan_head["num_bins"]), ("train_quantiles", 4))
    artifact.check_equal("plan/head/no_bin_edges", plan_head["bin_edges"], None)
    artifact.assert_passed()


def test_fixed_survival_bins_come_from_the_config(
    cohort, shared_cache, tmp_path, encoder_name, new_artifact, caplog
):
    """``binning: fixed`` with ``bin_edges: [6, 11, 16]`` on a cohort without a ``bin``
    column: the plan holds the edges as floats and the bin count they make, the bundle and
    the head ``soma.load`` rebuilds carry the same edges, and the fold's log line counts the
    training cases and events in each interval."""
    import soma

    artifact = new_artifact("slide_mil_survival_nll_fixed")
    head = {"name": "discrete_survival", "params": {"binning": "fixed", "bin_edges": [6, 11, 16]}}
    config = _config(cohort, tmp_path, encoder_name, head=head, metrics=["c_index"], cache_root=shared_cache)
    records = pd.read_csv(cohort.manifest("survival")).drop(columns="bin")
    config["cohort"]["records"] = str(tmp_path / "dataset_survival_times.csv")
    records.to_csv(config["cohort"]["records"], index=False)

    with caplog.at_level("INFO", logger="soma"):
        run = run_soma(config, tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)
    artifact.check_at_least("test/c_index", run.summary["test/c_index"], 0.75)

    edges = [6.0, 11.0, 16.0]
    plan_head = yaml.safe_load((run.run_dir / "plan.yaml").read_text())["learner"]["params"]["head"]["params"]
    artifact.check_equal(
        "plan/head/bins", (plan_head["binning"], plan_head["bin_edges"], plan_head["num_bins"]), ("fixed", edges, 4)
    )
    model = json.loads((run.run_dir / "bundle" / "model.json").read_text())
    artifact.check_equal("bundle/model.json/bin_edges", model["params"]["head"]["params"].get("bin_edges"), edges)
    artifact.check_equal("bundle/load/bin_edges", soma.load(run.run_dir / "bundle").model.task_head.bin_edges, edges)

    # Count each interval independently of the head: pandas' left-closed cut.
    train = set(pd.read_csv(cohort.splits_csv).query("split == 'train'")["sample_id"])
    training = records[records["sample_id"].isin(train)]
    intervals = pd.cut(training["time"], [0.0, *edges, np.inf], right=False)
    counts = training.groupby(intervals, observed=False)["event"].agg(["size", "sum"])
    labels = ["[0, 6)", "[6, 11)", "[11, 16)", "[16, inf)"]
    line = f"Fold 0: discrete_survival fixed bins on {len(training)} training cases:\n  " + " | ".join(
        f"{label}: {size} cases, {events} events" for label, (size, events) in zip(labels, counts.itertuples(index=False))
    )
    artifact.facts["fold_0_bins"] = line
    # Once when the plan resolves, once when the fold trains.
    artifact.check_equal("log/fold_0_bins", caplog.text.count(line), 2)
    artifact.assert_passed()


@pytest.mark.parametrize(
    ("scenario", "preset", "flags", "task", "head", "thresholds"),
    [
        (
            "classification", "slide_classification", [], "binary_classification",
            {"name": "multiclass_classification"}, {"balanced_accuracy": 0.8, "auroc_macro": 0.95},
        ),
        (
            "survival_cox", "slide_survival", ["--loss", "cox"], "survival",
            {"name": "cox_survival", "cox_window": 1}, {"c_index": 0.75},
        ),
    ],
    ids=["classification", "survival_cox"],
)
def test_a_slide_encoder_preset_runs_from_the_command_line(
    scenario, preset, flags, task, head, thresholds, cohort, tmp_path, encoded_images, new_artifact
):
    """``soma run --preset slide_classification|slide_survival --loss cox`` with the
    weight-free ``fake-slide`` encoder: each slide is tiled at ``fake``'s 32 px and 0.5 µm,
    its tiles with 10% tissue are embedded by ``fake`` and pooled by ``fake-slide`` into one
    vector, and the head trains on that vector with no aggregator, in batches of 32 (for
    Cox, the batch is the risk set: padded mode, ``cox_window`` 1). Every test slide is
    scored.

    The preset's probe recipe (AdamW at lr 3e-4) takes one step per epoch on the 16
    training slides, which barely moves a head over three features in 50 epochs. So the
    same preset, printed by ``soma init`` with only the learning rate raised, runs next: it
    reads the first run's features from the cache (zero tiles encoded), its loss falls and
    its metric thresholds hold.
    """
    artifact = new_artifact(f"slide_preset_{scenario}")
    records, out = cohort.manifest(task), tmp_path / "runs"

    shipped = run_preset(preset, ["--encoder", "fake-slide", *flags], records, cohort.splits_csv, out)
    artifact.record_run("preset", shipped)
    artifact.check_at_least("preset/tiles_encoded", sum(encoded_images), 1)
    plan = yaml.safe_load((shipped.run_dir / "plan.yaml").read_text())
    model = plan["learner"]["params"]
    artifact.check_equal("preset/plan/aggregator", model.get("aggregator"), None)
    artifact.check_equal("preset/plan/batch_size", plan["loaders"]["batch_size"], 32)
    artifact.check_equal("preset/plan/tissue", plan["features"]["extraction"]["masks"]["min_coverage"], {"tissue": 0.1})
    planned_head = {"name": model["head"]["name"], **model["head"]["params"]}
    artifact.check_equal("preset/plan/head", {key: planned_head[key] for key in head}, head)
    artifact.check_equal("preset/test/num_samples", shipped.summary["test/num_samples"], 8.0)

    encoded_images.clear()
    config = init_config(preset, "--encoder", "fake-slide", *flags)
    config["cohort"].update(records=str(records), splits=str(cohort.splits_csv))
    config["run"]["output_dir"] = str(out)
    config["learner"]["params"]["optimizer"]["params"]["lr"] = PROBE_SCENARIO_LR
    run = run_soma(config, tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_equal("run/tiles_encoded", sum(encoded_images), 0)
    artifact.check_training_reduced_loss("run", run)
    for metric, threshold in thresholds.items():
        artifact.check_at_least(f"run/test/{metric}", run.summary[f"test/{metric}"], threshold)
    artifact.assert_passed()


def test_cross_validated_aggregators_are_ranked_on_a_leaderboard(
    cohort, shared_cache, tmp_path, encoder_name, new_artifact
):
    """Two aggregators, 2-fold CV each, into one output root; the leaderboard ranks them."""
    artifact = new_artifact("slide_mil_cv_leaderboard")
    splits_csv = cohort.cv_splits(2)
    runs = {}
    for aggregator in ("abmil", "mean_pool"):
        config = _config(
            cohort,
            tmp_path,
            encoder_name,
            head={"name": "binary_classification"},
            metrics=["auroc"],
            cache_root=shared_cache,
            aggregator=aggregator,
            splits_csv=splits_csv,
        )
        runs[aggregator] = run_soma(config, tmp_path / f"{aggregator}.yaml")
        artifact.record_run(aggregator, runs[aggregator])
        artifact.check_training_reduced_loss(aggregator, runs[aggregator])
        for fold in (0, 1):
            fold_dir = runs[aggregator].run_dir / f"fold_{fold}"
            artifact.check_equal(
                f"{aggregator}/fold_{fold}/metrics.json", (fold_dir / "metrics.json").is_file(), True
            )
        artifact.check_at_least(
            f"{aggregator}/test/auroc_mean", runs[aggregator].summary["test/auroc_mean"], 0.9
        )

    with pytest.raises(SystemExit) as exit_info:
        soma_main(["leaderboard", "--root", str(tmp_path / "runs"), "--vary", "aggregator"])
    artifact.check_equal("leaderboard/exit_code", exit_info.value.code, 0)
    (board_json,) = (tmp_path / "runs" / "leaderboards").glob("*.json")
    board = json.loads(board_json.read_text())
    artifact.facts["leaderboard"] = board
    rows = {row["vary"]["aggregator"]: row for row in board["rows"]}
    artifact.check_equal("leaderboard/aggregators", sorted(rows), ["abmil", "mean_pool"])
    for aggregator, run in runs.items():
        artifact.check_equal(
            f"leaderboard/{aggregator}/mean",
            rows.get(aggregator, {}).get("mean"),
            run.summary["test/auroc_mean"],
        )
    artifact.assert_passed()


def test_flat_png_slides_render_their_previews(cohort, tmp_path, encoder_name, new_artifact):
    """PNG slides take their spacing from the manifest, previews included.

    Both previews are on by default and reopen each slide; one that drops the
    manifest's ``spacing_at_level_0`` cannot open a PNG and fails the slide.
    """
    artifact = new_artifact("slide_mil_flat_png")
    config = _config(
        cohort,
        tmp_path,
        encoder_name,
        head={"name": "binary_classification"},
        metrics=["auroc"],
        cache_root=tmp_path / "cache",
    )
    config["cohort"]["records"] = str(cohort.flat_manifest("binary_classification"))
    config["features"]["extraction"]["tiling"]["backend"] = "auto"
    run = run_soma(config, tmp_path / "config.yaml")
    artifact.record_run("run", run)
    artifact.check_training_reduced_loss("run", run)
    artifact.check_at_least("test/auroc", run.summary["test/auroc"], 0.95)
    for kind in ("mask", "tiling"):
        previews = list(tmp_path.glob(f"cache/tiling/*/previews/{kind}/*.jpg"))
        artifact.check_equal(f"previews/{kind}", len(previews), len(cohort.sample_ids))
    artifact.assert_passed()


def _tissue_cells(size: int = 384, tile: int = TILE_PX) -> list[tuple[int, int]]:
    """Level-0 origins of the grid cells that lie wholly inside the cohort's tissue disc."""
    centre, radius = size / 2, size * 0.4
    cells = []
    for y in range(0, size - tile + 1, tile):
        for x in range(0, size - tile + 1, tile):
            corners = [(x, y), (x + tile, y), (x, y + tile), (x + tile, y + tile)]
            if all((cx - centre) ** 2 + (cy - centre) ** 2 < radius**2 for cx, cy in corners):
                cells.append((x, y))
    return cells


def _bring_own_coordinates(cohort: SlideCohort, root: Path) -> tuple[Path, dict[str, int]]:
    """Write one tiling artifact per slide (3 to 8 tissue tiles) and a manifest naming it."""
    rng = np.random.default_rng(0)
    cells = _tissue_cells()
    frame = pd.read_csv(cohort.manifest("binary_classification"))
    paths, counts = [], {}
    for index, row in frame.iterrows():
        count = 3 + index % 6
        chosen = rng.choice(len(cells), count, replace=False)
        paths.append(
            str(
                write_coordinates_artifact(
                    root,
                    sample_id=row["sample_id"],
                    image_path=Path(row["image_path"]),
                    x=np.array([cells[i][0] for i in chosen]),
                    y=np.array([cells[i][1] for i in chosen]),
                    tile_size_px=TILE_PX,
                    slide_size=384,
                )
            )
        )
        counts[row["sample_id"]] = count
    frame["coordinates_path"] = paths
    manifest = root / "dataset.csv"
    frame.to_csv(manifest, index=False)
    return manifest, counts


def test_user_supplied_coordinates_replace_tiling(
    cohort, tmp_path, encoder_name, encoded_images, new_artifact
):
    """A manifest's ``coordinates_path`` tiles each slide with exactly the supplied set.

    No hs2p tiling runs: every slide's bag holds as many tiles as its artifact lists. A
    second run reuses the feature cache; editing one slide's artifact re-encodes only
    that slide, because the feature cache identity folds in the artifact's content.
    """
    artifact = new_artifact("slide_mil_supplied_coordinates")
    manifest, counts = _bring_own_coordinates(cohort, tmp_path / "coordinates")
    config = _config(
        cohort,
        tmp_path,
        encoder_name,
        head={"name": "binary_classification"},
        metrics=["auroc"],
        cache_root=tmp_path / "cache",
    )
    config["cohort"]["records"] = str(manifest)

    cold = run_soma(config, tmp_path / "config.yaml")
    artifact.record_run("cold", cold)
    artifact.check_training_reduced_loss("cold", cold)
    artifact.check_at_least("cold/test/auroc", cold.summary["test/auroc"], 0.95)
    store = CachedSetSource(cold.run_dir / "features")
    bag_sizes = {sid: int(store.load(sid).shape[0]) for sid in counts}
    artifact.check_equal("cold/bag_sizes", bag_sizes, counts)
    artifact.check_equal("cold/tiles_encoded", sum(encoded_images), sum(counts.values()))
    artifact.check_equal(
        "cold/no_hs2p_tiling", sorted(p.name for p in tmp_path.glob("**/previews/*/*.jpg")), []
    )
    # The recipe says the tiles came with the manifest: a later prediction needs them too.
    check_feature_recipe(artifact, "cold/bundle/feature_recipe", cold, supplied_coordinates=True)

    artifact.check_equal(
        "cold/no_scratch_left", sorted(p.name for p in tmp_path.glob("cache/tile/*/.slide2vec-*")), []
    )

    encoded_images.clear()
    run_soma(config, tmp_path / "config.yaml")
    artifact.check_equal("warm/tiles_encoded", sum(encoded_images), 0)

    # Drop one tile from one slide's artifact: only that slide is encoded again.
    edited = pd.read_csv(manifest).iloc[0]
    original = Path(edited["coordinates_path"])
    original_meta = coordinates_meta_path(original)
    backup = {path: path.read_bytes() for path in (original, original_meta)}
    cells = _tissue_cells()[: counts[edited["sample_id"]] - 1]
    write_coordinates_artifact(
        tmp_path / "coordinates",
        sample_id=edited["sample_id"],
        image_path=Path(edited["image_path"]),
        x=np.array([c[0] for c in cells]),
        y=np.array([c[1] for c in cells]),
        tile_size_px=TILE_PX,
        slide_size=384,
    )
    encoded_images.clear()
    edited_run = run_soma(config, tmp_path / "config.yaml")
    artifact.check_equal("edited/tiles_encoded", sum(encoded_images), len(cells))
    artifact.check_equal(
        "edited/bag_size",
        int(CachedSetSource(edited_run.run_dir / "features").load(edited["sample_id"]).shape[0]),
        len(cells),
    )
    # The cold run's features are untouched by the edited tile set, and returning to the
    # original artifact reuses them without encoding anything.
    artifact.check_equal(
        "edited/cold_bag_size",
        int(store.load(edited["sample_id"]).shape[0]),
        counts[edited["sample_id"]],
    )
    for path, content in backup.items():
        path.write_bytes(content)
    encoded_images.clear()
    restored = run_soma(config, tmp_path / "config.yaml")
    artifact.check_equal("restored/tiles_encoded", sum(encoded_images), 0)
    artifact.check_equal(
        "restored/bag_size",
        int(CachedSetSource(restored.run_dir / "features").load(edited["sample_id"]).shape[0]),
        counts[edited["sample_id"]],
    )
    artifact.assert_passed()


def _with_tissue_masks(cohort: SlideCohort, root: Path) -> Path:
    """The binary classification manifest with a tissue mask per slide (1 where the slide
    is not background), written under ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(cohort.manifest("binary_classification"))
    masks = []
    for row in frame.itertuples():
        image = tifffile.imread(row.image_path).astype(np.int16)
        tissue = np.abs(image - BACKGROUND).sum(axis=-1) > 40
        masks.append(str(write_mask(root / f"{row.sample_id}.tif", tissue)))
    frame["mask_path"] = masks
    manifest = root / "dataset.csv"
    frame.to_csv(manifest, index=False)
    return manifest


def _tiling_tile_counts(cache_root: Path) -> dict[str, int]:
    """The number of tiles of each slide in the tiling entry under ``cache_root``."""
    counts = {}
    for meta in cache_root.glob("tiling/*/artifacts/*.coordinates.meta.json"):
        sample_id = json.loads(meta.read_text())["provenance"]["sample_id"]
        counts[sample_id] = int(np.load(meta.with_name(meta.name.replace(".meta.json", ".npz")))["x"].shape[0])
    return counts


def test_a_slide_tiled_again_under_the_same_key_is_refused_then_extracted_again(
    cohort, tmp_path, encoder_name, encoded_images, new_artifact
):
    """A feature entry is tied to the tiles its features came from.

    The slides are tiled with their tissue masks. The tiling entry is then made again
    under the same key, and one slide's mask now keeps the top half of its tissue: the
    next run stops before any training, naming the slide and saying its tile set changed.
    Under ``cache.on_identity_mismatch: reextract``, only that slide's new tiles are
    encoded, the other slides are cache hits, and the run trains.
    """
    artifact = new_artifact("slide_mil_retiled_slide")
    manifest = _with_tissue_masks(cohort, tmp_path / "masks")
    config = _config(
        cohort,
        tmp_path,
        encoder_name,
        head={"name": "binary_classification"},
        metrics=["auroc"],
        cache_root=tmp_path / "cache",
    )
    config["cohort"]["records"] = str(manifest)
    config["features"]["extraction"]["tiling"]["mask_backend"] = "tifffile"
    config["features"]["extraction"]["segmentation"]["method"] = "precomputed_mask"

    cold = run_soma(config, tmp_path / "config.yaml")
    artifact.record_run("cold", cold)
    artifact.check_training_reduced_loss("cold", cold)
    tiles_before = _tiling_tile_counts(tmp_path / "cache")
    artifact.check_equal("cold/tiles_encoded", sum(encoded_images), sum(tiles_before.values()))

    # The same tiling key, made again: one slide's mask now selects other tiles.
    retiled = cohort.sample_ids[0]
    mask_path = tmp_path / "masks" / f"{retiled}.tif"
    mask = tifffile.imread(mask_path)
    mask[mask.shape[0] // 2 :] = 0
    write_mask(mask_path, mask)
    shutil.rmtree(tmp_path / "cache" / "tiling")
    encoded_images.clear()
    with pytest.raises(CacheTilingMismatch) as refused:
        soma_main(["run", str(tmp_path / "config.yaml")])
    message = str(refused.value)
    artifact.check_equal("refused/one_sample", "holds 1 sample whose tiling changed" in message, True)
    artifact.check_equal("refused/names_the_change", f"tile set changed: {retiled}" in message, True)
    artifact.check_equal("refused/names_reextract", "cache.on_identity_mismatch: reextract" in message, True)
    artifact.check_equal("refused/tiles_encoded", sum(encoded_images), 0)
    tiles_after = _tiling_tile_counts(tmp_path / "cache")
    artifact.check_equal(
        "refused/only_one_slide_has_other_tiles",
        sorted(sid for sid in tiles_before if tiles_after[sid] != tiles_before[sid]),
        [retiled],
    )

    config["features"]["cache"]["on_identity_mismatch"] = "reextract"
    reextracted = run_soma(config, tmp_path / "config.yaml")
    artifact.record_run("reextracted", reextracted)
    artifact.check_training_reduced_loss("reextracted", reextracted)
    artifact.check_equal("reextracted/tiles_encoded", sum(encoded_images), tiles_after[retiled])
    artifact.check_equal(
        "reextracted/bag_size",
        int(CachedSetSource(reextracted.run_dir / "features").load(retiled).shape[0]),
        tiles_after[retiled],
    )
    artifact.assert_passed()


def test_a_feature_entry_written_before_tiling_records_is_adopted_from_the_command_line(
    cohort, tmp_path, encoder_name, encoded_images, new_artifact, capsys
):
    """A feature entry that records no tiling (written before entries recorded one) is
    refused by the next run, which names ``soma adopt-tilings``. The command stamps every
    slide, whose tiling is older than its features and has as many tiles, encoding
    nothing; the run after it is a full cache hit with the same predictions."""
    artifact = new_artifact("slide_mil_adopt_tilings")
    config = _config(
        cohort,
        tmp_path,
        encoder_name,
        head={"name": "binary_classification"},
        metrics=["auroc"],
        cache_root=tmp_path / "cache",
    )
    config_path = tmp_path / "config.yaml"
    first = run_soma(config, config_path)
    artifact.record_run("first", first)
    for path in (tmp_path / "cache" / "tile").glob("*/cache_metadata.json"):
        metadata = json.loads(path.read_text())
        metadata.pop(TILING_RECORD_METADATA_KEY)
        path.write_text(json.dumps(metadata))

    encoded_images.clear()
    with pytest.raises(CacheTilingMismatch) as refused:
        soma_main(["run", str(config_path)])
    message = str(refused.value)
    count = len(cohort.sample_ids)
    artifact.check_equal("refused/counts_every_slide", f"holds {count} samples whose tiling changed" in message, True)
    artifact.check_equal("refused/no_record", "no tiling record: " in message, True)
    artifact.check_equal("refused/names_adopt_tilings", "soma adopt-tilings" in message, True)

    capsys.readouterr()
    soma_main(["adopt-tilings", str(config_path)])
    report = capsys.readouterr().out
    artifact.facts["adopt_tilings"] = report
    artifact.check_equal("adopted/stamps_every_slide", f"{count} stamped, 0 listed, 0 refused" in report, True)
    artifact.check_equal("adopted/tiles_encoded", sum(encoded_images), 0)

    second = run_soma(config, config_path)
    artifact.record_run("adopted", second)
    artifact.check_equal("adopted/run/tiles_encoded", sum(encoded_images), 0)
    artifact.check_equal(
        "adopted/run/predictions_identical",
        {k: sha256(p) for k, p in second.predictions().items()},
        artifact.runs["first"]["predictions_sha256"],
    )
    artifact.assert_passed()
