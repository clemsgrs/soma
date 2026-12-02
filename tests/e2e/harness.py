"""Drive ``soma run <config.yaml>`` end to end and turn a run into a repeatable artifact.

The artifact is the scenario's verifiable output: the metrics the run reported, the
checks the test applied to them, and content digests of the prediction files, all
free of timestamps, run ids and absolute paths. Two runs of the same code on the
same machine produce byte-identical artifacts, so ``diff`` between two artifacts is
a regression check in its own right.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from soma.cli import main as soma_main

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = Path(os.environ.get("SOMA_E2E_ARTIFACT_DIR", REPO_ROOT / "e2e-artifacts"))

#: Settings that keep every scenario in-process, single-threaded-loader and CPU-sized.
CPU_EXECUTION = {
    "num_gpus": 1,
    "num_workers_per_gpu": 0,
    "num_preprocessing_workers": 0,
    "precision": "fp32",
}
CPU_LOADER = {"num_workers": 0, "pin_memory": False, "persistent_workers": False}
#: The learning rate a probe preset's scenario raises the preset's 3e-4 to: on 16 training
#: samples the preset takes one step per epoch, too few at 3e-4 to move a head over the
#: fake encoders' three features in its 50 epochs.
PROBE_SCENARIO_LR = 5e-2


def learner_section(name: str, model: dict[str, Any], *, learning_rate: float, **params: Any) -> dict[str, Any]:
    """A YAML ``learner`` section: the ``model`` leaves, Adam at ``learning_rate`` (weight
    decay 1e-5) with cosine annealing, and any further ``params``."""
    return {
        "name": name,
        "params": {
            **model,
            "optimizer": {"name": "adam", "params": {"lr": learning_rate, "weight_decay": 1e-5}},
            "scheduler": "cosine",
            **params,
        },
    }


def trainer_section(epochs: int, *, patience: int | None = None, monitor: dict | None = None) -> dict[str, Any]:
    """A YAML ``trainer`` section: ``epochs`` with checkpoint selection and early stopping
    (patience defaults to the whole budget), on ``monitor`` (``{monitor, mode}``)."""
    monitor = dict(monitor or {})
    return {
        "max_epochs": epochs,
        "callbacks": [
            {"name": "checkpoint", "params": monitor},
            {"name": "early_stopping", "params": {**monitor, "patience": patience or epochs}},
        ],
    }


@dataclass
class Run:
    run_dir: Path
    summary: dict[str, float]
    config_path: Path

    def predictions(self) -> dict[str, Path]:
        """Every prediction file of the run: set-shape parquet and grid CSVs."""
        paths = [*self.run_dir.glob("predictions_*.parquet"), *self.run_dir.glob("predictions_*.csv")]
        return {p.name: p for p in sorted(paths)}

    def histories(self) -> dict[str, list[dict[str, Any]]]:
        """Per-fold epoch records, keyed ``""`` (single fold) or ``"fold_N"``."""
        paths = sorted(self.run_dir.glob("training_history.json")) + sorted(
            self.run_dir.glob("fold_*/training_history.json")
        )
        return {
            path.parent.name if path.parent != self.run_dir else "": json.loads(path.read_text())[
                "epochs"
            ]
            for path in paths
        }


def run_soma(config: dict[str, Any], config_path: Path, *cli_args: str) -> Run:
    """Write ``config`` as YAML and run it through the real CLI entry point, with any
    extra CLI arguments (``--feature-dir DIR``)."""
    output_root = Path(config["run"]["output_dir"])
    before = set(output_root.glob("experiments/*/runs/*"))
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    soma_main(["run", str(config_path), *cli_args])
    return _new_run(output_root, before, config_path)


def run_preset(preset: str, flags: Sequence[str], records: Path, splits: Path, output_root: Path) -> Run:
    """``soma run --preset PRESET`` with the preset's own ``flags`` on a cohort: the run as
    the preset builds it, with nothing edited."""
    before = set(output_root.glob("experiments/*/runs/*"))
    soma_main(
        [
            "run", "--preset", preset, *flags,
            "--cohort", str(records), "--splits", str(splits), "--out", str(output_root),
        ]
    )
    return _new_run(output_root, before, None)


def init_config(preset: str, *flags: str) -> dict[str, Any]:
    """The config ``soma init PRESET`` prints with the preset's own ``flags``, to edit."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        soma_main(["init", preset, *flags])
    return yaml.safe_load(printed.getvalue())


def _new_run(output_root: Path, before: set[Path], config_path: Path | None) -> Run:
    """The one run dir created under ``output_root`` since ``before``; its config is
    ``config_path``, or else the copy the run wrote."""
    created = sorted(set(output_root.glob("experiments/*/runs/*")) - before)
    assert len(created) == 1, f"expected one new run dir, found {created}"
    run_dir = created[0]
    summary = json.loads((run_dir / "summary.json").read_text())
    return Run(run_dir=run_dir, summary=summary, config_path=config_path or run_dir / "config.yaml")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Artifact:
    """Accumulates a scenario's evidence; ``write`` persists it as sorted JSON."""

    scenario: str
    #: Paths under this directory are recorded as ``<tmp>/...``.
    workdir: Path
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)

    def record_run(self, name: str, run: Run) -> None:
        config = yaml.safe_load(run.config_path.read_text())
        self.runs[name] = {
            "config": _relativize(config, self.workdir),
            "metrics": {k: _round(v) for k, v in sorted(run.summary.items())},
            "predictions_sha256": {k: sha256(p) for k, p in run.predictions().items()},
        }

    def check_at_least(self, name: str, value: float, threshold: float) -> None:
        self._check(name, value, f">= {threshold}", value >= threshold)

    def check_at_most(self, name: str, value: float, threshold: float) -> None:
        self._check(name, value, f"<= {threshold}", value <= threshold)

    def check_training_reduced_loss(self, name: str, run: Run, factor: float = 0.9) -> None:
        """The last epoch's train loss is below ``factor`` x the first epoch's, per fold.

        Metric thresholds alone cannot tell a trained model from an untrained one when a
        random projection of the features already orders the samples; a falling loss can.
        """
        histories = run.histories()
        self._check(f"{name}/training_history", len(histories), ">= 1", len(histories) >= 1)
        for fold, epochs in histories.items():
            ratio = epochs[-1]["train_loss"] / epochs[0]["train_loss"]
            label = f"{name}/{fold}/train_loss_ratio" if fold else f"{name}/train_loss_ratio"
            self._check(label, ratio, f"<= {factor}", ratio <= factor)

    def check_equal(self, name: str, value: Any, expected: Any) -> None:
        self._check(name, value, f"== {expected!r}", value == expected)

    def _check(self, name: str, value: Any, expectation: str, passed: bool) -> None:
        self.checks[name] = {"value": _round(value), "expect": expectation, "passed": bool(passed)}

    def payload(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "passed": all(check["passed"] for check in self.checks.values()),
            "checks": self.checks,
            "facts": self.facts,
            "runs": self.runs,
        }

    def write(self) -> Path:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        path = ARTIFACT_DIR / f"{self.scenario}.json"
        path.write_text(json.dumps(self.payload(), indent=2, sort_keys=True) + "\n")
        return path

    def assert_passed(self) -> None:
        """Write the artifact, then fail with every unmet check at once."""
        path = self.write()
        failed = {k: v for k, v in self.checks.items() if not v["passed"]}
        assert not failed, f"{self.scenario}: failed checks {failed} (artifact: {path})"


#: What a set-shape bundle's ``model.json`` records of a learner built from the ``mil``
#: leaf with its default params.
MIL_LEARNER_RECORD = {
    "class": "soma.learn.mil.MILLearner",
    "leaf": {"name": "mil", "params": {"checkpoint_cox_window": False, "loss": None}},
}
#: What a bundle's ``feature_source`` copies from the ``cache_metadata.json`` of the soma
#: feature cache entry its run read the features from.
FEATURE_SOURCE_KEYS = ("artifact_kind", "cache_key", "dtype", "encoder_name", "feature_identity", "feature_type")


def check_feature_source(artifact: Artifact, name: str, bundle: Path, cache_entry: Path) -> None:
    """``bundle``'s ``provenance.json`` identifies its features by the cache entry its run
    read, ``cache_entry``: the source's type, then the entry's cache key, artifact kind,
    encoder name, feature type, dtype and feature identity (with the identity block
    slide2vec wrote, not a pending record)."""
    recorded = json.loads((bundle / "provenance.json").read_text())["feature_source"]
    metadata = json.loads((cache_entry / "cache_metadata.json").read_text())
    artifact.check_equal(f"{name}/keys", sorted(recorded), sorted(["type", *FEATURE_SOURCE_KEYS]))
    artifact.check_equal(
        f"{name}/is_the_cache_entry",
        all(recorded.get(key) == metadata.get(key) for key in FEATURE_SOURCE_KEYS),
        True,
    )
    identity = (recorded.get("feature_identity") or {}).get("identity")
    artifact.check_equal(f"{name}/identity_recorded", identity is not None, True)


def check_feature_recipe(artifact: Artifact, name: str, run: Run, *, supplied_coordinates: bool) -> dict[str, Any]:
    """The run's bundle records how its features were made, in ``preprocessing.json``'s
    ``features``: the plan's ``encoder``, its ``extraction`` resolved as the run extracted
    with it, its ``spacing_policy``, the precision the encoder ran at (``fp32``, the fake
    encoders') as ``execution.precision``, and ``supplied_coordinates``, whether the
    manifest named each slide's tile coordinates (then no tiling ran). Read back from
    JSON, the first four hydrate into a ``FeaturesConfig`` with the plan's values. This
    holds for a cohort without a ``mask_path`` on every slide only: one with is tiled with
    its masks, and the recipe records segmentation ``precomputed_mask``. Returns the
    recorded recipe."""
    from soma import Plan
    from soma.config import FeaturesConfig, hydrate
    from soma.pipeline.extraction import resolve_pipeline_preprocessing

    recipe = dict(json.loads((run.run_dir / "bundle" / "preprocessing.json").read_text()).get("features") or {})
    artifact.check_equal(
        f"{name}/keys", sorted(recipe), ["encoder", "execution", "extraction", "spacing_policy", "supplied_coordinates"]
    )
    artifact.check_equal(f"{name}/supplied_coordinates", recipe.get("supplied_coordinates"), supplied_coordinates)
    plan = Plan.from_yaml(run.run_dir / "plan.yaml")
    # Not a FeaturesConfig field: it says where the tiles came from, not how to extract.
    features = hydrate(FeaturesConfig, {k: v for k, v in recipe.items() if k != "supplied_coordinates"})
    artifact.check_equal(f"{name}/encoder", features.encoder == plan.features.encoder, True)
    artifact.check_equal(f"{name}/extraction", features.extraction == resolve_pipeline_preprocessing(plan), True)
    artifact.check_equal(f"{name}/spacing_policy", features.spacing_policy, plan.features.spacing_policy)
    artifact.check_equal(f"{name}/execution", recipe.get("execution"), {"precision": "fp32"})
    return recipe


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    return value


def _relativize(value: Any, workdir: Path) -> Any:
    if isinstance(value, dict):
        return {k: _relativize(v, workdir) for k, v in value.items()}
    if isinstance(value, list):
        return [_relativize(v, workdir) for v in value]
    if isinstance(value, str) and value.startswith(str(workdir)):
        return "<tmp>" + value[len(str(workdir)) :]
    return value
