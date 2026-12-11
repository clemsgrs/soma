"""Launches of ``soma.extract`` and ``soma.Pipeline`` in processes of their own, which a
scenario starts side by side on one cache root.

Each launch runs in a new interpreter (``spawn``), on CPU, with the weight-free ``fake``
encoder. It writes the ``soma`` log to ``<name>.log`` and, when it ends, what it did to
``<name>.json``: the batch sizes its encoder was handed, the extraction phases its
``on_progress`` hook saw and the samples the extracted source serves. A launch can pause, holding whatever it holds at that point,
until the scenario lets it go: on its encoder's n-th call, or when its tiling starts.
The scenario orders the launches with these pauses and with the lines they log, never
with sleeps.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

__all__ = ["Launch", "Pause", "TWIN_ENCODER", "start_launch"]

#: A second tile encoder for the launches: ``fake`` under another name, so its features
#: go to another feature entry while its tiling entry is ``fake``'s.
TWIN_ENCODER = "fake-twin"
#: The longest a scenario waits for a launch to reach a point, in seconds.
TIMEOUT_S = 300.0


@dataclass(frozen=True)
class Pause:
    """Where a launch stops until :meth:`Launch.resume`: on its encoder's ``nth`` call
    (``"encoding"``), or on its first progress snapshot in the tiling phase
    (``"tiling"``)."""

    at: Literal["encoding", "tiling"]
    nth: int = 1


@dataclass
class Launch:
    """A launch running in its own process."""

    name: str
    process: Any
    log_path: Path
    result_path: Path
    paused: Any
    resumed: Any
    _result: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def pid(self) -> int:
        return int(self.process.pid)

    def wait_paused(self) -> None:
        """Wait until the launch is at its pause."""
        self._wait(self.paused.is_set, "reach its pause")

    def wait_logged(self, text: str) -> str:
        """Wait until the launch logs a line holding ``text``; return that line."""
        found: list[str] = []

        def logged() -> bool:
            found[:] = [line for line in self.log() if text in line]
            return bool(found)

        self._wait(logged, f"log {text!r}")
        return found[0]

    def resume(self) -> None:
        self.resumed.set()

    def kill(self) -> None:
        self.process.kill()
        self.process.join(TIMEOUT_S)

    def join(self) -> dict[str, Any]:
        """Wait for the launch to end and return what it did. A launch that failed raises,
        with its log."""
        self.process.join(TIMEOUT_S)
        if self.process.is_alive():
            self.process.kill()
            raise AssertionError(f"launch {self.name} did not end:\n" + "\n".join(self.log()))
        if self.process.exitcode != 0:
            raise AssertionError(
                f"launch {self.name} failed (exit code {self.process.exitcode}):\n" + "\n".join(self.log())
            )
        self._result = json.loads(self.result_path.read_text(encoding="utf-8"))
        return self._result

    def log(self) -> list[str]:
        if not self.log_path.is_file():
            return []
        return self.log_path.read_text(encoding="utf-8").splitlines()

    def _wait(self, condition, what: str) -> None:
        deadline = time.monotonic() + TIMEOUT_S
        while not condition():
            if not self.process.is_alive():
                if condition():
                    return
                raise AssertionError(
                    f"launch {self.name} ended (exit code {self.process.exitcode}) before it could "
                    f"{what}:\n" + "\n".join(self.log())
                )
            if time.monotonic() > deadline:
                raise AssertionError(f"launch {self.name} did not {what}:\n" + "\n".join(self.log()))
            time.sleep(0.05)


def start_launch(
    name: str,
    workdir: Path,
    *,
    extract: dict[str, Any] | None = None,
    pipeline: dict[str, Any] | None = None,
    pause: Pause | None = None,
) -> Launch:
    """Start a launch named ``name`` that writes its log and result under ``workdir``.

    ``extract`` holds the arguments of ``soma.extract``, with ``images`` the path of the
    image manifest CSV. ``pipeline`` holds ``config``, a YAML config path, which the
    launch runs with ``soma.Pipeline``.
    """
    context = multiprocessing.get_context("spawn")
    workdir.mkdir(parents=True, exist_ok=True)
    launch = Launch(
        name=name,
        process=None,
        log_path=workdir / f"{name}.log",
        result_path=workdir / f"{name}.json",
        paused=context.Event(),
        resumed=context.Event(),
    )
    launch.process = context.Process(
        target=_run,
        name=f"launch-{name}",
        args=(extract, pipeline, pause, str(launch.log_path), str(launch.result_path), launch.paused, launch.resumed),
        daemon=True,
    )
    launch.process.start()
    return launch


def _run(extract, pipeline, pause, log_path, result_path, paused, resumed) -> None:
    """The body of a launch's process."""
    import torch

    # CPU only, as the scenarios run: deterministic, and no shared GPU is touched.
    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0
    torch.set_num_threads(1)

    log_file = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = log_file
    handler = logging.StreamHandler(log_file)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    for name in ("soma", "py.warnings"):
        logging.getLogger(name).addHandler(handler)
        logging.getLogger(name).setLevel(logging.INFO)
    logging.captureWarnings(True)

    import soma
    from slide2vec.encoders.registry import encoder_registry

    if TWIN_ENCODER not in encoder_registry:
        encoder_registry.register(
            TWIN_ENCODER, encoder_registry.require("fake"), metadata=dict(encoder_registry.info("fake"))
        )

    def stop() -> None:
        paused.set()
        resumed.wait()

    encoded: list[int] = []
    fake = encoder_registry.require("fake")
    for method in ("encode_tiles", "encode_tiles_dense", "encode_tiles_dense_prenorm"):
        original = getattr(fake, method)

        def counting(self, batch, _original=original):
            if pause is not None and pause.at == "encoding" and len(encoded) + 1 == pause.nth:
                stop()
            encoded.append(int(batch.shape[0]))
            return _original(self, batch)

        setattr(fake, method, counting)

    phases: list[str] = []

    def on_progress(snapshot) -> None:
        if snapshot.phase == "tiling" and "tiling" not in phases and pause is not None and pause.at == "tiling":
            phases.append(snapshot.phase)
            stop()
        if not phases or phases[-1] != snapshot.phase:
            phases.append(snapshot.phase)

    samples: list[str] = []
    if extract is not None:
        from soma.data import ImageManifest

        arguments = dict(extract)
        images = ImageManifest.from_csv(arguments.pop("images"))
        samples = sorted(soma.extract(images, **arguments, on_progress=on_progress).sample_ids)
    if pipeline is not None:
        from soma.config import ExperimentConfig

        soma.Pipeline(ExperimentConfig.from_yaml(pipeline["config"]), on_extraction_progress=on_progress).run()
    result = {"encoded": encoded, "phases": phases, "samples": samples}
    Path(result_path).write_text(json.dumps(result), encoding="utf-8")
