"""Tests for PyPI packaging metadata."""

from pathlib import Path
import re
import tomllib


def test_pyproject_has_publish_ready_metadata():
    pyproject = Path("pyproject.toml")
    data = tomllib.loads(pyproject.read_text())

    project = data["project"]
    assert project["name"] == "soma-pathology"
    assert project["scripts"]["soma"] == "soma.__main__:entrypoint"
    assert re.fullmatch(r"\d+\.\d+\.\d+", project["version"]) is not None
    assert project["license"] == {"file": "LICENSE"}
    assert project["authors"] == [
        {"name": "Clément Grisi", "email": "clement.grisi@radboudumc.nl"}
    ]
    assert "classifiers" in project
    assert any("slide2vec" in dep for dep in project["dependencies"])

    urls = project["urls"]
    assert urls["Homepage"] == "https://github.com/clemsgrs/soma"
    assert urls["Source"] == "https://github.com/clemsgrs/soma"
    assert urls["Issues"] == "https://github.com/clemsgrs/soma/issues"

    wheel_targets = data["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel_targets["packages"] == ["soma"]

    sdist_targets = data["tool"]["hatch"]["build"]["targets"]["sdist"]
    assert sdist_targets["only-include"] == ["LICENSE", "README.md", "pyproject.toml", "soma"]


def test_slide2vec_minimum_is_aligned_with_hs2p_6():
    # slide2vec 7.1.0 requires hs2p 6.1.0; soma declares 6.1.2 (see the hs2p test). Its
    # ``PreprocessingConfig`` composes hs2p's tiling, segmentation, filter, mask and
    # preview dataclasses, and ``DenseOptions`` / ``ExecutionOptions`` carry the dense
    # and execution fields; soma holds the three as given (ADR 0019). 7.1.1 keeps the
    # ``ExecutionOptions`` GPU and worker counts as given and resolves them where a run
    # uses them (``resolved_num_gpus()``), so a plan reads the same on every machine.
    # 7.1.2 lifts the ``prism`` extra's torch<2.8 cap, so torchvision 0.23 (whose
    # keypoint transforms the point augmentation builds on) resolves. 7.1.3 records the
    # encoder's code in every sidecar and reads it from the registry
    # (``slide2vec.encoders.encoder_code``), which soma's cache checks on every hit;
    # 7.1.4 adds ``Model.dense_identity_differences``, which verifies a dense cache
    # after an upgrade. 7.1.6 loads a ``trust_remote_code`` encoder on one torchrun rank
    # before the others (several ranks filling the Transformers module cache at once could
    # fail a multi-GPU run), limits the progress lines its workers relay to one per second
    # and keeps a run alive when a progress file cannot be written, ends
    # ``Pipeline.run_with_coordinates`` with ``embedding.finished`` and ``run.finished``,
    # and reads only the requested rows of a tiling directory other cohorts share. 7.1.7
    # requires hs2p 6.1.3, so soma and slide2vec read masks by one rule, and leaves the
    # cuFile setup to hs2p. 7.0.0 resumes an artifact only when its sidecar records the full
    # feature identity, and ``Model.pooled_identity_differences`` (6.3.2) reports a
    # required field the record lacks as ``MISSING_FIELD`` instead of accepting it, which
    # soma's cache check relies on. Earlier floors: 6.3.3 tiles for a patient-level model
    # without the slides' patient ids; 6.3.4 adds the ``patch_features_prenorm`` dense
    # feature kind the EVA segmentation benchmarks tap.
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert "slide2vec[fm]>=7.1.7" in data["project"]["dependencies"]


def test_hs2p_minimum_provides_registered_roi_mask_reads():
    # hs2p 5.0 removed the label-read helpers soma's dense reader used; soma reads masks
    # through hs2p.Mask, aligned to the slide's level-0 grid. 5.0.1 sizes the coverage
    # estimate's tiles like tiling (tolerance); 5.0.2 samples a region at the grid's
    # recorded spacing without a float-noise shift and reports the in-canvas part of an
    # overhanging ROI (AlignedMask.dimensions_within_canvas). 5.1.0 renders previews of
    # flat PNG/JPEG slides with their manifest spacing. 6.0.0 rejects unknown config keys
    # and values of the wrong type (soma composes typed hs2p configs, so none reach it),
    # takes ``resolve_tissue_mask`` settings as one ``SegmentationConfig``, records
    # ``null`` segmentation thresholds when no segmentation ran, and lets ``auto`` skip a
    # backend that opens a file but cannot decode it. 6.1.0 is the floor slide2vec 7.1.0
    # requires; soma holds its mask vocabulary (``MaskSamplingConfig``) as given. 6.1.1
    # adds ``tiling.grid``: with one floor, every soma install sees the same tiling fields,
    # so a plan names the same fields and its cache keys come out the same everywhere.
    # 6.1.2 shares cuCIM's native-stderr redirect across threads (the outermost context
    # saves fd 2, the last one out restores it), so the tiling cache's parallel backend
    # probe cannot leave fd 2 on ``/dev/null``. 6.1.3 gives an output pixel the same mask
    # pixel from every window a region read starts at, for the spacing ratios of a label
    # map's grid (453/112, say), so the bands ``soma predict`` reads a restricting mask in
    # and the windows ``soma evaluate`` reads agree on every pixel
    # (``tests/evaluation/test_mask_scope.py``). It also samples a full read by the rule
    # of a region read.
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert "hs2p>=6.1.3" in data["project"]["dependencies"]


def test_release_metadata_matches_license_and_verified_python_support():
    pyproject = Path("pyproject.toml")
    data = tomllib.loads(pyproject.read_text())

    license_text = Path("LICENSE").read_text(encoding="utf-8")
    classifiers = set(data["project"]["classifiers"])

    assert "Apache License" in license_text
    assert "License :: OSI Approved :: Apache Software License" in classifiers

    python_classifiers = {
        classifier.rsplit("::", maxsplit=1)[-1].strip()
        for classifier in classifiers
        if classifier.startswith("Programming Language :: Python :: 3.")
    }
    assert python_classifiers == {"3.11"}
    assert 'python-version: "3.11"' in Path(".github/workflows/release.yaml").read_text(
        encoding="utf-8"
    )
    assert 'python-version: "3.11"' in Path(".github/workflows/docs.yaml").read_text(
        encoding="utf-8"
    )
    assert "ARG PYTHON_VERSION=3.11" in Path("Dockerfile.ci").read_text(encoding="utf-8")


def test_public_import_surface_dependencies_are_declared():
    data = tomllib.loads(Path("pyproject.toml").read_text())
    dependencies = {
        re.split(r"[<>=!~;\\[]", dependency, maxsplit=1)[0].strip().lower()
        for dependency in data["project"]["dependencies"]
    }

    # These packages are imported by modules exposed from `import soma`, so a fresh
    # install must not rely on them arriving only as transitive dependencies.
    assert {"pillow", "rich"}.issubset(dependencies)
    # torchvision is imported by the dense augmentation / segmentation loaders.
    assert "torchvision" in dependencies

    # Pixel classifiers were removed with their xgboost extra.
    assert "xgboost" not in dependencies
    assert "pixel" not in data["project"]["optional-dependencies"]

    import soma

    assert soma.Pipeline is not None
    # Features enter through the soma.extract verb (ADR 0021); no extractor class.
    assert callable(soma.extract)
    assert not hasattr(soma, "FeatureExtractor")
    assert not hasattr(soma, "FeatureExtractionResult")
    assert not hasattr(soma, "TileFeatureExtractor")
    assert not hasattr(soma, "DenseTileFeatureExtractor")


def test_the_wheel_includes_every_benchmark_protocol_s_package_data():
    # Reference rows, results ledgers and committed configs live next to each protocol
    # (soma/benchmark/<protocol>/); the wheel's include globs must reach every one of them.
    from fnmatch import fnmatch

    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    include = data["tool"]["hatch"]["build"]["targets"]["wheel"]["include"]
    package_data = [
        path.as_posix()
        for path in Path("soma/benchmark").rglob("*")
        if path.is_file() and path.suffix in {".csv", ".json", ".yaml"}
    ]

    assert package_data
    assert [path for path in package_data if not any(fnmatch(path, glob) for glob in include)] == []


def test_import_linter_is_a_dev_dependency():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert any(dependency.startswith("import-linter") for dependency in data["project"]["optional-dependencies"]["dev"])
