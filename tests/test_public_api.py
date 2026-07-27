from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import arva
from arva.contracts import Benchmark
from arva.errors import ContractError, RegistrationError
from arva.registry import Registry


def _benchmark() -> Benchmark:
    return Benchmark(
        name="tiny",
        task="binary",
        features=np.arange(48, dtype=float).reshape(12, 4),
        labels=np.asarray([0, 1] * 6),
        sample_ids=np.asarray([f"id-{index}" for index in range(12)]),
        regions=np.asarray(["a"] * 6 + ["b"] * 6),
    )


def test_public_surface_is_explicit() -> None:
    assert arva.__version__ == "0.1.0"
    assert "Benchmark" in arva.__all__
    assert "run_evaluation" in arva.__all__
    assert not any(name.startswith("_") and name != "__version__" for name in arva.__all__)


def test_benchmark_contract_is_read_only_and_content_identified() -> None:
    benchmark = _benchmark()
    assert benchmark.n_samples == 12
    assert len(benchmark.digest) == 64
    assert not benchmark.features.flags.writeable
    with pytest.raises(ValueError):
        benchmark.features[0, 0] = 2.0


def test_benchmark_rejects_duplicate_ids() -> None:
    with pytest.raises(ContractError, match="sample_ids must be unique"):
        Benchmark(
            name="bad",
            task="binary",
            features=np.ones((4, 2)),
            labels=np.asarray([0, 1, 0, 1]),
            sample_ids=np.asarray(["same"] * 4),
            regions=np.asarray(["a", "a", "b", "b"]),
        )


def test_benchmark_rejects_unstable_public_content() -> None:
    with pytest.raises(ContractError, match="features must be numeric"):
        Benchmark(
            name="bad-features",
            task="binary",
            features=np.asarray([["a"], ["b"], ["c"], ["d"]]),
            labels=np.asarray([0, 1, 0, 1]),
            sample_ids=np.asarray(["a", "b", "c", "d"]),
            regions=np.asarray(["a", "a", "b", "b"]),
        )
    with pytest.raises(ContractError, match="metadata must be"):
        Benchmark(
            name="bad-metadata",
            task="binary",
            features=np.ones((4, 2)),
            labels=np.asarray([0, 1, 0, 1]),
            sample_ids=np.asarray(["a", "b", "c", "d"]),
            regions=np.asarray(["a", "a", "b", "b"]),
            metadata={"unstable": object()},
        )


def test_registry_does_not_silently_replace_components() -> None:
    registry = Registry.with_defaults()
    with pytest.raises(RegistrationError, match="already registered"):
        registry.register_metric("accuracy", lambda *_: 0.0, role="diagnostic")
    registry.register_metric("accuracy", lambda *_: 0.0, role="diagnostic", replace=True)
    metric = registry.metric("accuracy")
    assert (
        metric.function(
            _benchmark(),
            np.asarray([0]),
            np.asarray([0]),
            None,
            np.asarray([0]),
        )
        == 0.0
    )


def test_metric_roles_and_worst_region_metric_are_explicit() -> None:
    benchmark = _benchmark()
    registry = Registry.with_defaults()
    metric = registry.metric("worst_region_macro_f1")
    score = metric.function(
        benchmark,
        np.asarray([0, 1, 0, 1]),
        np.asarray([0, 1, 1, 1]),
        None,
        np.asarray([0, 1, 6, 7]),
    )
    assert metric.role == "deployment"
    assert score == pytest.approx(1 / 3)
    with pytest.raises(RegistrationError, match="metric role"):
        registry.register_metric("bad-role", lambda *_: 0.0, role="headline")  # type: ignore[arg-type]


def test_base_import_does_not_load_optional_frameworks() -> None:
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; import arva; "
        "print(int('torch' in sys.modules), int('geopandas' in sys.modules), int('pyproj' in sys.modules))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env={"PYTHONPATH": str(root / "src")},
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "0 0 0"
