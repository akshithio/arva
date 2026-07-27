"""CPU-only end-to-end extension example."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from arva.artifacts import ResultArtifact, read_results
from arva.config import EvaluationConfig, LabelAllocationConfig, ProbeConfig
from arva.contracts import Benchmark
from arva.evaluation import run_evaluation
from arva.registry import Registry
from arva.splits import GeographicHoldout, generate_splits, load_splits

DEFAULT_OUTPUT_DIRECTORY = Path("arva-synthetic-output")


def build_synthetic_benchmark() -> Benchmark:
    """Create a deterministic, balanced four-region classification task."""

    rng = np.random.default_rng(2026)
    n_regions = 4
    samples_per_region = 60
    n = n_regions * samples_per_region
    labels = np.tile(np.arange(3, dtype=np.int64), n // 3)
    regions = np.repeat(np.asarray(["north", "south", "east", "west"]), samples_per_region)
    class_signal = np.eye(3, dtype=np.float64)[labels]
    region_offsets = {
        "north": np.asarray([0.8, 0.0, 0.0]),
        "south": np.asarray([0.0, 0.6, 0.0]),
        "east": np.asarray([0.0, 0.0, 0.4]),
        "west": np.asarray([-0.3, 0.2, 0.1]),
    }
    signal = np.vstack([class_signal[index] + region_offsets[str(regions[index])] for index in range(n)])
    noise = rng.normal(0.0, 0.35, size=(n, 5))
    features = np.column_stack((signal, noise))
    centers = {
        "north": (47.0, -94.0),
        "south": (31.0, -94.0),
        "east": (39.0, -76.0),
        "west": (39.0, -119.0),
    }
    coordinates = np.asarray(
        [
            (
                centers[str(region)][0] + rng.normal(0.0, 0.6),
                centers[str(region)][1] + rng.normal(0.0, 0.6),
            )
            for region in regions
        ],
        dtype=np.float64,
    )
    official_roles = np.empty(n, dtype=object)
    for label in range(3):
        label_indices = np.flatnonzero(labels == label)
        label_indices = label_indices[rng.permutation(len(label_indices))]
        n_train = int(0.6 * len(label_indices))
        n_validation = int(0.2 * len(label_indices))
        official_roles[label_indices[:n_train]] = "train"
        official_roles[label_indices[n_train : n_train + n_validation]] = "validation"
        official_roles[label_indices[n_train + n_validation :]] = "test"
    return Benchmark(
        name="synthetic_crops",
        task="multiclass",
        features=features,
        labels=labels,
        sample_ids=np.asarray([f"field-{index:04d}" for index in range(n)]),
        regions=regions,
        coordinates=coordinates,
        official_roles=official_roles,
        label_names=("grain", "legume", "root"),
        metadata={"source": "deterministic installed example", "evaluation_unit": "field"},
    )


@dataclass(frozen=True)
class SummaryRepresentation:
    """Minimal external representation adapter used by the example."""

    name: str = "summary_features"
    version: str = "1"

    def encode(self, benchmark: Benchmark) -> NDArray[np.float64]:
        features = np.asarray(benchmark.features, dtype=np.float64)
        return np.column_stack(
            (
                features,
                np.square(features[:, :3]),
                features.mean(axis=1),
            )
        )


def run_example(output_directory: Path | str = DEFAULT_OUTPUT_DIRECTORY) -> ResultArtifact:
    """Run the complete extension workflow and verify the persisted artifacts."""

    output = Path(output_directory)
    registry = Registry.with_defaults()
    registry.register_benchmark("synthetic_crops", build_synthetic_benchmark)
    registry.register_representation("summary_features", SummaryRepresentation)

    benchmark = registry.benchmark("synthetic_crops")
    representation = registry.representation("summary_features")
    generate_splits(
        benchmark,
        (GeographicHoldout(targets=("north",)),),
        seed=7,
        output_dir=output / "splits",
    )
    splits = load_splits(output / "splits", benchmark)
    config = EvaluationConfig(
        seed=7,
        probe=ProbeConfig(family="logistic", max_iter=2_000),
        metrics=("macro_f1", "balanced_accuracy"),
        label_allocation=LabelAllocationConfig(
            fractions=(0.0, 0.5, 1.0),
            additive_counts=(5, 10),
            include_full_references=True,
            minimum_budget=20,
        ),
        write_predictions=True,
    )
    run_evaluation(
        benchmark,
        representation,
        splits,
        config,
        output_dir=output / "evaluation",
        registry=registry,
    )
    artifact = read_results(output / "evaluation" / "results.json")
    if artifact.benchmark != benchmark.name or not artifact.rows:
        raise RuntimeError("installed example result verification failed")
    return artifact


def main() -> None:
    artifact = run_example()
    print(f"result={DEFAULT_OUTPUT_DIRECTORY / 'evaluation' / 'results.json'}")
    print(f"rows={len(artifact.rows)}")
    print(f"artifact_sha256={artifact.digest}")


if __name__ == "__main__":
    main()
