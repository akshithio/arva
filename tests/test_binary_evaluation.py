from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from arva.config import EvaluationConfig, LabelAllocationConfig
from arva.contracts import Benchmark, IdentityRepresentation
from arva.errors import EvaluationError
from arva.evaluation import run_evaluation
from arva.splits import GeographicHoldout, SplitArtifact


def _binary_benchmark() -> Benchmark:
    rng = np.random.default_rng(91)
    n = 120
    labels = np.tile(np.asarray([0, 1]), n // 2)
    regions = np.repeat(np.asarray(["north", "south", "east", "west"]), n // 4)
    features = np.column_stack(
        (
            labels + rng.normal(0.0, 0.3, n),
            np.asarray([{"north": 1.0, "south": -1.0, "east": 0.5, "west": -0.5}[region] for region in regions]),
            rng.normal(0.0, 1.0, n),
        )
    )
    return Benchmark(
        name="binary-fields",
        task="binary",
        features=features,
        labels=labels,
        sample_ids=np.asarray([f"binary-{index:03d}" for index in range(n)]),
        regions=regions,
    )


def test_binary_label_access_routes_use_validated_thresholds(tmp_path: Path) -> None:
    benchmark = _binary_benchmark()
    split = GeographicHoldout(targets=("north",)).generate(benchmark, 9)
    artifact = run_evaluation(
        benchmark,
        IdentityRepresentation(),
        split,
        EvaluationConfig(
            seed=9,
            metrics=("f1", "worst_region_balanced_accuracy"),
            label_allocation=LabelAllocationConfig(
                fractions=(0.0, 1.0),
                additive_counts=(5,),
                include_full_references=True,
                minimum_budget=10,
            ),
            write_predictions=True,
        ),
        output_dir=tmp_path,
    )
    assert len(artifact.rows) == 12
    assert {row["metric_role"] for row in artifact.rows} == {"deployment"}
    assert {row["test_examples"] for row in artifact.rows} == {len(split[0].partitions["target_test"])}
    assert set(split[0].partitions["target_test"]).isdisjoint(set(split[0].partitions["target_label_pool"]))


def test_binary_route_rejects_one_class_threshold_validation(tmp_path: Path) -> None:
    benchmark = _binary_benchmark()
    sample_ids = tuple(benchmark.sample_ids.tolist())
    split = SplitArtifact(
        benchmark=benchmark.name,
        benchmark_digest=benchmark.digest,
        regime="custom",
        seed=3,
        target="custom-target",
        supports_target_labels=False,
        partitions={
            "source_train": sample_ids[:80],
            "source_validation": tuple(
                sample_id
                for sample_id, label in zip(sample_ids[80:100], benchmark.labels[80:100], strict=True)
                if label == 0
            ),
            "source_test": (),
            "target_label_pool": (),
            "target_test": sample_ids[100:],
        },
    )
    with pytest.raises(EvaluationError, match="validation must contain both fitted classes"):
        run_evaluation(
            benchmark,
            IdentityRepresentation(),
            (split,),
            EvaluationConfig(seed=3, metrics=("f1",)),
            output_dir=tmp_path,
        )
