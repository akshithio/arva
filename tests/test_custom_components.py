from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from arva.config import EvaluationConfig, LabelAllocationConfig, ProbeConfig
from arva.evaluation import run_evaluation
from arva.examples.synthetic import SummaryRepresentation, build_synthetic_benchmark
from arva.registry import Registry
from arva.splits import GeographicHoldout, RandomSplit


def _custom_probe(config: ProbeConfig, seed: int, n_fit: int) -> Any:
    del n_fit
    strength = 0.5 if config.hyperparameter is None else float(config.hyperparameter)
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=strength, max_iter=config.max_iter, random_state=seed),
    )


def _correct_rate(benchmark, y_true, y_pred, probabilities, test_indices) -> float:
    del benchmark, probabilities, test_indices
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def test_custom_probe_and_metric_require_no_dispatch_edits(tmp_path: Path) -> None:
    benchmark = build_synthetic_benchmark()
    split = RandomSplit().generate(benchmark, 17)
    registry = Registry.with_defaults()
    registry.register_probe("custom_linear", _custom_probe, accepts_sample_weight=True)
    registry.register_metric("correct_rate", _correct_rate, role="diagnostic")
    artifact = run_evaluation(
        benchmark,
        SummaryRepresentation(),
        split,
        EvaluationConfig(
            seed=17,
            probe=ProbeConfig(family="custom_linear", max_iter=1_000),
            metrics=("correct_rate",),
        ),
        output_dir=tmp_path,
        registry=registry,
    )
    assert len(artifact.rows) == 1
    assert artifact.rows[0]["probe"] == "custom_linear"
    assert artifact.rows[0]["metric"] == "correct_rate"
    assert artifact.rows[0]["metric_role"] == "diagnostic"


def test_fixed_allocation_final_fit_uses_the_complete_selected_budget(tmp_path: Path) -> None:
    benchmark = build_synthetic_benchmark()
    split = GeographicHoldout(targets=("north",)).generate(benchmark, 17)
    fit_sizes: list[int] = []

    def recording_probe(config: ProbeConfig, seed: int, n_fit: int) -> Any:
        fit_sizes.append(n_fit)
        return _custom_probe(config, seed, n_fit)

    registry = Registry.with_defaults()
    registry.register_probe("recording_linear", recording_probe, accepts_sample_weight=True)
    artifact = run_evaluation(
        benchmark,
        SummaryRepresentation(),
        split,
        EvaluationConfig(
            seed=17,
            probe=ProbeConfig(family="recording_linear", max_iter=1_000),
            metrics=("macro_f1",),
            label_allocation=LabelAllocationConfig(
                fractions=(0.0, 1.0),
                additive_counts=(),
                include_full_references=False,
                minimum_budget=20,
            ),
        ),
        output_dir=tmp_path,
        registry=registry,
    )
    allocation_totals = [
        row["total_labels"] for row in artifact.rows if str(row["route"]).startswith("fixed_budget_allocation")
    ]
    assert fit_sizes == [162, 48, 48]
    assert allocation_totals == [48, 48]
