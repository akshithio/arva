"""End-to-end evaluation over validated benchmark and split contracts."""

from __future__ import annotations

import hashlib
import math
import os
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split

from arva.artifacts import (
    PREDICTION_SCHEMA_VERSION,
    ResultArtifact,
    canonical_json,
    encode_or_load,
    selected_set_digest,
    sha256_file,
    validate_prediction_row,
)
from arva.config import EvaluationConfig
from arva.contracts import Benchmark, RepresentationAdapter
from arva.errors import ArtifactError, ContractError, EvaluationError
from arva.registry import ProbeDefinition, Registry
from arva.splits import SplitArtifact


@dataclass(frozen=True)
class _Route:
    name: str
    selected_ids: tuple[str, ...]
    calibration_fit_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    source_labels: int
    target_labels: int
    allocation_fraction: float | None = None
    additive_count: int | None = None


def _seed_for(seed: int, split_digest: str, route: str) -> int:
    payload = canonical_json({"seed": seed, "split": split_digest, "route": route})
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _class_balance_weights(labels: NDArray[Any]) -> NDArray[np.float64]:
    values, counts = np.unique(labels, return_counts=True)
    n = len(labels)
    classes = len(values)
    weights = {value: n / (classes * count) for value, count in zip(values.tolist(), counts.tolist(), strict=True)}
    return np.asarray([weights[value] for value in labels.tolist()], dtype=np.float64)


def _index_map(benchmark: Benchmark) -> dict[str, int]:
    return {str(sample_id): index for index, sample_id in enumerate(benchmark.sample_ids.tolist())}


def _indices(ids: tuple[str, ...], mapping: dict[str, int], *, context: str) -> NDArray[np.int64]:
    try:
        return np.asarray([mapping[sample_id] for sample_id in ids], dtype=np.int64)
    except KeyError as exc:
        raise ContractError(f"{context}: unknown sample ID {exc.args[0]!r}") from exc


def _internal_validation(
    benchmark: Benchmark,
    selected_ids: tuple[str, ...],
    mapping: dict[str, int],
    *,
    seed: int,
    context: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if len(selected_ids) < 6:
        raise EvaluationError(f"{context}: at least six labels are required for an internal validation split")
    selected_indices = _indices(selected_ids, mapping, context=context)
    labels = benchmark.labels[selected_indices]
    try:
        fit_ids, validation_ids = train_test_split(
            np.asarray(selected_ids),
            test_size=0.2,
            random_state=seed,
            shuffle=True,
            stratify=labels,
        )
    except ValueError as exc:
        raise EvaluationError(f"{context}: route-internal validation split is infeasible: {exc}") from exc
    return tuple(str(value) for value in fit_ids.tolist()), tuple(str(value) for value in validation_ids.tolist())


def _allocation_target_count(fraction: float, budget: int) -> int:
    return int(math.floor(float(fraction) * int(budget) + 0.5))


def _routes(
    benchmark: Benchmark,
    split: SplitArtifact,
    config: EvaluationConfig,
    mapping: dict[str, int],
) -> tuple[_Route, ...]:
    source_train = tuple(split.partitions["source_train"])
    source_validation = tuple(split.partitions["source_validation"])
    if not source_validation:
        raise EvaluationError(f"{benchmark.name}/{split.regime}/{split.target}: source_validation is empty")
    routes: list[_Route] = [
        _Route(
            name="source_only",
            selected_ids=source_train,
            calibration_fit_ids=source_train,
            validation_ids=source_validation,
            source_labels=len(source_train),
            target_labels=0,
        )
    ]
    allocation = config.label_allocation
    if allocation is None or not split.supports_target_labels:
        return tuple(routes)

    source_order = split.source_order
    target_order = split.target_order
    budget = min(len(source_order), len(target_order))
    if allocation.budget_cap is not None:
        budget = min(budget, allocation.budget_cap)
    if budget < allocation.minimum_budget:
        raise EvaluationError(
            f"{benchmark.name}/{split.target}: fixed allocation budget {budget} is below "
            f"the declared minimum {allocation.minimum_budget}"
        )
    for fraction in allocation.fractions:
        target_count = _allocation_target_count(fraction, budget)
        source_count = budget - target_count
        selected = tuple(source_order[:source_count]) + tuple(target_order[:target_count])
        route_name = f"fixed_budget_allocation@{int(round(100 * fraction))}"
        fit_ids, validation_ids = _internal_validation(
            benchmark,
            selected,
            mapping,
            seed=_seed_for(config.seed, split.digest, route_name),
            context=f"{benchmark.name}/{split.target}/{route_name}",
        )
        routes.append(
            _Route(
                name=route_name,
                selected_ids=selected,
                calibration_fit_ids=fit_ids,
                validation_ids=validation_ids,
                source_labels=source_count,
                target_labels=target_count,
                allocation_fraction=float(fraction),
            )
        )

    for count in allocation.additive_counts:
        if count > len(target_order):
            raise EvaluationError(
                f"{benchmark.name}/{split.target}: additive target count {count} exceeds "
                f"the available pool of {len(target_order)}"
            )
        selected = source_train + tuple(target_order[:count])
        route_name = f"source_plus_target@{count}"
        routes.append(
            _Route(
                name=route_name,
                selected_ids=selected,
                calibration_fit_ids=selected,
                validation_ids=source_validation,
                source_labels=len(source_train),
                target_labels=count,
                additive_count=count,
            )
        )

    if allocation.include_full_references:
        target_only = tuple(split.partitions["target_label_pool"])
        target_fit_ids, target_validation_ids = _internal_validation(
            benchmark,
            target_only,
            mapping,
            seed=_seed_for(config.seed, split.digest, "target_only_full"),
            context=f"{benchmark.name}/{split.target}/target_only_full",
        )
        reference_specs = (
            (
                "target_only_full",
                target_only,
                target_fit_ids,
                target_validation_ids,
                0,
                len(target_order),
            ),
            (
                "source_plus_target_full",
                source_train + tuple(split.partitions["target_label_pool"]),
                source_train + tuple(split.partitions["target_label_pool"]),
                source_validation,
                len(source_train),
                len(target_order),
            ),
        )
        for (
            route_name,
            selected,
            calibration_fit_ids,
            validation_ids,
            source_count,
            target_count,
        ) in reference_specs:
            routes.append(
                _Route(
                    name=route_name,
                    selected_ids=selected,
                    calibration_fit_ids=calibration_fit_ids,
                    validation_ids=validation_ids,
                    source_labels=source_count,
                    target_labels=target_count,
                )
            )

    names = [route.name for route in routes]
    if len(names) != len(set(names)):
        raise EvaluationError(f"duplicate route names generated for {benchmark.name}/{split.target}: {names}")
    return tuple(routes)


def _fit(
    probe: ProbeDefinition,
    config: EvaluationConfig,
    matrix: NDArray[np.float64],
    labels: NDArray[Any],
    fit_indices: NDArray[np.int64],
    *,
    seed: int,
) -> Any:
    fit_labels = labels[fit_indices]
    if len(np.unique(fit_labels)) < 2:
        raise EvaluationError("probe fitting requires at least two classes")
    estimator = probe.factory(config.probe, seed, len(fit_indices))
    fit_kwargs: dict[str, Any] = {}
    if config.probe.class_balance and probe.accepts_sample_weight:
        weights = _class_balance_weights(fit_labels)
        if hasattr(estimator, "steps") and estimator.steps:
            fit_kwargs[f"{estimator.steps[-1][0]}__sample_weight"] = weights
        else:
            fit_kwargs["sample_weight"] = weights
    try:
        estimator.fit(matrix[fit_indices], fit_labels, **fit_kwargs)
    except Exception as exc:
        raise EvaluationError(f"probe fit failed: {type(exc).__name__}: {exc}") from exc
    if not hasattr(estimator, "predict_proba"):
        raise EvaluationError("registered probe must implement predict_proba")
    return estimator


def _binary_threshold(
    estimator: Any,
    matrix: NDArray[np.float64],
    labels: NDArray[Any],
    validation_indices: NDArray[np.int64],
) -> tuple[float, Any]:
    classes = np.asarray(estimator.classes_)
    if len(classes) != 2:
        raise EvaluationError(f"binary probe fitted {len(classes)} classes")
    positive = classes[-1]
    validation_labels = np.asarray(labels[validation_indices])
    if set(np.unique(validation_labels).tolist()) != set(classes.tolist()):
        raise EvaluationError(
            "binary threshold validation must contain both fitted classes; "
            f"fitted={classes.tolist()}, validation={np.unique(validation_labels).tolist()}"
        )
    probabilities = np.asarray(estimator.predict_proba(matrix[validation_indices]), dtype=np.float64)[:, -1]
    binary = np.asarray(validation_labels == positive, dtype=np.int64)
    precision, recall, thresholds = precision_recall_curve(binary, probabilities)
    if not len(thresholds):
        return 0.5, positive
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2.0 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best = int(np.argmax(f1))
    return float(thresholds[best]), positive


def _predict(
    benchmark: Benchmark,
    estimator: Any,
    calibration_estimator: Any,
    matrix: NDArray[np.float64],
    labels: NDArray[Any],
    validation_indices: NDArray[np.int64],
    test_indices: NDArray[np.int64],
) -> tuple[NDArray[Any], NDArray[np.float64]]:
    probabilities = np.asarray(estimator.predict_proba(matrix[test_indices]), dtype=np.float64)
    classes = np.asarray(estimator.classes_)
    if probabilities.ndim != 2 or probabilities.shape != (len(test_indices), len(classes)):
        raise EvaluationError(
            f"predict_proba returned shape {probabilities.shape}; expected ({len(test_indices)}, {len(classes)})"
        )
    if not np.isfinite(probabilities).all():
        raise EvaluationError("probe produced non-finite probabilities")
    if benchmark.task == "binary":
        threshold, positive = _binary_threshold(
            calibration_estimator,
            matrix,
            labels,
            validation_indices,
        )
        negative = classes[0]
        predictions = np.where(probabilities[:, -1] >= threshold, positive, negative)
    else:
        predictions = classes[np.argmax(probabilities, axis=1)]
    return np.asarray(predictions), probabilities


def _config_payload(config: EvaluationConfig) -> dict[str, Any]:
    return {
        "seed": config.seed,
        "probe": asdict(config.probe),
        "metrics": list(config.metrics),
        "label_allocation": None if config.label_allocation is None else asdict(config.label_allocation),
        "write_predictions": config.write_predictions,
    }


def _write_prediction_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise ArtifactError(f"refusing to overwrite existing prediction artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("wb") as handle:
        for row in rows:
            validate_prediction_row(row)
            handle.write(canonical_json(row) + b"\n")
    os.replace(temporary, path)


def run_evaluation(
    benchmark: Benchmark,
    representation: RepresentationAdapter,
    splits: Sequence[SplitArtifact],
    config: EvaluationConfig,
    *,
    output_dir: Path | str,
    registry: Registry | None = None,
) -> ResultArtifact:
    """Run every declared split and route, then write a validated result artifact."""

    if not splits:
        raise ContractError("at least one split artifact is required")
    split_tuple = tuple(splits)
    if len({split.digest for split in split_tuple}) != len(split_tuple):
        raise ContractError("split artifacts must be unique")
    for split in split_tuple:
        split.validate_against(benchmark)
    components = registry or Registry.with_defaults()
    probe = components.probe(config.probe.family)
    metrics = {name: components.metric(name) for name in config.metrics}
    root = Path(output_dir)
    result_path = root / "results.json"
    if result_path.exists():
        raise ArtifactError(f"refusing to overwrite existing result artifact: {result_path}")

    matrix, embedding_manifest = encode_or_load(
        benchmark,
        representation,
        root / "embeddings",
    )
    mapping = _index_map(benchmark)
    result_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []

    for split in sorted(split_tuple, key=lambda item: (item.regime, item.target, item.seed, item.digest)):
        test_ids = tuple(split.partitions["target_test"])
        test_indices = _indices(test_ids, mapping, context=f"{benchmark.name}/{split.target}/target_test")
        for route in _routes(benchmark, split, config, mapping):
            selected_indices = _indices(
                route.selected_ids,
                mapping,
                context=f"{split.target}/{route.name}/selected",
            )
            validation_indices = _indices(
                route.validation_ids,
                mapping,
                context=f"{split.target}/{route.name}/validation",
            )
            estimator = _fit(
                probe,
                config,
                matrix,
                benchmark.labels,
                selected_indices,
                seed=_seed_for(config.seed, split.digest, route.name),
            )
            calibration_estimator = estimator
            if benchmark.task == "binary" and route.calibration_fit_ids != route.selected_ids:
                calibration_fit_indices = _indices(
                    route.calibration_fit_ids,
                    mapping,
                    context=f"{split.target}/{route.name}/calibration_fit",
                )
                calibration_estimator = _fit(
                    probe,
                    config,
                    matrix,
                    benchmark.labels,
                    calibration_fit_indices,
                    seed=_seed_for(config.seed, split.digest, route.name),
                )
            predictions, probabilities = _predict(
                benchmark,
                estimator,
                calibration_estimator,
                matrix,
                benchmark.labels,
                validation_indices,
                test_indices,
            )
            for metric_name, metric in metrics.items():
                score = metric.function(
                    benchmark,
                    np.asarray(benchmark.labels[test_indices]),
                    predictions,
                    probabilities,
                    test_indices,
                )
                if not math.isfinite(score):
                    raise EvaluationError(
                        f"{benchmark.name}/{split.target}/{route.name}/{metric_name} produced a non-finite score"
                    )
                result_rows.append(
                    {
                        "benchmark": benchmark.name,
                        "representation": str(representation.name),
                        "regime": split.regime,
                        "split_seed": split.seed,
                        "evaluation_seed": config.seed,
                        "target": split.target,
                        "route": route.name,
                        "probe": config.probe.family,
                        "metric": metric_name,
                        "metric_role": metric.role,
                        "score": float(score),
                        "source_labels": route.source_labels,
                        "target_labels": route.target_labels,
                        "total_labels": route.source_labels + route.target_labels,
                        "test_examples": len(test_indices),
                        "split_sha256": split.digest,
                        "selected_set_sha256": selected_set_digest(route.selected_ids),
                        "allocation_fraction": route.allocation_fraction,
                        "additive_count": route.additive_count,
                    }
                )
            if config.write_predictions:
                confidence = probabilities.max(axis=1)
                for row_index, sample_id in enumerate(test_ids):
                    prediction_rows.append(
                        {
                            "schema_version": PREDICTION_SCHEMA_VERSION,
                            "benchmark": benchmark.name,
                            "representation": str(representation.name),
                            "regime": split.regime,
                            "split_seed": split.seed,
                            "evaluation_seed": config.seed,
                            "target": split.target,
                            "route": route.name,
                            "sample_id": sample_id,
                            "region": str(benchmark.regions[test_indices[row_index]]),
                            "true_label": str(benchmark.labels[test_indices[row_index]]),
                            "predicted_label": str(predictions[row_index]),
                            "confidence": float(confidence[row_index]),
                            "probability_labels": [str(value) for value in estimator.classes_],
                            "probabilities": [float(value) for value in probabilities[row_index].tolist()],
                        }
                    )

    predictions_file = None
    predictions_sha256 = None
    if config.write_predictions:
        predictions_file = "predictions.jsonl"
        _write_prediction_rows(root / predictions_file, prediction_rows)
        predictions_sha256 = sha256_file(root / predictions_file)

    artifact = ResultArtifact(
        benchmark=benchmark.name,
        benchmark_digest=benchmark.digest,
        representation=str(representation.name),
        representation_version=str(representation.version),
        evaluation_config=_config_payload(config),
        split_digests=tuple(sorted(split.digest for split in split_tuple)),
        embedding_manifest=embedding_manifest,
        rows=tuple(result_rows),
        predictions_file=predictions_file,
        predictions_sha256=predictions_sha256,
    )
    artifact.write(result_path)
    return artifact
