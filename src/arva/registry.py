"""Explicit, instance-local component registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from arva.config import ProbeConfig
from arva.contracts import Benchmark, RepresentationAdapter
from arva.errors import RegistrationError
from arva.splits import GeographicHoldout, PublishedSplit, RandomSplit, SpatialClustering, SplitStrategy

BenchmarkFactory: TypeAlias = Callable[[], Benchmark]
RepresentationFactory: TypeAlias = Callable[[], RepresentationAdapter]
ProbeFactory: TypeAlias = Callable[[ProbeConfig, int, int], Any]
MetricFunction: TypeAlias = Callable[
    [
        Benchmark,
        NDArray[Any],
        NDArray[Any],
        NDArray[np.float64] | None,
        NDArray[np.int64],
    ],
    float,
]
MetricRole: TypeAlias = Literal["deployment", "diagnostic"]
RegimeFactory: TypeAlias = Callable[[], SplitStrategy]


@dataclass(frozen=True)
class ProbeDefinition:
    """Registered estimator builder and its fit capabilities."""

    factory: ProbeFactory
    accepts_sample_weight: bool


@dataclass(frozen=True)
class MetricDefinition:
    """Registered scalar metric and its declared reporting role."""

    function: MetricFunction
    role: MetricRole


def _logistic(config: ProbeConfig, seed: int, n_fit: int) -> Any:
    del n_fit
    regularization = 1.0 if config.hyperparameter is None else float(config.hyperparameter)
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=regularization,
            max_iter=config.max_iter,
            random_state=seed,
            solver="lbfgs",
        ),
    )


def _mlp(config: ProbeConfig, seed: int, n_fit: int) -> Any:
    del n_fit
    alpha = 1e-3 if config.hyperparameter is None else float(config.hyperparameter)
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=alpha,
            max_iter=config.max_iter,
            random_state=seed,
        ),
    )


def _knn(config: ProbeConfig, seed: int, n_fit: int) -> Any:
    del seed
    neighbors = 20 if config.hyperparameter is None else int(config.hyperparameter)
    neighbors = max(1, min(neighbors, n_fit - 1))
    return make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=neighbors, metric="cosine", weights="distance"),
    )


def _accuracy(
    benchmark: Benchmark,
    y_true: NDArray[Any],
    y_pred: NDArray[Any],
    probabilities: NDArray[np.float64] | None,
    test_indices: NDArray[np.int64],
) -> float:
    del benchmark, probabilities, test_indices
    return float(accuracy_score(y_true, y_pred))


def _balanced_accuracy(
    benchmark: Benchmark,
    y_true: NDArray[Any],
    y_pred: NDArray[Any],
    probabilities: NDArray[np.float64] | None,
    test_indices: NDArray[np.int64],
) -> float:
    del benchmark, probabilities, test_indices
    return float(balanced_accuracy_score(y_true, y_pred))


def _f1(
    benchmark: Benchmark,
    y_true: NDArray[Any],
    y_pred: NDArray[Any],
    probabilities: NDArray[np.float64] | None,
    test_indices: NDArray[np.int64],
) -> float:
    del probabilities, test_indices
    average = "binary" if benchmark.task == "binary" else "macro"
    labels = benchmark.classes
    positive = labels[-1] if benchmark.task == "binary" else 1
    return float(
        f1_score(
            y_true,
            y_pred,
            average=average,
            pos_label=positive,
            zero_division=0,
        )
    )


def _macro_f1(
    benchmark: Benchmark,
    y_true: NDArray[Any],
    y_pred: NDArray[Any],
    probabilities: NDArray[np.float64] | None,
    test_indices: NDArray[np.int64],
) -> float:
    del benchmark, probabilities, test_indices
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _worst_region_score(
    benchmark: Benchmark,
    y_true: NDArray[Any],
    y_pred: NDArray[Any],
    test_indices: NDArray[np.int64],
    *,
    scorer: Callable[[NDArray[Any], NDArray[Any]], float],
) -> float:
    regions = np.asarray(benchmark.regions)[test_indices]
    scores = [scorer(y_true[regions == region], y_pred[regions == region]) for region in sorted(set(regions.tolist()))]
    if not scores:
        raise ValueError("worst-region metric received no evaluation regions")
    return float(min(scores))


def _worst_region_balanced_accuracy(
    benchmark: Benchmark,
    y_true: NDArray[Any],
    y_pred: NDArray[Any],
    probabilities: NDArray[np.float64] | None,
    test_indices: NDArray[np.int64],
) -> float:
    del probabilities
    return _worst_region_score(
        benchmark,
        y_true,
        y_pred,
        test_indices,
        scorer=lambda truth, prediction: float(balanced_accuracy_score(truth, prediction)),
    )


def _worst_region_macro_f1(
    benchmark: Benchmark,
    y_true: NDArray[Any],
    y_pred: NDArray[Any],
    probabilities: NDArray[np.float64] | None,
    test_indices: NDArray[np.int64],
) -> float:
    del probabilities
    return _worst_region_score(
        benchmark,
        y_true,
        y_pred,
        test_indices,
        scorer=lambda truth, prediction: float(f1_score(truth, prediction, average="macro", zero_division=0)),
    )


class Registry:
    """A local registry with no mutable process-wide state.

    Registration rejects duplicate names by default. A deliberate replacement
    requires ``replace=True`` so importing an extension can never silently change
    another component's meaning.
    """

    def __init__(self) -> None:
        self._benchmarks: dict[str, BenchmarkFactory] = {}
        self._representations: dict[str, RepresentationFactory] = {}
        self._probes: dict[str, ProbeDefinition] = {}
        self._metrics: dict[str, MetricDefinition] = {}
        self._regimes: dict[str, RegimeFactory] = {}

    @staticmethod
    def _name(name: str) -> str:
        normalized = str(name).strip()
        if not normalized:
            raise RegistrationError("component name must be nonempty")
        return normalized

    @staticmethod
    def _register(
        mapping: dict[str, Any],
        name: str,
        value: Any,
        *,
        replace: bool,
        kind: str,
    ) -> None:
        if name in mapping and not replace:
            raise RegistrationError(f"{kind} {name!r} is already registered")
        mapping[name] = value

    def register_benchmark(self, name: str, factory: BenchmarkFactory, *, replace: bool = False) -> None:
        self._register(
            self._benchmarks,
            self._name(name),
            factory,
            replace=replace,
            kind="benchmark",
        )

    def register_representation(
        self,
        name: str,
        factory: RepresentationFactory,
        *,
        replace: bool = False,
    ) -> None:
        self._register(
            self._representations,
            self._name(name),
            factory,
            replace=replace,
            kind="representation",
        )

    def register_probe(
        self,
        name: str,
        factory: ProbeFactory,
        *,
        accepts_sample_weight: bool,
        replace: bool = False,
    ) -> None:
        definition = ProbeDefinition(factory=factory, accepts_sample_weight=accepts_sample_weight)
        self._register(self._probes, self._name(name), definition, replace=replace, kind="probe")

    def register_metric(
        self,
        name: str,
        function: MetricFunction,
        *,
        role: MetricRole,
        replace: bool = False,
    ) -> None:
        if role not in {"deployment", "diagnostic"}:
            raise RegistrationError(f"metric role must be 'deployment' or 'diagnostic', got {role!r}")
        definition = MetricDefinition(function=function, role=role)
        self._register(self._metrics, self._name(name), definition, replace=replace, kind="metric")

    def register_regime(self, name: str, factory: RegimeFactory, *, replace: bool = False) -> None:
        self._register(self._regimes, self._name(name), factory, replace=replace, kind="regime")

    @staticmethod
    def _get(mapping: dict[str, Any], name: str, kind: str) -> Any:
        try:
            return mapping[name]
        except KeyError as exc:
            raise RegistrationError(f"unknown {kind} {name!r}; registered names are {sorted(mapping)}") from exc

    def benchmark(self, name: str) -> Benchmark:
        return self._get(self._benchmarks, name, "benchmark")()

    def representation(self, name: str) -> RepresentationAdapter:
        return self._get(self._representations, name, "representation")()

    def probe(self, name: str) -> ProbeDefinition:
        return self._get(self._probes, name, "probe")

    def metric(self, name: str) -> MetricDefinition:
        return self._get(self._metrics, name, "metric")

    def regime(self, name: str) -> SplitStrategy:
        return self._get(self._regimes, name, "regime")()

    def names(self, kind: str) -> tuple[str, ...]:
        if kind == "benchmark":
            return tuple(sorted(self._benchmarks))
        if kind == "representation":
            return tuple(sorted(self._representations))
        if kind == "probe":
            return tuple(sorted(self._probes))
        if kind == "metric":
            return tuple(sorted(self._metrics))
        if kind == "regime":
            return tuple(sorted(self._regimes))
        raise RegistrationError(
            f"unknown component kind {kind!r}; known kinds are "
            "['benchmark', 'metric', 'probe', 'regime', 'representation']"
        )

    @classmethod
    def with_defaults(cls) -> Registry:
        """Create a fresh registry containing only the documented built-ins."""

        registry = cls()
        registry.register_probe("logistic", _logistic, accepts_sample_weight=True)
        registry.register_probe("mlp", _mlp, accepts_sample_weight=True)
        registry.register_probe("knn", _knn, accepts_sample_weight=False)
        registry.register_metric("accuracy", _accuracy, role="diagnostic")
        registry.register_metric("balanced_accuracy", _balanced_accuracy, role="deployment")
        registry.register_metric("f1", _f1, role="deployment")
        registry.register_metric("macro_f1", _macro_f1, role="deployment")
        registry.register_metric(
            "worst_region_balanced_accuracy",
            _worst_region_balanced_accuracy,
            role="deployment",
        )
        registry.register_metric(
            "worst_region_macro_f1",
            _worst_region_macro_f1,
            role="deployment",
        )
        registry.register_regime(RandomSplit().name, RandomSplit)
        registry.register_regime(PublishedSplit().name, PublishedSplit)
        registry.register_regime(GeographicHoldout().name, GeographicHoldout)
        registry.register_regime(SpatialClustering().name, SpatialClustering)
        return registry
