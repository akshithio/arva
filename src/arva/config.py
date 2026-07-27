"""Typed public configuration objects."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from arva.errors import ContractError


class Regime(StrEnum):
    """Supported split-construction identifiers."""

    RANDOM_ID = "random_id"
    PUBLISHED = "official"
    GEOGRAPHIC_HOLDOUT = "geographic_ood"
    SPATIAL_CLUSTERING = "spatial_cluster_ood"


@dataclass(frozen=True)
class ProbeConfig:
    """A reproducible lightweight probe specification."""

    family: str = "logistic"
    hyperparameter: float | int | None = None
    max_iter: int = 20_000
    class_balance: bool = True

    def __post_init__(self) -> None:
        if not self.family:
            raise ContractError("probe family must be a nonempty registered name")
        if self.max_iter < 1:
            raise ContractError("probe max_iter must be positive")
        if self.hyperparameter is not None and not isfinite(float(self.hyperparameter)):
            raise ContractError("probe hyperparameter must be finite")


@dataclass(frozen=True)
class LabelAllocationConfig:
    """Target-label routes used by a geographic holdout."""

    fractions: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    additive_counts: tuple[int, ...] = (5, 10, 25, 50)
    include_full_references: bool = True
    minimum_budget: int = 50
    budget_cap: int | None = None

    def __post_init__(self) -> None:
        if not self.fractions:
            raise ContractError("at least one fixed-budget allocation fraction is required")
        if tuple(sorted(set(self.fractions))) != self.fractions:
            raise ContractError("allocation fractions must be unique and sorted")
        if any(not isfinite(value) or value < 0.0 or value > 1.0 for value in self.fractions):
            raise ContractError("allocation fractions must be finite values in [0, 1]")
        if tuple(sorted(set(self.additive_counts))) != self.additive_counts:
            raise ContractError("additive target counts must be unique and sorted")
        if any(value < 1 for value in self.additive_counts):
            raise ContractError("additive target counts must be positive")
        if self.minimum_budget < 1:
            raise ContractError("minimum allocation budget must be positive")
        if self.budget_cap is not None and self.budget_cap < self.minimum_budget:
            raise ContractError("budget cap cannot be smaller than the minimum allocation budget")


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration shared by every split in one evaluation."""

    seed: int = 0
    probe: ProbeConfig = ProbeConfig()
    metrics: tuple[str, ...] = ("balanced_accuracy",)
    label_allocation: LabelAllocationConfig | None = None
    write_predictions: bool = False

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ContractError("evaluation seed must be nonnegative")
        if not self.metrics or any(not metric for metric in self.metrics):
            raise ContractError("at least one nonempty metric name is required")
        if len(set(self.metrics)) != len(self.metrics):
            raise ContractError("metric names must be unique")
