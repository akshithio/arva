"""ARVA public package."""

from arva._version import __version__
from arva.artifacts import ResultArtifact, read_results
from arva.config import EvaluationConfig, LabelAllocationConfig, ProbeConfig, Regime
from arva.contracts import Benchmark, IdentityRepresentation, RepresentationAdapter
from arva.errors import (
    ArtifactError,
    ArvaError,
    ContractError,
    EvaluationError,
    MissingOptionalDependencyError,
    RegistrationError,
)
from arva.evaluation import run_evaluation
from arva.registry import Registry
from arva.splits import (
    GeographicHoldout,
    PublishedSplit,
    RandomSplit,
    SpatialClustering,
    SplitArtifact,
    SplitStrategy,
    generate_splits,
    load_splits,
)

__all__ = [
    "ArtifactError",
    "ArvaError",
    "Benchmark",
    "ContractError",
    "EvaluationConfig",
    "EvaluationError",
    "GeographicHoldout",
    "IdentityRepresentation",
    "LabelAllocationConfig",
    "MissingOptionalDependencyError",
    "ProbeConfig",
    "PublishedSplit",
    "RandomSplit",
    "Regime",
    "RegistrationError",
    "Registry",
    "RepresentationAdapter",
    "ResultArtifact",
    "SpatialClustering",
    "SplitArtifact",
    "SplitStrategy",
    "__version__",
    "generate_splits",
    "load_splits",
    "read_results",
    "run_evaluation",
]
