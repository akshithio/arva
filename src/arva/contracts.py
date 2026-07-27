"""Public benchmark and representation contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from arva.errors import ContractError

TaskType = Literal["binary", "multiclass"]
_OFFICIAL_ROLES = frozenset({"train", "validation", "test"})


def _readonly_array(value: Any, *, name: str, ndim: int | None = None) -> NDArray[Any]:
    array = np.array(value, copy=True)
    if ndim is not None and array.ndim != ndim:
        raise ContractError(f"{name} must have {ndim} dimensions, got shape {array.shape}")
    array.setflags(write=False)
    return array


def _string_array(value: Any, *, name: str) -> NDArray[np.str_]:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ContractError(f"{name} must be one-dimensional, got shape {array.shape}")
    normalized = np.asarray([str(item) for item in array.tolist()], dtype=str)
    normalized.setflags(write=False)
    return normalized


def _update_array_digest(digest: Any, array: NDArray[Any]) -> None:
    contiguous = np.ascontiguousarray(array)
    digest.update(str(contiguous.dtype).encode())
    digest.update(str(contiguous.shape).encode())
    if contiguous.dtype.kind in {"O", "U"}:
        digest.update(json.dumps(contiguous.tolist(), ensure_ascii=False, separators=(",", ":")).encode())
    else:
        digest.update(contiguous.tobytes(order="C"))


@dataclass(frozen=True)
class Benchmark:
    """A self-contained classification benchmark.

    ``features[i]``, ``labels[i]``, ``sample_ids[i]``, ``regions[i]``, and
    ``coordinates[i]`` describe the same evaluation unit. Coordinates, when
    present, are latitude/longitude degrees in ``(lat, lon)`` order. Published
    split roles use exactly ``train``, ``validation``, and ``test``.
    """

    name: str
    task: TaskType
    features: NDArray[Any]
    labels: NDArray[Any]
    sample_ids: NDArray[Any]
    regions: NDArray[Any]
    coordinates: NDArray[Any] | None = None
    official_roles: NDArray[Any] | None = None
    label_names: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ContractError("benchmark name must be nonempty")
        if self.task not in {"binary", "multiclass"}:
            raise ContractError(f"unsupported benchmark task {self.task!r}")

        features = _readonly_array(self.features, name="features")
        if features.ndim < 2:
            raise ContractError(f"features must have a sample axis and at least one feature axis, got {features.shape}")
        if features.dtype.kind not in {"b", "i", "u", "f", "c"}:
            raise ContractError(f"features must be numeric, got dtype {features.dtype}")
        if not np.isfinite(features).all():
            raise ContractError("features must be finite")
        labels = _readonly_array(self.labels, name="labels", ndim=1)
        sample_ids = _string_array(self.sample_ids, name="sample_ids")
        regions = _string_array(self.regions, name="regions")
        n = len(labels)
        for name, value in (("features", features), ("sample_ids", sample_ids), ("regions", regions)):
            if len(value) != n:
                raise ContractError(f"{name} has {len(value)} rows but labels has {n}")
        if n < 4:
            raise ContractError("a benchmark needs at least four evaluation units")
        if len(set(sample_ids.tolist())) != n:
            raise ContractError("sample_ids must be unique")
        if any(not value for value in sample_ids.tolist()):
            raise ContractError("sample_ids must be nonempty")
        if any(not value for value in regions.tolist()):
            raise ContractError("regions must be nonempty")

        classes = np.unique(labels)
        if len(classes) < 2:
            raise ContractError("labels must contain at least two classes")
        if self.task == "binary" and len(classes) != 2:
            raise ContractError(f"binary benchmark must contain exactly two classes, found {len(classes)}")

        coordinates = None
        if self.coordinates is not None:
            try:
                coordinates = _readonly_array(
                    np.asarray(self.coordinates, dtype=np.float64),
                    name="coordinates",
                    ndim=2,
                )
            except (TypeError, ValueError) as exc:
                raise ContractError("coordinates must be numeric latitude/longitude pairs") from exc
            if coordinates.shape != (n, 2):
                raise ContractError(f"coordinates must have shape ({n}, 2), got {coordinates.shape}")
            numeric = np.asarray(coordinates, dtype=float)
            if not np.isfinite(numeric).all():
                raise ContractError("coordinates must be finite")
            if np.any(numeric[:, 0] < -90.0) or np.any(numeric[:, 0] > 90.0):
                raise ContractError("coordinate latitude must be in [-90, 90]")
            if np.any(numeric[:, 1] < -180.0) or np.any(numeric[:, 1] > 180.0):
                raise ContractError("coordinate longitude must be in [-180, 180]")

        official_roles = None
        if self.official_roles is not None:
            official_roles = _string_array(self.official_roles, name="official_roles")
            if len(official_roles) != n:
                raise ContractError(f"official_roles has {len(official_roles)} rows but labels has {n}")
            unknown = set(official_roles.tolist()) - _OFFICIAL_ROLES
            if unknown:
                raise ContractError(f"unknown published split roles: {sorted(unknown)}")
            missing = _OFFICIAL_ROLES - set(official_roles.tolist())
            if missing:
                raise ContractError(f"published split is missing roles: {sorted(missing)}")

        label_names = tuple(str(value) for value in self.label_names)
        if label_names and len(label_names) != len(classes):
            raise ContractError(
                f"label_names has {len(label_names)} entries but the benchmark contains {len(classes)} classes"
            )
        if any(not value for value in label_names):
            raise ContractError("label_names must be nonempty strings")

        metadata = dict(self.metadata)
        try:
            json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ContractError("metadata must be finite JSON-serializable content") from exc

        object.__setattr__(self, "features", features)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "sample_ids", sample_ids)
        object.__setattr__(self, "regions", regions)
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "official_roles", official_roles)
        object.__setattr__(self, "label_names", label_names)
        object.__setattr__(self, "metadata", MappingProxyType(metadata))

    @property
    def n_samples(self) -> int:
        """Number of independently split evaluation units."""

        return len(self.labels)

    @property
    def classes(self) -> NDArray[Any]:
        """Sorted task labels."""

        classes = np.unique(self.labels)
        classes.setflags(write=False)
        return classes

    @property
    def digest(self) -> str:
        """Deterministic content identity used by split and embedding artifacts."""

        digest = hashlib.sha256()
        digest.update(self.name.encode())
        digest.update(self.task.encode())
        for array in (self.features, self.labels, self.sample_ids, self.regions):
            _update_array_digest(digest, array)
        if self.coordinates is not None:
            _update_array_digest(digest, self.coordinates)
        if self.official_roles is not None:
            _update_array_digest(digest, self.official_roles)
        digest.update(
            json.dumps(
                dict(self.metadata),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
        )
        return digest.hexdigest()


@runtime_checkable
class RepresentationAdapter(Protocol):
    """A frozen representation that emits one feature row per benchmark unit."""

    @property
    def name(self) -> str:
        """Stable adapter name recorded in artifacts."""

    @property
    def version(self) -> str:
        """Adapter or weight version recorded in artifacts."""

    def encode(self, benchmark: Benchmark) -> NDArray[Any]:
        """Return a finite ``(n_samples, n_features)`` representation matrix."""


@dataclass(frozen=True)
class IdentityRepresentation:
    """Use a benchmark's numeric feature matrix without an encoder."""

    name: str = "raw"
    version: str = "1"

    def encode(self, benchmark: Benchmark) -> NDArray[np.float64]:
        values = np.asarray(benchmark.features, dtype=np.float64)
        return values.reshape(len(values), -1)
