"""Deterministic split generation and validated split artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree

from arva.config import Regime
from arva.contracts import Benchmark
from arva.errors import ArtifactError, ContractError

SPLIT_SCHEMA_VERSION = 1
PARTITION_NAMES = (
    "source_train",
    "source_validation",
    "source_test",
    "target_label_pool",
    "target_test",
)
_EARTH_RADIUS_KM = 6_371.0088


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _content_digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _seed_for(seed: int, *parts: str) -> int:
    digest = hashlib.sha256()
    digest.update(int(seed).to_bytes(8, byteorder="big", signed=False))
    for part in parts:
        digest.update(b"\0")
        digest.update(part.encode())
    return int.from_bytes(digest.digest()[:4], byteorder="big", signed=False)


def _partition_ids(sample_ids: NDArray[np.str_], indices: NDArray[np.int64]) -> tuple[str, ...]:
    return tuple(str(value) for value in sample_ids[np.asarray(indices, dtype=np.int64)].tolist())


def _split_indices(
    indices: NDArray[np.int64],
    labels: NDArray[Any],
    *,
    test_fraction: float,
    seed: int,
    context: str,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    if not 0.0 < test_fraction < 1.0:
        raise ContractError(f"{context}: split fraction must be in (0, 1), got {test_fraction}")
    if len(indices) < 4:
        raise ContractError(f"{context}: at least four examples are required, found {len(indices)}")
    selected_labels = np.asarray(labels)[indices]
    try:
        train, test = train_test_split(
            indices,
            test_size=test_fraction,
            random_state=int(seed),
            shuffle=True,
            stratify=selected_labels,
        )
    except ValueError as exc:
        raise ContractError(f"{context}: stratified split is infeasible: {exc}") from exc
    return np.sort(np.asarray(train, dtype=np.int64)), np.sort(np.asarray(test, dtype=np.int64))


def _ordered_ids(
    sample_ids: NDArray[np.str_],
    indices: NDArray[np.int64],
    *,
    seed: int,
) -> tuple[str, ...]:
    values = np.asarray(sample_ids)[indices]
    order = np.random.default_rng(seed).permutation(len(values))
    return tuple(str(value) for value in values[order].tolist())


def _purge_near_target(
    benchmark: Benchmark,
    source_indices: NDArray[np.int64],
    target_indices: NDArray[np.int64],
    radius_km: float,
) -> tuple[NDArray[np.int64], int]:
    if radius_km < 0.0 or not math.isfinite(radius_km):
        raise ContractError("purge radius must be a finite nonnegative number")
    if radius_km == 0.0:
        return source_indices, 0
    if benchmark.coordinates is None:
        raise ContractError(f"{benchmark.name}: a positive purge radius requires coordinates")
    source_coords = np.deg2rad(np.asarray(benchmark.coordinates[source_indices], dtype=float))
    target_coords = np.deg2rad(np.asarray(benchmark.coordinates[target_indices], dtype=float))
    tree = BallTree(target_coords, metric="haversine")
    nearest, _ = tree.query(source_coords, k=1)
    keep = nearest[:, 0] * _EARTH_RADIUS_KM > radius_km
    retained = source_indices[keep]
    if not len(retained):
        raise ContractError(f"{benchmark.name}: {radius_km:g} km purge removed every source example")
    return np.sort(retained), int((~keep).sum())


@dataclass(frozen=True)
class SplitArtifact:
    """One immutable, sample-ID-based split realization."""

    benchmark: str
    benchmark_digest: str
    regime: str
    seed: int
    target: str
    supports_target_labels: bool
    partitions: Mapping[str, tuple[str, ...]]
    source_order: tuple[str, ...] = ()
    target_order: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = SPLIT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SPLIT_SCHEMA_VERSION:
            raise ContractError(f"unsupported split schema {self.schema_version}; expected {SPLIT_SCHEMA_VERSION}")
        if not self.benchmark or not self.benchmark_digest or not self.regime or not self.target:
            raise ContractError("split benchmark, benchmark_digest, regime, and target must be nonempty")
        if self.seed < 0:
            raise ContractError("split seed must be nonnegative")
        if set(self.partitions) != set(PARTITION_NAMES):
            raise ContractError(
                f"split partitions must be exactly {list(PARTITION_NAMES)}, found {sorted(self.partitions)}"
            )
        normalized: dict[str, tuple[str, ...]] = {}
        owners: dict[str, str] = {}
        for partition in PARTITION_NAMES:
            values = tuple(str(value) for value in self.partitions[partition])
            if len(values) != len(set(values)):
                raise ContractError(f"{partition} contains duplicate sample IDs")
            for sample_id in values:
                previous = owners.setdefault(sample_id, partition)
                if previous != partition:
                    raise ContractError(f"sample {sample_id!r} appears in both {previous} and {partition}")
            normalized[partition] = values
        if not normalized["source_train"]:
            raise ContractError("source_train cannot be empty")
        if not normalized["target_test"]:
            raise ContractError("target_test cannot be empty")
        if self.supports_target_labels and not normalized["target_label_pool"]:
            raise ContractError("a target-label split must contain a target_label_pool")
        if not self.supports_target_labels and normalized["target_label_pool"]:
            raise ContractError("a split without target-label support cannot contain a target_label_pool")

        source_order = tuple(str(value) for value in self.source_order)
        target_order = tuple(str(value) for value in self.target_order)
        if self.supports_target_labels:
            if set(source_order) != set(normalized["source_train"]):
                raise ContractError("source_order must contain every source_train ID exactly once")
            if set(target_order) != set(normalized["target_label_pool"]):
                raise ContractError("target_order must contain every target_label_pool ID exactly once")
            if len(source_order) != len(set(source_order)) or len(target_order) != len(set(target_order)):
                raise ContractError("label orders cannot contain duplicate sample IDs")
        elif source_order or target_order:
            raise ContractError("label orders are only valid for target-label splits")

        object.__setattr__(self, "partitions", MappingProxyType(normalized))
        object.__setattr__(self, "source_order", source_order)
        object.__setattr__(self, "target_order", target_order)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def payload(self) -> dict[str, Any]:
        """Canonical serializable content, excluding the outer checksum."""

        return {
            "schema_version": self.schema_version,
            "benchmark": self.benchmark,
            "benchmark_digest": self.benchmark_digest,
            "regime": self.regime,
            "seed": self.seed,
            "target": self.target,
            "supports_target_labels": self.supports_target_labels,
            "partitions": {name: list(self.partitions[name]) for name in PARTITION_NAMES},
            "source_order": list(self.source_order),
            "target_order": list(self.target_order),
            "metadata": dict(self.metadata),
        }

    @property
    def digest(self) -> str:
        """SHA-256 identity of the split content."""

        return _content_digest(self.payload())

    def validate_against(self, benchmark: Benchmark) -> None:
        """Verify dataset identity and complete, known sample membership."""

        if benchmark.name != self.benchmark:
            raise ContractError(f"split benchmark {self.benchmark!r} does not match {benchmark.name!r}")
        if benchmark.digest != self.benchmark_digest:
            raise ContractError("split benchmark digest does not match the supplied benchmark")
        known = set(benchmark.sample_ids.tolist())
        assigned = set().union(*(set(values) for values in self.partitions.values()))
        unknown = assigned - known
        if unknown:
            raise ContractError(f"split contains unknown sample IDs: {sorted(unknown)[:5]}")

    def write(self, path: Path | str) -> Path:
        """Write a checksummed artifact and refuse to replace an existing file."""

        destination = Path(path)
        if destination.exists():
            raise ArtifactError(f"refusing to overwrite existing split artifact: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        document = {"artifact_sha256": self.digest, **self.payload()}
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_bytes(_canonical_json(document) + b"\n")
        os.replace(temporary, destination)
        return destination

    @classmethod
    def read(cls, path: Path | str) -> SplitArtifact:
        """Read and verify a split artifact."""

        source = Path(path)
        try:
            document = json.loads(source.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"cannot read split artifact {source}: {exc}") from exc
        expected = document.pop("artifact_sha256", None)
        if not isinstance(expected, str):
            raise ArtifactError(f"split artifact {source} is missing artifact_sha256")
        actual = _content_digest(document)
        if actual != expected:
            raise ArtifactError(f"split artifact checksum mismatch: expected {expected}, computed {actual}")
        try:
            return cls(
                benchmark=document["benchmark"],
                benchmark_digest=document["benchmark_digest"],
                regime=document["regime"],
                seed=int(document["seed"]),
                target=document["target"],
                supports_target_labels=bool(document["supports_target_labels"]),
                partitions={name: tuple(document["partitions"][name]) for name in PARTITION_NAMES},
                source_order=tuple(document.get("source_order", ())),
                target_order=tuple(document.get("target_order", ())),
                metadata=document.get("metadata", {}),
                schema_version=int(document["schema_version"]),
            )
        except (KeyError, TypeError, ValueError, ContractError) as exc:
            raise ArtifactError(f"invalid split artifact {source}: {exc}") from exc


class SplitStrategy(Protocol):
    """Extension point for a deterministic split construction."""

    @property
    def name(self) -> str:
        """Stable split-construction identifier."""

    def generate(self, benchmark: Benchmark, seed: int) -> tuple[SplitArtifact, ...]:
        """Generate one or more validated split realizations."""


@dataclass(frozen=True)
class RandomSplit:
    """Stratified within-domain reference."""

    test_fraction: float = 0.2
    validation_fraction: float = 0.1
    name: str = Regime.RANDOM_ID.value

    def generate(self, benchmark: Benchmark, seed: int) -> tuple[SplitArtifact, ...]:
        indices = np.arange(benchmark.n_samples, dtype=np.int64)
        train_validation, test = _split_indices(
            indices,
            benchmark.labels,
            test_fraction=self.test_fraction,
            seed=_seed_for(seed, self.name, "test"),
            context=f"{benchmark.name}/{self.name}/test",
        )
        relative_validation = self.validation_fraction / (1.0 - self.test_fraction)
        train, validation = _split_indices(
            train_validation,
            benchmark.labels,
            test_fraction=relative_validation,
            seed=_seed_for(seed, self.name, "validation"),
            context=f"{benchmark.name}/{self.name}/validation",
        )
        artifact = SplitArtifact(
            benchmark=benchmark.name,
            benchmark_digest=benchmark.digest,
            regime=self.name,
            seed=seed,
            target="within_domain",
            supports_target_labels=False,
            partitions={
                "source_train": _partition_ids(benchmark.sample_ids, train),
                "source_validation": _partition_ids(benchmark.sample_ids, validation),
                "source_test": (),
                "target_label_pool": (),
                "target_test": _partition_ids(benchmark.sample_ids, test),
            },
            metadata={
                "construction": "stratified random",
                "test_fraction": self.test_fraction,
                "validation_fraction": self.validation_fraction,
            },
        )
        return (artifact,)


@dataclass(frozen=True)
class PublishedSplit:
    """Dataset-provided train, validation, and test roles."""

    name: str = Regime.PUBLISHED.value

    def generate(self, benchmark: Benchmark, seed: int) -> tuple[SplitArtifact, ...]:
        if benchmark.official_roles is None:
            raise ContractError(f"{benchmark.name}: published split requested but official_roles is absent")
        role_indices = {
            role: np.flatnonzero(benchmark.official_roles == role).astype(np.int64)
            for role in ("train", "validation", "test")
        }
        artifact = SplitArtifact(
            benchmark=benchmark.name,
            benchmark_digest=benchmark.digest,
            regime=self.name,
            seed=seed,
            target="published_test",
            supports_target_labels=False,
            partitions={
                "source_train": _partition_ids(benchmark.sample_ids, role_indices["train"]),
                "source_validation": _partition_ids(benchmark.sample_ids, role_indices["validation"]),
                "source_test": (),
                "target_label_pool": (),
                "target_test": _partition_ids(benchmark.sample_ids, role_indices["test"]),
            },
            metadata={"construction": "published benchmark"},
        )
        return (artifact,)


@dataclass(frozen=True)
class GeographicHoldout:
    """Leave one named region out with a disjoint target-label pool and test set."""

    targets: tuple[str, ...] | None = None
    target_test_fraction: float = 0.2
    source_validation_fraction: float = 0.1
    purge_radius_km: float = 0.0
    name: str = Regime.GEOGRAPHIC_HOLDOUT.value

    def generate(self, benchmark: Benchmark, seed: int) -> tuple[SplitArtifact, ...]:
        targets = self.targets or tuple(sorted(set(benchmark.regions.tolist())))
        unknown = set(targets) - set(benchmark.regions.tolist())
        if unknown:
            raise ContractError(f"{benchmark.name}: unknown geographic targets {sorted(unknown)}")
        artifacts: list[SplitArtifact] = []
        for target in targets:
            target_indices = np.flatnonzero(benchmark.regions == target).astype(np.int64)
            source_indices = np.flatnonzero(benchmark.regions != target).astype(np.int64)
            source_indices, purge_count = _purge_near_target(
                benchmark,
                source_indices,
                target_indices,
                self.purge_radius_km,
            )
            source_train, source_validation = _split_indices(
                source_indices,
                benchmark.labels,
                test_fraction=self.source_validation_fraction,
                seed=_seed_for(seed, self.name, target, "source_validation"),
                context=f"{benchmark.name}/{self.name}/{target}/source",
            )
            target_pool, target_test = _split_indices(
                target_indices,
                benchmark.labels,
                test_fraction=self.target_test_fraction,
                seed=_seed_for(seed, self.name, target, "target_test"),
                context=f"{benchmark.name}/{self.name}/{target}/target",
            )
            artifacts.append(
                SplitArtifact(
                    benchmark=benchmark.name,
                    benchmark_digest=benchmark.digest,
                    regime=self.name,
                    seed=seed,
                    target=target,
                    supports_target_labels=True,
                    partitions={
                        "source_train": _partition_ids(benchmark.sample_ids, source_train),
                        "source_validation": _partition_ids(benchmark.sample_ids, source_validation),
                        "source_test": (),
                        "target_label_pool": _partition_ids(benchmark.sample_ids, target_pool),
                        "target_test": _partition_ids(benchmark.sample_ids, target_test),
                    },
                    source_order=_ordered_ids(
                        benchmark.sample_ids,
                        source_train,
                        seed=_seed_for(seed, self.name, target, "source_order"),
                    ),
                    target_order=_ordered_ids(
                        benchmark.sample_ids,
                        target_pool,
                        seed=_seed_for(seed, self.name, target, "target_order"),
                    ),
                    metadata={
                        "construction": "named geographic holdout",
                        "target_test_fraction": self.target_test_fraction,
                        "source_validation_fraction": self.source_validation_fraction,
                        "purge_radius_km": self.purge_radius_km,
                        "purged_source_count": purge_count,
                    },
                )
            )
        return tuple(artifacts)


@dataclass(frozen=True)
class SpatialClustering:
    """Coordinate-derived spherical clusters with whole-cluster target tests."""

    n_clusters: int = 5
    target_clusters: tuple[int, ...] | None = None
    purge_radius_km: float = 0.0
    name: str = Regime.SPATIAL_CLUSTERING.value

    def generate(self, benchmark: Benchmark, seed: int) -> tuple[SplitArtifact, ...]:
        if benchmark.coordinates is None:
            raise ContractError(f"{benchmark.name}: spatial clustering requires coordinates")
        if self.n_clusters < 3:
            raise ContractError("spatial clustering requires at least three clusters")
        if benchmark.n_samples < self.n_clusters * 2:
            raise ContractError(
                f"{benchmark.name}: {benchmark.n_samples} samples are insufficient for {self.n_clusters} clusters"
            )
        latlon = np.deg2rad(np.asarray(benchmark.coordinates, dtype=float))
        lat = latlon[:, 0]
        lon = latlon[:, 1]
        unit_sphere = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
        model = KMeans(
            n_clusters=self.n_clusters,
            random_state=_seed_for(seed, self.name, "kmeans"),
            n_init=20,
        )
        labels = model.fit_predict(unit_sphere)
        target_clusters = self.target_clusters or tuple(range(self.n_clusters))
        if set(target_clusters) - set(range(self.n_clusters)):
            raise ContractError(f"target_clusters must be in 0..{self.n_clusters - 1}")

        centers = model.cluster_centers_
        normalized = centers / np.linalg.norm(centers, axis=1, keepdims=True)
        artifacts: list[SplitArtifact] = []
        for target_cluster in target_clusters:
            similarity = normalized @ normalized[target_cluster]
            candidates = [cluster for cluster in range(self.n_clusters) if cluster != target_cluster]
            validation_cluster = min(candidates, key=lambda cluster: (similarity[cluster], cluster))
            target_indices = np.flatnonzero(labels == target_cluster).astype(np.int64)
            validation_indices = np.flatnonzero(labels == validation_cluster).astype(np.int64)
            source_indices = np.flatnonzero((labels != target_cluster) & (labels != validation_cluster)).astype(
                np.int64
            )
            source_indices, purge_count = _purge_near_target(
                benchmark,
                source_indices,
                target_indices,
                self.purge_radius_km,
            )
            if not len(validation_indices):
                raise ContractError(f"{benchmark.name}: spatial validation cluster is empty")
            target = f"cluster_{target_cluster}"
            artifacts.append(
                SplitArtifact(
                    benchmark=benchmark.name,
                    benchmark_digest=benchmark.digest,
                    regime=self.name,
                    seed=seed,
                    target=target,
                    supports_target_labels=False,
                    partitions={
                        "source_train": _partition_ids(benchmark.sample_ids, source_indices),
                        "source_validation": _partition_ids(benchmark.sample_ids, validation_indices),
                        "source_test": (),
                        "target_label_pool": (),
                        "target_test": _partition_ids(benchmark.sample_ids, target_indices),
                    },
                    metadata={
                        "construction": "spherical coordinate clustering",
                        "n_clusters": self.n_clusters,
                        "target_cluster": target_cluster,
                        "validation_cluster": validation_cluster,
                        "purge_radius_km": self.purge_radius_km,
                        "purged_source_count": purge_count,
                    },
                )
            )
        return tuple(artifacts)


def _artifact_filename(artifact: SplitArtifact) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", artifact.target).strip("-") or "target"
    return f"{slug}-{artifact.digest[:10]}.json"


def generate_splits(
    benchmark: Benchmark,
    strategies: Sequence[SplitStrategy],
    *,
    seed: int,
    output_dir: Path | str,
) -> tuple[SplitArtifact, ...]:
    """Generate, validate, and persist all requested split constructions."""

    if seed < 0:
        raise ContractError("split seed must be nonnegative")
    if not strategies:
        raise ContractError("at least one split strategy is required")
    names = [strategy.name for strategy in strategies]
    if len(names) != len(set(names)):
        raise ContractError(f"split strategy names must be unique, found {names}")
    root = Path(output_dir)
    artifacts: list[SplitArtifact] = []
    for strategy in strategies:
        generated = strategy.generate(benchmark, seed)
        if not generated:
            raise ContractError(f"split strategy {strategy.name!r} generated no artifacts")
        for artifact in generated:
            artifact.validate_against(benchmark)
            path = root / artifact.regime / str(artifact.seed) / _artifact_filename(artifact)
            artifact.write(path)
            artifacts.append(artifact)
    return tuple(artifacts)


def load_splits(root: Path | str, benchmark: Benchmark | None = None) -> tuple[SplitArtifact, ...]:
    """Load every split artifact below a directory in deterministic order."""

    source = Path(root)
    paths = sorted(source.rglob("*.json"))
    if not paths:
        raise ArtifactError(f"no split artifacts found under {source}")
    artifacts = tuple(SplitArtifact.read(path) for path in paths)
    if benchmark is not None:
        for artifact in artifacts:
            artifact.validate_against(benchmark)
    return artifacts
