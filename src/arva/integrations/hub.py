"""Released ARVA embeddings, labels, and splits through the optional ``hub`` dependency group."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arva.errors import ArtifactError, ContractError, MissingOptionalDependencyError

REPO_ID = "akshithio/arva"
TABULAR_BENCHMARKS = ("cropharvest", "eurocropsml", "breizhcrops", "sustainbench_kenya")
DENSE_BENCHMARKS = ("pastis",)
CONSTRUCTIONS = ("random_id", "official", "geographic_ood", "spatial_cluster_ood")


def _hub() -> Any:
    try:
        import huggingface_hub
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "loading released ARVA artifacts requires the optional hub dependencies; install arva-eo[hub]"
        ) from exc
    return huggingface_hub


def _fetch(path: str, revision: str | None, cache_dir: Path | str | None) -> Path:
    hub = _hub()
    try:
        local = hub.hf_hub_download(
            REPO_ID, path, repo_type="dataset", revision=revision, cache_dir=cache_dir
        )
    except hub.errors.EntryNotFoundError as exc:
        raise ArtifactError(f"{path} is not part of the {REPO_ID} release") from exc
    return Path(local)


def _children(path: str, revision: str | None) -> list[str]:
    hub = _hub()
    try:
        entries = hub.HfApi().list_repo_tree(REPO_ID, repo_type="dataset", path_in_repo=path, revision=revision)
        return sorted(entry.path.rsplit("/", 1)[-1] for entry in entries)
    except hub.errors.EntryNotFoundError:
        return []


def list_paper_models(benchmark: str, *, revision: str | None = None) -> list[str]:
    """Representations released for ``benchmark``."""

    return _children(f"cache/embeddings/{benchmark}", revision)


def list_paper_targets(
    benchmark: str,
    construction: str = "geographic_ood",
    *,
    seed: int = 0,
    revision: str | None = None,
) -> list[str]:
    """Held-out targets released for one benchmark, split construction, and seed."""

    return _children(f"splits/{benchmark}/{construction}/{seed}", revision)


def _resolve_target(benchmark: str, construction: str, target: str | None, seed: int, revision: str | None) -> str:
    if construction not in CONSTRUCTIONS:
        raise ContractError(f"construction must be one of {CONSTRUCTIONS}, got {construction!r}")
    targets = list_paper_targets(benchmark, construction, seed=seed, revision=revision)
    if not targets:
        raise ArtifactError(f"no released {construction} splits for {benchmark} at seed {seed}")
    if target is None:
        if len(targets) == 1:
            return targets[0]
        raise ContractError(f"{benchmark}/{construction} has several targets; choose one of {targets}")
    if target not in targets:
        raise ContractError(f"{target!r} is not a released {benchmark}/{construction} target; choose one of {targets}")
    return target


def _read_assignments(path: Path) -> dict[str, tuple[str, str]]:
    with path.open(newline="") as handle:
        return {row["stable_id"]: (row["partition"], row["domain"]) for row in csv.DictReader(handle)}


@dataclass(frozen=True)
class PaperEmbeddings:
    """One released representation aligned with its labels and one frozen split."""

    benchmark: str
    model: str
    construction: str
    target: str
    seed: int
    features: NDArray[np.float32]
    labels: NDArray[np.int64]
    sample_ids: NDArray[np.str_]
    domains: NDArray[np.str_]
    partitions: NDArray[np.str_]

    def split(self, partition: str) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Features and labels of one partition, such as ``source_train`` or ``target_test``."""

        rows = np.flatnonzero(self.partitions == partition)
        if rows.size == 0:
            present = sorted(set(self.partitions.tolist()) - {""})
            raise ContractError(f"partition {partition!r} is empty here; present partitions are {present}")
        return np.asarray(self.features[rows], dtype=np.float32), self.labels[rows]


def load_paper_embeddings(
    benchmark: str,
    model: str,
    *,
    construction: str = "geographic_ood",
    target: str | None = None,
    seed: int = 0,
    artifact: str = "baseline",
    revision: str | None = None,
    cache_dir: Path | str | None = None,
) -> PaperEmbeddings:
    """Download one released representation with its labels and frozen split assignment.

    Rows excluded by a split, such as points purged near the target, carry an empty partition.
    """

    if benchmark in DENSE_BENCHMARKS:
        raise ContractError(f"{benchmark} is released as per-patch pixel tiles; use load_paper_tiles")
    if benchmark not in TABULAR_BENCHMARKS:
        raise ContractError(f"benchmark must be one of {TABULAR_BENCHMARKS + DENSE_BENCHMARKS}, got {benchmark!r}")
    target = _resolve_target(benchmark, construction, target, seed, revision)
    try:
        embedding_path = _fetch(f"cache/embeddings/{benchmark}/{model}/{artifact}.npy", revision, cache_dir)
    except ArtifactError as exc:
        models = list_paper_models(benchmark, revision=revision)
        raise ArtifactError(f"no {artifact} {model} embeddings for {benchmark}; released models are {models}") from exc
    features = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
    labels = np.load(_fetch(f"index/{benchmark}/labels.npy", revision, cache_dir), allow_pickle=False)
    sample_ids = np.array(
        _fetch(f"index/{benchmark}/sample_ids.txt", revision, cache_dir).read_text().splitlines(), dtype=np.str_
    )
    if not features.shape[0] == labels.shape[0] == sample_ids.shape[0]:
        raise ArtifactError(
            f"{benchmark} rows disagree: {features.shape[0]} embeddings, {labels.shape[0]} labels, "
            f"{sample_ids.shape[0]} sample ids"
        )
    assignments = _read_assignments(
        _fetch(f"splits/{benchmark}/{construction}/{seed}/{target}/assignments.csv", revision, cache_dir)
    )
    missing = sorted(set(sample_ids.tolist()) - assignments.keys())
    if missing:
        raise ArtifactError(f"{benchmark} split assignments do not cover sample ids such as {missing[:3]}")
    partitions = np.array([assignments[sample_id][0] for sample_id in sample_ids.tolist()], dtype=np.str_)
    domains = np.array([assignments[sample_id][1] for sample_id in sample_ids.tolist()], dtype=np.str_)
    return PaperEmbeddings(
        benchmark=benchmark,
        model=model,
        construction=construction,
        target=target,
        seed=seed,
        features=features,
        labels=labels.astype(np.int64, copy=False),
        sample_ids=sample_ids,
        domains=domains,
        partitions=partitions,
    )


@dataclass(frozen=True)
class PaperTile:
    """One released PASTIS-R tile: pixel embeddings, pixel labels, and the patch's partition."""

    patch_id: str
    partition: str
    domain: str
    features_path: Path
    labels_path: Path

    def load(self) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        features = np.load(self.features_path, allow_pickle=False)
        labels = np.load(self.labels_path, allow_pickle=False)
        return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def load_paper_tiles(
    model: str,
    *,
    construction: str = "geographic_ood",
    target: str | None = None,
    seed: int = 0,
    partitions: Sequence[str] | None = None,
    artifact: str = "baseline",
    revision: str | None = None,
    cache_dir: Path | str | None = None,
) -> tuple[PaperTile, ...]:
    """Download the released PASTIS-R tiles of ``model`` for the requested partitions of one split."""

    benchmark = DENSE_BENCHMARKS[0]
    target = _resolve_target(benchmark, construction, target, seed, revision)
    assignments = _read_assignments(
        _fetch(f"splits/{benchmark}/{construction}/{seed}/{target}/assignments.csv", revision, cache_dir)
    )
    wanted = {
        patch_id: value
        for patch_id, value in assignments.items()
        if value[0] and (partitions is None or value[0] in partitions)
    }
    if not wanted:
        raise ContractError(f"no {benchmark} patches fall in partitions {partitions}")
    prefix = f"cache/embeddings/{benchmark}/{model}/{artifact}"
    root = Path(
        _hub().snapshot_download(
            REPO_ID,
            repo_type="dataset",
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=[f"{prefix}/*/{patch_id}_*" for patch_id in sorted(wanted)],
        )
    )
    tiles = []
    for labels_path in sorted((root / prefix).glob("*/*.labels.npy")):
        patch_id = labels_path.name.split("_", 1)[0]
        if patch_id not in wanted:
            continue
        partition, domain = wanted[patch_id]
        features_path = labels_path.with_name(labels_path.name.replace(".labels.npy", ".npy"))
        tiles.append(PaperTile(patch_id, partition, domain, features_path, labels_path))
    if not tiles:
        models = list_paper_models(benchmark, revision=revision)
        raise ArtifactError(f"no {artifact} {model} tiles for {benchmark}; released models are {models}")
    return tuple(tiles)
