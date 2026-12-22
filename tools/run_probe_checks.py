"""Run the paper's three probe checks on the released embeddings and splits.

Each check changes one thing about the logistic-probe experiment and keeps the rest:

pca               StandardScaler -> PCA(128) -> logistic regression, with the PCA fit on each probe's
                  own training rows, so every representation is read through 128 dimensions.
clustered_labels  The fixed-budget allocation with target labels drawn cluster by cluster. The target
                  label pool is split into spatial k-means cells, and whole cells are taken in a
                  label-blind random order that keeps the released order inside each cell.
regularization    C chosen from {0.01, 0.1, 1, 10, 100} on validation data from each probe's own
                  training population, for every split construction, the allocation curve, and the
                  complete-pool references.

Inputs are the released benchmark caches, embeddings, and splits under ``data/``. Edit the CONFIG block
and run the file without command-line arguments. ``tools/summarize_probe_checks.py`` reads the output.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# One BLAS thread, as in src/main.py: threaded reductions change the summation order and move lbfgs.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from evals import compat, probes  # noqa: E402
from evals import evals as EV  # noqa: E402
from evals import split_artifacts as SA  # noqa: E402
from utils import cacheutils, runstate  # noqa: E402

# ===================== CONFIG (edit me; no CLI) =============================
CHECK = "clustered_labels"  # "pca" | "clustered_labels" | "regularization"
BENCHMARKS = ["cropharvest", "eurocropsml", "breizhcrops", "pastis"]
MODELS = None  # None runs every model evaluated on the benchmark
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
N_JOBS = 8
# clustered_labels only: also fit the released random order on this machine, for a paired comparison
# on hardware whose floating-point results differ from the released rows.
SAME_HOST_BASELINE = False
OUTPUT = ROOT / "data/output/checks"
# ===========================================================================

SPLITS_ROOT = cacheutils.SCRATCH / "splits"
GEOGRAPHIC = SA.LABEL_ACCESS_REGIME
MAX_DENSE_PIXELS = 50_000  # sampled pixels per PASTIS-R partition, as in src/main.py
PCA_DIM = 128
N_CLUSTERS = 20
CLUSTER_SEED = 0
CLUSTER_ORDER_SALT = 7919  # keeps the cluster-order stream apart from every other seeded stream
TARGET_PERCENTS = (25, 50, 75, 100)

_FIXED_BUILD_LOGISTIC = probes._build_logistic


def _build_logistic_pca(hp: float, *, solver: str, seed: int, n_fit: int) -> Any:
    del n_fit
    clf = LogisticRegression(
        C=hp, max_iter=probes.LINEAR_MAX_ITER, solver=solver, tol=probes.LINEAR_TOL, random_state=seed,
    )
    return make_pipeline(StandardScaler(), PCA(n_components=PCA_DIM, svd_solver="covariance_eigh"), clf)


def configure_probe(check: str) -> None:
    """Set the probe for one check. Called inside every worker because the settings are module globals."""
    probes._build_logistic = _build_logistic_pca if check == "pca" else _FIXED_BUILD_LOGISTIC
    probes.configure(tuning=check == "regularization")


# --------------------------------------------------------------------------- #
# Clustered target-label order
# --------------------------------------------------------------------------- #
def cluster_cells(latlon: np.ndarray) -> np.ndarray:
    """Spherical k-means cell of every target-pool unit, from coordinates alone."""
    coords = np.asarray(latlon, dtype=float)
    if not np.isfinite(coords).all():
        raise RuntimeError("clustered_labels needs a finite coordinate for every target-pool unit")
    lat, lon = np.radians(coords[:, 0]), np.radians(coords[:, 1])
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
    k = min(N_CLUSTERS, len(np.unique(np.round(xyz, 9), axis=0)))
    return KMeans(n_clusters=k, random_state=CLUSTER_SEED, n_init=10).fit_predict(xyz)


def clustered_order(cells: np.ndarray, seed: int) -> np.ndarray:
    """Positions that visit whole cells in a random order and keep the incoming order inside a cell."""
    shuffled = np.random.default_rng([seed, CLUSTER_ORDER_SALT]).permutation(np.unique(cells))
    rank = {int(cell): position for position, cell in enumerate(shuffled)}
    return np.argsort([rank[int(cell)] for cell in cells], kind="stable")


def record_cells(rows: list[dict], ordered_cells: np.ndarray, random_cells: np.ndarray, budget: int) -> None:
    """Add the number of cells that supply each route's target labels."""
    for row in rows:
        k = SA.allocation_target_count(int(row["label_budget"]), budget)
        row["n_target_cells_total"] = len(np.unique(random_cells))
        row["n_target_cells_used"] = len(np.unique(ordered_cells[:k]))
        row["n_target_cells_used_random"] = len(np.unique(random_cells[:k]))


def _route_settings(check: str, clustered: bool) -> dict[str, Any]:
    references = check == "regularization"
    return {
        "percents": TARGET_PERCENTS if clustered else (0, *TARGET_PERCENTS),
        "counts": (),
        "full_target_reference": references,
        "full_combined_reference": references,
    }


def _meta(benchmark: str, model: str, item: Any, budget_type: str) -> dict[str, Any]:
    split = item.split
    return {
        "model": model, "benchmark": benchmark, "method": EV.ERM_METHOD, "split_regime": item.regime,
        "domain_basis": split.group_kind, "holdout": split.label, "target_role": split.target_role,
        "probe_family": "logistic", "budget_type": budget_type, "label_access_route": "", "seed": int(item.seed),
    }


# --------------------------------------------------------------------------- #
# Tabular benchmarks
# --------------------------------------------------------------------------- #
def tabular_source_cell(check, benchmark, model, item, emb, y) -> list[dict]:
    """The full-source probe of one split, scored on its evaluation set."""
    configure_probe(check)
    probe_fn = {"binary": EV.run_probes, "multiclass": EV.run_probes_multiclass}[EV.load_benchmark(benchmark).LABEL_KIND]
    split = item.split
    complete_target = (
        np.concatenate([split.target_label_pool, split.target_test]) if split.supports_target_labels else None
    )
    rows, _ = runstate._probe_cell(
        probe_fn, emb, split.source_train, split.source_val,
        split.target_test if split.has_target else split.source_test,
        y, item.domains, _meta(benchmark, model, item, "source"), int(item.seed), "logistic", [1.0],
        complete_target=complete_target, write_predictions=False,
    )
    return rows


def tabular_label_access_cell(check, benchmark, model, item, access, emb, y, latlon, clustered) -> list[dict]:
    """The fixed-budget allocation routes of one geographic holdout."""
    configure_probe(check)
    probe_fn = {
        "binary": EV.run_probes_label_access, "multiclass": EV.run_probes_multiclass_label_access,
    }[EV.load_benchmark(benchmark).LABEL_KIND]
    split = item.split
    train, val, pool, test = split.source_train, split.source_val, split.target_label_pool, split.target_test
    source_order = _positions(access.source_ranked_idx, train)
    target_order = random_order = _positions(access.target_ranked_idx, pool)
    if check == "clustered_labels":
        cells = cluster_cells(latlon[pool])
        if clustered:
            target_order = random_order[clustered_order(cells[random_order], int(item.seed))]
    rows: list[dict[str, Any]] = []
    probe_fn(
        rows, emb[train], emb[pool], emb[test], y[train], y[pool], y[test], int(item.seed),
        budget=int(access.benchmark_budget), source_order=source_order, target_order=target_order,
        meta=_meta(benchmark, model, item, "label_access"), x_val=emb[val], y_val=y[val], family="logistic",
        **_route_settings(check, clustered),
    )
    if check == "clustered_labels":
        record_cells(rows, cells[target_order], cells[random_order], int(access.benchmark_budget))
    return rows


def _positions(ranked_idx: np.ndarray, partition: np.ndarray) -> np.ndarray:
    """Convert ranked benchmark rows into positions inside their partition."""
    position = {int(row): i for i, row in enumerate(np.asarray(partition))}
    order = np.asarray([position[int(row)] for row in np.asarray(ranked_idx)], dtype=np.int64)
    if len(order) != len(partition):
        raise RuntimeError("a label order does not cover its partition")
    return order


def load_embedding(benchmark: str, model: str, sample_ids: np.ndarray) -> np.ndarray:
    """Memory-map a released embedding after its bytes, shape, and row order match cache.json."""
    record = json.loads((cacheutils.SCRATCH / "logs/cache.json").read_text())["embeddings"][f"{benchmark}/{model}/baseline"]
    path = cacheutils.embedding_cache_path(benchmark, model)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    found = {
        "artifact_sha256": digest, "sample_ids_digest": cacheutils.sample_ids_digest(sample_ids),
        "shape": list(values.shape), "dtype": str(values.dtype),
    }
    mismatched = [key for key, value in found.items() if record[key] != value]
    if mismatched:
        raise RuntimeError(f"{benchmark}/{model}: {', '.join(mismatched)} does not match cache.json")
    return values


def tabular_jobs(check: str, benchmark: str, models: list[str], clustered: bool) -> Iterator[tuple[str, list]]:
    bench_mod = EV.load_benchmark(benchmark)
    bench = cacheutils.cached_bench(benchmark)
    y, _ = bench_mod.make_targets(bench)
    sample_ids, latlon = np.asarray(bench.sample_ids), np.asarray(bench.latlon, dtype=float)
    del bench  # the raw series are several gigabytes and no cell reads them
    id_map = {str(sample_id): i for i, sample_id in enumerate(sample_ids.tolist())}
    regimes = bench_mod.SPLIT_REGIMES if check == "regularization" else [GEOGRAPHIC]
    loaded = SA.load_tabular_splits(SPLITS_ROOT, benchmark, sample_ids, regimes, SEEDS)
    headline = [item for item in loaded if item.split.target_role == "headline"]
    for model in models:
        emb = load_embedding(benchmark, model, sample_ids)
        jobs = []
        for item in headline:
            if check != "clustered_labels":
                jobs.append(delayed(tabular_source_cell)(check, benchmark, model, item, emb, y))
            if check != "pca" and item.regime == GEOGRAPHIC and item.label_access_sha256 is not None:
                access = SA.load_label_access(
                    SPLITS_ROOT, benchmark, item.seed, item.split, id_map, item.label_access_sha256,
                    benchmark_budget=item.label_access_budget,
                )
                jobs.append(delayed(tabular_label_access_cell)(
                    check, benchmark, model, item, access, emb, y, latlon, clustered,
                ))
        yield model, jobs


# --------------------------------------------------------------------------- #
# PASTIS-R (dense, allocated by patch)
# --------------------------------------------------------------------------- #
def dense_source_cell(check, model, item, emb_dir, folds) -> list[dict]:
    """The full-source probe of one split, scored on its evaluation patches."""
    configure_probe(check)
    split, seed = item.split, int(item.seed)
    x_train, y_train, groups_train, _, _ = cacheutils.load_dense_samples(
        emb_dir, folds, MAX_DENSE_PIXELS, seed, patch_ids=set(split.source_train_patches))
    x_val, y_val, _, _, _ = cacheutils.load_dense_samples(
        emb_dir, folds, MAX_DENSE_PIXELS, seed + 10_000, patch_ids=set(split.source_val_patches))
    test_patches = {int(p) for p in (split.target_test_patches if split.has_target else split.source_test_patches)}
    rows: list[dict[str, Any]] = []
    EV.run_probes_segmentation(
        rows, x_train, x_val, y_train, y_val, seed,
        eval_streams={"test": lambda: cacheutils.iter_dense_tiles(emb_dir, folds, patch_ids=test_patches)},
        budgets=[1.0], meta=_meta("pastis", model, item, "source"), groups_train=groups_train, family="logistic",
    )
    return rows


def dense_label_access_cell(check, model, item, access, emb_dir, folds, patch_tile, patch_latlon, clustered) -> list[dict]:
    """The patch-level allocation routes of one geographic holdout."""
    configure_probe(check)
    split, seed = item.split, int(item.seed)
    x_val, y_val, _, _, _ = cacheutils.load_dense_samples(
        emb_dir, folds, MAX_DENSE_PIXELS, seed + 10_000, patch_ids=set(split.source_val_patches))
    pool = [int(p) for p in split.target_label_pool_patches]
    target_order = random_order = np.asarray([int(p) for p in access.target_ranked_patches], dtype=np.int64)
    if check == "clustered_labels":
        cell_of = dict(zip(pool, cluster_cells(np.asarray([patch_latlon[p] for p in pool])), strict=True))
        random_cells = np.asarray([cell_of[int(p)] for p in random_order])
        if clustered:
            target_order = random_order[clustered_order(random_cells, seed)]
    n_units = len(split.source_train_patches) + len(pool)
    per_patch_cap = max(1, MAX_DENSE_PIXELS // max(1, n_units))
    rows: list[dict[str, Any]] = []
    EV.run_probes_segmentation_label_access(
        rows, seed,
        source_patches=frozenset(int(p) for p in split.source_train_patches),
        pool_patches=frozenset(pool),
        target_test_patches=frozenset(int(p) for p in split.target_test_patches),
        source_order=access.source_ranked_patches, target_order=tuple(target_order.tolist()),
        budget=int(access.benchmark_budget),
        load_pixels=lambda patch_ids: cacheutils.load_dense_patch_pixels(
            emb_dir, folds, {int(p) for p in patch_ids}, run_seed=seed, per_patch_cap=per_patch_cap),
        stream_eval=lambda patch_ids: cacheutils.iter_dense_tiles_with_ids(
            emb_dir, folds, patch_ids={int(p) for p in patch_ids}),
        x_val=x_val, y_val=y_val, meta=_meta("pastis", model, item, "label_access"),
        family="logistic", patch_domain=patch_tile, **_route_settings(check, clustered),
    )
    if check == "clustered_labels":
        ordered_cells = np.asarray([cell_of[int(p)] for p in target_order])
        record_cells(rows, ordered_cells, random_cells, int(access.benchmark_budget))
    return rows


def dense_jobs(check: str, models: list[str], clustered: bool) -> Iterator[tuple[str, list]]:
    bench_mod = EV.load_benchmark("pastis")
    bench = cacheutils.cached_bench("pastis")
    patch_fold = {int(patch.patch_id): int(patch.fold) for patch in bench.patches}
    patch_tile = {int(k): v for k, v in bench.patch_tiles.items()}
    patch_latlon = {int(k): tuple(v) for k, v in bench.patch_latlon.items()}
    folds = set(patch_fold.values())
    regimes = bench_mod.SPLIT_REGIMES if check == "regularization" else [GEOGRAPHIC]
    loaded = SA.load_dense_splits(SPLITS_ROOT, "pastis", patch_fold, patch_tile, regimes, SEEDS)
    headline = [item for seed in SEEDS for item in loaded[seed] if item.split.target_role == "headline"]
    for model in models:
        emb_dir = cacheutils.dense_embedding_cache_dir("pastis", model)
        if not emb_dir.is_dir():
            raise FileNotFoundError(f"missing dense embedding cache: {emb_dir}")
        jobs = []
        for item in headline:
            if check != "clustered_labels":
                jobs.append(delayed(dense_source_cell)(check, model, item, emb_dir, folds))
            if check != "pca" and item.regime == GEOGRAPHIC and item.label_access_sha256 is not None:
                access = SA.load_dense_label_access(
                    SPLITS_ROOT, "pastis", item.seed, item.split, item.label_access_sha256,
                    benchmark_budget=item.label_access_budget,
                )
                jobs.append(delayed(dense_label_access_cell)(
                    check, model, item, access, emb_dir, folds, patch_tile, patch_latlon, clustered,
                ))
        yield model, jobs


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run(check: str, benchmark: str, output: Path, clustered: bool) -> None:
    models = compat.eligible_models(benchmark)
    if MODELS is not None:
        models = [model for model in models if model in MODELS]
    if EV.load_benchmark(benchmark).LABEL_KIND == "segmentation":
        work = dense_jobs(check, models, clustered)
    else:
        work = tabular_jobs(check, benchmark, models, clustered)
    output.mkdir(parents=True, exist_ok=True)
    for model, jobs in work:
        started = time.time()
        path = output / f"{benchmark}__{model}.jsonl"
        # Each finished cell is written at once, so a stopped run keeps its completed cells.
        with path.open("w") as handle:
            for rows in Parallel(n_jobs=N_JOBS, backend="loky", max_nbytes="1M", return_as="generator_unordered")(jobs):
                handle.writelines(json.dumps(_json_safe(row), sort_keys=True) + "\n" for row in rows)
                handle.flush()
        print(f"{check} {benchmark}/{model}: {len(jobs)} cells in {time.time() - started:.0f}s -> {path}", flush=True)


def main() -> int:
    if CHECK not in ("pca", "clustered_labels", "regularization"):
        raise ValueError(f"unknown CHECK {CHECK!r}")
    for benchmark in BENCHMARKS:
        run(CHECK, benchmark, OUTPUT / CHECK, clustered=CHECK == "clustered_labels")
        if CHECK == "clustered_labels" and SAME_HOST_BASELINE:
            run(CHECK, benchmark, OUTPUT / CHECK / "same-host-baseline", clustered=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
