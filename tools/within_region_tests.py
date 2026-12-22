"""Within-region tests and across-region summaries for the paper's headline comparisons.

Every comparison is paired within target region and seed, averaged over the seeds in each region, and
averaged over regions with equal weight. Two summaries answer different questions:

within region   a 95% paired t interval over the seeds in each region, combined with equal region
                weight (Welch-Satterthwaite degrees of freedom). It asks whether the effect is nonzero
                on the evaluated regions.
across regions  how much the effect varies between regions: a 95% bootstrap over target regions when a
                benchmark has more than four, and otherwise the minimum, median, and maximum region mean.
                The resampling seed differs from the paper's, so bootstrap endpoints can differ from the
                printed ones by a few thousandths.

The input is ``consolidated_probe_rows.jsonl`` from ``results/`` in the released dataset. Edit the
CONFIG block and run the file without command-line arguments.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

# ===================== CONFIG (edit me; no CLI) =============================
RELEASED_ROWS = [
    ROOT / "data/results/final-analysis-8seed-8b647d1/rows/consolidated_probe_rows.jsonl",
    ROOT / "data/results/final-analysis-sustainbench-kenya-8seed-852df3d/rows/consolidated_probe_rows.jsonl",
]
# ===========================================================================

PRIMARY_METRIC = {
    "cropharvest": "calibrated_f1",
    "eurocropsml": "macro_f1",
    "breizhcrops": "macro_f1",
    "pastis": "miou",
    "sustainbench_kenya": "macro_f1",
}
MIN_REGIONS_FOR_BOOTSTRAP = 5
BOOTSTRAP_DRAWS = 10_000

#: (region, seed) -> score, or a paired difference of two scores
Scores = dict[tuple[str, int], float]


class RowKey(NamedTuple):
    """The identity of one scored probe."""

    benchmark: str
    model: str
    region: str
    seed: int
    split: str
    route: str  # "source" for the full-source probe, otherwise the label-access route
    target_percent: int  # target share of the fixed budget; 0 for every other route
    evaluation: str


class Effect(NamedTuple):
    mean: float
    low: float
    high: float
    p: float
    across: str
    regions_positive: int  # regions with a significant positive effect
    regions_negative: int  # regions with a significant negative effect
    regions: int


def row_key(row: dict[str, Any]) -> RowKey:
    source = row["budget_type"] == "source"
    return RowKey(
        row["benchmark"], row["model"], str(row["holdout"]), int(row["seed"]), row["split_regime"],
        "source" if source else row["label_access_route"],
        0 if source else int(row["label_budget"]), row["evaluation_split"],
    )


def primary_score(row: dict[str, Any]) -> float:
    return float(row[PRIMARY_METRIC[row["benchmark"]]])


def read_rows(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def released_scores(paths: Iterable[Path]) -> dict[RowKey, float]:
    """Primary-metric scores of the headline logistic probes, without the capped sensitivity runs."""
    return {
        row_key(row): primary_score(row)
        for row in read_rows(paths)
        if row["experiment"].startswith("E1-E2-E4") and row["probe_family"] == "logistic"
        and row["target_role"] == "headline"
    }


def select(scores: dict[RowKey, float], benchmark: str, model: str, split: str, route: str, evaluation: str,
           target_percent: int = 0) -> Scores:
    return {
        (key.region, key.seed): value
        for key, value in scores.items()
        if key.benchmark == benchmark and key.model == model
        and key[4:] == (split, route, target_percent, evaluation)
    }


def paired(first: Scores, second: Scores) -> Scores:
    return {cell: first[cell] - second[cell] for cell in first.keys() & second.keys()}


def region_values(differences: Scores) -> dict[str, np.ndarray]:
    by_region: dict[str, list[float]] = defaultdict(list)
    for (region, _seed), value in sorted(differences.items()):
        by_region[region].append(value)
    return {region: np.asarray(values) for region, values in by_region.items()}


def equal_region_mean(scores: Scores) -> float:
    return float(np.mean([values.mean() for values in region_values(scores).values()]))


def effect(differences: Scores) -> Effect:
    regions = list(region_values(differences).values())
    means = np.asarray([values.mean() for values in regions])
    mean, n = float(means.mean()), len(regions)

    variances = np.asarray([values.var(ddof=1) / len(values) for values in regions])
    standard_error = math.sqrt(variances.sum()) / n
    spread = sum(v**2 / (len(values) - 1) for v, values in zip(variances, regions, strict=True))
    freedom = max(variances.sum() ** 2 / spread, 1.0)
    margin = stats.t.ppf(0.975, freedom) * standard_error
    p = float(2 * stats.t.sf(abs(mean / standard_error), freedom))

    if n >= MIN_REGIONS_FOR_BOOTSTRAP:
        draws = np.random.default_rng(0).integers(0, n, size=(BOOTSTRAP_DRAWS, n))
        low, high = np.quantile(means[draws].mean(axis=1), [0.025, 0.975])
        across = f"[{low:.3f}, {high:.3f}]"
    else:
        across = f"{means.min():.3f} / {np.median(means):.3f} / {means.max():.3f}"

    significant = [stats.ttest_1samp(values, 0).pvalue < 0.05 for values in regions]
    return Effect(
        mean, mean - margin, mean + margin, p, across,
        sum(s and m > 0 for s, m in zip(significant, means, strict=True)),
        sum(s and m < 0 for s, m in zip(significant, means, strict=True)), n,
    )


def comparisons(scores: dict[RowKey, float]) -> dict[str, Callable[[str, str], Scores]]:
    """The paper's paired comparisons, each mapping (benchmark, model) to per-cell differences."""

    def geographic(benchmark: str, model: str, evaluation: str = "test") -> Scores:
        return select(scores, benchmark, model, "geographic_ood", "source", evaluation)

    def gap(benchmark: str, model: str, evaluation: str) -> Scores:
        in_distribution = select(scores, benchmark, model, "random_id", "source", "test")
        by_seed = {seed: value for (_region, seed), value in in_distribution.items()}
        return {
            (region, seed): by_seed[seed] - value
            for (region, seed), value in geographic(benchmark, model, evaluation).items() if seed in by_seed
        }

    def allocation(benchmark: str, model: str, percent: int) -> Scores:
        return select(scores, benchmark, model, "geographic_ood", "fixed_budget_allocation", "target_test", percent)

    def target_only(benchmark: str, model: str) -> Scores:
        return select(scores, benchmark, model, "geographic_ood", "target_only_full", "target_test")

    return {
        "ID-OOD gap, target test": lambda b, m: gap(b, m, "test"),
        "ID-OOD gap, whole target region": lambda b, m: gap(b, m, "complete_target"),
        "25% fixed-budget gain": lambda b, m: paired(allocation(b, m, 25), allocation(b, m, 0)),
        "100% fixed-budget gain": lambda b, m: paired(allocation(b, m, 100), allocation(b, m, 0)),
        "Complete-pool target-only gain": lambda b, m: paired(target_only(b, m), geographic(b, m)),
        "Learned minus raw, source-only": lambda b, m: {} if m == "raw" else paired(geographic(b, m), geographic(b, "raw")),
    }


def main() -> int:
    scores = released_scores(RELEASED_ROWS)
    settings = sorted({(key.benchmark, key.model) for key in scores},
                      key=lambda setting: (list(PRIMARY_METRIC).index(setting[0]), setting[1]))
    for title, differences in comparisons(scores).items():
        print(f"\n## {title}\n")
        print("| benchmark | representation | mean | within region, 95% t | p | across regions | regions + / - / all |")
        print("|---|---|---|---|---|---|---|")
        for benchmark, model in settings:
            cells = differences(benchmark, model)
            if cells:
                e = effect(cells)
                print(f"| {benchmark} | {model} | {e.mean:.4f} | [{e.low:.4f}, {e.high:.4f}] | {e.p:.1e} | {e.across} "
                      f"| {e.regions_positive} / {e.regions_negative} / {e.regions} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
