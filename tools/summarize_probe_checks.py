"""Summarize the PCA, clustered-label, and regularization checks against the released rows.

Reads the output of ``tools/run_probe_checks.py`` and the released ``consolidated_probe_rows.jsonl``,
and aggregates both as the paper does: paired within region and seed, averaged over seeds in each
region, then over regions with equal weight. Edit the CONFIG block and run the file without
command-line arguments. A check whose folder is absent is skipped.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import within_region_tests as W  # noqa: E402

# ===================== CONFIG (edit me; no CLI) =============================
RELEASED_ROWS = W.RELEASED_ROWS
PCA_ROWS = ROOT / "data/output/checks/pca"
CLUSTERED_ROWS = ROOT / "data/output/checks/clustered_labels"
REGULARIZATION_ROWS = ROOT / "data/output/checks/regularization"
# ===========================================================================

NATIVE_128 = ("presto", "tessera")  # PCA(128) only rotates these, so the native score stands in when not rerun
BASELINE_FOLDER = "same-host-baseline"  # random-order rows refit beside the clustered ones
TARGET_PERCENTS = (25, 50, 75, 100)
PRIMARY_EVALUATIONS = ("test", "target_test")


def settings_in(scores: dict[W.RowKey, float]) -> list[tuple[str, str]]:
    order = list(W.PRIMARY_METRIC)
    return sorted({(key.benchmark, key.model) for key in scores}, key=lambda s: (order.index(s[0]), s[1]))


def scores_in(paths: list[Path]) -> dict[W.RowKey, float]:
    return {W.row_key(row): W.primary_score(row) for row in W.read_rows(paths)}


def geographic(scores: dict[W.RowKey, float], benchmark: str, model: str) -> W.Scores:
    return W.select(scores, benchmark, model, "geographic_ood", "source", "test")


def summarize_pca(released: dict[W.RowKey, float]) -> None:
    reduced = scores_in(sorted(PCA_ROWS.glob("*.jsonl")))
    print("\n## 128-dimension PCA, source-only geographic holdout\n")
    print("| benchmark | representation | native | 128-d | 128-d minus raw at 128-d | within region, 95% t |")
    print("|---|---|---|---|---|---|")
    above = total = 0
    for benchmark, model in settings_in({key: value for key, value in released.items()
                                         if any(key.benchmark == other.benchmark for other in reduced)}):
        native = geographic(released, benchmark, model)
        narrow = geographic(reduced, benchmark, model) or (native if model in NATIVE_128 else {})
        if not narrow:
            continue
        row = f"| {benchmark} | {model} | {W.equal_region_mean(native):.3f} | {W.equal_region_mean(narrow):.3f} |"
        if model != "raw":
            e = W.effect(W.paired(narrow, geographic(reduced, benchmark, "raw")))
            above, total = above + (e.mean > 0), total + 1
            row += f" {e.mean:+.4f} | [{e.low:+.4f}, {e.high:+.4f}] |"
        else:
            row += " | |"
        print(row)
    print(f"\n{above} of {total} learned representations score above raw at 128 dimensions.")


def summarize_clustered(released: dict[W.RowKey, float]) -> None:
    rows = list(W.read_rows(sorted(CLUSTERED_ROWS.glob("*.jsonl"))))
    clustered = {W.row_key(row): W.primary_score(row) for row in rows}
    refit = scores_in(sorted((CLUSTERED_ROWS / BASELINE_FOLDER).glob("*.jsonl")))
    refit_settings = {(key.benchmark, key.model) for key in refit}
    baseline = refit | {k: v for k, v in released.items() if (k.benchmark, k.model) not in refit_settings}

    cells: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    for row in rows:
        cells[(row["benchmark"], int(row["label_budget"]))].append(
            (row["n_target_cells_used"], row["n_target_cells_used_random"]))

    def allocation(scores: dict[W.RowKey, float], benchmark: str, model: str, percent: int) -> W.Scores:
        return W.select(scores, benchmark, model, "geographic_ood", "fixed_budget_allocation", "target_test", percent)

    print("\n## Clustered target labels, gain over the all-source route\n")
    print("| benchmark | representation | target share | clustered | within region, 95% t | random |")
    print("|---|---|---|---|---|---|")
    gains: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    for benchmark, model in settings_in(clustered):
        source = allocation(baseline, benchmark, model, 0)
        for percent in TARGET_PERCENTS:
            differences = W.paired(allocation(clustered, benchmark, model, percent), source)
            e = W.effect(differences)
            released_gain = W.paired(allocation(baseline, benchmark, model, percent), source)
            random = W.equal_region_mean({cell: released_gain[cell] for cell in differences})
            gains[(benchmark, percent)].append((e.mean, random))
            print(f"| {benchmark} | {model} | {percent}% | {e.mean:+.4f} | [{e.low:+.4f}, {e.high:+.4f}] | {random:+.4f} |")

    print("\n| benchmark | target share | cells, clustered / random | mean gain, clustered / random |")
    print("|---|---|---|---|")
    for (benchmark, percent), values in gains.items():
        used, used_random = np.mean(cells[(benchmark, percent)], axis=0)
        mean, mean_random = np.mean(values, axis=0)
        print(f"| {benchmark} | {percent}% | {used:.1f} / {used_random:.1f} | {mean:.3f} / {mean_random:.3f} |")
    lowest = min(mean for values in gains.values() for mean, _ in values)
    print(f"\nThe smallest clustered gain over every setting and share is {lowest:+.4f}.")


def summarize_regularization(released: dict[W.RowKey, float]) -> None:
    tuned = scores_in(sorted(REGULARIZATION_ROWS.rglob("*.jsonl")))
    shared = [key for key in tuned if key in released and key.evaluation in PRIMARY_EVALUATIONS]
    change = np.asarray([tuned[key] - released[key] for key in shared])
    print("\n## Selected C against C = 1\n")
    print(f"{len(shared):,} probes, mean change {change.mean():+.4f}, median absolute change {np.median(np.abs(change)):.4f}.\n")

    fixed = {key: released[key] for key in shared}
    tuned = {key: tuned[key] for key in shared}
    fixed_effects, tuned_effects = W.comparisons(fixed), W.comparisons(tuned)
    print("| comparison | benchmark | representation | C = 1 | selected C |")
    print("|---|---|---|---|---|")
    changed = []
    for title, differences in fixed_effects.items():
        for benchmark, model in settings_in(tuned):
            before, after = differences(benchmark, model), tuned_effects[title](benchmark, model)
            if before and after:
                old, new = W.equal_region_mean(before), W.equal_region_mean(after)
                print(f"| {title} | {benchmark} | {model} | {old:+.4f} | {new:+.4f} |")
                if (old > 0) != (new > 0):
                    changed.append(f"{title}, {benchmark} {model}")
    print("\nEffects that change sign: " + ("; ".join(changed) if changed else "none") + ".")


def main() -> int:
    released = W.released_scores(path for path in RELEASED_ROWS if path.is_file())
    for folder, summarize in (
        (PCA_ROWS, summarize_pca), (CLUSTERED_ROWS, summarize_clustered), (REGULARIZATION_ROWS, summarize_regularization),
    ):
        if folder.is_dir():
            summarize(released)
        else:
            print(f"\nNo rows in {folder}; run tools/run_probe_checks.py for this check first.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
