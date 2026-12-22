"""Generate the SustainBench Kenya splits for seeds 0-7."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from evals import split_artifacts as SA  # noqa: E402
from tools import generate_splits as generator  # noqa: E402

SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]


def main() -> int:
    generator.BENCHMARKS = ["sustainbench_kenya"]
    generator.REGIMES = ["random_id", "official", "geographic_ood"]
    generator.SEEDS = list(SEEDS)
    generator.split_spec.RUN_SEEDS = tuple(SEEDS)
    generator.LOGS_PATH = SA.benchmark_log_path(generator.SPLITS_ROOT, "sustainbench_kenya")
    generator.AUDIT_ONLY = False
    return generator.main()


if __name__ == "__main__":
    raise SystemExit(main())
