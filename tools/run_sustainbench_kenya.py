"""Run the SustainBench Kenya embeddings and probes for seeds 0-7."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import main as runner  # noqa: E402

BENCHMARKS = ["sustainbench_kenya"]
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
ACTIVE_PROBES = ["logistic", "mlp"]
SPLIT_REGIMES = ["random_id", "official", "geographic_ood"]
PROBE_CAP = 100_000
CONTROLLED_TOTAL_BUDGET_CAP = 100_000


def configure() -> None:
    runner.BENCHMARKS = list(BENCHMARKS)
    runner.ACTIVE_MODELS = None
    runner.SEEDS = list(SEEDS)
    runner.ACTIVE_PROBES = list(ACTIVE_PROBES)
    runner.SPLIT_REGIMES = list(SPLIT_REGIMES)
    runner.RUN_STAGES = ["gen_embeddings", "probing"]
    runner.PROBE_CAP = PROBE_CAP
    runner.PROBE_TUNING = False
    runner.S2_ONLY = False
    runner.CONTROLLED_TOTAL_BUDGET_CAP = CONTROLLED_TOTAL_BUDGET_CAP
    runner.WRITE_PREDICTIONS = True
    runner.OVERWRITE_MODE = False
    runner.STRICT_MODE = False
    runner.perf.PROBE_CAP = PROBE_CAP
    runner.runstate.CONTROLLED_TOTAL_BUDGET_CAP = CONTROLLED_TOTAL_BUDGET_CAP
    runner._probes.configure(tuning=False)
    os.environ["STRICT_MODE"] = ""


def main() -> int:
    configure()
    if runner.gputils.SHARD_ENV not in os.environ:
        return runner.gputils.fan_out(
            runner.GPU_SHARDS,
            entrypoint=Path(__file__).resolve(),
            log_prefix="sustainbench_kenya_shard",
        )
    runner.LAUNCH_GPU_SHARDS = False
    runner._tee_stdout_to_log()
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
