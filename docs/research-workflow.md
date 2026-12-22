# Relationship to the paper experiment

The public package expresses the reusable contract. The source repository also
contains the exact implementation used for the ARVA paper grid.

## Shared scientific meaning

Both layers preserve:

- the four split constructions;
- source and target population separation;
- untouched target-test evaluation;
- fixed-budget source/target label allocation;
- additive labels as a separate operational analysis;
- complete local and combined references;
- explicit probes, metrics, seeds, and result identities;
- raw-input controls and per-target rows.

## Paper-specific behavior

The research source additionally handles:

- CropHarvest, EuroCropsML, BreizhCrops, SustainBench-Kenya, and dense PASTIS-R
  loaders;
- five frozen representation systems and their native modality contracts;
- patch-atomic segmentation budgets and pixel streaming;
- paper compatibility exclusions and common-input controls;
- complete cache, split, environment, and run manifests;
- experiment completion, analysis, and scheduler utilities.

These details are not generic defaults. They remain in the source tree rather
than leaking into the `arva` namespace.

## SustainBench-Kenya

SustainBench-Kenya has its own scripts because it runs three split constructions
instead of four. The public release has no field coordinates, so spatial
clustering is unsupported and the geographic holdout has no distance purge.

```bash
bash tools/download_sustainbench_kenya.sh
python tools/preflight_dataset_digests.py
python tools/generate_sustainbench_kenya_splits.py
python tools/run_sustainbench_kenya.py
```

Set `benchmarks` to `["sustainbench_kenya"]` in the preflight CONFIG block, and
export the digest it prints as `DATA_FINGERPRINT` before generating the splits.
The scripts use seeds 0 to 7, and the generated splits match the released files.

## Probe checks and within-region tests

Three scripts reproduce the checks around the main experiment. Each has a CONFIG
block at the top and takes no command-line arguments.

- `tools/run_probe_checks.py` refits the probes with 128-dimension PCA, with
  target labels drawn by spatial cluster, or with a selected regularization
  strength.
- `tools/summarize_probe_checks.py` compares those rows with the released ones.
- `tools/within_region_tests.py` computes the within-region tests and the
  across-region summaries from the released rows alone.

They read the released files from these places in a source checkout:

| Dataset path | Checkout path |
|---|---|
| `cache/benchmark/`, `cache/embeddings/` | `data/cache/benchmark/`, `data/cache/embeddings/` |
| `cache/cache.json` | `data/logs/cache.json` |
| `splits/` | `data/splits/` |
| `splits.json` | `data/logs/splits.json` |
| `results/` | `data/results/` |

## Compatibility boundary

The validated paper implementation remains frozen at its recorded revision.
The public package was added beside it; no benchmark population, split
membership, probe behavior, metric, seed, aggregation rule, cache, or result was
changed. Existing paper tests continue to run against the source modules.

The wheel intentionally excludes `src/main.py`, paper dataset/model modules,
tests, local tools, caches, results, and scheduler logic. Researchers extending
the public harness should use `Benchmark`, `RepresentationAdapter`,
`SplitStrategy`, `Registry`, and the public artifact readers rather than editing
paper orchestration.

## Licensing boundary

The software and documentation are licensed under the MIT License. Original
project-authored data, annotations, metadata, and released split or data
artifacts are licensed under CC BY 4.0. Those terms do not replace the licenses
or access conditions of third-party datasets, model weights, imagery, or other
upstream material.
