# Reproducibility and seeds

The public package supports Python 3.11 and pins the numerical versions used by
the validated probe environment:

- NumPy 1.26.4
- SciPy 1.17.1
- scikit-learn 1.9.0

Changing those versions may change optimizer results even when split membership
is identical.

## Seed behavior

- Split seeds control stratified membership, frozen label orders, and spatial
  clustering initialization.
- Evaluation seeds control probe initialization and route-internal validation.
- Stable SHA-256-derived sub-seeds avoid process-randomized Python hashes.
- The benchmark digest, split digest, selected-label-set digest, and embedding
  manifest make the realized inputs inspectable.

Published split membership does not change with seed, but the seed remains in
the artifact as run provenance. Geographic target tests, fixed label orders,
and probe fits are deterministic for the same benchmark and seed.

## Aggregation

Public result artifacts retain one row per target and seed. They do not silently
pool regions or task metrics. For paper-style uncertainty, compute paired
effects within target and seed, average seeds within each target, and weight
target regions equally. Then report two summaries:

- A within-region test shows whether the effect is nonzero on the evaluated
  regions. It combines the paired t intervals over the seeds in each region with
  equal region weight.
- An across-region summary shows how much the effect varies between regions. Use
  a 95% bootstrap over target regions when there are many targets, and the
  minimum, median, and maximum region mean when there are three or four.

`tools/within_region_tests.py` computes both for the paper's comparisons.

## Scientific invariants

Target-test examples never enter fitting, validation, threshold selection, label
ordering, or route construction. Fixed-budget routes preserve total label
count. Additive routes are distinct. Spatial clustering remains zero-shot.
Writers refuse replacement so a rerun cannot silently relabel an existing
artifact.
