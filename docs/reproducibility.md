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
effects within target and seed, average seeds within each target, weight target
regions equally, and treat target region as the primary resampling unit. With
only three or four targets, show every target and treat intervals as
descriptive.

## Scientific invariants

Target-test examples never enter fitting, validation, threshold selection, label
ordering, or route construction. Fixed-budget routes preserve total label
count. Additive routes are distinct. Spatial clustering remains zero-shot.
Writers refuse replacement so a rerun cannot silently relabel an existing
artifact.
