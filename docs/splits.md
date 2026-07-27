# Split semantics and label access

Each split artifact contains exactly five named partitions:

- `source_train`
- `source_validation`
- `source_test`
- `target_label_pool`
- `target_test`

Membership is stored by stable sample ID, not array position. Partitions must be
disjoint. The benchmark digest prevents a split from being reused with different
data.

## Stratified random

`RandomSplit` creates a stratified within-domain train, validation, and test
reference. It does not create a target-label pool and should not be interpreted
as geographic deployment.

## Published benchmark

`PublishedSplit` consumes exact roles supplied by the benchmark. It fails when
roles are absent or incomplete and never reconstructs a supposed published
split from heuristics.

## Geographic holdout

`GeographicHoldout` withholds each declared named region. Non-target examples
become source train and validation populations. Target examples are split into
a label pool and untouched target test. A positive `purge_radius_km` removes
source examples too close to the target population and requires coordinates.

This is the only built-in construction that supports target-label routes.

## Spatial clustering

`SpatialClustering` clusters latitude/longitude coordinates on the unit sphere.
One whole cluster is target test, the most distant remaining cluster is source
validation, and other clusters form source training after any declared purge.
It is a zero-target-label split-sensitivity construction.

## Label routes

The complete source-only route uses all `source_train` labels. A geographic
split can additionally run:

- fixed-budget allocations at declared target fractions;
- complete source plus a declared number of target labels;
- complete target-only and complete source-plus-target references.

For fixed allocation, the common budget is the minimum available source and
target order length, optionally capped. Target count uses deterministic
round-half-up and source count is the remainder, so the total remains fixed.
Source and target orders are frozen in the split artifact. Additive counts are
reported separately because they increase total training size and because a
label does not have an equivalent cost across tasks.

The final probe always fits every selected label-budget example. Fixed
allocations and the target-only complete reference use a deterministic internal
fold only to choose a binary decision threshold; that fold is not discarded
from the final fit. Source-only, additive, and complete combined routes use the
split's source validation partition for threshold choice, matching the paper
route semantics.

If a declared route is infeasible, evaluation raises an error. It never clamps,
redraws, or silently omits the route.
