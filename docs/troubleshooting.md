# Troubleshooting

## `ContractError`

The supplied data or component violates a declared scientific contract. Common
causes are duplicate sample IDs, misaligned arrays, missing published roles,
invalid coordinates, fewer than two training classes, or an infeasible
stratified split. Fix the input; do not catch the error and silently drop a
region.

## `ArtifactError`

An artifact is partial, has a checksum mismatch, was created from a different
benchmark or representation, or already occupies the requested output path.
Use a fresh output directory or inspect the mismatch. ARVA does not offer an
overwrite flag.

## `EvaluationError`

A declared route cannot fit or score as specified. The message identifies the
target and route. Typical causes are a fixed budget below the declared minimum,
an additive count larger than the target pool, missing validation examples, or
one-class fit data.

## Optional integration missing

Install the extra named in `MissingOptionalDependencyError`. Base import should
never fail because an optional integration is unavailable.

## Split or result changes between runs

Compare benchmark, split, selected-set, and embedding digests first. If they
match, verify Python and numerical dependency versions and the explicit seed.
If they do not match, the runs did not consume the same experiment.

## Dataset or weight download on import

This indicates an integration bug. The public package never downloads data or
weights during import. Model and dataset adapters must perform external access
only when explicitly constructed or called.
