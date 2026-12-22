# Architecture and package boundaries

ARVA has one reusable public layer and one paper-specific research layer.

## Public package

`src/arva/` is the only package included in the wheel. Its dependency direction
is:

1. `contracts.py` and `config.py` define inputs and declared choices.
2. `splits.py` turns a benchmark into immutable sample-ID assignments.
3. `artifacts.py` validates cached representations and result schemas.
4. `registry.py` provides explicit extension points.
5. `evaluation.py` fits probes and writes result rows.

`arva.__init__` exports the complete supported surface. Integrations below
`arva.integrations` are optional and never imported by `import arva`.

## Paper-specific research source

The repository also retains the validated experiment implementation:

- `src/main.py` contains the frozen experiment configuration and orchestration.
- `src/dataio/` and `src/evals/benchmarks/` contain the five paper dataset
  implementations.
- `src/models/` contains model-specific wrappers.
- `src/evals/` and `src/utils/` contain dense PASTIS-R evaluation, cache
  provenance, completion validation, paper contrasts, and scheduler support.
- `tools/` contains split generation, cache audit, and migration utilities, the
  SustainBench-Kenya run, and the paper's probe checks and within-region tests.

Those modules remain available from a source checkout for paper reproduction,
but they are not installed by the public wheel and do not define the public API.
This keeps machine orchestration, local data expectations, and optional model
frameworks out of base imports.

## Data flow

A public run follows one direction:

`Benchmark` → `SplitArtifact` → cached representation → probe routes → metric
rows → `ResultArtifact`.

Every boundary validates identities and shapes. Existing artifacts are accepted
only when their checksums and declared identities match. Public writers refuse
to overwrite an existing artifact.
