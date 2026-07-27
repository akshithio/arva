# ARVA

ARVA (Agricultural Robustness across Varied Areas) evaluates how frozen
Earth-observation representations behave when a deployment population changes
geographically. It compares split constructions, source-only transfer,
controlled source/target label allocation, local-training references,
worst-region behavior, and a no-encoder control without updating the encoder.

**Dataset:** [ARVA on Hugging Face](https://huggingface.co/datasets/akshithio/arva)

The reusable package is designed for researchers evaluating their own numeric
features or cached representations. The paper-specific benchmark loaders, model
wrappers, experiment grid, and machine orchestration remain in the source
repository and are not imported by the public package.

## Scientific scope

ARVA answers three questions:

1. Are target-region labels more useful than the same number of source-region
   labels?
2. How much does the reported result depend on split construction?
3. Do learned representations improve on task-matched raw inputs, and do
   benchmark averages conceal severe regional failures?

ARVA does not establish universal model rankings, isolate architecture from
pretraining or preprocessing, equate label costs across tasks, or turn a
target-trained score into an oracle ceiling. Results remain conditional on the
declared target population, inputs, probe, metric, and available labels.

## Package and Python versions

- Distribution: `arva-eo`
- Import: `arva`
- Version source: `arva._version.__version__`
- Supported Python: 3.11

## Installation

From a source checkout:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install .
```

For development:

```bash
.venv/bin/python -m pip install ".[dev]"
.venv/bin/python -m pytest tests
.venv/bin/ruff check src tests examples
```

The base package installs only the numerical dependencies needed by the public
CPU evaluation path. Dataset libraries, coordinate projection, visualization,
and model frameworks are optional.

## CPU quickstart

Run the installed synthetic extension workflow from any directory:

```bash
python -m arva.examples.synthetic
```

It defines a benchmark and representation adapter, creates a deterministic
geographic split, fits a logistic probe, evaluates two metrics across source,
fixed-budget, additive, and complete-pool routes, writes checksummed artifacts,
and reads the result back through the public API.

The complete executable source is
[`src/arva/examples/synthetic.py`](src/arva/examples/synthetic.py). The same
workflow is an integration test, so adding the example required no edits to
paper-specific registries or orchestration.

## Public API

The stable public surface is exported from `arva`:

- Contracts: `Benchmark`, `RepresentationAdapter`,
  `IdentityRepresentation`
- Configuration: `ProbeConfig`, `LabelAllocationConfig`,
  `EvaluationConfig`, `Regime`
- Split strategies: `RandomSplit`, `PublishedSplit`,
  `GeographicHoldout`, `SpatialClustering`
- Split artifacts: `SplitArtifact`, `generate_splits`, `load_splits`
- Evaluation: `run_evaluation`
- Results: `ResultArtifact`, `read_results`
- Extension: `Registry`
- Errors: `ContractError`, `ArtifactError`, `EvaluationError`,
  `MissingOptionalDependencyError`, `RegistrationError`

Registries are explicit instances, not mutable process-wide state. Duplicate
registration fails unless the caller deliberately requests replacement.

## Split constructions

| Paper term | Program identifier | Target-label access | Role |
|---|---|---:|---|
| Stratified random split | `random_id` | No | Within-domain reference |
| Published benchmark split | `official` | No | Dataset-released setting |
| Geographic holdout split | `geographic_ood` | Yes | Named-region deployment transfer |
| Spatial clustering split | `spatial_cluster_ood` | No | Coordinate-derived split sensitivity |

Only the geographic holdout supplies a disjoint target-label pool. Spatial
clustering is zero-shot split sensitivity and never gains target labels.
Positive purge distances require coordinates and are recorded in the split
artifact.

## Documentation

- [Architecture and package boundaries](docs/architecture.md)
- [Benchmark, representation, probe, and metric contracts](docs/contracts.md)
- [Split semantics and label access](docs/splits.md)
- [Artifact and result schemas](docs/artifacts.md)
- [Reproducibility and seed behavior](docs/reproducibility.md)
- [Adding benchmarks, models, probes, metrics, or regimes](docs/extending.md)
- [Optional dependencies](docs/optional-dependencies.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Paper experiment relationship](docs/research-workflow.md)

## Build verification

Maintainers build both release artifacts with:

```bash
python -m build
```

Release verification installs the wheel in a clean environment, runs
`pip check`, imports from outside the repository, executes the complete
synthetic workflow, installs the `geo` extra, and inspects wheel and source
distribution contents before any publication.

## License

ARVA software and documentation are available under the [MIT License](LICENSE).
Original project-authored data and released data artifacts are available under
[CC BY 4.0](LICENSE-DATA). Third-party datasets, model weights, and assets
retain their original terms.
