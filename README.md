# ARVA

ARVA (Agricultural Robustness across Varied Areas) evaluates how frozen
Earth-observation representations behave when a deployment population changes
geographically. It compares split constructions, source-only transfer,
controlled source/target label allocation, local-training references,
worst-region behavior, and a raw-input control, all without updating the encoder.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/holdout-dark.gif">
    <img src="docs/assets/holdout-light.gif" alt="Maps of EuroCropsML, BreizhCrops, and PASTIS-R in which each region takes a turn as the held-out target while the other regions train the probe" width="820">
  </picture>
</p>

**Paper:** [arXiv:2612.35743](https://arxiv.org/abs/2612.35743)

**Dataset:** [ARVA on Hugging Face](https://huggingface.co/datasets/akshithio/arva)

## Released embeddings

The frozen representations, labels, and splits from the paper load in three
lines:

```bash
pip install "arva-eo[hub] @ git+https://github.com/akshithio/arva"
```

```python
from arva.integrations.hub import load_paper_embeddings

data = load_paper_embeddings("breizhcrops", "galileo", construction="geographic_ood", target="frh04")
X_train, y_train = data.split("source_train")
X_test, y_test = data.split("target_test")
```

This works for CropHarvest, EuroCropsML, BreizhCrops, and SustainBench-Kenya.
`list_paper_models` and `list_paper_targets` show what each benchmark
releases, and `load_paper_tiles` returns the PASTIS-R pixel tiles of one split.

The reusable package is designed for researchers evaluating their own numeric
features or cached representations. The paper-specific benchmark loaders, model
wrappers, experiment grid, and machine orchestration remain in the source
repository and are not imported by the public package.

## Paper

ARVA is accepted at the KDD 2027 Datasets and Benchmarks Track.

Akshith Garapati, Rajiv Ranjan, Dharmendra Saraswat, and David I. Inouye. 2027.
ARVA: Evaluating Geographic Robustness in Earth-Observation Foundation Models
for Agricultural Deployment. In Proceedings of the 33rd ACM SIGKDD Conference
on Knowledge Discovery and Data Mining V.1 (KDD 2027), San Jose, CA, USA.
<https://doi.org/10.1145/3862868.3871579>

The paper is also on arXiv at <https://arxiv.org/abs/2612.35743>.

## Scientific scope

The paper asks four questions:

1. How much does performance drop in a held-out region?
2. How much do target-region labels help?
3. How does split construction change conclusions about geographic robustness?
4. Are frozen Earth-observation foundation model representations better than raw
   inputs?

ARVA does not establish universal model rankings, isolate architecture from
pretraining or preprocessing, equate label costs across tasks, or turn a
target-trained score into an oracle ceiling. Results remain conditional on the
declared target population, inputs, probe, metric, and available labels.

## Findings

Benchmark averages hide severe regional failures. On EuroCropsML, source-only
probes average .010 on Portugal, while the benchmark average is .083.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/regional-failures-dark.gif">
    <img src="docs/assets/regional-failures-light.gif" alt="Per-region source-only scores for EuroCropsML, BreizhCrops, and PASTIS-R against each benchmark average, then arrows to the scores of probes trained on each region's own labels" width="820">
  </picture>
</p>

Target-region labels are worth more than source labels at the same budget.
Replacing a quarter of a fixed labeling budget with target-region labels
improves all 20 primary settings by 1.6 to 14.8 points, and all five
SustainBench-Kenya settings by 7.1 to 17.7 points.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/label-allocation-dark.gif">
    <img src="docs/assets/label-allocation-light.gif" alt="A fixed budget of 40 labels shifting from source-region to target-region labels while the gain on CropHarvest, EuroCropsML, BreizhCrops, and PASTIS-R rises" width="820">
  </picture>
</p>

Split construction changes which model looks best. The highest-scoring
representation changes in three of the four primary benchmarks, and one
representation's score moves by up to 20.1 points between held-out splits of the
same benchmark.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/split-sensitivity-dark.gif">
    <img src="docs/assets/split-sensitivity-light.gif" alt="Bar charts of each representation's score on four benchmarks, re-ranking as the split moves from stratified random to dataset-defined, geographic holdout, and spatial clustering" width="820">
  </picture>
</p>

Learned representations do not consistently beat raw inputs. Under the
geographic holdout, 5 of 16 learned representations do not exceed the
raw-input control. On SustainBench-Kenya, all four exceed it.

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
| Dataset-defined split | `official` | No | Dataset-released setting |
| Geographic holdout | `geographic_ood` | Yes | Named-region deployment transfer |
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

## Citation

```bibtex
@inproceedings{garapati2027arva,
  title     = {{ARVA}: Evaluating Geographic Robustness in Earth-Observation Foundation Models for Agricultural Deployment},
  author    = {Garapati, Akshith and Ranjan, Rajiv and Saraswat, Dharmendra and Inouye, David I.},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  series    = {KDD '27},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3862868.3871579},
}
```

## License

ARVA software and documentation are available under the [MIT License](LICENSE).
Original project-authored data and released data artifacts are available under
[CC BY 4.0](LICENSE-DATA). Third-party datasets, model weights, and assets
retain their original terms.
