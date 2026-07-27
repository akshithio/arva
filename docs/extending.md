# Extending ARVA

Extensions are passed through a `Registry` instance or directly to public
functions. No central dispatch file needs editing.

## Add a benchmark

Create a function that returns a validated `Benchmark`, then register that
factory with `Registry.register_benchmark`. Supply stable sample IDs and region
identities. Add coordinates only when they are actual latitude/longitude values,
and supply published roles only when they reproduce the dataset release.

The complete installed example is
[`build_synthetic_benchmark`](../src/arva/examples/synthetic.py).

## Add a representation or model

Implement `RepresentationAdapter`: declare `name` and `version`, then return one
finite feature row per benchmark unit from `encode`. Register a zero-argument
factory with `Registry.register_representation`.

The example
[`SummaryRepresentation`](../src/arva/examples/synthetic.py) is deliberately
small but exercises the same cache and result contracts as an encoder adapter.
An adapter can read a precomputed matrix instead of running a model.

## Add a split construction

Implement `SplitStrategy` with a unique `name` and deterministic `generate`
method returning `SplitArtifact` objects. All sample membership, target-label
capability, and randomness must be explicit in the artifact. Register a factory
with `Registry.register_regime`.

## Add a probe

Register a probe factory with `Registry.register_probe`, declaring whether the
estimator accepts sample weights. The factory receives `ProbeConfig`, a
deterministic seed, and fit-set size. The returned estimator must expose
probabilities and fitted classes.

## Add a metric

Register a function with `Registry.register_metric`. It receives benchmark
context, true labels, predictions, probabilities, and the evaluated benchmark
row indices. It must return one finite scalar. Registration also requires an
explicit `deployment` or `diagnostic` reporting role.

[`tests/test_custom_components.py`](../tests/test_custom_components.py) executes
custom probe and metric registration end to end. Duplicate component names fail
unless `replace=True` is supplied deliberately.
