# Public contracts

## Benchmark

`Benchmark` represents the smallest independently split and budgeted evaluation
unit. Its aligned fields are:

| Field | Shape or type | Meaning |
|---|---|---|
| `features` | `(N, ...)` | Raw numeric input available to an adapter |
| `labels` | `(N,)` | Binary or multiclass task labels |
| `sample_ids` | `(N,)` unique strings | Stable artifact identity |
| `regions` | `(N,)` strings | Geographic population identity |
| `coordinates` | optional `(N, 2)` | Latitude, longitude in degrees |
| `official_roles` | optional `(N,)` | `train`, `validation`, or `test` |
| `label_names` | optional tuple | Human-readable class names |
| `metadata` | mapping | Dataset version and evaluation-unit notes |

Arrays are copied and made read-only at construction. The benchmark digest binds
features, labels, IDs, regions, optional coordinates and roles, and metadata.
Changing any of them invalidates dependent splits and embeddings.

The public contract covers binary and multiclass classification. Dense
segmentation remains in the paper-specific research implementation because its
atomic split unit is a patch while its scoring unit is a pixel.

## Representation adapter

A representation adapter declares string `name` and `version` attributes and an
`encode(benchmark)` method. It must return a finite numeric matrix with shape
`(N, D)`, preserving benchmark row order. It must not read target-test labels.

`IdentityRepresentation` flattens the benchmark features and provides the
no-encoder control. The installed `SummaryRepresentation` example shows a custom
adapter.

## Probe

`ProbeConfig` declares the registered family, one optional hyperparameter,
iteration cap, and class-balancing policy. A registered probe factory receives
the configuration, deterministic seed, and fit-set size. Its estimator must
implement `fit`, `predict_proba`, and `classes_`.

Built-ins are logistic regression, a shallow multilayer perceptron, and
distance-weighted cosine nearest neighbors. Probe defaults are explicit and no
hyperparameter search occurs silently.

Binary probes select their decision threshold on the route's declared
validation data, never on target-test labels.

## Metric

A metric receives the benchmark, true labels, predicted labels, probability
matrix, and exact benchmark row indices for the evaluated examples. The indices
allow group-aware metrics without reconstructing split membership or relying on
ambient state. It returns one finite scalar and declares whether its reporting
role is `deployment` or `diagnostic`.

Built-ins are accuracy, balanced accuracy, binary/task-aware F1, macro-F1,
worst-region balanced accuracy, and worst-region macro-F1. Accuracy is
diagnostic; the class-balanced and worst-region metrics are deployment metrics.
Custom metrics must declare a role at registration.

Metrics are evaluated independently for every split target and route. ARVA does
not average incompatible task metrics into one scalar.
