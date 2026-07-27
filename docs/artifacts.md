# Artifact and result schemas

## Layout

A typical run contains:

```text
run/
├── splits/<regime>/<seed>/<target>-<digest>.json
└── evaluation/
    ├── embeddings/
    │   ├── embeddings.npy
    │   └── manifest.json
    ├── predictions.jsonl
    └── results.json
```

Predictions are optional. Split, embedding, and result artifacts are always
checksummed.

## Split artifact

The split schema records the benchmark name and digest, construction, seed,
target, target-label capability, five canonical partitions, frozen source and
target orders when applicable, and construction metadata such as purge radius.

## Embedding artifact

The embedding manifest records:

- benchmark name and digest;
- ordered sample-ID digest;
- representation name and version;
- array shape and data type;
- array SHA-256.

A partial cache or any identity mismatch is an error. No dataset or model is
loaded merely to import the package.

## Result artifact

Every metric row records benchmark, representation, split construction, split
seed, evaluation seed, target, route, probe, metric, declared metric role,
score, source and target label counts, test count, split digest,
selected-label-set digest, and optional fixed-fraction or additive count.

`results.json` binds those rows to the evaluation configuration, all consumed
split digests, and the embedding manifest. `read_results` verifies the outer
checksum and every row before returning a `ResultArtifact`.

Optional prediction rows record their schema version, split and evaluation
seeds, sample ID, region, true and predicted label, confidence,
probability-column labels, and probabilities. The explicit column labels
prevent class-probability arrays from being interpreted by position alone.
`results.json` records the prediction-file SHA-256; the reader verifies that
checksum and every prediction row.

## Stability

All public schemas currently use version `1`. Readers reject unknown versions,
unknown fields, duplicate cells, unsafe relative paths, non-finite scores, and
inconsistent label counts. Schema changes require a version change and explicit
migration; silent fallback is not supported.
