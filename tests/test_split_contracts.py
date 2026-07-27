from __future__ import annotations

import json

import pytest

from arva.errors import ArtifactError
from arva.examples.synthetic import build_synthetic_benchmark
from arva.splits import (
    GeographicHoldout,
    PublishedSplit,
    RandomSplit,
    SpatialClustering,
    generate_splits,
    load_splits,
)


def test_all_builtin_split_constructions_generate_and_reload(tmp_path) -> None:
    benchmark = build_synthetic_benchmark()
    strategies = (
        RandomSplit(),
        PublishedSplit(),
        GeographicHoldout(targets=("north",)),
        SpatialClustering(n_clusters=4, target_clusters=(0,)),
    )
    artifacts = generate_splits(benchmark, strategies, seed=11, output_dir=tmp_path)
    loaded = load_splits(tmp_path, benchmark)
    assert len(artifacts) == 4
    assert {artifact.regime for artifact in loaded} == {
        "random_id",
        "official",
        "geographic_ood",
        "spatial_cluster_ood",
    }
    assert {artifact.digest for artifact in artifacts} == {artifact.digest for artifact in loaded}


def test_split_generation_is_deterministic(tmp_path) -> None:
    benchmark = build_synthetic_benchmark()
    first = GeographicHoldout(targets=("north",)).generate(benchmark, 5)[0]
    second = GeographicHoldout(targets=("north",)).generate(benchmark, 5)[0]
    changed_seed = GeographicHoldout(targets=("north",)).generate(benchmark, 6)[0]
    assert first.digest == second.digest
    assert first.digest != changed_seed.digest
    assert set(first.source_order) == set(first.partitions["source_train"])
    assert set(first.target_order) == set(first.partitions["target_label_pool"])


def test_split_checksum_tampering_is_rejected(tmp_path) -> None:
    benchmark = build_synthetic_benchmark()
    generate_splits(
        benchmark,
        (RandomSplit(),),
        seed=3,
        output_dir=tmp_path,
    )
    path = next(tmp_path.rglob("*.json"))
    document = json.loads(path.read_text())
    document["target"] = "changed"
    path.write_text(json.dumps(document))
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        load_splits(tmp_path, benchmark)
