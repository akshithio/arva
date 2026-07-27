from __future__ import annotations

import json

import pytest

from arva.artifacts import read_results
from arva.errors import ArtifactError
from arva.examples.synthetic import run_example


def test_installed_synthetic_extension_workflow(tmp_path) -> None:
    output = tmp_path / "run"
    artifact = run_example(output)
    loaded = read_results(output / "evaluation" / "results.json")
    assert artifact.digest == loaded.digest
    assert len(loaded.rows) == 16
    assert {row["route"] for row in loaded.rows} == {
        "source_only",
        "fixed_budget_allocation@0",
        "fixed_budget_allocation@50",
        "fixed_budget_allocation@100",
        "source_plus_target@5",
        "source_plus_target@10",
        "target_only_full",
        "source_plus_target_full",
    }
    assert {row["metric"] for row in loaded.rows} == {"macro_f1", "balanced_accuracy"}
    assert (output / "evaluation" / "predictions.jsonl").is_file()
    assert (output / "evaluation" / "embeddings" / "manifest.json").is_file()
    manifest = json.loads((output / "evaluation" / "embeddings" / "manifest.json").read_text())
    assert manifest["representation"] == "summary_features"
    assert manifest["shape"][0] == 240
    first_prediction = json.loads((output / "evaluation" / "predictions.jsonl").read_text().splitlines()[0])
    assert first_prediction["region"] == "north"
    assert first_prediction["probability_labels"] == ["0", "1", "2"]


def test_example_refuses_to_overwrite_results(tmp_path) -> None:
    output = tmp_path / "run"
    run_example(output)
    with pytest.raises(ArtifactError, match="overwrite|existing"):
        run_example(output)


def test_result_reader_rejects_tampered_predictions(tmp_path) -> None:
    output = tmp_path / "run"
    run_example(output)
    predictions = output / "evaluation" / "predictions.jsonl"
    predictions.write_text(predictions.read_text() + "{}\n")
    with pytest.raises(ArtifactError, match="prediction artifact checksum mismatch"):
        read_results(output / "evaluation" / "results.json")
