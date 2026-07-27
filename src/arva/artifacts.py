"""Portable embedding and result artifact contracts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arva.contracts import Benchmark, RepresentationAdapter
from arva.errors import ArtifactError, ContractError

EMBEDDING_SCHEMA_VERSION = 1
RESULT_SCHEMA_VERSION = 1
PREDICTION_SCHEMA_VERSION = 1
RESULT_ROW_FIELDS = frozenset(
    {
        "benchmark",
        "representation",
        "regime",
        "split_seed",
        "evaluation_seed",
        "target",
        "route",
        "probe",
        "metric",
        "metric_role",
        "score",
        "source_labels",
        "target_labels",
        "total_labels",
        "test_examples",
        "split_sha256",
        "selected_set_sha256",
        "allocation_fraction",
        "additive_count",
    }
)
PREDICTION_ROW_FIELDS = frozenset(
    {
        "schema_version",
        "benchmark",
        "representation",
        "regime",
        "split_seed",
        "evaluation_seed",
        "target",
        "route",
        "sample_id",
        "region",
        "true_label",
        "predicted_label",
        "confidence",
        "probability_labels",
        "probabilities",
    }
)


def canonical_json(payload: Mapping[str, Any]) -> bytes:
    """Stable JSON representation used by every public manifest."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_id_digest(sample_ids: NDArray[Any]) -> str:
    payload = [str(value) for value in np.asarray(sample_ids).tolist()]
    return sha256_bytes(canonical_json({"sample_ids": payload}))


def selected_set_digest(sample_ids: tuple[str, ...] | list[str]) -> str:
    return sha256_bytes(canonical_json({"sample_ids": list(sample_ids)}))


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _validate_embedding_matrix(matrix: NDArray[Any], benchmark: Benchmark) -> NDArray[np.float64]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2:
        raise ContractError(f"representation must have shape (n_samples, n_features), got {values.shape}")
    if values.shape[0] != benchmark.n_samples:
        raise ContractError(
            f"representation has {values.shape[0]} rows but benchmark has {benchmark.n_samples} samples"
        )
    if values.shape[1] < 1:
        raise ContractError("representation must contain at least one feature")
    if not np.isfinite(values).all():
        raise ContractError("representation contains non-finite values")
    return np.ascontiguousarray(values)


def encode_or_load(
    benchmark: Benchmark,
    representation: RepresentationAdapter,
    directory: Path | str,
) -> tuple[NDArray[np.float64], Mapping[str, Any]]:
    """Create or verify a portable embedding cache.

    A partial cache is an error. Existing files are accepted only when every
    identity field and the array checksum match the requested inputs.
    """

    root = Path(directory)
    matrix_path = root / "embeddings.npy"
    manifest_path = root / "manifest.json"
    present = (matrix_path.exists(), manifest_path.exists())
    if present[0] != present[1]:
        raise ArtifactError(f"partial embedding cache under {root}; both embeddings.npy and manifest.json are required")

    expected_identity = {
        "schema_version": EMBEDDING_SCHEMA_VERSION,
        "benchmark": benchmark.name,
        "benchmark_sha256": benchmark.digest,
        "sample_ids_sha256": sample_id_digest(benchmark.sample_ids),
        "representation": str(representation.name),
        "representation_version": str(representation.version),
    }
    if all(present):
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"cannot read embedding manifest {manifest_path}: {exc}") from exc
        mismatches = {
            key: (manifest.get(key), value) for key, value in expected_identity.items() if manifest.get(key) != value
        }
        if mismatches:
            raise ArtifactError(f"embedding identity mismatch under {root}: {mismatches}")
        if manifest.get("array_sha256") != sha256_file(matrix_path):
            raise ArtifactError(f"embedding array checksum mismatch under {root}")
        try:
            loaded = np.load(matrix_path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ArtifactError(f"cannot load embedding array {matrix_path}: {exc}") from exc
        matrix = _validate_embedding_matrix(loaded, benchmark)
        if list(matrix.shape) != manifest.get("shape") or str(matrix.dtype) != manifest.get("dtype"):
            raise ArtifactError(f"embedding shape or dtype does not match its manifest under {root}")
        return matrix, MappingProxyType(manifest)

    matrix = _validate_embedding_matrix(representation.encode(benchmark), benchmark)
    root.mkdir(parents=True, exist_ok=True)
    temporary_matrix = matrix_path.with_name(f".{matrix_path.name}.{uuid.uuid4().hex}.tmp")
    with temporary_matrix.open("wb") as handle:
        np.save(handle, matrix, allow_pickle=False)
    os.replace(temporary_matrix, matrix_path)
    manifest = {
        **expected_identity,
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "array_sha256": sha256_file(matrix_path),
    }
    _atomic_bytes(manifest_path, canonical_json(manifest) + b"\n")
    return matrix, MappingProxyType(manifest)


def validate_result_row(row: Mapping[str, Any]) -> None:
    """Validate one stable result-schema row."""

    missing = RESULT_ROW_FIELDS - set(row)
    extra = set(row) - RESULT_ROW_FIELDS
    if missing or extra:
        raise ContractError(f"result row schema mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    for field in ("benchmark", "representation", "regime", "target", "route", "probe", "metric", "split_sha256"):
        if not isinstance(row[field], str) or not row[field]:
            raise ContractError(f"result field {field} must be a nonempty string")
    if row["metric_role"] not in {"deployment", "diagnostic"}:
        raise ContractError("metric_role must be 'deployment' or 'diagnostic'")
    if not isinstance(row["selected_set_sha256"], str) or not row["selected_set_sha256"]:
        raise ContractError("selected_set_sha256 must be a nonempty string")
    for field in ("split_seed", "evaluation_seed"):
        if not isinstance(row[field], int) or row[field] < 0:
            raise ContractError(f"result {field} must be a nonnegative integer")
    if not isinstance(row["score"], (float, int)) or not math.isfinite(float(row["score"])):
        raise ContractError("result score must be finite")
    for field in ("source_labels", "target_labels", "total_labels", "test_examples"):
        if not isinstance(row[field], int) or row[field] < 0:
            raise ContractError(f"result field {field} must be a nonnegative integer")
    if row["total_labels"] != row["source_labels"] + row["target_labels"]:
        raise ContractError("total_labels must equal source_labels + target_labels")
    fraction = row["allocation_fraction"]
    if fraction is not None and (not isinstance(fraction, (float, int)) or not 0.0 <= float(fraction) <= 1.0):
        raise ContractError("allocation_fraction must be null or a number in [0, 1]")
    additive = row["additive_count"]
    if additive is not None and (not isinstance(additive, int) or additive < 1):
        raise ContractError("additive_count must be null or a positive integer")


def validate_prediction_row(row: Mapping[str, Any]) -> None:
    """Validate one portable per-example prediction row."""

    missing = PREDICTION_ROW_FIELDS - set(row)
    extra = set(row) - PREDICTION_ROW_FIELDS
    if missing or extra:
        raise ContractError(f"prediction row schema mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    if row["schema_version"] != PREDICTION_SCHEMA_VERSION:
        raise ContractError(
            f"unsupported prediction schema {row['schema_version']}; expected {PREDICTION_SCHEMA_VERSION}"
        )
    for field in (
        "benchmark",
        "representation",
        "regime",
        "target",
        "route",
        "sample_id",
        "region",
        "true_label",
        "predicted_label",
    ):
        if not isinstance(row[field], str) or not row[field]:
            raise ContractError(f"prediction field {field} must be a nonempty string")
    for field in ("split_seed", "evaluation_seed"):
        if not isinstance(row[field], int) or row[field] < 0:
            raise ContractError(f"prediction {field} must be a nonnegative integer")
    confidence = row["confidence"]
    if (
        not isinstance(confidence, (float, int))
        or not math.isfinite(float(confidence))
        or not 0.0 <= float(confidence) <= 1.0
    ):
        raise ContractError("prediction confidence must be a finite number in [0, 1]")
    probability_labels = row["probability_labels"]
    probabilities = row["probabilities"]
    if (
        not isinstance(probability_labels, list)
        or not probability_labels
        or any(not isinstance(value, str) or not value for value in probability_labels)
        or len(set(probability_labels)) != len(probability_labels)
    ):
        raise ContractError("probability_labels must be a nonempty list of unique strings")
    if (
        not isinstance(probabilities, list)
        or len(probabilities) != len(probability_labels)
        or any(
            not isinstance(value, (float, int)) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0
            for value in probabilities
        )
    ):
        raise ContractError("probabilities must align with probability_labels and lie in [0, 1]")
    if not math.isclose(sum(float(value) for value in probabilities), 1.0, abs_tol=1e-6):
        raise ContractError("prediction probabilities must sum to one")


@dataclass(frozen=True)
class ResultArtifact:
    """A complete set of metric rows for one benchmark/representation run."""

    benchmark: str
    benchmark_digest: str
    representation: str
    representation_version: str
    evaluation_config: Mapping[str, Any]
    split_digests: tuple[str, ...]
    embedding_manifest: Mapping[str, Any]
    rows: tuple[Mapping[str, Any], ...]
    predictions_file: str | None = None
    predictions_sha256: str | None = None
    schema_version: int = RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RESULT_SCHEMA_VERSION:
            raise ContractError(f"unsupported result schema {self.schema_version}; expected {RESULT_SCHEMA_VERSION}")
        if (
            not self.benchmark
            or not self.benchmark_digest
            or not self.representation
            or not self.representation_version
        ):
            raise ContractError(
                "result benchmark, benchmark_digest, representation, and representation_version must be nonempty"
            )
        if not self.rows:
            raise ContractError("result artifact must contain at least one row")
        if not self.split_digests or len(set(self.split_digests)) != len(self.split_digests):
            raise ContractError("split_digests must be nonempty and unique")
        normalized_rows: list[Mapping[str, Any]] = []
        keys: set[tuple[Any, ...]] = set()
        for row in self.rows:
            normalized = dict(row)
            validate_result_row(normalized)
            key = (
                normalized["split_sha256"],
                normalized["route"],
                normalized["probe"],
                normalized["metric"],
            )
            if key in keys:
                raise ContractError(f"duplicate result cell {key}")
            keys.add(key)
            if normalized["benchmark"] != self.benchmark:
                raise ContractError("result row benchmark does not match the result artifact")
            if normalized["representation"] != self.representation:
                raise ContractError("result row representation does not match the result artifact")
            normalized_rows.append(MappingProxyType(normalized))
        if set(row["split_sha256"] for row in normalized_rows) - set(self.split_digests):
            raise ContractError("a result row references an undeclared split digest")
        if self.predictions_file is not None:
            predictions = Path(self.predictions_file)
            if predictions.is_absolute() or ".." in predictions.parts:
                raise ContractError("predictions_file must be a safe relative path")
            if not isinstance(self.predictions_sha256, str) or len(self.predictions_sha256) != 64:
                raise ContractError("predictions_sha256 must be present when predictions_file is declared")
        elif self.predictions_sha256 is not None:
            raise ContractError("predictions_sha256 requires predictions_file")
        object.__setattr__(self, "evaluation_config", MappingProxyType(dict(self.evaluation_config)))
        object.__setattr__(self, "embedding_manifest", MappingProxyType(dict(self.embedding_manifest)))
        object.__setattr__(self, "rows", tuple(normalized_rows))

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "benchmark": self.benchmark,
            "benchmark_digest": self.benchmark_digest,
            "representation": self.representation,
            "representation_version": self.representation_version,
            "evaluation_config": dict(self.evaluation_config),
            "split_digests": list(self.split_digests),
            "embedding_manifest": dict(self.embedding_manifest),
            "rows": [dict(row) for row in self.rows],
            "predictions_file": self.predictions_file,
            "predictions_sha256": self.predictions_sha256,
        }

    @property
    def digest(self) -> str:
        return sha256_bytes(canonical_json(self.payload()))

    def write(self, path: Path | str) -> Path:
        destination = Path(path)
        if destination.exists():
            raise ArtifactError(f"refusing to overwrite existing result artifact: {destination}")
        document = {"artifact_sha256": self.digest, **self.payload()}
        _atomic_bytes(destination, canonical_json(document) + b"\n")
        return destination

    @classmethod
    def read(cls, path: Path | str) -> ResultArtifact:
        source = Path(path)
        try:
            document = json.loads(source.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"cannot read result artifact {source}: {exc}") from exc
        expected = document.pop("artifact_sha256", None)
        if not isinstance(expected, str):
            raise ArtifactError(f"result artifact {source} is missing artifact_sha256")
        actual = sha256_bytes(canonical_json(document))
        if expected != actual:
            raise ArtifactError(f"result artifact checksum mismatch: expected {expected}, computed {actual}")
        try:
            artifact = cls(
                benchmark=document["benchmark"],
                benchmark_digest=document["benchmark_digest"],
                representation=document["representation"],
                representation_version=document["representation_version"],
                evaluation_config=document["evaluation_config"],
                split_digests=tuple(document["split_digests"]),
                embedding_manifest=document["embedding_manifest"],
                rows=tuple(document["rows"]),
                predictions_file=document.get("predictions_file"),
                predictions_sha256=document.get("predictions_sha256"),
                schema_version=int(document["schema_version"]),
            )
        except (KeyError, TypeError, ValueError, ContractError) as exc:
            raise ArtifactError(f"invalid result artifact {source}: {exc}") from exc
        if artifact.predictions_file is not None:
            prediction_path = source.parent / artifact.predictions_file
            if not prediction_path.is_file():
                raise ArtifactError(f"result artifact references missing predictions file {prediction_path}")
            actual_predictions_sha256 = sha256_file(prediction_path)
            if actual_predictions_sha256 != artifact.predictions_sha256:
                raise ArtifactError(
                    "prediction artifact checksum mismatch: "
                    f"expected {artifact.predictions_sha256}, "
                    f"computed {actual_predictions_sha256}"
                )
            try:
                lines = prediction_path.read_text().splitlines()
                if not lines:
                    raise ContractError("prediction artifact must contain at least one row")
                for line_number, line in enumerate(lines, start=1):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ContractError(f"prediction row {line_number} is not valid JSON: {exc}") from exc
                    validate_prediction_row(row)
            except (OSError, ContractError) as exc:
                raise ArtifactError(f"invalid prediction artifact {prediction_path}: {exc}") from exc
        return artifact


def read_results(path: Path | str) -> ResultArtifact:
    """Public convenience wrapper for result loading and validation."""

    return ResultArtifact.read(path)
