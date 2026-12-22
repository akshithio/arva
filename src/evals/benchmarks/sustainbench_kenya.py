"""Benchmark: SustainBench Kenya crop-type classification.

The pinned SustainBench release is a field-level Sentinel-2 time-series benchmark
from Bungoma, Busia, and Siaya in 2017. The public archive stores one masked
``(14, 365)`` array per field: the 13 Sentinel-2 bands plus GCVI, with calendar
days masked when no cloud-free observation is available.

The loader verifies the official archive before unpickling its masked arrays,
excludes the release's 53 pilot records and 8 unlabeled records, and exposes the
remaining 5,685 fields at native cadence. It computes NDVI without dropping GCVI
or any native band. The public release does not include field coordinates, so
location is explicitly unavailable and ``spatial_cluster_ood`` is unsupported.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

from dataio.get_input import Benchmark, ModalitySeries, NativeSeries
from evals import partition, split_spec

BENCHMARK = "sustainbench_kenya"
LABEL_KIND = "multiclass"

ARCHIVE_NAME = "crop_type_kenya.zip"
ARCHIVE_SHA256 = "37280f18b135d749a2033479f70ea6bcfe31f3ffe631c5a1c7d37c7cfff29273"
METADATA_MEMBER = "crop_type_kenya_2017_metadata.csv"

REGIONS = ("Bungoma", "Busia", "Siaya")
GEOGRAPHIC_HOLDOUTS = list(REGIONS)
GEOGRAPHIC_PURGE_KM = 0.0

# The release columns define one held-out test region and the other two source
# regions. They contain no validation marker, so the loader freezes a
# class-and-region-stratified 90/10 subdivision of the published source pool.
OFFICIAL_FOLDS = (
    ("busia_test", "fold_busia_test"),
    ("bungoma_test", "fold_bungoma_test"),
    ("siaya_test", "fold_siaya_test"),
)
OFFICIAL_HOLDOUTS = [name for name, _column in OFFICIAL_FOLDS]
SPLIT_REGIMES = ["random_id", "official", "geographic_ood"]

CROP_NAMES = [
    "banana",
    "beans",
    "cassava",
    "groundnut",
    "maize",
    "non-crop",
    "other",
    "sugarcane",
    "sweet potatoes",
]

S2_BANDS = [
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B9",
    "B10",
    "B11",
    "B12",
    "GCVI",
    "NDVI",
]
_B4_INDEX = S2_BANDS.index("B4")
_B8_INDEX = S2_BANDS.index("B8")
_RAW_CHANNELS = 14
_DAYS_IN_2017 = 365
_DOY_TO_MONTH = (
    np.arange(_DAYS_IN_2017, dtype="timedelta64[D]") + np.datetime64("2017-01-01")
).astype("datetime64[M]").astype(np.int64) - np.datetime64("2017-01").astype("datetime64[M]").astype(np.int64)


def _label_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


_LABEL_ID = {_label_key(name): index for index, name in enumerate(CROP_NAMES)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def _metadata_rows(archive: zipfile.ZipFile) -> tuple[list[dict[str, str]], dict[str, int]]:
    try:
        text = archive.read(METADATA_MEMBER).decode("utf-8-sig")
    except KeyError as exc:
        raise ValueError(f"{ARCHIVE_NAME} is missing {METADATA_MEMBER}") from exc

    raw_rows = list(csv.DictReader(io.StringIO(text)))
    required = {
        "fileName",
        "cropType",
        "fieldID",
        "region",
        "fold_random",
        *(column for _name, column in OFFICIAL_FOLDS),
    }
    if not raw_rows or not required.issubset(raw_rows[0]):
        found = sorted(raw_rows[0]) if raw_rows else []
        raise ValueError(f"Unexpected SustainBench metadata schema: found {found}")

    eligible: list[dict[str, str]] = []
    excluded = Counter()
    for row in raw_rows:
        if row["region"].strip().lower() == "pilot":
            excluded["pilot"] += 1
            continue
        if not row["cropType"].strip():
            excluded["missing_label"] += 1
            continue
        if row["region"] not in REGIONS:
            raise ValueError(f"Unknown SustainBench Kenya region {row['region']!r}")
        key = _label_key(row["cropType"])
        if key not in _LABEL_ID:
            raise ValueError(f"Unknown SustainBench Kenya crop type {row['cropType']!r}")
        file_name = PurePosixPath(row["fileName"])
        if file_name.name != row["fileName"] or file_name.suffix != ".npy":
            raise ValueError(f"Unsafe or malformed SustainBench member name {row['fileName']!r}")
        eligible.append(row)
    return eligible, {
        "raw_metadata_records": len(raw_rows),
        "pilot_records_excluded": excluded["pilot"],
        "unlabeled_records_excluded": excluded["missing_label"],
    }


def _load_series(archive: zipfile.ZipFile, file_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    member = f"timeseries/{file_name}"
    try:
        payload = archive.read(member)
    except KeyError as exc:
        raise ValueError(f"{ARCHIVE_NAME} is missing {member}") from exc

    array = np.load(io.BytesIO(payload), allow_pickle=True)
    if not np.ma.isMaskedArray(array) or array.shape != (_RAW_CHANNELS, _DAYS_IN_2017):
        raise ValueError(f"{member}: expected masked ({_RAW_CHANNELS}, {_DAYS_IN_2017}), got {type(array).__name__} {array.shape}")
    mask = np.asarray(array.mask, dtype=bool)
    if mask.shape != array.shape or not np.all(mask == mask[0]):
        raise ValueError(f"{member}: channels do not share one acquisition-day mask")

    valid_days = np.flatnonzero(~mask[0])
    if not len(valid_days):
        raise ValueError(f"{member}: no valid Sentinel-2 observations")
    values = np.asarray(array.data[:, valid_days].T, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{member}: non-finite value in an unmasked observation")

    red = values[:, _B4_INDEX]
    nir = values[:, _B8_INDEX]
    denominator = nir + red
    ndvi = np.divide(nir - red, denominator, out=np.zeros_like(nir), where=denominator != 0)
    values = np.concatenate([values, ndvi[:, None]], axis=1).astype(np.float32)
    doy = (valid_days + 1).astype(np.float32)
    months = _DOY_TO_MONTH[valid_days].astype(np.int64)
    return values, months, doy


def _official_splits(
    rows: list[dict[str, str]],
    labels: np.ndarray,
    groups: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    splits: dict[str, dict[str, np.ndarray]] = {}
    for name, column in OFFICIAL_FOLDS:
        fold_values = np.asarray([row[column] for row in rows], dtype=object)
        unknown = sorted(set(fold_values.tolist()) - {"train", "test"})
        if unknown:
            raise ValueError(f"{column}: unexpected split values {unknown}")
        source = np.flatnonzero(fold_values == "train")
        target = np.flatnonzero(fold_values == "test")
        train_n, val_n = split_spec.official_source_train_val_sizes(len(source))
        if not len(target) or val_n <= 0:
            continue
        assigned = partition.partition_source(
            [str(label) for label in labels[source].tolist()],
            [str(group) for group in groups[source].tolist()],
            [("source_train", train_n), ("source_val", val_n)],
            seed=0,
        )
        splits[name] = {
            "train": np.sort(source[assigned["source_train"]]),
            "val": np.sort(source[assigned["source_val"]]),
            "test": np.sort(target),
        }
    return splits


def load_benchmark(
    root: Path = Path("data/input/benchmarks"),
    max_samples: int | None = None,
    shuffle: bool = True,
    seed: int = 0,
) -> Benchmark:
    """Load the verified SustainBench Kenya release at native observation cadence."""
    archive_path = root / BENCHMARK / ARCHIVE_NAME
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"SustainBench Kenya archive not found: {archive_path}. "
            "Run tools/download_sustainbench_kenya.sh."
        )
    digest = _sha256(archive_path)
    if digest != ARCHIVE_SHA256:
        raise ValueError(
            f"SustainBench Kenya archive SHA-256 mismatch: {digest} != {ARCHIVE_SHA256}"
        )

    with zipfile.ZipFile(archive_path) as archive:
        rows, quality = _metadata_rows(archive)
        order = np.arange(len(rows), dtype=np.int64)
        if shuffle:
            order = np.random.default_rng(seed).permutation(order)
        if max_samples is not None:
            order = order[:max_samples]
        rows = [rows[int(index)] for index in order]
        if not rows:
            raise ValueError(f"No eligible SustainBench Kenya records in {archive_path}")

        series: list[np.ndarray] = []
        months: list[np.ndarray] = []
        doys: list[np.ndarray] = []
        labels: list[int] = []
        groups: list[str] = []
        sample_ids: list[str] = []
        for row in rows:
            values, month, doy = _load_series(archive, row["fileName"])
            series.append(values)
            months.append(month)
            doys.append(doy)
            labels.append(_LABEL_ID[_label_key(row["cropType"])])
            groups.append(row["region"])
            sample_ids.append(f"field:{row['fieldID']}")

    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("SustainBench Kenya fieldID values are not unique after exclusions")

    labels_array = np.asarray(labels, dtype=np.int64)
    groups_array = np.asarray(groups, dtype=object)
    n = len(rows)
    years = [np.full(len(values), 2017, dtype=np.int64) for values in series]
    native = NativeSeries(
        s2=ModalitySeries(series, months, doys, years, list(S2_BANDS)),
        s1=ModalitySeries.absent(n),
        climate=ModalitySeries.absent(n),
    )
    quality.update(
        {
            "archive_sha256": digest,
            "canonical_population": n,
            "coordinates_available": False,
            "region_counts": dict(Counter(groups)),
            "class_counts": {
                CROP_NAMES[index]: count
                for index, count in sorted(Counter(labels).items())
            },
            "official_validation": "derived fixed class-and-region-stratified 90/10 source split",
        }
    )
    return Benchmark(
        name=BENCHMARK,
        label_kind=LABEL_KIND,
        native=native,
        labels=labels_array,
        groups=groups_array,
        latlon=np.full((n, 2), np.nan, dtype=np.float32),
        label_names=list(CROP_NAMES),
        years=np.full(n, 2017, dtype=np.int64),
        sample_ids=np.asarray(sample_ids, dtype=object),
        official_splits=_official_splits(rows, labels_array, groups_array),
        data_quality=quality,
    )


def make_targets(bench) -> tuple[np.ndarray, np.ndarray]:
    """Crop-type class id and named Kenya region for each field."""
    return bench.labels.astype(np.int64), np.asarray(bench.groups, dtype=object)
