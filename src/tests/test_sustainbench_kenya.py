"""SustainBench Kenya pinned-release loader, split, and compatibility contracts."""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile

import numpy as np
import pytest

from evals import compat, split_spec
from evals.benchmarks import sustainbench_kenya as kenya
from evals.regimes import geographic_ood, official, random_id


def _masked_series() -> bytes:
    data = np.zeros((14, 365), dtype=np.float64)
    mask = np.ones((14, 365), dtype=bool)
    valid = np.asarray([0, 31, 181], dtype=np.int64)
    mask[:, valid] = False
    for channel in range(13):
        data[channel, valid] = 1_000 + channel * 100
    data[kenya._B4_INDEX, valid] = 1_000
    data[kenya._B8_INDEX, valid] = 3_000
    data[13, valid] = 2.0
    buffer = io.BytesIO()
    np.ma.array(data, mask=mask).dump(buffer)
    return buffer.getvalue()


def _write_release(root, records_per_region=12):
    base = root / kenya.BENCHMARK
    base.mkdir(parents=True)
    archive = base / kenya.ARCHIVE_NAME
    fieldnames = [
        "fileName",
        "cropType",
        "fieldID",
        "region",
        "fold_random",
        "fold_busia_test",
        "fold_bungoma_test",
        "fold_siaya_test",
    ]
    rows = []
    field_id = 1
    classes = ["Maize", "Beans", "Non-Crop"]
    for region in kenya.REGIONS:
        for index in range(records_per_region):
            file_name = f"kenya_2017_sentinel2_timeseries_{field_id}.npy"
            row = {
                "fileName": file_name,
                "cropType": classes[index % len(classes)],
                "fieldID": str(field_id),
                "region": region,
                "fold_random": "test" if index % 5 == 0 else "train",
            }
            for target, column in (
                ("Busia", "fold_busia_test"),
                ("Bungoma", "fold_bungoma_test"),
                ("Siaya", "fold_siaya_test"),
            ):
                row[column] = "test" if region == target else "train"
            rows.append(row)
            field_id += 1
    rows.extend(
        [
            {
                "fileName": "pilot.npy",
                "cropType": "Maize",
                "fieldID": "9001",
                "region": "pilot",
                "fold_random": "train",
                "fold_busia_test": "train",
                "fold_bungoma_test": "train",
                "fold_siaya_test": "train",
            },
            {
                "fileName": "unlabeled.npy",
                "cropType": "",
                "fieldID": "9002",
                "region": "Busia",
                "fold_random": "train",
                "fold_busia_test": "test",
                "fold_bungoma_test": "train",
                "fold_siaya_test": "train",
            },
        ]
    )

    metadata = io.StringIO()
    writer = csv.DictWriter(metadata, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = _masked_series()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        output.writestr(kenya.METADATA_MEMBER, metadata.getvalue())
        for row in rows:
            output.writestr(f"timeseries/{row['fileName']}", payload)
    return archive


def _allow_test_archive(monkeypatch, archive):
    monkeypatch.setattr(kenya, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())


def test_loader_excludes_pilot_and_unlabeled_records(tmp_path, monkeypatch):
    archive = _write_release(tmp_path)
    _allow_test_archive(monkeypatch, archive)

    bench = kenya.load_benchmark(root=tmp_path, shuffle=False)

    assert bench.n_samples == 36
    assert bench.native.s2.bands == kenya.S2_BANDS
    assert bench.available_modalities() == {"s2", "time"}
    assert set(bench.groups.tolist()) == set(kenya.REGIONS)
    assert len(set(bench.sample_ids.tolist())) == 36
    assert np.isnan(bench.latlon).all()
    assert bench.data_quality["pilot_records_excluded"] == 1
    assert bench.data_quality["unlabeled_records_excluded"] == 1
    assert bench.data_quality["canonical_population"] == 36

    first = bench.native.s2.values[0]
    assert first.shape == (3, 15)
    np.testing.assert_array_equal(bench.native.s2.months[0], np.asarray([0, 1, 6]))
    np.testing.assert_array_equal(bench.native.s2.doy[0], np.asarray([1.0, 32.0, 182.0]))
    np.testing.assert_allclose(first[:, -1], 0.5)
    np.testing.assert_allclose(first[:, -2], 2.0)


def test_loader_refuses_unpinned_archive(tmp_path):
    _write_release(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        kenya.load_benchmark(root=tmp_path, shuffle=False)


def test_official_anchors_preserve_published_target_regions(tmp_path, monkeypatch):
    archive = _write_release(tmp_path)
    _allow_test_archive(monkeypatch, archive)
    bench = kenya.load_benchmark(root=tmp_path, shuffle=False)

    splits = {split.label: split for split in official.iter_source_target_splits(bench, kenya, 4)}
    assert set(splits) == set(kenya.OFFICIAL_HOLDOUTS)
    target_of = {
        "busia_test": "Busia",
        "bungoma_test": "Bungoma",
        "siaya_test": "Siaya",
    }
    for name, target in target_of.items():
        split = splits[name]
        assert set(bench.groups[split.target_test].tolist()) == {target}
        assert target not in set(bench.groups[split.source_train].tolist())
        assert target not in set(bench.groups[split.source_val].tolist())
        assert split.target_label_pool.size == 0
        assert split.has_target and not split.supports_target_labels


def test_three_supported_regimes_have_expected_route_shapes(tmp_path, monkeypatch):
    archive = _write_release(tmp_path)
    _allow_test_archive(monkeypatch, archive)
    bench = kenya.load_benchmark(root=tmp_path, shuffle=False)

    random_split = next(random_id.iter_source_target_splits(bench, kenya, 3))
    assert sum(len(part) for part in random_split.as_partitions().values()) == 36

    geographic = list(geographic_ood.iter_source_target_splits(bench, kenya, 3))
    assert [split.label for split in geographic] == list(kenya.REGIONS)
    assert all(split.supports_target_labels for split in geographic)
    assert all(len(split.target_label_pool) and len(split.target_test) for split in geographic)
    assert kenya.SPLIT_REGIMES == ["random_id", "official", "geographic_ood"]


def test_spec_and_model_matrix_are_explicit():
    spec = split_spec.ALL_SPECS[kenya.BENCHMARK]
    assert spec.population == 5_685
    assert spec.purge_km == 0.0
    assert spec.geographic_targets == kenya.REGIONS
    assert sum(split_spec.SUSTAINBENCH_KENYA_REGION_POPULATION.values()) == spec.population
    assert compat.eligible_models(kenya.BENCHMARK) == [
        "tessera",
        "olmoearth",
        "galileo",
        "presto",
        "raw",
    ]
    assert not compat.is_eligible(kenya.BENCHMARK, "agrifm")
