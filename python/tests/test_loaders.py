from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from enose_sps.loaders import load_all, load_dataset


ROOT = Path(__file__).resolve().parents[2] / "Datasets" / "Datasets"


@pytest.fixture(scope="module")
def all_results():
    return load_all(ROOT)


def test_all_datasets_load_with_audited_shapes(all_results) -> None:
    results = all_results

    assert {key: len(value.records) for key, value in results.items()} == {
        "P1": 12,
        "P2": 420,
        "P3": 420,
        "P4": 1,
        "P5": 99,
        "P6": 419,
        "P7": 35,
        "P8": 276,
    }
    assert results["P1"].records[0].signals.shape == (2220, 11)
    assert Counter(len(record.axis) for record in results["P2"].records) == {60: 300, 120: 120}
    assert results["P3"].records[0].signals.shape == (300, 7)
    assert results["P4"].records[0].signals.shape == (3800, 56)
    assert results["P5"].records[0].signals.shape == (15, 30)
    assert results["P5"].records[0].axis_unit == "V"
    assert results["P6"].records[0].signals.shape[1] == 46
    assert results["P7"].records[0].signals.shape == (1501, 10)
    assert results["P8"].records[0].fs_hz is None
    assert Counter(len(record.axis) for record in results["P8"].records)


def test_sampling_is_unknown_where_source_has_no_uniform_time_unit(all_results) -> None:
    for dataset in ("P2", "P4", "P5", "P6", "P7", "P8"):
        assert all(record.fs_hz is None for record in all_results[dataset].records)
    assert all_results["P1"].records[0].fs_hz == 1 / 60
    assert all_results["P3"].records[0].fs_hz == 1
    assert all(record.meta.get("nominal_fs_hz") == 1 for record in all_results["P6"].records)


def test_labels_and_targets_remain_aligned(all_results) -> None:
    p1 = all_results["P1"].records[0]
    assert len(p1.targets["class"]) == len(p1.signals)
    assert len(p1.targets["tvc"]) == len(p1.signals)

    p3 = all_results["P3"].records
    assert Counter(record.label for record in p3) == {"Explosives": 243, "No_explosives": 177}
    assert all(np.isfinite(record.signals).all() for record in p3)

    p7 = all_results["P7"].records[0]
    assert set(p7.targets) == {"gas_a", "gas_b"}
    assert len(p7.targets["gas_a"]) == len(p7.signals)

    p8 = all_results["P8"].records
    mango = next(record for record in p8 if record.name == "mango1_as7263")
    assert "level" in mango.targets
    assert "label" not in mango.targets


def test_unified_csv_preserves_metadata_targets(tmp_path: Path) -> None:
    from enose_sps.loaders import export_unified_csv

    record = load_dataset("P5", ROOT).records[0]
    path = export_unified_csv(record, tmp_path / "sample.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# {")
    assert lines[1].startswith("heater_voltage,sensor_01")
    assert len(lines) == len(record.axis) + 2