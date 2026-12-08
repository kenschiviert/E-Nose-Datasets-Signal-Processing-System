from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from openpyxl import load_workbook


DATASET_FOLDERS = {
    "P1": "Dataset for electronic nose from various beef cuts",
    "P2": "The dataset for pork adulteration from electronic nose system",
    "P3": "Mixed explosives dataset",
    "P4": "Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation",
    "P5": "Staircase thermal modulation artificial OB dataset",
    "P6": "Calibration chemicals selection for electronic noses based on Silhouette coefficient",
    "P7": "NH3H2 Gas mixture dataset for Electronic Nose system",
    "P8": "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables",
}


@dataclass(slots=True)
class Recording:
    dataset: str
    name: str
    axis: np.ndarray
    signals: np.ndarray
    channels: tuple[str, ...]
    axis_name: str
    axis_unit: str
    fs_hz: float | None = None
    label: str | None = None
    targets: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.axis = np.asarray(self.axis)
        self.signals = np.asarray(self.signals, dtype=np.float64)
        if self.signals.ndim != 2:
            raise ValueError(f"signals must have shape (N, C), got {self.signals.shape}")
        if self.axis.ndim != 1 or len(self.axis) != len(self.signals):
            raise ValueError("axis length must match the number of signal samples")
        if len(self.channels) != self.signals.shape[1]:
            raise ValueError("channel names must match the signal channel count")
        for name, values in self.targets.items():
            if len(values) != len(self.axis):
                raise ValueError(f"target {name!r} length must match the number of samples")


@dataclass(slots=True)
class DatasetLoadResult:
    dataset: str
    records: list[Recording]
    warnings: list[str] = field(default_factory=list)


def _record(
    dataset: str,
    name: str,
    axis: np.ndarray,
    signals: np.ndarray,
    channels: tuple[str, ...],
    *,
    axis_name: str = "sample_index",
    axis_unit: str = "sample",
    fs_hz: float | None = None,
    label: str | None = None,
    targets: dict[str, np.ndarray] | None = None,
    meta: dict[str, Any] | None = None,
) -> Recording:
    return Recording(
        dataset=dataset,
        name=name,
        axis=axis,
        signals=signals,
        channels=channels,
        axis_name=axis_name,
        axis_unit=axis_unit,
        fs_hz=fs_hz,
        label=label,
        targets=targets or {},
        meta=meta or {},
    )


def _load_p1(folder: Path) -> DatasetLoadResult:
    path = folder / "e-nose_dataset_12_beef_cuts.xlsx"
    workbook = load_workbook(path, read_only=True, data_only=True)
    records: list[Recording] = []
    for sheet in workbook.worksheets:
        rows = list(sheet.iter_rows(values_only=True))
        headers = tuple(str(value) for value in rows[0])
        minutes = np.asarray([float(row[0]) for row in rows[1:]], dtype=np.float64)
        values = np.asarray([[float(value) for value in row] for row in rows[1:]], dtype=np.float64)
        records.append(
            _record(
                "P1",
                sheet.title,
                (minutes - minutes[0]) * 60.0,
                values[:, 3:14],
                headers[3:14],
                axis_name="time",
                axis_unit="s",
                fs_hz=1.0 / 60.0,
                targets={"tvc": values[:, 1], "class": values[:, 2].astype(np.int64)},
                meta={"time_origin_min": float(minutes[0])},
            )
        )
    workbook.close()
    return DatasetLoadResult("P1", records)


def _load_p2(folder: Path) -> DatasetLoadResult:
    data_folder = folder / "Data_Pork_Adulteration"
    channel_names = (
        "MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138",
        "temperature", "humidity",
    )
    records: list[Recording] = []
    length_counts: defaultdict[int, int] = defaultdict(int)
    for path in sorted(data_folder.glob("*.csv")):
        values = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
        code = path.stem.split("_", 1)[0]
        records.append(
            _record(
                "P2",
                path.stem,
                np.arange(len(values), dtype=np.int64),
                values,
                channel_names,
                label=code,
                meta={"class_code": code, "source_file": path.name},
            )
        )
        length_counts[len(values)] += 1
    warnings = []
    if length_counts != {60: 300, 120: 120}:
        warnings.append(f"Observed record lengths differ from audited counts: {dict(length_counts)}")
    if length_counts.get(120):
        warnings.append("S010 and S090 files contain 120 rows although the dataset PDF states 60; rows preserved.")
    return DatasetLoadResult("P2", records, warnings)


def _load_p3(folder: Path) -> DatasetLoadResult:
    data_folder = folder / "mixed_explosives_dataset"
    with h5py.File(data_folder / "sensors_data_augmented.h5", "r") as handle:
        values = handle["dataset_1"][:]
    labels = [line.strip() for line in (data_folder / "binary_labels_augmented.txt").read_text(encoding="utf-8-sig").splitlines()]
    if len(labels) != len(values):
        raise ValueError(f"P3 has {len(values)} signals but {len(labels)} labels")
    channels = ("temperature", "MOX1", "MOX2", "MOX3", "MOX4", "MOX5", "MOX6")
    records = [
        _record(
            "P3",
            f"sample_{index + 1:03d}",
            np.arange(values.shape[2], dtype=np.float64),
            values[index].T,
            channels,
            axis_name="time",
            axis_unit="s",
            fs_hz=1.0,
            label=label,
            meta={"temperature_channel": "temperature", "class_index": index},
        )
        for index, label in enumerate(labels)
    ]
    return DatasetLoadResult("P3", records)


def _load_p4(folder: Path) -> DatasetLoadResult:
    path = next(folder.glob("*.xlsx"))
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook["Raw Data"]
    rows = list(sheet.iter_rows(values_only=True))
    group_names: list[str] = []
    current_group = "unknown"
    for value in rows[0]:
        if value is not None:
            current_group = str(value)
        group_names.append(current_group)
    channels = tuple(f"{group_names[column]} {rows[1][column]}" for column in range(len(rows[1])))
    values = np.asarray([[float(value) for value in row] for row in rows[2:]], dtype=np.float64)
    workbook.close()
    warning = (
        "Workbook contains one 3800x56 table grouped under eight IDA headers; PDF describes 80-point responses. "
        "Labels and sampling interval are unresolved; values are preserved as an unlabeled table."
    )
    record = _record(
        "P4",
        "Raw Data",
        np.arange(len(values), dtype=np.int64),
        values,
        channels,
        meta={"source_file": path.name, "schema_status": "unresolved", "ida_groups": sorted(set(group_names))},
    )
    return DatasetLoadResult("P4", [record], [warning])


def _load_p5(folder: Path) -> DatasetLoadResult:
    workbook = load_workbook(folder / "data.xlsx", read_only=True, data_only=True)
    sheet = workbook.active
    matrix = np.asarray(list(sheet.values), dtype=np.float64)
    workbook.close()
    labels_workbook = load_workbook(folder / "label.xlsx", read_only=True, data_only=True)
    labels = np.asarray([row[0] for row in labels_workbook.active.values], dtype=np.int64)
    labels_workbook.close()
    if len(labels) != len(matrix):
        raise ValueError(f"P5 has {len(matrix)} signal rows but {len(labels)} labels")
    voltages = np.arange(2.6, 5.4 + 0.001, 0.2)
    records = []
    for index, (row, label) in enumerate(zip(matrix, labels, strict=True)):
        signals = row.reshape(30, 15).T
        records.append(
            _record(
                "P5",
                f"odor_{index + 1:03d}",
                voltages,
                signals,
                tuple(f"sensor_{sensor + 1:02d}" for sensor in range(30)),
                axis_name="heater_voltage",
                axis_unit="V",
                label=str(label),
                meta={"axis_is_time": False},
            )
        )
    return DatasetLoadResult("P5", records)


def _load_p6(folder: Path) -> DatasetLoadResult:
    data_folder = folder / "data" / "dataset"
    records: list[Recording] = []
    for path in sorted(data_folder.rglob("*.txt")):
        timestamps: list[datetime] = []
        sensor_rows: list[list[float]] = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
            fields = line.split()
            if len(fields) != 56:
                raise ValueError(f"{path.name}:{line_number} has {len(fields)} fields, expected 56")
            timestamps.append(datetime.strptime(f"{fields[2]} {fields[3]}", "%Y/%m/%d %H:%M:%S"))
            sensor_rows.append([float(value) for value in fields[5:51]])
        start = timestamps[0]
        axis = np.asarray([(stamp - start).total_seconds() for stamp in timestamps], dtype=np.float64)
        parts = path.stem.split("-")
        analyte = parts[1] if len(parts) > 1 else "unknown"
        records.append(
            _record(
                "P6",
                path.stem,
                axis,
                np.asarray(sensor_rows, dtype=np.float64),
                tuple(f"sensor_{index + 1:02d}" for index in range(46)),
                axis_name="time",
                axis_unit="s",
                label=analyte,
                meta={"batch_group": path.parent.name, "source_file": path.name, "nominal_fs_hz": 1.0},
            )
        )
    return DatasetLoadResult("P6", records, ["P6 timestamp stream contains duplicate, skipped, and out-of-order seconds; original order retained."])


def _load_p7(folder: Path) -> DatasetLoadResult:
    path = next(folder.glob("*.csv"))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups: dict[str, list[dict[str, str]]] = {}
    order: list[str] = []
    for row in rows:
        label = row["Label"]
        if label not in groups:
            groups[label] = []
            order.append(label)
        groups[label].append(row)
    if order != list(dict.fromkeys(order)):
        raise ValueError("P7 label groups are not contiguous")
    features = tuple(f"feature_{index}" for index in range(1, 11))
    records = []
    for label in order:
        group = groups[label]
        signals = np.asarray([[float(row[f"feature {index}"]) for index in range(1, 11)] for row in group])
        gas_a = np.asarray([float(row["Gas A"]) for row in group])
        gas_b = np.asarray([float(row["Gas B"]) for row in group])
        if len(set(zip(gas_a, gas_b, strict=True))) != 1:
            raise ValueError(f"P7 label {label} has more than one concentration pair")
        records.append(
            _record(
                "P7",
                f"mixture_{int(label):02d}",
                np.arange(len(group), dtype=np.int64),
                signals,
                features,
                label=label,
                targets={"gas_a": gas_a, "gas_b": gas_b},
                meta={"time_unit": None, "source_file": path.name},
            )
        )
    return DatasetLoadResult("P7", records, ["P7 samples are grouped by their documented label; time sampling is unknown."])


def _load_p8(folder: Path) -> DatasetLoadResult:
    data_folder = folder / "Dataset"
    records: list[Recording] = []
    warnings: list[str] = []
    for path in sorted(data_folder.rglob("*.csv")):
        sensor = path.name.split("-", 1)[0]
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                product_id, separator, raw_values = row["value"].partition(":")
                if not separator:
                    raise ValueError(f"{path.name} has a value without product prefix: {row['value']!r}")
                row["_product_id"] = product_id
                row["_sensor_values"] = raw_values
                groups[product_id].append(row)
        for product_id, product_rows in sorted(groups.items()):
            product_rows.sort(key=lambda row: row["created_at"])
            timestamps = [datetime.fromisoformat(row["created_at"].replace(" UTC", "+00:00")) for row in product_rows]
            axis = np.asarray([(stamp - timestamps[0]).total_seconds() for stamp in timestamps], dtype=np.float64)
            values = np.asarray([[float(value) for value in row["_sensor_values"].split(",")] for row in product_rows])
            channels = (tuple(f"AS7263_{index + 1}" for index in range(values.shape[1]))
                        if sensor == "as7263" else (sensor,))
            targets: dict[str, np.ndarray] = {}
            for field_name in ("label", "level"):
                if any(field_name in row for row in product_rows):
                    targets[field_name] = np.asarray([
                        (row.get(field_name) or "").strip() or None for row in product_rows
                    ], dtype=object)
            observed_labels = {value for value in targets.get("label", []) if value is not None}
            label = next(iter(observed_labels)) if len(observed_labels) == 1 else None
            records.append(
                _record(
                    "P8",
                    f"{product_id}_{sensor}",
                    axis,
                    values,
                    channels,
                    axis_name="time",
                    axis_unit="s",
                    label=label,
                    targets=targets,
                    meta={
                        "sensor_type": sensor,
                        "time_origin_utc": timestamps[0].isoformat(),
                        "source_file": path.name,
                        "target_may_vary": len(observed_labels) > 1,
                    },
                )
            )
    missing_target = sum(
        not any(name in record.targets for name in ("label", "level"))
        for record in records
    )
    if missing_target:
        warnings.append(f"{missing_target} product-sensor series have no target field; missing labels preserved.")
    warnings.append("P8 timestamps are irregular; resampling is required before frequency-domain analysis.")
    warnings.append("P8 `level` values are preserved separately and are not assumed equivalent to `label`.")
    return DatasetLoadResult("P8", records, warnings)


_LOADERS = {
    "P1": _load_p1,
    "P2": _load_p2,
    "P3": _load_p3,
    "P4": _load_p4,
    "P5": _load_p5,
    "P6": _load_p6,
    "P7": _load_p7,
    "P8": _load_p8,
}


def load_dataset(dataset: str, root: Path | str = "Datasets/Datasets") -> DatasetLoadResult:
    dataset = dataset.upper()
    if dataset not in _LOADERS:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {tuple(_LOADERS)}")
    folder = Path(root) / DATASET_FOLDERS[dataset]
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    return _LOADERS[dataset](folder)


def load_all(root: Path | str = "Datasets/Datasets") -> dict[str, DatasetLoadResult]:
    return {dataset: load_dataset(dataset, root) for dataset in _LOADERS}


def export_unified_csv(recording: Recording, destination: Path | str) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": recording.dataset,
        "name": recording.name,
        "label": recording.label,
        "axis": recording.axis_name,
        "axis_unit": recording.axis_unit,
        "fs_hz": recording.fs_hz,
        "meta": recording.meta,
    }
    with destination.open("w", encoding="utf-8", newline="") as stream:
        stream.write("# " + json.dumps(metadata, ensure_ascii=True, default=str) + "\n")
        writer = csv.writer(stream)
        writer.writerow([recording.axis_name, *recording.channels, *[f"target_{name}" for name in recording.targets]])
        for index in range(len(recording.axis)):
            target_values = [values[index] for values in recording.targets.values()]
            writer.writerow([recording.axis[index], *recording.signals[index], *target_values])
    return destination