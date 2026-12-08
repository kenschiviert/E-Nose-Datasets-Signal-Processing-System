from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Property, Signal, Slot, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from enose_sps import backend, dsp
from enose_sps.features import baseline_subtract, savgol_smooth_and_derivative
from enose_sps.pipeline import preprocess_signals, truncate_record


class EnoseController(QObject):
    timeChanged = Signal()
    channelsChanged = Signal()
    spectrumChanged = Signal()
    filteredSpectrumChanged = Signal()
    filterChanged = Signal()
    featuresChanged = Signal()
    validationChanged = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._time: list[float] = []
        self._channels: list[str] = []
        self._measured: list[float] = []
        self._processed: list[float] = []
        self._spectrum: list[float] = []
        self._filtered_spectrum: list[float] = []
        self._filter_response: list[float] = []
        self._features = ""
        self._validation = ""
        self._channel = ""
        self._engine = "python"
        self._baseline = True
        self._filter = "Savitzky-Golay"
        self._zero_phase = True
        self._window = "hann"
        self._t_seconds = 30
        self._axis_name = "time"
        self._axis_unit = "s"
        self._fs_hz = 1.0
        self._all_signals: np.ndarray | None = None
        self._source_channels: list[str] = []
        self._file_name = ""
        self._load_validation()

    def _load_validation(self) -> None:
        path = PROJECT_ROOT / "results" / "metrics.json"
        if not path.exists():
            self._validation = "metrics.json belum tersedia"
            return
        metrics = json.loads(path.read_text(encoding="utf-8"))
        rows = metrics.get("results", [])
        best = max(rows, key=lambda row: row["mean_accuracy"]) if rows else None
        majority = rows[0]["majority_mean_accuracy"] if rows else 0.0
        if best:
            self._validation = (
                f"P3 | akurasi terbaik {best['mean_accuracy']:.3f} +/- {best['std_accuracy']:.3f} | "
                f"T={best['T_seconds']} s | {best['feature_type']} | {best['model']} | "
                f"kompensasi={best['dynamic_compensation']} | baseline mayoritas={majority:.3f}"
            )

    @Property("QVariantList", notify=timeChanged)
    def time(self) -> list[float]:
        return self._time

    @Property("QVariantList", notify=timeChanged)
    def measured(self) -> list[float]:
        return self._measured

    @Property("QVariantList", notify=timeChanged)
    def processed(self) -> list[float]:
        return self._processed

    @Property("QVariantList", notify=spectrumChanged)
    def spectrum(self) -> list[float]:
        return self._spectrum

    @Property("QVariantList", notify=filteredSpectrumChanged)
    def filteredSpectrum(self) -> list[float]:
        return self._filtered_spectrum

    @Property("QVariantList", notify=filterChanged)
    def filterResponse(self) -> list[float]:
        return self._filter_response

    @Property("QVariantList", notify=channelsChanged)
    def channels(self) -> list[str]:
        return self._channels

    @Property(str, notify=featuresChanged)
    def features(self) -> str:
        return self._features

    @Property(str, notify=validationChanged)
    def validation(self) -> str:
        return self._validation

    @Property(str, notify=channelsChanged)
    def channel(self) -> str:
        return self._channel

    @Property(str, constant=True)
    def fileName(self) -> str:
        return self._file_name

    @Slot(str)
    def openFile(self, path: str) -> None:
        local_path = QUrl(path).toLocalFile() if path.startswith("file:") else path
        csv_path = Path(local_path)
        if not csv_path.exists():
            return
        header_lines = csv_path.read_text(encoding="utf-8").splitlines()
        metadata = {}
        if header_lines and header_lines[0].startswith("# "):
            metadata = json.loads(header_lines[0][2:].replace("'", '"'))
        with csv_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        if not rows:
            return
        column_names = list(rows[0].keys())
        axis_name = column_names[0]
        source_channels = list(column_names[1:])
        channel_names = [name for name in source_channels if name.lower() != "temperature"]
        self._source_channels = source_channels
        self._channels = channel_names
        self._channel = channel_names[0] if channel_names else ""
        self._axis_name = metadata.get("axis", axis_name)
        self._axis_unit = metadata.get("axis_unit", "")
        self._fs_hz = float(metadata.get("fs_hz") or 1.0)
        self._time = [float(row[axis_name]) for row in rows]
        self._all_signals = np.asarray([[float(row[name]) for name in column_names[1:]] for row in rows], dtype=np.float64)
        self._file_name = csv_path.name
        self._update()
        self.channelsChanged.emit()

    @Slot(str)
    def setChannel(self, name: str) -> None:
        self._channel = name
        self._update()

    @Slot(str)
    def setEngine(self, name: str) -> None:
        self._engine = name.lower()
        try:
            backend.set_backend(self._engine)
        except RuntimeError:
            backend.set_backend("python")
            self._engine = "python"
        self._update()

    @Slot(bool)
    def setBaseline(self, enabled: bool) -> None:
        self._baseline = enabled
        self._update()

    @Slot(str)
    def setFilter(self, name: str) -> None:
        self._filter = name
        self._update()

    @Slot(bool)
    def setZeroPhase(self, enabled: bool) -> None:
        self._zero_phase = enabled
        self._update()

    @Slot(str)
    def setWindow(self, name: str) -> None:
        self._window = name.lower()
        self._update()

    @Slot(int)
    def setT(self, value: int) -> None:
        self._t_seconds = value
        self._update()

    def _update(self) -> None:
        if self._all_signals is None or not self._channel:
            return
        channel_names = [name for name in self._channels if name.lower() != "temperature"]
        if self._channel not in channel_names:
            channel_names = list(self._channels)
        channel_index = self._source_channels.index(self._channel) if self._channel in self._source_channels else 0
        signals = truncate_record(self._all_signals, self._fs_hz, self._t_seconds)
        if channel_index >= signals.shape[1]:
            channel_index = 0
        values = signals[:, channel_index].copy()
        if self._baseline:
            values = baseline_subtract(values[:, None])[:, 0]
        if self._filter == "Median":
            values = backend.median_filter(values, 5)
        elif self._filter == "Butterworth":
            values = dsp.butterworth_filter(values, self._fs_hz, 0.03, order=4, zero_phase=self._zero_phase)
        else:
            smoothed, _ = savgol_smooth_and_derivative(values[:, None], fs_hz=self._fs_hz)
            values = smoothed[:, 0]

        sample_count = len(values)
        self._measured = self._all_signals[:sample_count, channel_index].tolist()
        self._processed = values.tolist()
        self._time = (np.arange(sample_count) / self._fs_hz).tolist()

        frequencies, amplitude = dsp.rfft_magnitude(self._measured, self._fs_hz, self._window)
        filtered_frequencies, filtered_amplitude = dsp.rfft_magnitude(self._processed, self._fs_hz, self._window)
        self._spectrum = [float(value) for value in amplitude]
        self._filtered_spectrum = [float(value) for value in filtered_amplitude]

        fir = dsp.fir_hamming_kernel(31, 0.03, self._fs_hz)
        _, response = dsp.fft(fir), dsp.fft(fir)
        response_values = np.abs(response[:len(response) // 2])
        self._filter_response = response_values.tolist()

        smoothed, derivative = preprocess_signals(signals, fs_hz=self._fs_hz)
        time_features = dsp.first_order_compensation(smoothed[:, channel_index], tau=0.0, dt=1.0 / self._fs_hz) if False else smoothed[:, channel_index]
        self._features = (
            f"channel={self._channel}; engine={self._engine}; samples={sample_count}; "
            f"peak={float(np.max(values)):.6g}; mean={float(np.mean(values)):.6g}; "
            f"std={float(np.std(values)):.6g}; T={self._t_seconds}s"
        )
        self.timeChanged.emit()
        self.spectrumChanged.emit()
        self.filteredSpectrumChanged.emit()
        self.filterChanged.emit()
        self.featuresChanged.emit()


def main() -> int:
    app = QGuiApplication(sys.argv)
    engine = QQmlApplicationEngine()
    controller = EnoseController()
    engine.rootContext().setContextProperty("controller", controller)
    engine.load(QUrl.fromLocalFile(str(PROJECT_ROOT / "qml" / "Main.qml")))
    if not engine.rootObjects():
        return 1
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
