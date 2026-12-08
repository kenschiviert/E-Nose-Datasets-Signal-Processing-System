from __future__ import annotations

import numpy as np

from .features import (
    baseline_subtract,
    dft_magnitude_features,
    first_order_compensation,
    median_smooth,
    savgol_smooth_and_derivative,
    time_features,
)


def truncate_record(signals: np.ndarray, fs_hz: float, t_seconds: int) -> np.ndarray:
    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("signals must have shape (samples, channels)")
    if fs_hz <= 0:
        raise ValueError("fs_hz must be positive")
    count = min(len(values), int(round(t_seconds * fs_hz)))
    return values[:count]


def preprocess_signals(signals: np.ndarray, fs_hz: float = 1.0, tau_s: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(signals, dtype=np.float64)
    if len(values) == 0:
        raise ValueError("at least one sample is required")
    baseline = baseline_subtract(values)
    median = median_smooth(baseline)
    if tau_s != 0.0:
        median = first_order_compensation(median, tau_s=tau_s, dt_s=1.0 / fs_hz)
    smoothed, derivative = savgol_smooth_and_derivative(median, fs_hz=fs_hz)
    return smoothed, derivative


def extract_features(
    signals: np.ndarray,
    fs_hz: float,
    feature_type: str,
    k_bins: int | None = None,
    tau_s: float = 0.0,
) -> np.ndarray:
    smoothed, derivative = preprocess_signals(signals, fs_hz=fs_hz, tau_s=tau_s)
    if feature_type == "time":
        return time_features(smoothed, derivative)
    if feature_type == "dft":
        if k_bins is None:
            raise ValueError("k_bins is required for DFT features")
        return dft_magnitude_features(smoothed, k_bins=k_bins)
    raise ValueError("feature_type must be 'time' or 'dft'")
