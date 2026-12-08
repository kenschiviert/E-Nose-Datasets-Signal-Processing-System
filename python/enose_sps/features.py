from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


BASELINE_SAMPLES = 10
MEDIAN_KERNEL = 5
SG_WINDOW = 5
SG_POLYORDER = 2


def baseline_subtract(signals: np.ndarray, baseline_samples: int = BASELINE_SAMPLES) -> np.ndarray:
    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("signals must have shape (samples, channels)")
    if len(values) == 0:
        raise ValueError("signals must contain at least one sample")
    count = min(baseline_samples, len(values))
    baseline = values[:count].mean(axis=0)
    return values - baseline


def median_smooth(signals: np.ndarray, kernel_size: int = MEDIAN_KERNEL) -> np.ndarray:
    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("signals must have shape (samples, channels)")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    result = np.empty_like(values)
    for channel in range(values.shape[1]):
        result[:, channel] = median_filter(values[:, channel], kernel_size)
    return result


def median_filter(values: np.ndarray, kernel_size: int) -> np.ndarray:
    from enose_sps.dsp import median_filter as dsp_median

    return dsp_median(values, kernel_size)


def savgol_smooth_and_derivative(
    signals: np.ndarray,
    fs_hz: float,
    window_length: int = SG_WINDOW,
    polyorder: int = SG_POLYORDER,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("signals must have shape (samples, channels)")
    window = min(window_length, len(values))
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return values.copy(), np.gradient(values, 1.0 / fs_hz, axis=0)
    if window <= polyorder:
        window = polyorder + 1
        if window % 2 == 0:
            window += 1
    if window > len(values):
        window = len(values)
        if window % 2 == 0:
            window -= 1
    if window <= polyorder:
        return values.copy(), np.gradient(values, 1.0 / fs_hz, axis=0)
    smoothed = savgol_filter(values, window_length=window, polyorder=polyorder, deriv=0, delta=1.0 / fs_hz, axis=0, mode="interp")
    derivative = savgol_filter(values, window_length=window, polyorder=polyorder, deriv=1, delta=1.0 / fs_hz, axis=0, mode="interp")
    return smoothed, derivative


def time_features(smoothed: np.ndarray, derivative: np.ndarray) -> np.ndarray:
    smoothed = np.asarray(smoothed, dtype=np.float64)
    derivative = np.asarray(derivative, dtype=np.float64)
    if smoothed.shape != derivative.shape or smoothed.ndim != 2:
        raise ValueError("smoothed and derivative must have matching two-dimensional shapes")
    if len(smoothed) == 0:
        raise ValueError("feature extraction requires at least one sample")
    peak = np.max(smoothed, axis=0)
    area = np.trapezoid(smoothed, axis=0)
    max_slope = np.max(derivative, axis=0)
    steady_count = max(1, len(smoothed) // 5)
    steady_state = np.mean(smoothed[-steady_count:], axis=0)
    return np.concatenate((peak, area, max_slope, steady_state))


def dft_magnitude_features(signals: np.ndarray, k_bins: int) -> np.ndarray:
    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("signals must have shape (samples, channels)")
    if k_bins < 1:
        raise ValueError("k_bins must be positive")
    if len(values) < 2:
        return np.zeros(values.shape[1] * k_bins, dtype=np.float64)
    transformed = np.abs(np.fft.rfft(values - values.mean(axis=0, keepdims=True), axis=0))
    bins = transformed[:k_bins]
    if len(bins) < k_bins:
        bins = np.pad(bins, ((0, k_bins - len(bins)), (0, 0)), mode="constant")
    return bins.reshape(-1, order="F")


def first_order_compensation(signals: np.ndarray, tau_s: float, dt_s: float) -> np.ndarray:
    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("signals must have shape (samples, channels)")
    if tau_s < 0 or dt_s <= 0:
        raise ValueError("tau_s must be non-negative and dt_s positive")
    if len(values) < 2:
        return values.copy()
    derivative = np.gradient(values, dt_s, axis=0)
    return values + tau_s * derivative


def estimate_tau_seconds(records: list, channel_index: int) -> float:
    if not records:
        raise ValueError("at least one training record is required")
    times: list[float] = []
    for record in records:
        values = np.asarray(record.signals, dtype=np.float64)
        if values.ndim != 2 or channel_index >= values.shape[1]:
            raise ValueError("invalid training signal shape")
        series = baseline_subtract(values)[:, channel_index]
        series = median_smooth(series[:, None])[:, 0]
        if len(series) < 2:
            continue
        start = float(np.mean(series[:10]))
        steady = float(np.mean(series[-max(1, len(series) // 5):]))
        target = start + 0.632 * (steady - start)
        if steady == start:
            continue
        candidates = np.flatnonzero(series >= target) if steady > start else np.flatnonzero(series <= target)
        if len(candidates):
            times.append(float(candidates[0]))
    if not times:
        return 0.0
    return float(np.median(times))
