from __future__ import annotations

import math

import numpy as np
from scipy import signal


def direct_convolution(values: np.ndarray, kernel: np.ndarray, mode: str = "full") -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if values.ndim != 1 or kernel.ndim != 1:
        raise ValueError("direct_convolution accepts one-dimensional arrays")
    if mode not in {"full", "same", "valid"}:
        raise ValueError("mode must be 'full', 'same', or 'valid'")
    full = np.zeros(len(values) + len(kernel) - 1, dtype=np.float64)
    for index, value in enumerate(values):
        full[index:index + len(kernel)] += value * kernel
    if mode == "full":
        return full
    if mode == "same":
        start = (len(kernel) - 1) // 2
        return full[start:start + len(values)]
    if len(values) < len(kernel):
        return np.empty(0, dtype=np.float64)
    start = min(len(values), len(kernel)) - 1
    length = max(len(values), len(kernel)) - min(len(values), len(kernel)) + 1
    return full[start:start + length]


def moving_average_kernel(length: int) -> np.ndarray:
    if length < 1:
        raise ValueError("length must be positive")
    return np.full(length, 1.0 / length, dtype=np.float64)


def moving_average(values: np.ndarray, length: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if length < 1:
        raise ValueError("length must be positive")
    if len(values) == 0:
        return np.empty(0, dtype=np.float64)
    half = length // 2
    padded = np.pad(values, (half, length - half - 1), mode="edge")
    return np.convolve(padded, moving_average_kernel(length), mode="valid")


def gaussian_kernel(length: int, sigma: float) -> np.ndarray:
    if length < 1 or sigma <= 0:
        raise ValueError("length and sigma must be positive")
    positions = np.arange(length, dtype=np.float64) - (length - 1) / 2
    kernel = np.exp(-0.5 * (positions / sigma) ** 2)
    return kernel / kernel.sum()


def savitzky_golay_kernel(
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
) -> np.ndarray:
    if window_length % 2 != 1 or window_length < 1:
        raise ValueError("window_length must be a positive odd integer")
    if polyorder >= window_length or polyorder < 0 or deriv > polyorder or deriv < 0:
        raise ValueError("require 0 <= deriv <= polyorder < window_length")
    if delta <= 0:
        raise ValueError("delta must be positive")
    half = window_length // 2
    positions = np.arange(-half, half + 1, dtype=np.float64)
    design = np.vander(positions, N=polyorder + 1, increasing=True)
    coefficients = np.linalg.pinv(design)[deriv]
    return coefficients * math.factorial(deriv) / delta**deriv


def savitzky_golay(
    values: np.ndarray,
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < window_length:
        raise ValueError("values must be one-dimensional and at least window_length long")
    kernel = savitzky_golay_kernel(window_length, polyorder, deriv, delta)
    half = window_length // 2
    padded = np.pad(values, (half, half), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window_length)
    return windows @ kernel


def median_filter(values: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or kernel_size < 1 or kernel_size % 2 != 1:
        raise ValueError("values must be one-dimensional and kernel_size must be positive and odd")
    half = kernel_size // 2
    padded = np.pad(values, (half, half), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, kernel_size), axis=1)


def dft(values: np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.asarray(values, dtype=np.complex128)
    moved = np.moveaxis(values, axis, 0)
    length = moved.shape[0]
    indices = np.arange(length)
    matrix = np.exp(-2j * np.pi * np.outer(indices, indices) / length)
    transformed = np.tensordot(matrix, moved, axes=(1, 0))
    return np.moveaxis(transformed, 0, axis)


def fft(values: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.fft.fft(np.asarray(values), axis=axis)


def rfft_magnitude(values: np.ndarray, fs_hz: float, window: str = "hann") -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or fs_hz <= 0:
        raise ValueError("values must be one-dimensional with at least two samples and positive fs_hz")
    window_values = _window(window, len(values))
    transformed = np.fft.rfft((values - values.mean()) * window_values)
    magnitude = np.abs(transformed) / window_values.sum()
    if len(values) % 2 == 0:
        magnitude[1:-1] *= 2
    else:
        magnitude[1:] *= 2
    return np.fft.rfftfreq(len(values), d=1.0 / fs_hz), magnitude


def welch_psd(
    values: np.ndarray,
    fs_hz: float,
    segment_length: int,
    overlap: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or fs_hz <= 0:
        raise ValueError("values must be one-dimensional and fs_hz must be positive")
    if segment_length < 2 or segment_length > len(values):
        raise ValueError("segment_length must be between 2 and the signal length")
    overlap = segment_length // 2 if overlap is None else overlap
    if overlap < 0 or overlap >= segment_length:
        raise ValueError("overlap must be in [0, segment_length)")
    window = _periodic_hann(segment_length)
    scale = fs_hz * np.sum(window**2)
    step = segment_length - overlap
    starts = range(0, len(values) - segment_length + 1, step)
    periodograms = []
    for start in starts:
        segment = values[start:start + segment_length]
        transformed = np.fft.rfft((segment - segment.mean()) * window)
        power = np.abs(transformed) ** 2 / scale
        if segment_length % 2 == 0:
            power[1:-1] *= 2
        else:
            power[1:] *= 2
        periodograms.append(power)
    frequencies = np.fft.rfftfreq(segment_length, d=1.0 / fs_hz)
    return frequencies, np.mean(periodograms, axis=0)


def stft(
    values: np.ndarray,
    fs_hz: float,
    segment_length: int,
    overlap: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or fs_hz <= 0:
        raise ValueError("values must be one-dimensional and fs_hz must be positive")
    if segment_length < 2 or segment_length > len(values):
        raise ValueError("segment_length must be between 2 and the signal length")
    overlap = segment_length // 2 if overlap is None else overlap
    if overlap < 0 or overlap >= segment_length:
        raise ValueError("overlap must be in [0, segment_length)")
    step = segment_length - overlap
    window = _periodic_hann(segment_length)
    padded = np.pad(values, (0, segment_length - 1), mode="constant")
    starts = np.arange(0, len(values) - overlap + 1, step)
    frames = np.asarray([padded[start:start + segment_length] for start in starts])
    spectrum = np.fft.rfft(frames * window, axis=1).T / window.sum()
    times = (starts + segment_length / 2) / fs_hz
    return np.fft.rfftfreq(segment_length, d=1.0 / fs_hz), times, spectrum


def butterworth_filter(
    values: np.ndarray,
    fs_hz: float,
    cutoff_hz: float,
    order: int = 4,
    zero_phase: bool = False,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or fs_hz <= 0 or not 0 < cutoff_hz < fs_hz / 2:
        raise ValueError("require a one-dimensional signal and 0 < cutoff_hz < Nyquist")
    if order < 1:
        raise ValueError("order must be positive")
    numerator, denominator = signal.butter(order, cutoff_hz, fs=fs_hz)
    return signal.filtfilt(numerator, denominator, values) if zero_phase else signal.lfilter(numerator, denominator, values)


def fir_hamming_kernel(tap_count: int, cutoff_hz: float, fs_hz: float) -> np.ndarray:
    if tap_count < 3 or tap_count % 2 != 1 or fs_hz <= 0 or not 0 < cutoff_hz < fs_hz / 2:
        raise ValueError("tap_count must be odd and cutoff_hz must lie below Nyquist")
    normalized_cutoff = cutoff_hz / fs_hz
    positions = np.arange(tap_count, dtype=np.float64) - (tap_count - 1) / 2
    kernel = 2 * normalized_cutoff * np.sinc(2 * normalized_cutoff * positions)
    kernel *= np.hamming(tap_count)
    return kernel / kernel.sum()


def filter_response(
    numerator: np.ndarray,
    denominator: np.ndarray,
    fs_hz: float,
    points: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if fs_hz <= 0 or points < 2:
        raise ValueError("fs_hz must be positive and points must be at least 2")
    frequencies, response = signal.freqz(numerator, denominator, worN=points, fs=fs_hz)
    with np.errstate(divide="ignore"):
        magnitude_db = 20 * np.log10(np.maximum(np.abs(response), np.finfo(float).tiny))
    _, delay_samples = signal.group_delay((numerator, denominator), w=2 * np.pi * frequencies / fs_hz)
    return frequencies, magnitude_db, delay_samples / fs_hz


def first_order_compensation(values: np.ndarray, tau_s: float, dt_s: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or tau_s < 0 or dt_s <= 0:
        raise ValueError("require at least two samples, tau_s >= 0, and dt_s > 0")
    derivative = np.gradient(values, dt_s)
    return values + tau_s * derivative


def _window(name: str, length: int) -> np.ndarray:
    if name == "hann":
        return np.hanning(length)
    if name == "hamming":
        return np.hamming(length)
    if name == "rectangular":
        return np.ones(length, dtype=np.float64)
    raise ValueError("window must be 'hann', 'hamming', or 'rectangular'")


def _periodic_hann(length: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / length)