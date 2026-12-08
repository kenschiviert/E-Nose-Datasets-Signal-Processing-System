import numpy as np
from scipy import signal

from enose_sps.dsp import (
    butterworth_filter,
    direct_convolution,
    dft,
    fft,
    fir_hamming_kernel,
    first_order_compensation,
    gaussian_kernel,
    median_filter,
    moving_average_kernel,
    rfft_magnitude,
    savitzky_golay,
    savitzky_golay_kernel,
    stft,
    welch_psd,
)


def test_direct_convolution_matches_numpy_modes() -> None:
    values = np.array([1.0, -2.0, 3.0, 0.5])
    kernel = np.array([0.2, 0.6, 0.2])
    for mode in ("full", "same", "valid"):
        np.testing.assert_allclose(direct_convolution(values, kernel, mode), np.convolve(values, kernel, mode))


def test_smoothing_kernels_and_filters_match_scipy() -> None:
    values = np.random.default_rng(42).normal(size=257)
    window_length = 9
    assert np.isclose(moving_average_kernel(5).sum(), 1)
    assert np.isclose(gaussian_kernel(window_length, 1.5).sum(), 1)
    filtered = median_filter(values, 5)
    np.testing.assert_allclose(filtered[2:-2], signal.medfilt(values, kernel_size=5)[2:-2], atol=1e-12)

    kernel = savitzky_golay_kernel(window_length, 3)
    assert np.isclose(kernel.sum(), 1)
    actual = savitzky_golay(values, window_length, 3)
    expected = signal.savgol_filter(values, window_length, 3, mode="interp")
    np.testing.assert_allclose(actual[4:-4], expected[4:-4], atol=1e-10)


def test_savitzky_golay_derivative_matches_scipy() -> None:
    values = np.linspace(0, 1, 101) ** 2
    window_length = 9
    actual = savitzky_golay(values, window_length, 2, deriv=1, delta=0.01)
    expected = signal.savgol_filter(values, window_length, 2, deriv=1, delta=0.01, mode="interp")
    np.testing.assert_allclose(actual[4:-4], expected[4:-4], atol=1e-10)


def test_dft_and_fft_match_numpy() -> None:
    values = np.random.default_rng(7).normal(size=(32, 3))
    np.testing.assert_allclose(dft(values), np.fft.fft(values, axis=0), atol=1e-10)
    np.testing.assert_allclose(fft(values), np.fft.fft(values, axis=0), atol=1e-12)


def test_spectrum_welch_and_stft_match_scipy() -> None:
    fs_hz = 10.0
    time = np.arange(1000) / fs_hz
    values = np.sin(2 * np.pi * time)
    frequencies, magnitude = rfft_magnitude(values, fs_hz)
    assert frequencies[np.argmax(magnitude)] == 1.0

    frequencies, power = welch_psd(values, fs_hz, 256, 128)
    expected_f, expected_power = signal.welch(values, fs=fs_hz, nperseg=256, noverlap=128)
    np.testing.assert_allclose(frequencies, expected_f)
    np.testing.assert_allclose(power, expected_power, rtol=1e-12, atol=1e-12)

    frequencies, times, spectrum = stft(values, fs_hz, 128, 64)
    expected_f, expected_t, expected_spectrum = signal.stft(
        values, fs=fs_hz, nperseg=128, noverlap=64, boundary=None
    )
    np.testing.assert_allclose(frequencies, expected_f)
    np.testing.assert_allclose(times, expected_t)
    np.testing.assert_allclose(spectrum, expected_spectrum, rtol=1e-12, atol=1e-12)


def test_filters_and_dynamic_compensation() -> None:
    fs_hz = 10.0
    values = np.random.default_rng(21).normal(size=300)
    numerator, denominator = signal.butter(4, 1.0, fs=fs_hz)
    np.testing.assert_allclose(butterworth_filter(values, fs_hz, 1.0), signal.lfilter(numerator, denominator, values))
    np.testing.assert_allclose(
        butterworth_filter(values, fs_hz, 1.0, zero_phase=True),
        signal.filtfilt(numerator, denominator, values),
    )

    tap_count = 9
    fir = fir_hamming_kernel(tap_count, 1.0, fs_hz)
    expected_fir = signal.firwin(tap_count, 1.0, fs=fs_hz, window="hamming")
    np.testing.assert_allclose(fir, expected_fir, atol=1e-12)
    ramp = np.arange(10, dtype=np.float64) * 2
    np.testing.assert_allclose(first_order_compensation(ramp, tau_s=3, dt_s=1), ramp + 6)