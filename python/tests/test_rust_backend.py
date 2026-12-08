import numpy as np
import pytest

from enose_sps import backend


@pytest.fixture(scope="module", autouse=True)
def rust_backend():
    backend.set_backend("rust")
    yield
    backend.set_backend("python")


def test_moving_average_matches_python() -> None:
    values = np.array([1.0, -2.0, 3.5, 7.0, 0.25])
    for length in (1, 2, 3, 4, 5):
        expected = backend.dsp.moving_average(values, length)
        actual = backend.moving_average(values, length)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_median_filter_matches_python() -> None:
    values = np.array([1.0, 100.0, 3.0, 4.0, -8.0, 6.0])
    for size in (1, 3, 5):
        expected = backend.dsp.median_filter(values, size)
        actual = backend.median_filter(values, size)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_gaussian_kernel_matches_python() -> None:
    for length, sigma in ((1, 1.0), (5, 1.5), (8, 0.75)):
        expected = backend.dsp.gaussian_kernel(length, sigma)
        actual = backend.gaussian_kernel(length, sigma)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_first_order_compensation_matches_python() -> None:
    values = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
    expected = backend.dsp.first_order_compensation(values, tau_s=3.0, dt_s=0.5)
    actual = backend.first_order_compensation(values, tau=3.0, dt=0.5)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
