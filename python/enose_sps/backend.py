from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Callable

import numpy as np

from . import dsp

_active_backend = "python"


def set_backend(name: str) -> str:
    global _active_backend
    name = name.lower()
    if name not in {"python", "rust"}:
        raise ValueError("backend must be 'python' or 'rust'")
    if name == "rust":
        get_rust_module()
    _active_backend = name
    return _active_backend


def get_backend() -> str:
    return _active_backend


def get_rust_module():
    try:
        import enose_dsp_rust
    except ImportError as exc:
        raise RuntimeError(
            "Rust backend is unavailable. Build it with: maturin develop --features extension-module"
        ) from exc
    return enose_dsp_rust


def _as_list(values: Sequence[float] | np.ndarray) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must contain only finite numbers")
    return array.tolist()


def moving_average(values: Sequence[float] | np.ndarray, length: int) -> np.ndarray:
    if _active_backend == "rust":
        result = get_rust_module().moving_average(_as_list(values), length)
        return np.asarray(result, dtype=np.float64)
    return dsp.moving_average(np.asarray(values), length)


def median_filter(values: Sequence[float] | np.ndarray, size: int = 3) -> np.ndarray:
    if _active_backend == "rust":
        result = get_rust_module().median_filter(_as_list(values), size)
        return np.asarray(result, dtype=np.float64)
    return dsp.median_filter(np.asarray(values), size)


def gaussian_kernel(length: int, sigma: float) -> np.ndarray:
    if _active_backend == "rust":
        result = get_rust_module().gaussian_kernel(length, sigma)
        return np.asarray(result, dtype=np.float64)
    return dsp.gaussian_kernel(length, sigma)


def first_order_compensation(
    values: Sequence[float] | np.ndarray,
    tau: float,
    dt: float,
) -> np.ndarray:
    if _active_backend == "rust":
        result = get_rust_module().first_order_compensation(_as_list(values), tau, dt)
        return np.asarray(result, dtype=np.float64)
    return dsp.first_order_compensation(np.asarray(values), tau, dt)


def auto_backend() -> str:
    preferred = os.environ.get("ENOSE_DSP_BACKEND", "python").lower()
    if preferred not in {"python", "rust"}:
        preferred = "python"
    if preferred == "rust":
        try:
            get_rust_module()
        except RuntimeError:
            preferred = "python"
    set_backend(preferred)
    return preferred


# Initialize from the environment, without making Python startup depend on the wheel.
active_backend = auto_backend()
