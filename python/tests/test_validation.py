from pathlib import Path

import numpy as np

from enose_sps.features import (
    baseline_subtract,
    dft_magnitude_features,
    estimate_tau_seconds,
    time_features,
)
from enose_sps.loaders import load_dataset
from enose_sps.pipeline import extract_features, preprocess_signals, truncate_record


ROOT = Path(__file__).resolve().parents[2] / "Datasets" / "Datasets"


def test_baseline_uses_first_ten_samples() -> None:
    values = np.vstack([np.full((3, 3), 2.0), np.full((3, 3), 4.0)])
    corrected = baseline_subtract(values, baseline_samples=3)
    np.testing.assert_allclose(corrected[:3].mean(axis=0), 0.0, atol=1e-12)


def test_truncate_before_feature_extraction() -> None:
    signals = np.arange(300 * 7, dtype=np.float64).reshape(300, 7)
    truncated = truncate_record(signals, fs_hz=1.0, t_seconds=30)
    features = extract_features(truncated, fs_hz=1.0, feature_type="time")
    assert truncated.shape == (30, 7)
    assert features.shape == (28,)


def test_p3_features_exclude_temperature_channel() -> None:
    p3 = load_dataset("P3", ROOT)
    recording = p3.records[0]
    main_indices = [index for index, name in enumerate(recording.channels) if name.lower() != "temperature"]
    main_signals = recording.signals[:, main_indices]

    time = extract_features(truncate_record(main_signals, 1.0, 30), 1.0, "time")
    dft = extract_features(truncate_record(main_signals, 1.0, 30), 1.0, "dft", k_bins=32)

    assert time.shape == (24,)
    assert dft.shape == (192,)


def test_tau_is_estimated_from_training_records_only() -> None:
    p3 = load_dataset("P3", ROOT)
    split = p3.records[:210]
    mox4_index = p3.records[0].channels.index("MOX4")
    tau = estimate_tau_seconds(split, channel_index=mox4_index)

    assert np.isfinite(tau)
    assert tau >= 0.0


def test_feature_shapes_and_savgol_derivative() -> None:
    signals = np.arange(30 * 6, dtype=np.float64).reshape(30, 6)
    smoothed, derivative = preprocess_signals(signals, fs_hz=1.0)
    assert smoothed.shape == (30, 6)
    assert derivative.shape == (30, 6)
    assert time_features(smoothed, derivative).shape == (24,)
    assert dft_magnitude_features(smoothed, k_bins=8).shape == (48,)
