from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from enose_sps.evaluate import evaluate_p3
from enose_sps.dsp import (
    butterworth_filter,
    filter_response,
    fir_hamming_kernel,
    median_filter,
    stft,
    welch_psd,
)
from enose_sps.features import baseline_subtract, savgol_smooth_and_derivative, estimate_tau_seconds
from enose_sps.loaders import load_dataset


def main() -> None:
    data_root = PROJECT_ROOT / "Datasets" / "Datasets"
    metrics = evaluate_p3(data_root)

    results_dir = PROJECT_ROOT / "results"
    p3_dir = results_dir / "data" / "P3"
    p3_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    accuracy_path = p3_dir / "accuracy.csv"
    fieldnames = [
        "T_seconds",
        "dynamic_compensation",
        "feature_type",
        "model",
        "mean_accuracy",
        "std_accuracy",
        "majority_mean_accuracy",
        "majority_std_accuracy",
        "fold_accuracies",
        "selected_params_folds",
    ]
    with accuracy_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics["results"]:
            writer.writerow({
                "T_seconds": row["T_seconds"],
                "dynamic_compensation": str(row["dynamic_compensation"]).lower(),
                "feature_type": row["feature_type"],
                "model": row["model"],
                "mean_accuracy": f"{row['mean_accuracy']:.12f}",
                "std_accuracy": f"{row['std_accuracy']:.12f}",
                "majority_mean_accuracy": f"{row['majority_mean_accuracy']:.12f}",
                "majority_std_accuracy": f"{row['majority_std_accuracy']:.12f}",
                "fold_accuracies": json.dumps(row["fold_accuracies"]),
                "selected_params_folds": json.dumps(row["selected_params_folds"]),
            })

    confusion_path = p3_dir / "confusion_matrices.csv"
    confusion_fields = [
        "T_seconds",
        "dynamic_compensation",
        "feature_type",
        "model",
        "true_label",
        "predicted_label",
        "count",
    ]
    with confusion_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=confusion_fields)
        writer.writeheader()
        for row in metrics["confusion_matrices"]:
            writer.writerow({
                "T_seconds": row["T_seconds"],
                "dynamic_compensation": str(row["dynamic_compensation"]).lower(),
                "feature_type": row["feature_type"],
                "model": row["model"],
                "true_label": row["true_label"],
                "predicted_label": row["predicted_label"],
                "count": row["count"],
            })

    records = load_dataset("P3", data_root).records
    mox1_index = records[0].channels.index("MOX1")
    mox4_index = records[0].channels.index("MOX4")

    raw_path = p3_dir / "raw_responses.csv"
    with raw_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "Explosives_MOX1", "No_explosives_MOX1"])
        explosive = next(record for record in records if record.label == "Explosives")
        no_explosive = next(record for record in records if record.label == "No_explosives")
        explosive_values = explosive.signals[:, mox1_index]
        no_explosive_values = no_explosive.signals[:, mox1_index]
        for index in range(max(len(explosive_values), len(no_explosive_values))):
            writer.writerow([
                index,
                explosive_values[index] if index < len(explosive_values) else "",
                no_explosive_values[index] if index < len(no_explosive_values) else "",
            ])

    sample = next(record for record in records if record.name == "sample_001")
    raw = sample.signals[:, mox1_index]
    baseline = baseline_subtract(raw[:, None])[:, 0]
    median = median_filter(baseline, 5)
    smoothed, _ = savgol_smooth_and_derivative(baseline[:, None], fs_hz=1.0)
    butter = butterworth_filter(baseline, fs_hz=1.0, cutoff_hz=0.03, order=4, zero_phase=False)
    butter_zero = butterworth_filter(baseline, fs_hz=1.0, cutoff_hz=0.03, order=4, zero_phase=True)

    filter_path = p3_dir / "filter_comparison.csv"
    with filter_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "measured", "baseline", "median", "savgol", "butterworth_causal", "butterworth_zero_phase"])
        for index, value in enumerate(raw):
            writer.writerow([index, value, baseline[index], median[index], smoothed[index, 0], butter[index], butter_zero[index]])

    numerator, denominator = np.asarray([1.0]), np.asarray([1.0])
    fir = fir_hamming_kernel(31, 0.03, 1.0)
    response_path = p3_dir / "filter_response.csv"
    with response_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frequency_hz", "magnitude_db", "group_delay_s"])
        frequencies = np.fft.rfftfreq(1024, d=1.0)
        fir_spectrum = np.abs(np.fft.rfft(fir, n=1024))
        fir_magnitude = 20.0 * np.log10(np.maximum(fir_spectrum, np.finfo(float).tiny))
        fir_delay = (len(fir) - 1) / 2.0
        for frequency, magnitude in zip(frequencies, fir_magnitude, strict=True):
            writer.writerow([f"{frequency:.12g}", f"{magnitude:.12f}", f"{fir_delay:.12f}"])

    tau_s = estimate_tau_seconds(records, mox4_index)
    compensated_path = p3_dir / "measured_vs_compensated.csv"
    measured_mox4 = baseline_subtract(sample.signals)[:, mox4_index]
    derivative = np.gradient(measured_mox4, 1.0)
    compensated_mox4 = measured_mox4 + tau_s * derivative
    with compensated_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "measured_mox4", "compensated_mox4", "tau_s"])
        for index, value in enumerate(measured_mox4):
            writer.writerow([index, f"{value:.12f}", f"{compensated_mox4[index]:.12f}", f"{tau_s:.12f}"])

    frequencies, measured_psd = welch_psd(baseline, fs_hz=1.0, segment_length=64)
    _, filtered_psd = welch_psd(butter_zero, fs_hz=1.0, segment_length=64)
    psd_path = p3_dir / "welch_psd.csv"
    with psd_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frequency_hz", "measured_psd", "filtered_psd"])
        for frequency, measured, filtered in zip(frequencies, measured_psd, filtered_psd, strict=True):
            writer.writerow([f"{frequency:.12f}", f"{measured:.12e}", f"{filtered:.12e}"])

    stft_frequencies, stft_times, stft_spectrum = stft(butter_zero, fs_hz=1.0, segment_length=64, overlap=32)
    stft_path = p3_dir / "stft.csv"
    with stft_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "frequency_hz", "magnitude"])
        for frequency_index, frequency in enumerate(stft_frequencies):
            for time_index, time_s in enumerate(stft_times):
                writer.writerow([f"{time_s:.12f}", f"{frequency:.12f}", f"{abs(stft_spectrum[frequency_index, time_index]):.12e}"])

    k_values: dict[int, list[float]] = {8: [], 16: [], 32: []}
    with accuracy_path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["feature_type"] != "dft":
                continue
            selected = json.loads(row["selected_params_folds"])
            for params in selected:
                if params.get("K") in k_values:
                    k_values[int(params["K"])].append(float(row["mean_accuracy"]))
    k_path = p3_dir / "k_accuracy.csv"
    with k_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["K", "mean_accuracy", "fold_count"])
        for k_bins, accuracies in k_values.items():
            mean_accuracy = float(np.mean(accuracies)) if accuracies else 0.0
            writer.writerow([k_bins, f"{mean_accuracy:.12f}", len(accuracies)])

    t_path = p3_dir / "t_accuracy.csv"
    with t_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["T_seconds", "dynamic_compensation", "feature_type", "model", "mean_accuracy", "std_accuracy"])
        with accuracy_path.open("r", encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                writer.writerow([
                    row["T_seconds"], row["dynamic_compensation"], row["feature_type"], row["model"],
                    row["mean_accuracy"], row["std_accuracy"],
                ])

    t_series_path = p3_dir / "t_accuracy_dft_knn_no_compensation.csv"
    with t_series_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["T_seconds", "mean_accuracy", "std_accuracy"])
        with t_path.open("r", encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                if row["feature_type"] == "dft" and row["model"] == "knn" and row["dynamic_compensation"] == "false":
                    writer.writerow([row["T_seconds"], row["mean_accuracy"], row["std_accuracy"]])

    confusion_matrix_path = p3_dir / "confusion_30_dft_knn.csv"
    label_index = {"No_explosives": 0, "Explosives": 1}
    with confusion_matrix_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["predicted_index", "true_index", "count"])
        with confusion_path.open("r", encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                if (row["T_seconds"] == "30" and row["dynamic_compensation"] == "false"
                        and row["feature_type"] == "dft" and row["model"] == "knn"):
                    writer.writerow([
                        label_index[row["predicted_label"]],
                        label_index[row["true_label"]],
                        row["count"],
                    ])

    print(f"Metrics: {metrics_path}")
    print(f"P3 accuracy: {accuracy_path}")
    print(f"P3 confusion matrices: {confusion_path}")
    print(f"P3 exploratory tau (full P3): {tau_s:.12f} s")


if __name__ == "__main__":
    main()
