from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import estimate_tau_seconds
from .loaders import load_dataset
from .pipeline import extract_features, truncate_record

SEED = 42
OBSERVATION_TIMES = (10, 20, 30, 60, 120, 300)
DFT_K_CANDIDATES = (8, 16, 32)
KNN_K_CANDIDATES = (3, 5, 7)


def _main_signals(recording) -> np.ndarray:
    channels = [index for index, name in enumerate(recording.channels) if name.lower() != "temperature"]
    if not channels:
        raise ValueError("P3 has no non-temperature channels")
    return np.asarray(recording.signals, dtype=np.float64)[:, channels]


def _channel_names(recording) -> tuple[str, ...]:
    return tuple(name for name in recording.channels if name.lower() != "temperature")


def _feature_matrix(records: list, indices: np.ndarray, t_seconds: int, feature_type: str, k_bins: int | None, tau_s: float, cache: dict | None = None) -> np.ndarray:
    key = (tuple(int(index) for index in indices), t_seconds, feature_type, k_bins, round(tau_s, 12))
    if cache is not None and key in cache:
        return cache[key]
    rows = []
    for index in indices:
        recording = records[int(index)]
        fs_hz = float(recording.fs_hz or 1.0)
        signals = truncate_record(_main_signals(recording), fs_hz=fs_hz, t_seconds=t_seconds)
        rows.append(extract_features(signals, fs_hz=fs_hz, feature_type=feature_type, k_bins=k_bins, tau_s=tau_s))
    matrix = np.asarray(rows, dtype=np.float64)
    if cache is not None:
        cache[key] = matrix
    return matrix


def _inner_knn(x_train: np.ndarray, y_train: np.ndarray) -> tuple[int, list[float]]:
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipeline, {"knn__n_neighbors": list(KNN_K_CANDIDATES)}, cv=inner_cv, scoring="accuracy")
    search.fit(x_train, y_train)
    return int(search.best_params_["knn__n_neighbors"]), search.cv_results_["mean_test_score"].tolist()


def _knn_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, k: int) -> np.ndarray:
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])
    pipeline.fit(x_train, y_train)
    return pipeline.predict(x_test)


def _lda_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])
    pipeline.fit(x_train, y_train)
    return pipeline.predict(x_test)


def evaluate_p3(data_root: Path) -> dict:
    result = load_dataset("P3", data_root)
    records = result.records
    labels = np.asarray([record.label for record in records])
    indices = np.arange(len(records))
    classes = sorted(set(labels.tolist()))
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    feature_cache: dict = {}

    rows: list[dict] = []
    confusion_rows: list[dict] = []

    for t_seconds in OBSERVATION_TIMES:
        for compensation in (False, True):
            for feature_type in ("time", "dft"):
                for model_name in ("knn", "lda"):
                    fold_accuracies: list[float] = []
                    majority_accuracies: list[float] = []
                    selected_params: list[dict] = []
                    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
                    class_to_index = {label: index for index, label in enumerate(classes)}

                    for train_indices, test_indices in outer_cv.split(indices, labels):
                        tau_s = 0.0
                        if compensation:
                            train_records = [records[int(index)] for index in train_indices]
                            mox4_index = records[0].channels.index("MOX4")
                            tau_s = estimate_tau_seconds(train_records, channel_index=mox4_index)

                        if feature_type == "time":
                            x_train = _feature_matrix(records, train_indices, t_seconds, "time", None, tau_s, feature_cache)
                            x_test = _feature_matrix(records, test_indices, t_seconds, "time", None, tau_s, feature_cache)
                            selected_k = 5
                            if model_name == "knn":
                                selected_k, _ = _inner_knn(x_train, labels[train_indices])
                                predictions = _knn_predict(x_train, labels[train_indices], x_test, selected_k)
                                selected_params.append({"k": selected_k, "K": None})
                            else:
                                predictions = _lda_predict(x_train, labels[train_indices], x_test)
                                selected_params.append({"k": None, "K": None})
                        else:
                            best_score = -np.inf
                            best_k = DFT_K_CANDIDATES[0]
                            best_neighbor_k = 5
                            best_predictions = None
                            for k_bins in DFT_K_CANDIDATES:
                                x_candidate_train = _feature_matrix(records, train_indices, t_seconds, "dft", k_bins, tau_s, feature_cache)
                                x_candidate_test = _feature_matrix(records, test_indices, t_seconds, "dft", k_bins, tau_s, feature_cache)
                                if model_name == "knn":
                                    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
                                    pipeline = Pipeline([
                                        ("scale", StandardScaler()),
                                        ("knn", KNeighborsClassifier()),
                                    ])
                                    search = GridSearchCV(pipeline, {"knn__n_neighbors": list(KNN_K_CANDIDATES)}, cv=inner_cv, scoring="accuracy")
                                    search.fit(x_candidate_train, labels[train_indices])
                                    candidate_score = float(search.best_score_)
                                    candidate_k = int(search.best_params_["knn__n_neighbors"])
                                    if candidate_score > best_score:
                                        best_score = candidate_score
                                        best_k = k_bins
                                        best_neighbor_k = candidate_k
                                        pipeline.fit(x_candidate_train, labels[train_indices])
                                        best_predictions = pipeline.predict(x_candidate_test)
                                else:
                                    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
                                    lda_pipeline = Pipeline([
                                        ("scale", StandardScaler()),
                                        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                                    ])
                                    candidate_score = float(cross_val_score(lda_pipeline, x_candidate_train, labels[train_indices], cv=inner_cv, scoring="accuracy").mean())
                                    if candidate_score > best_score:
                                        best_score = candidate_score
                                        best_k = k_bins
                                        lda_pipeline.fit(x_candidate_train, labels[train_indices])
                                        best_predictions = lda_pipeline.predict(x_candidate_test)
                            if best_predictions is None:
                                raise RuntimeError("no model predictions generated")
                            predictions = best_predictions
                            selected_params.append({"k": best_neighbor_k if model_name == "knn" else None, "K": best_k})

                        y_test = labels[test_indices]
                        fold_accuracies.append(float(accuracy_score(y_test, predictions)))
                        counts = Counter(labels[train_indices].tolist())
                        majority = max(counts, key=counts.get)
                        majority_predictions = np.full(len(y_test), majority, dtype=labels.dtype)
                        majority_accuracies.append(float(accuracy_score(y_test, majority_predictions)))
                        matrix = confusion_matrix(y_test, predictions, labels=classes)
                        confusion += matrix

                        for true_label, predicted_label in zip(y_test, predictions, strict=True):
                            key = (str(true_label), str(predicted_label))
                            _ = key

                    mean_accuracy = float(np.mean(fold_accuracies))
                    std_accuracy = float(np.std(fold_accuracies, ddof=1)) if len(fold_accuracies) > 1 else 0.0
                    majority_mean = float(np.mean(majority_accuracies))
                    majority_std = float(np.std(majority_accuracies, ddof=1)) if len(majority_accuracies) > 1 else 0.0
                    rows.append({
                        "dataset": "P3",
                        "T_seconds": t_seconds,
                        "dynamic_compensation": compensation,
                        "feature_type": feature_type,
                        "model": model_name,
                        "mean_accuracy": mean_accuracy,
                        "std_accuracy": std_accuracy,
                        "fold_accuracies": fold_accuracies,
                        "majority_mean_accuracy": majority_mean,
                        "majority_std_accuracy": majority_std,
                        "selected_params_folds": selected_params,
                    })

                    for row_index, true_label in enumerate(classes):
                        for column_index, predicted_label in enumerate(classes):
                            confusion_rows.append({
                                "dataset": "P3",
                                "T_seconds": t_seconds,
                                "dynamic_compensation": compensation,
                                "feature_type": feature_type,
                                "model": model_name,
                                "true_label": true_label,
                                "predicted_label": predicted_label,
                                "count": int(confusion[row_index, column_index]),
                            })

    class_counts = dict(sorted(Counter(labels.tolist()).items()))
    return {
        "dataset": "P3",
        "seed": SEED,
        "outer_folds": 5,
        "inner_folds": 3,
        "observation_times_seconds": list(OBSERVATION_TIMES),
        "temperature_channel_excluded": True,
        "class_counts": class_counts,
        "preprocessing": {
            "baseline_samples": 10,
            "median_kernel": 5,
            "savgol_window": 5,
            "savgol_polyorder": 2,
            "dynamic_compensation": "first-order x + tau dx/dt",
        },
        "feature_types": {
            "time": "peak, area, max_slope, steady_state per non-temperature channel",
            "dft": "magnitude of DFT bins selected by inner 3-fold CV",
        },
        "models": {
            "knn": {"candidate_k": list(KNN_K_CANDIDATES), "main_k": 5},
            "lda": {"solver": "lsqr", "shrinkage": "auto"},
        },
        "results": rows,
        "confusion_matrices": confusion_rows,
    }
