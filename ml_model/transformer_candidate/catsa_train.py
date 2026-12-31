"""Research-only CATSA Transformer experiment with participant-held-out evaluation.

The target is a protocol label: baseline/resting block (0) versus a
stress-inducing cognitive-task block (1). It is not a momentary self-report
or a clinical stress label. Task names, timestamps and participant IDs are
metadata only and are never model inputs.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .model import SmallTransformerEncoder


DATASET_TITLE = "CATSA: A Wrist-Worn Wearable Dataset for Stress Analysis"
DATASET_DOI = "10.6084/m9.figshare.28690988"
DATASET_VERSION = "2"
DATASET_LICENSE = "CC BY 4.0"
EXPECTED_RATES = {"bvp": 64.0, "acc": 32.0, "eda": 4.0, "temp": 4.0, "hr": 1.0}
EXPECTED_CONDITIONS = {"baseline", "stroop", "logic", "sudoku", "nback"}
STRESS_CONDITIONS = EXPECTED_CONDITIONS - {"baseline"}
WINDOW_SECONDS = 60.0
WINDOW_STEP_SECONDS = 15.0
SEQUENCE_LENGTH = 4

CONFIGS = [
    {"name": "small", "d_model": 16, "n_heads": 2, "n_layers": 1, "feedforward_dim": 32, "dropout": 0.20},
    {"name": "medium", "d_model": 32, "n_heads": 4, "n_layers": 1, "feedforward_dim": 64, "dropout": 0.20},
]


def _number(row: list[str]) -> list[float] | None:
    try:
        vals = [float(cell.strip()) for cell in row if cell.strip() != ""]
    except (ValueError, TypeError):
        return None
    return vals if vals else None


def _safe_moments(values: np.ndarray) -> tuple[float, float]:
    """Return bias-corrected skew and Fisher kurtosis without cancellation warnings.

    Nearly constant sensor channels carry no reliable shape information; their
    standardized moments are reported as zero rather than emitting unstable
    infinities/NaNs from floating-point cancellation.
    """
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(x.size)
    if n < 3:
        return 0.0, 0.0
    mean = float(np.mean(x))
    std = float(np.std(x))
    if not np.isfinite(std) or std <= 1e-10 * max(1.0, abs(mean)):
        return 0.0, 0.0
    z = (x - mean) / std
    skew_value = float((np.sqrt(n * (n - 1)) / (n - 2)) * np.mean(z ** 3))
    if n < 4:
        kurtosis_value = 0.0
    else:
        b2 = float(np.mean(z ** 4))
        kurtosis_value = float(
            ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * b2 - 3 * (n - 1))
        )
    if not np.isfinite(skew_value):
        skew_value = 0.0
    if not np.isfinite(kurtosis_value):
        kurtosis_value = 0.0
    return skew_value, kurtosis_value


def read_e4_csv(archive: zipfile.ZipFile, member: zipfile.ZipInfo, channel: str) -> dict[str, Any]:
    """Read standard Empatica E4 CSV (start epoch, sample rate, then samples).

    Headerless numeric-only exports are also accepted, using the published
    channel sample rate and a common zero start. Unsupported shapes fail closed.
    """
    import io

    text = archive.read(member).decode("utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise ValueError(f"Empty signal file: {member.filename}")

    start_epoch = 0.0
    sample_rate = EXPECTED_RATES[channel]
    first = _number(rows[0]) if rows else None
    second = _number(rows[1]) if len(rows) > 1 else None
    offset = 0
    if first is not None and len(first) == 1 and second is not None and len(second) == 1:
        possible_rate = second[0]
        if 0.05 <= possible_rate <= 512:
            start_epoch = first[0]
            sample_rate = possible_rate
            offset = 2

    data_rows: list[list[float]] = []
    for row in rows[offset:]:
        values = _number(row)
        if values is None:
            continue
        data_rows.append(values)

    if not data_rows:
        raise ValueError(f"No numeric samples in {member.filename}")
    widths = {len(row) for row in data_rows}
    if len(widths) != 1:
        raise ValueError(f"Inconsistent columns in {member.filename}: {sorted(widths)}")
    data = np.asarray(data_rows, dtype=np.float64)
    expected_width = 3 if channel == "acc" else 1
    if data.shape[1] != expected_width:
        raise ValueError(
            f"{member.filename}: expected {expected_width} column(s) for {channel}, got {data.shape[1]}"
        )
    if not (0.05 <= sample_rate <= 512):
        raise ValueError(f"Invalid sample rate {sample_rate} in {member.filename}")
    finite_rows = np.isfinite(data).all(axis=1)
    if finite_rows.mean() < 0.95:
        raise ValueError(f"Less than 95% finite data in {member.filename}")
    return {
        "data": data,
        "start": float(start_epoch),
        "rate": float(sample_rate),
        "path": member.filename,
        "finite_fraction": float(finite_rows.mean()),
    }


def _signal_stats(prefix: str, values: np.ndarray, sample_rate: float) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size < max(10, int(sample_rate * 10)):
        raise ValueError(f"Insufficient finite samples for {prefix}")
    dx = np.diff(x)
    t = np.arange(x.size, dtype=np.float64) / sample_rate
    slope = float(np.polyfit(t, x, 1)[0]) if x.size > 1 else 0.0
    skew_value, kurtosis_value = _safe_moments(x)
    result = {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(np.std(x)),
        f"{prefix}_median": float(np.median(x)),
        f"{prefix}_min": float(np.min(x)),
        f"{prefix}_max": float(np.max(x)),
        f"{prefix}_range": float(np.ptp(x)),
        f"{prefix}_rms": float(np.sqrt(np.mean(np.square(x)))),
        f"{prefix}_skew": skew_value,
        f"{prefix}_kurtosis": kurtosis_value,
        f"{prefix}_slope_per_sec": slope,
        f"{prefix}_diff_mean": float(np.mean(dx)) if dx.size else 0.0,
        f"{prefix}_diff_std": float(np.std(dx)) if dx.size else 0.0,
    }
    return {key: value if np.isfinite(value) else 0.0 for key, value in result.items()}


def extract_window_features(signals: dict[str, dict[str, Any]], absolute_start: float) -> dict[str, float]:
    features: dict[str, float] = {}
    absolute_end = absolute_start + WINDOW_SECONDS
    channel_windows: dict[str, np.ndarray] = {}

    for channel, signal in signals.items():
        fs = signal["rate"]
        start = int(math.floor((absolute_start - signal["start"]) * fs))
        stop = int(math.ceil((absolute_end - signal["start"]) * fs))
        start = max(0, start)
        stop = min(len(signal["data"]), stop)
        segment = signal["data"][start:stop]
        expected = int(WINDOW_SECONDS * fs)
        if len(segment) < int(expected * 0.95):
            raise ValueError(f"{channel} window has only {len(segment)}/{expected} samples")
        channel_windows[channel] = segment

    bvp = channel_windows["bvp"][:, 0]
    features.update(_signal_stats("bvp", bvp, signals["bvp"]["rate"]))
    freq, power = welch(bvp, fs=signals["bvp"]["rate"], nperseg=min(len(bvp), 1024))
    for name, low, high in (("0p5_2", 0.5, 2.0), ("2_4", 2.0, 4.0), ("4_8", 4.0, 8.0)):
        mask = (freq >= low) & (freq < high)
        band_power = float(np.trapezoid(power[mask], freq[mask])) if mask.sum() >= 2 else 0.0
        features[f"bvp_psd_power_{name}_hz"] = band_power if np.isfinite(band_power) else 0.0

    eda = channel_windows["eda"][:, 0]
    temp = channel_windows["temp"][:, 0]
    hr = channel_windows["hr"][:, 0]
    features.update(_signal_stats("eda", eda, signals["eda"]["rate"]))
    features.update(_signal_stats("temp", temp, signals["temp"]["rate"]))
    features.update(_signal_stats("hr", hr, signals["hr"]["rate"]))

    acc = channel_windows["acc"]
    for index, axis in enumerate(("x", "y", "z")):
        features.update(_signal_stats(f"acc_{axis}", acc[:, index], signals["acc"]["rate"]))
    magnitude = np.sqrt(np.sum(np.square(acc), axis=1))
    features.update(_signal_stats("acc_magnitude", magnitude, signals["acc"]["rate"]))

    if not features or not np.isfinite(np.asarray(list(features.values()), dtype=float)).all():
        raise ValueError("Extracted feature vector contains non-finite values")
    return features


def load_catsa_sequences(dataset_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any], list[str]]:
    """Load CATSA folders and create within-condition, participant-safe sequences."""
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    required_files = set(EXPECTED_RATES)
    folder_files: dict[str, dict[str, zipfile.ZipInfo]] = defaultdict(dict)
    skipped: list[dict[str, str]] = []
    archive_path = dataset_root if dataset_root.is_file() else None

    def index_archive(archive):
        indexed = defaultdict(dict)
        nested_archives = []
        for member in archive.infolist():
            if member.is_dir():
                continue
            name = PurePosixPath(member.filename)
            if name.suffix.lower() == ".zip":
                nested_archives.append(member)
                continue
            channel = name.name.lower().removesuffix(".csv")
            if channel in required_files:
                indexed[str(name.parent)][channel] = member
        return indexed, nested_archives

    if archive_path is not None and archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path) as archive:
            folder_files, nested_archives = index_archive(archive)
            if folder_files:
                return _sequences_from_archive(archive, folder_files, skipped)
            # Figshare's article download is a wrapper ZIP containing the
            # actual CATSA.zip dataset and a participant metadata CSV.
            if nested_archives:
                with zipfile.ZipFile(io.BytesIO(archive.read(nested_archives[0]))) as inner:
                    inner_files, deeper_archives = index_archive(inner)
                    if inner_files:
                        return _sequences_from_archive(inner, inner_files, skipped)
                    if deeper_archives:
                        with zipfile.ZipFile(io.BytesIO(inner.read(deeper_archives[0]))) as deepest:
                            deepest_files, _ = index_archive(deepest)
                            if deepest_files:
                                return _sequences_from_archive(deepest, deepest_files, skipped)
            raise RuntimeError(
                "ZIP archive contains no recognized BVP/ACC/EDA/TEMP/HR CSV files. "
                f"Top-level entries: {[item.filename for item in archive.infolist()[:20]]}"
            )

    zip_candidates = list(dataset_root.rglob("*.zip"))
    if len(zip_candidates) == 1:
        return load_catsa_sequences(zip_candidates[0])

    # Extracted dataset support.
    for path in dataset_root.rglob("*.csv"):
        channel = path.stem.lower()
        if channel in required_files:
            folder_files[str(path.parent)][channel] = path
    return _sequences_from_extracted(dataset_root, folder_files, skipped)


def _sequences_from_archive(archive, folder_files, skipped):
    return _build_sequences(folder_files, skipped, lambda member, channel: read_e4_csv(archive, member, channel))


def _read_extracted(path: Path, channel: str) -> dict[str, Any]:
    class LocalArchive:
        @staticmethod
        def read(member):
            return member.read_bytes()
    class Member:
        def __init__(self, p):
            self.filename = str(p)
            self._path = p
        def read(self):
            return self._path.read_bytes()
    # Reuse the parser with a minimal archive adapter.
    adapter = LocalArchive()
    original_read = adapter.read
    adapter.read = lambda member: member.read()
    return read_e4_csv(adapter, Member(path), channel)


def _sequences_from_extracted(root, folder_files, skipped):
    return _build_sequences(folder_files, skipped, lambda path, channel: _read_extracted(path, channel))


def _build_sequences(folder_files, skipped, reader):
    xs: list[np.ndarray] = []
    ys: list[int] = []
    groups: list[str] = []
    conditions: list[str] = []
    starts: list[float] = []
    feature_names: list[str] | None = None
    segment_counts: Counter[str] = Counter()
    window_counts: Counter[str] = Counter()

    for folder, members in sorted(folder_files.items()):
        folder_path = PurePosixPath(folder)
        condition = folder_path.name.lower()
        if condition not in EXPECTED_CONDITIONS:
            continue
        participant = folder_path.parent.name
        missing = sorted(required for required in EXPECTED_RATES if required not in members)
        if missing:
            skipped.append({"folder": folder, "reason": f"missing channels: {missing}"})
            continue
        try:
            signals = {name: reader(members[name], name) for name in EXPECTED_RATES}
            common_start = max(item["start"] for item in signals.values())
            common_end = min(
                item["start"] + (len(item["data"]) - 1) / item["rate"]
                for item in signals.values()
            )
            duration = common_end - common_start
            if duration < 105:
                raise ValueError(f"aligned recording is too short ({duration:.1f}s)")
            window_starts = np.arange(
                0.0, duration - WINDOW_SECONDS + 1e-8, WINDOW_STEP_SECONDS, dtype=float
            )
            features_for_segment: list[dict[str, float]] = []
            valid_starts: list[float] = []
            for relative_start in window_starts:
                try:
                    row = extract_window_features(signals, common_start + float(relative_start))
                except ValueError:
                    continue
                if feature_names is None:
                    feature_names = list(row.keys())
                elif list(row.keys()) != feature_names:
                    raise ValueError("Feature ordering changed within the dataset")
                features_for_segment.append(row)
                valid_starts.append(float(relative_start))
            if len(features_for_segment) < SEQUENCE_LENGTH:
                raise ValueError("fewer than four valid 60-second windows")
            matrix = np.asarray(
                [[row[name] for name in feature_names] for row in features_for_segment],
                dtype=np.float32,
            )
            for index in range(len(matrix) - SEQUENCE_LENGTH + 1):
                seq_times = np.asarray(valid_starts[index:index + SEQUENCE_LENGTH])
                if not np.allclose(np.diff(seq_times), WINDOW_STEP_SECONDS, atol=1e-6, rtol=0):
                    continue
                xs.append(matrix[index:index + SEQUENCE_LENGTH])
                ys.append(0 if condition == "baseline" else 1)
                groups.append(participant)
                conditions.append(condition)
                starts.append(float(seq_times[0]))
            segment_counts[f"{participant}:{condition}"] += 1
            window_counts[condition] += len(features_for_segment)
        except Exception as error:
            skipped.append({"folder": folder, "reason": f"{type(error).__name__}: {error}"})

    if not xs or feature_names is None:
        raise RuntimeError(
            "No complete CATSA sequences were built. Check the archive layout and E4 CSV format. "
            f"First skipped entries: {skipped[:5]}"
        )
    X = np.stack(xs).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    groups_array = np.asarray(groups, dtype=str)
    conditions_array = np.asarray(conditions, dtype=str)
    starts_array = np.asarray(starts, dtype=np.float64)
    participants = sorted(np.unique(groups_array).tolist())
    if len(participants) < 10:
        raise RuntimeError(f"Expected a participant-diverse dataset; only {len(participants)} participants loaded")
    if set(np.unique(y)) != {0, 1}:
        raise RuntimeError("Both baseline and stress-task labels are required")
    report = {
        "dataset": DATASET_TITLE,
        "doi": DATASET_DOI,
        "version": DATASET_VERSION,
        "license": DATASET_LICENSE,
        "label_semantics": "baseline/rest=0; stress-inducing cognitive-task phase=1; not a momentary self-report",
        "participants_loaded": len(participants),
        "participant_ids": participants,
        "condition_sequence_counts": dict(Counter(conditions_array.tolist())),
        "class_counts": {"baseline": int((y == 0).sum()), "task_phase": int((y == 1).sum())},
        "window_seconds": WINDOW_SECONDS,
        "window_step_seconds": WINDOW_STEP_SECONDS,
        "sequence_length": SEQUENCE_LENGTH,
        "sequence_span_seconds": WINDOW_SECONDS + (SEQUENCE_LENGTH - 1) * WINDOW_STEP_SECONDS,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "segments_loaded": len(segment_counts),
        "windows_by_condition": dict(window_counts),
        "skipped_folders": skipped,
        "task_folder_is_metadata_only": True,
        "participant_id_is_group_only": True,
        "timestamps_are_not_model_features": True,
    }
    return X, y, groups_array, conditions_array, starts_array, report, feature_names


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _metric_dict(y_true: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    prediction = (probability >= 0.5).astype(np.int64)
    auc = float(roc_auc_score(y_true, probability)) if np.unique(y_true).size == 2 else None
    return {
        "n_sequences": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "stress_precision": float(precision_score(y_true, prediction, zero_division=0)),
        "stress_recall": float(recall_score(y_true, prediction, zero_division=0)),
        "stress_f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": auc,
        "mcc": float(matthews_corrcoef(y_true, prediction)),
        "confusion_matrix_labels_0_1": confusion_matrix(y_true, prediction, labels=[0, 1]).tolist(),
    }


def _make_transformer(n_features: int, config: dict[str, Any]):
    return SmallTransformerEncoder(
        n_features=n_features,
        sequence_length=SEQUENCE_LENGTH,
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        feedforward_dim=config["feedforward_dim"],
        dropout=config["dropout"],
    )


def fit_transformer(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: dict[str, Any],
    seed: int,
    max_epochs: int,
    patience: int | None,
    X_validation: np.ndarray | None = None,
    y_validation: np.ndarray | None = None,
):
    set_seed(seed)
    n_features = X_train.shape[-1]
    scaler = StandardScaler().fit(X_train.reshape(-1, n_features))
    train_scaled = scaler.transform(X_train.reshape(-1, n_features)).reshape(X_train.shape).astype(np.float32)
    train_tensor = torch.from_numpy(train_scaled)
    target_tensor = torch.from_numpy(y_train.astype(np.float32))
    dataset = torch.utils.data.TensorDataset(train_tensor, target_tensor)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=min(64, max(1, len(dataset))), shuffle=True,
        generator=generator, num_workers=0,
    )
    model = _make_transformer(n_features, config)
    positive_weight = float((y_train == 0).sum()) / max(1.0, float((y_train == 1).sum()))
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, dtype=torch.float32)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    val_tensor = None
    val_y = None
    if X_validation is not None and y_validation is not None:
        val_scaled = scaler.transform(X_validation.reshape(-1, n_features)).reshape(X_validation.shape).astype(np.float32)
        val_tensor = torch.from_numpy(val_scaled)
        val_y = y_validation.astype(np.int64)

    best_state = None
    best_epoch = max_epochs
    best_score = -1.0
    best_loss = float("inf")
    epochs_without_improvement = 0
    best_validation_loss = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if val_tensor is None:
            continue
        model.eval()
        with torch.inference_mode():
            logits = model(val_tensor)
            val_loss = float(criterion(logits, torch.from_numpy(val_y.astype(np.float32))).item())
            val_probability = torch.sigmoid(logits).numpy().astype(np.float64)
        score = float(balanced_accuracy_score(val_y, (val_probability >= 0.5).astype(int)))
        improved = score > best_score + 1e-9 or (abs(score - best_score) <= 1e-9 and val_loss < best_loss)
        if improved:
            best_score = score
            best_loss = val_loss
            best_epoch = epoch
            best_validation_loss = val_loss
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if patience is not None and epochs_without_improvement >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, scaler, {
        "best_epoch": int(best_epoch),
        "validation_balanced_accuracy": None if best_score < 0 else float(best_score),
        "validation_loss": best_validation_loss,
    }


def _predict_transformer(model, scaler, X: np.ndarray) -> np.ndarray:
    n_features = X.shape[-1]
    scaled = scaler.transform(X.reshape(-1, n_features)).reshape(X.shape).astype(np.float32)
    model.eval()
    with torch.inference_mode():
        probability = torch.sigmoid(model(torch.from_numpy(scaled))).numpy().astype(np.float64)
    return probability


def _fit_classical_models(X_train, y_train, X_test, seed):
    flat_train = X_train.reshape(len(X_train), -1)
    flat_test = X_test.reshape(len(X_test), -1)
    scale = StandardScaler().fit(flat_train)
    train_scaled = scale.transform(flat_train)
    test_scaled = scale.transform(flat_test)

    logistic = LogisticRegression(
        C=0.5, max_iter=3000, class_weight="balanced", solver="lbfgs", random_state=seed
    )
    logistic.fit(train_scaled, y_train)
    lr_probability = logistic.predict_proba(test_scaled)[:, list(logistic.classes_).index(1)]

    forest = RandomForestClassifier(
        n_estimators=250, max_depth=10, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
    )
    forest.fit(flat_train, y_train)
    rf_probability = forest.predict_proba(flat_test)[:, list(forest.classes_).index(1)]
    return lr_probability, rf_probability


def _tune_inside_outer_fold(X_train, y_train, groups_train, seed, max_epochs, patience):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    inner_train_idx, inner_val_idx = next(splitter.split(X_train, y_train, groups_train))
    if set(np.unique(y_train[inner_train_idx])) != {0, 1} or set(np.unique(y_train[inner_val_idx])) != {0, 1}:
        raise ValueError("Inner participant-held-out split must contain both classes")
    candidates = []
    for config in CONFIGS:
        _, _, fit_info = fit_transformer(
            X_train[inner_train_idx], y_train[inner_train_idx], config,
            seed=seed + config["d_model"], max_epochs=max_epochs, patience=patience,
            X_validation=X_train[inner_val_idx], y_validation=y_train[inner_val_idx],
        )
        candidates.append({**config, **fit_info})
    candidates.sort(
        key=lambda item: (
            -float(item["validation_balanced_accuracy"] or -1.0),
            float(item["validation_loss"] if item["validation_loss"] is not None else float("inf")),
            int(item["d_model"]),
        )
    )
    selected = candidates[0]
    config = {key: selected[key] for key in ("name", "d_model", "n_heads", "n_layers", "feedforward_dim", "dropout")}
    return config, int(selected["best_epoch"]), candidates


def evaluate_grouped_cv(X, y, groups, conditions, max_epochs, patience, seed):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    probabilities = {
        "transformer": np.full(len(y), np.nan, dtype=float),
        "logistic_regression": np.full(len(y), np.nan, dtype=float),
        "random_forest": np.full(len(y), np.nan, dtype=float),
    }
    fold_reports = []
    all_best_epochs: list[int] = []
    config_counts: Counter[str] = Counter()

    for fold, (train_idx, test_idx) in enumerate(outer.split(X, y, groups), start=1):
        if set(np.unique(y[train_idx])) != {0, 1} or set(np.unique(y[test_idx])) != {0, 1}:
            raise ValueError(f"Outer fold {fold} is missing a class")
        config, chosen_epoch, tuning = _tune_inside_outer_fold(
            X[train_idx], y[train_idx], groups[train_idx],
            seed + fold * 101, max_epochs, patience,
        )
        model, scaler, _ = fit_transformer(
            X[train_idx], y[train_idx], config,
            seed=seed + fold * 1009, max_epochs=chosen_epoch, patience=None,
        )
        probabilities["transformer"][test_idx] = _predict_transformer(model, scaler, X[test_idx])
        lr_p, rf_p = _fit_classical_models(X[train_idx], y[train_idx], X[test_idx], seed + fold)
        probabilities["logistic_regression"][test_idx] = lr_p
        probabilities["random_forest"][test_idx] = rf_p

        heldout = sorted(np.unique(groups[test_idx]).tolist())
        fold_reports.append({
            "fold": fold,
            "held_out_participants": heldout,
            "train_participants": int(len(np.unique(groups[train_idx]))),
            "test_sequences": int(len(test_idx)),
            "selected_transformer": config,
            "selected_epoch_from_inner_validation": chosen_epoch,
            "inner_candidates": tuning,
            "metrics": {
                name: _metric_dict(y[test_idx], p[test_idx])
                for name, p in probabilities.items()
            },
        })
        all_best_epochs.append(chosen_epoch)
        config_counts[config["name"]] += 1

    if any(not np.isfinite(value).all() for value in probabilities.values()):
        raise RuntimeError("Grouped CV did not generate complete OOF predictions")

    oof = pd.DataFrame({
        "participant_id": groups,
        "condition_metadata_only": conditions,
        "stress_inducing_task_label": y,
        "transformer_probability": probabilities["transformer"],
        "logistic_regression_probability": probabilities["logistic_regression"],
        "random_forest_probability": probabilities["random_forest"],
    })
    overall = {
        name: _metric_dict(y, probability)
        for name, probability in probabilities.items()
    }
    per_subject: dict[str, Any] = {}
    for subject in sorted(np.unique(groups).tolist()):
        mask = groups == subject
        per_subject[str(subject)] = {
            name: _metric_dict(y[mask], probability[mask])
            for name, probability in probabilities.items()
        }
    selected_name = sorted(config_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    selected_config = next(item for item in CONFIGS if item["name"] == selected_name)
    return {
        "validation": "5-fold StratifiedGroupKFold; participant held out; inner GroupShuffleSplit selects architecture and epoch",
        "participant_count": int(len(np.unique(groups))),
        "sequence_count": int(len(y)),
        "class_counts": {"baseline": int((y == 0).sum()), "stress_inducing_task": int((y == 1).sum())},
        "overall_oof_metrics": overall,
        "per_participant_oof_metrics": per_subject,
        "folds": fold_reports,
        "selected_architecture_counts": dict(config_counts),
        "final_refit_config": selected_config,
        "final_refit_epochs": int(np.median(all_best_epochs)),
        "probabilities_are_calibrated": False,
    }, oof


def evaluate_stress_task_holdout(X, y, groups, conditions, max_epochs, patience, seed):
    """Stress-task generalization: each stress task is unseen during training."""
    tasks = sorted(set(conditions.tolist()) & STRESS_CONDITIONS)
    if len(tasks) < 2:
        return {"status": "skipped", "reason": "Fewer than two stress task folders were available"}
    summaries = {}
    for task_index, heldout_task in enumerate(tasks):
        training_pool = np.flatnonzero(conditions != heldout_task)
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + task_index)
        fold_metrics = []
        for fold, (pool_train, pool_test) in enumerate(
            outer.split(X[training_pool], y[training_pool], groups[training_pool]), start=1
        ):
            train_idx = training_pool[pool_train]
            test_participants = np.unique(groups[training_pool[pool_test]])
            test_mask = np.isin(groups, test_participants) & (
                (conditions == "baseline") | (conditions == heldout_task)
            )
            test_idx = np.flatnonzero(test_mask)
            if len(test_idx) == 0 or set(np.unique(y[train_idx])) != {0, 1} or set(np.unique(y[test_idx])) != {0, 1}:
                raise ValueError(f"Invalid task-holdout fold for {heldout_task} / fold {fold}")
            config, chosen_epoch, _ = _tune_inside_outer_fold(
                X[train_idx], y[train_idx], groups[train_idx],
                seed + 20000 + task_index * 1000 + fold, max_epochs, patience,
            )
            model, scaler, _ = fit_transformer(
                X[train_idx], y[train_idx], config,
                seed=seed + 30000 + task_index * 1000 + fold,
                max_epochs=chosen_epoch, patience=None,
            )
            transformer_p = _predict_transformer(model, scaler, X[test_idx])
            lr_p, rf_p = _fit_classical_models(X[train_idx], y[train_idx], X[test_idx], seed + fold)
            fold_metrics.append({
                "fold": fold,
                "held_out_participants": sorted(test_participants.tolist()),
                "train_task_conditions": sorted(set(conditions[train_idx].tolist())),
                "test_task_conditions": sorted(set(conditions[test_idx].tolist())),
                "selected_config": config["name"],
                "selected_epoch": chosen_epoch,
                "metrics": {
                    "transformer": _metric_dict(y[test_idx], transformer_p),
                    "logistic_regression": _metric_dict(y[test_idx], lr_p),
                    "random_forest": _metric_dict(y[test_idx], rf_p),
                },
            })
        summaries[heldout_task] = fold_metrics
    metric_names = (
        "accuracy", "balanced_accuracy", "stress_precision", "stress_recall",
        "stress_f1", "roc_auc", "mcc",
    )
    mean_fold_metrics: dict[str, Any] = {}
    std_fold_metrics: dict[str, Any] = {}
    for task_name, fold_reports in summaries.items():
        mean_fold_metrics[task_name] = {}
        std_fold_metrics[task_name] = {}
        for model_name in ("transformer", "logistic_regression", "random_forest"):
            mean_fold_metrics[task_name][model_name] = {
                metric: float(np.mean([item["metrics"][model_name][metric] for item in fold_reports]))
                for metric in metric_names
            }
            std_fold_metrics[task_name][model_name] = {
                metric: float(np.std([item["metrics"][model_name][metric] for item in fold_reports], ddof=1))
                for metric in metric_names
            }
    return {
        "validation": "stress-task-held-out plus participant-held-out; baseline/rest retained; held-out task absent from all training participants",
        "task_results": summaries,
        "mean_fold_metrics_by_held_out_task": mean_fold_metrics,
        "std_fold_metrics_by_held_out_task": std_fold_metrics,
        "interpretation": "Tests transfer to a stress-inducing task type not seen during training; labels remain protocol/task-phase labels, not momentary self-reports. Fold means and standard deviations describe this protocol only and are not external validation.",
    }


def fit_final_artifact(X, y, report, feature_names, output_dir: Path, seed: int):
    config = report["final_refit_config"]
    epochs = report["final_refit_epochs"]
    model, scaler, _ = fit_transformer(
        X, y, config, seed=seed + 99999, max_epochs=epochs, patience=None,
    )
    artifact = {
        "model_state_dict": model.state_dict(),
        "model_config": config,
        "sequence_length": SEQUENCE_LENGTH,
        "feature_names": feature_names,
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "window_seconds": WINDOW_SECONDS,
        "window_step_seconds": WINDOW_STEP_SECONDS,
        "label_semantics": "baseline/rest=0; stress-inducing cognitive-task block=1; not a direct stress self-report",
        "dataset_doi": DATASET_DOI,
        "dataset_version": DATASET_VERSION,
        "research_only": True,
        "probabilities_calibrated": False,
    }
    torch.save(artifact, output_dir / "catsa_transformer_research.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Extracted CATSA directory or downloaded CATSA ZIP")
    parser.add_argument("--output-dir", type=Path, default=Path("catsa_transformer_results"))
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-task-holdout", action="store_true")
    args = parser.parse_args()
    if args.max_epochs < 2 or args.patience < 1:
        parser.error("--max-epochs must be >=2 and --patience must be >=1")

    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    X, y, groups, conditions, starts, dataset_report, feature_names = load_catsa_sequences(args.dataset_root)
    cv_report, oof = evaluate_grouped_cv(
        X, y, groups, conditions, args.max_epochs, args.patience, args.seed
    )
    task_holdout = None if args.skip_task_holdout else evaluate_stress_task_holdout(
        X, y, groups, conditions, args.max_epochs, args.patience, args.seed
    )
    fit_final_artifact(X, y, cv_report, feature_names, args.output_dir, args.seed)

    report = {
        "experiment": "NeuroSense CATSA wearable Transformer research candidate",
        "dataset_audit": dataset_report,
        "evaluation": cv_report,
        "stress_task_generalization": task_holdout,
        "safety_and_interpretation": {
            "production_eligible": False,
            "clinical_or_diagnostic_claim": False,
            "probabilities_calibrated": False,
            "label_is_individual_self_report": False,
            "label_is_protocol_task_phase": True,
            "task_folder_and_timestamp_used_as_model_feature": False,
            "participant_held_out_validation": True,
            "independent_external_validation_pending": True,
            "neurosense_hardware_domain_validation_pending": True,
            "reason": "CATSA labels identify baseline/rest versus researcher-designated stress-inducing cognitive tasks. The dataset description does not provide per-window self-reported stress labels; task-specific and fixed-order effects remain possible.",
        },
    }
    (args.output_dir / "catsa_transformer_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    oof.insert(1, "sequence_start_seconds_within_condition", starts)
    oof.to_csv(args.output_dir / "catsa_transformer_oof_predictions.csv", index=False)
    print(json.dumps({
        "participants": dataset_report["participants_loaded"],
        "sequences": int(len(y)),
        "features": len(feature_names),
        "overall_oof_metrics": cv_report["overall_oof_metrics"],
        "task_holdout_status": "skipped" if task_holdout is None else "completed",
        "artifact": str(args.output_dir / "catsa_transformer_research.pt"),
        "production_eligible": False,
    }, indent=2))


if __name__ == "__main__":
    main()
