#!/usr/bin/env python3
"""Reproduce the packaged 5-fold participant-grouped WESAD window evaluation.

Expected CSV metadata: subject_id, target_stress (0=baseline, 1=stress),
window_start_sec, and optional condition. All remaining columns are the
ordered numeric 63-feature table. Outputs are local only; never commit
participant-level predictions or feature rows to the repository.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


METADATA_COLUMNS = {"subject_id", "target_stress", "window_start_sec", "condition"}
N_SPLITS = 5
RANDOM_STATE = 42

SCHEMA_PATH = Path(__file__).resolve().parent / "wesad_window_candidate" / "feature_schema.json"


def load_feature_schema() -> list[str]:
    """Load the canonical 63-feature names in the packaged model's exact order."""
    if not SCHEMA_PATH.is_file():
        raise FileNotFoundError(f"WESAD feature schema not found: {SCHEMA_PATH}")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    columns = schema.get("feature_columns_in_order")
    if not isinstance(columns, list) or len(columns) != 63 or len(set(columns)) != 63:
        raise ValueError("WESAD schema must contain 63 unique ordered feature names.")
    return columns


def create_candidate() -> Pipeline:
    """Recreate the supplied 5-fold candidate's exact preprocessing/model recipe."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", RobustScaler()),
        ("model", LogisticRegression(
            C=0.5,
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )),
    ])


def ece_10_bins(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 11)
    total = 0.0
    for index in range(10):
        mask = (probabilities >= edges[index]) & (
            probabilities < edges[index + 1]
            if index < 9 else probabilities <= edges[index + 1]
        )
        if mask.any():
            total += mask.sum() / len(y_true) * abs(
                float(probabilities[mask].mean()) - float(y_true[mask].mean())
            )
    return float(total)


def validate_frame(frame: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
    required = {"subject_id", "target_stress", "window_start_sec"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required metadata columns: {missing}")
    if frame["subject_id"].isna().any():
        raise ValueError("Missing subject_id; participant-grouped validation cannot proceed.")

    groups = frame["subject_id"].astype(str).str.strip()
    if groups.eq("").any() or groups.nunique() < N_SPLITS:
        raise ValueError(f"At least {N_SPLITS} non-empty participants are required.")

    timestamps = pd.to_numeric(frame["window_start_sec"], errors="coerce")
    timestamp_values = timestamps.to_numpy(dtype=float)
    if timestamps.isna().any() or not np.isfinite(timestamp_values).all():
        raise ValueError("window_start_sec must contain finite numeric values.")
    window_keys = pd.DataFrame({
        "subject_id": groups.to_numpy(),
        "window_start_sec": timestamp_values,
    })
    if window_keys.duplicated().any():
        raise ValueError("Duplicate subject/window timestamp keys are not allowed.")

    labels = pd.to_numeric(frame["target_stress"], errors="coerce")
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError("target_stress must contain exactly 0=baseline and 1=stress.")

    timestamps = pd.to_numeric(frame["window_start_sec"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("window_start_sec must contain finite numeric values.")
    if frame.duplicated(["subject_id", "window_start_sec"]).any():
        raise ValueError("Duplicate subject/window timestamp keys are not allowed.")

    features = [column for column in frame.columns if column not in METADATA_COLUMNS]
    if len(features) != 63:
        raise ValueError(f"Expected exactly 63 WESAD features; found {len(features)}.")
    if features != load_feature_schema():
        raise ValueError(
            "WESAD feature names/order do not match the packaged 63-feature schema."
        )
    numeric = frame[features].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    if numeric.isna().all(axis=0).any():
        empty = numeric.columns[numeric.isna().all(axis=0)].tolist()
        raise ValueError(f"Entire feature columns are missing: {empty}")
    if numeric.isna().all(axis=1).any():
        raise ValueError("Rows with no finite feature values are not allowed.")

    return features, labels.to_numpy(dtype=int), groups.to_numpy(dtype=str)


def evaluate_frame(frame: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features, y, groups = validate_frame(frame)
    X = frame[features].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    predictions = np.full(len(frame), -1, dtype=int)
    probabilities = np.full(len(frame), np.nan, dtype=float)
    fold_rows: list[dict[str, Any]] = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if len(train_groups.intersection(test_groups)) != 0:
            raise RuntimeError("Participant leakage detected between a fold's train/test rows.")
        if len(test_groups) == 0 or set(np.unique(y[train_idx])) != {0, 1}:
            raise RuntimeError("Fold is missing participants or both training classes.")

        fitted = create_candidate()
        fitted.fit(X.iloc[train_idx], y[train_idx])
        predictions[test_idx] = fitted.predict(X.iloc[test_idx])
        probabilities[test_idx] = fitted.predict_proba(X.iloc[test_idx])[:, 1]

        y_fold = y[test_idx]
        fold_rows.append({
            "fold": fold,
            "participants": sorted(test_groups),
            "windows": int(len(test_idx)),
            "accuracy": float(accuracy_score(y_fold, predictions[test_idx])),
            "balanced_accuracy": float(balanced_accuracy_score(y_fold, predictions[test_idx])),
            "stress_f1": float(f1_score(y_fold, predictions[test_idx], zero_division=0)),
            "stress_recall": float(recall_score(y_fold, predictions[test_idx], zero_division=0)),
            "roc_auc": (
                float(roc_auc_score(y_fold, probabilities[test_idx]))
                if len(np.unique(y_fold)) == 2 else None
            ),
        })

    if (predictions < 0).any() or not np.isfinite(probabilities).all():
        raise RuntimeError("Every row must receive exactly one finite out-of-fold prediction.")

    participant_rows = []
    for subject in sorted(np.unique(groups)):
        mask = groups == subject
        participant_rows.append({
            "subject_id": str(subject),
            "windows": int(mask.sum()),
            "balanced_accuracy": float(balanced_accuracy_score(y[mask], predictions[mask])),
            "stress_f1": float(f1_score(y[mask], predictions[mask], zero_division=0)),
        })

    summary = {
        "dataset": "WESAD-derived 60-second windows",
        "validation": "5-fold StratifiedGroupKFold",
        "splitter": {
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
        },
        "participant_leakage_check": "passed",
        "rows": int(len(frame)),
        "participants": int(len(np.unique(groups))),
        "features": int(len(features)),
        "class_counts": {
            "baseline": int((y == 0).sum()),
            "stress": int((y == 1).sum()),
        },
        "model": "Pipeline(SimpleImputer(median), RobustScaler, LogisticRegression(C=0.5,class_weight=balanced,max_iter=2000))",
        "metrics": {
            "accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "stress_precision": float(precision_score(y, predictions, zero_division=0)),
            "stress_recall": float(recall_score(y, predictions, zero_division=0)),
            "stress_f1": float(f1_score(y, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, probabilities)),
            "mcc": float(matthews_corrcoef(y, predictions)),
            "confusion_matrix_labels_0_1": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
            "brier_score": float(brier_score_loss(y, probabilities)),
            "ece_10_bins": ece_10_bins(y, probabilities),
        },
        "folds": fold_rows,
        "participant_metrics": participant_rows,
        "limitations": [
            "OOF probabilities are raw; no post-hoc probability calibration was fitted.",
            "This dataset is WESAD-derived and does not validate NeuroSense physical hardware.",
            "ACC-only performance is close to or above the all-modality result in some protocols; investigate movement/task confounding.",
            "The supplied historical OOF prediction and subject-performance exports must not be used for subject-level claims unless their fold provenance is reconciled.",
        ],
    }

    oof = pd.DataFrame({
        "subject_id": groups,
        "actual_stress": y,
        "predicted_stress": predictions,
        "stress_probability": probabilities,
    })
    return summary, oof, pd.DataFrame(fold_rows), pd.DataFrame(participant_rows)


def run(dataset: Path, output_dir: Path) -> dict[str, Any]:
    frame = pd.read_csv(dataset)
    summary, oof, folds, participants = evaluate_frame(frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "wesad_window_groupkfold5_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    oof.to_csv(output_dir / "LogisticRegression_oof.csv", index=False)
    folds.to_csv(output_dir / "fold_metrics.csv", index=False)
    participants.to_csv(output_dir / "participant_metrics.csv", index=False)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/local/wesad_groupkfold5"))
    args = parser.parse_args()
    run(args.dataset, args.output_dir)


if __name__ == "__main__":
    main()
