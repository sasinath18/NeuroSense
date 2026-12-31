#!/usr/bin/env python3
"""Strict participant-held-out evaluation for precomputed 60-second WESAD windows.

CSV metadata: subject_id, target_stress (0=baseline, 1=stress), window_start_sec.
All other columns are numeric engineered features (EDA_*, BVP_*, TEMP_*, ACC_*).
This evaluator never overwrites the separate deployed eight-feature model.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVC


SCHEMA_PATH = Path(__file__).resolve().parent / "wesad_window_candidate" / "feature_schema.json"


def load_feature_schema() -> list[str]:
    """Load the exact ordered features used by the packaged WESAD candidate."""
    if not SCHEMA_PATH.is_file():
        raise FileNotFoundError(f"WESAD feature schema not found: {SCHEMA_PATH}")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    columns = schema.get("feature_columns_in_order")
    if not isinstance(columns, list) or len(columns) != 63 or len(set(columns)) != 63:
        raise ValueError("WESAD schema must contain 63 unique ordered feature names.")
    return columns


def ece_10_bins(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 11)
    error = 0.0
    for index in range(10):
        mask = (probabilities >= edges[index]) & (
            probabilities < edges[index + 1] if index < 9 else probabilities <= edges[index + 1]
        )
        if mask.any():
            error += mask.sum() / len(y_true) * abs(
                float(probabilities[mask].mean()) - float(y_true[mask].mean())
            )
    return float(error)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    metadata = {"subject_id", "target_stress", "window_start_sec", "condition"}
    return [column for column in frame.columns if column not in metadata]


def model_candidates() -> dict[str, Pipeline]:
    return {
        "Dummy_most_frequent": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),
        # Exact packaged WESAD candidate pipeline: primary candidate-matched LOSO result.
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", RobustScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5, random_state=42)),
        ]),
        # Retain the prior C=1.0 / StandardScaler recipe as a separately named reference.
        "LogisticRegression_C1_StandardScaler_reference": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0, random_state=42)),
        ]),
        "LinearSVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LinearSVC(class_weight="balanced", C=1.0, max_iter=5000, random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=80, class_weight="balanced_subsample", min_samples_leaf=2,
                max_features="sqrt", random_state=42, n_jobs=1,
            )),
        ]),
        "ExtraTrees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesClassifier(
                n_estimators=80, class_weight="balanced", min_samples_leaf=2,
                max_features="sqrt", random_state=42, n_jobs=1,
            )),
        ]),
    }


def validate(frame: pd.DataFrame):
    required = {"subject_id", "target_stress", "window_start_sec"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")
    if frame["subject_id"].isna().any():
        raise ValueError("Missing subject_id; participant-held-out validation cannot proceed.")
    frame = frame.copy()
    groups = frame["subject_id"].astype(str).str.strip()
    if groups.eq("").any() or groups.nunique() < 4:
        raise ValueError("At least four non-empty participant IDs are required.")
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
    y = pd.to_numeric(frame["target_stress"], errors="coerce")
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("target_stress must contain exactly 0=baseline and 1=stress.")
    features = feature_columns(frame)
    if len(features) != 63:
        raise ValueError(f"Expected exactly 63 WESAD features; found {len(features)}.")
    if features != load_feature_schema():
        raise ValueError(
            "WESAD feature names/order do not match the packaged 63-feature schema."
        )
    frame[features] = frame[features].apply(pd.to_numeric, errors="coerce")
    frame[features] = frame[features].replace([np.inf, -np.inf], np.nan)
    empty = frame[features].columns[frame[features].isna().all()].tolist()
    if empty:
        raise ValueError(f"Entire feature columns are missing: {empty}")
    return features, y.astype(int), groups


def evaluate(frame, columns, y, groups, name, estimator, output_dir=None):
    X = frame[columns]
    predictions = np.full(len(frame), -1, dtype=int)
    scores = np.full(len(frame), np.nan, dtype=float)
    participant_rows = []

    for fold, (train_idx, test_idx) in enumerate(LeaveOneGroupOut().split(X, y, groups), start=1):
        train_groups = set(groups.iloc[train_idx].unique())
        test_groups = set(groups.iloc[test_idx].unique())
        if len(test_groups) != 1 or not train_groups.isdisjoint(test_groups):
            raise RuntimeError("LOSO participant-leakage check failed.")

        fitted = clone(estimator)
        fitted.fit(X.iloc[train_idx], y.iloc[train_idx])
        fold_pred = fitted.predict(X.iloc[test_idx])
        predictions[test_idx] = fold_pred

        if hasattr(fitted, "predict_proba"):
            fold_score = fitted.predict_proba(X.iloc[test_idx])[:, 1]
        else:
            fold_score = fitted.decision_function(
                fitted[:-1].transform(X.iloc[test_idx])
            )
        scores[test_idx] = fold_score
        y_test = y.iloc[test_idx].to_numpy()
        participant_rows.append({
            "model": name,
            "fold": fold,
            "participant_id": next(iter(test_groups)),
            "windows": int(len(test_idx)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, fold_pred)),
            "stress_f1": float(f1_score(y_test, fold_pred, zero_division=0)),
            "stress_recall": float(recall_score(y_test, fold_pred, zero_division=0)),
        })

    if (predictions < 0).any() or not np.isfinite(scores).all():
        raise RuntimeError("Every row must receive one valid out-of-fold prediction.")

    probability_model = hasattr(estimator, "predict_proba")
    summary = {
        "model": name,
        "rows": int(len(frame)),
        "participants": int(groups.nunique()),
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "stress_precision": float(precision_score(y, predictions, zero_division=0)),
        "stress_recall": float(recall_score(y, predictions, zero_division=0)),
        "stress_f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "mcc": float(matthews_corrcoef(y, predictions)),
        "confusion_matrix_labels_0_1": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
        "mean_participant_balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in participant_rows])),
        "sd_participant_balanced_accuracy": float(np.std([row["balanced_accuracy"] for row in participant_rows], ddof=1)),
        "min_participant_balanced_accuracy": float(min(row["balanced_accuracy"] for row in participant_rows)),
        "max_participant_balanced_accuracy": float(max(row["balanced_accuracy"] for row in participant_rows)),
        "brier_score": float(brier_score_loss(y, scores)) if probability_model else None,
        "ece_10_bins": ece_10_bins(y.to_numpy(), scores) if probability_model else None,
        "score_interpretation": (
            "Raw OOF probabilities; diagnostic only, not post-hoc calibrated."
            if probability_model else "Decision scores; not probabilities."
        ),
    }

    if output_dir is not None:
        pd.DataFrame({
            "subject_id": groups, "actual_stress": y,
            "predicted_stress": predictions, "score": scores,
        }).to_csv(output_dir / f"{name}_oof.csv", index=False)
    return summary, participant_rows


def run_ablation(frame, features, y, groups):
    sensor_features = {
        sensor: [column for column in features if column.startswith(sensor + "_")]
        for sensor in ("EDA", "BVP", "TEMP", "ACC")
    }
    sets = {
        "EDA_only": sensor_features["EDA"],
        "BVP_only": sensor_features["BVP"],
        "TEMP_only": sensor_features["TEMP"],
        "ACC_only": sensor_features["ACC"],
        "EDA_BVP": sensor_features["EDA"] + sensor_features["BVP"],
        "EDA_BVP_TEMP": sensor_features["EDA"] + sensor_features["BVP"] + sensor_features["TEMP"],
        "all_modalities": features,
    }
    estimator = model_candidates()["LogisticRegression"]  # candidate-matched RobustScaler / C=0.5 recipe
    results = []
    for name, columns in sets.items():
        summary, _ = evaluate(frame, columns, y, groups, name, estimator)
        results.append({
            "feature_set": name, "feature_count": len(columns),
            "balanced_accuracy": summary["balanced_accuracy"],
            "accuracy": summary["accuracy"], "stress_f1": summary["stress_f1"],
            "stress_recall": summary["stress_recall"], "roc_auc": summary["roc_auc"],
            "brier_score": summary["brier_score"],
        })
    return results


def run(dataset: Path, output_dir: Path, include_ablation: bool = True) -> dict[str, Any]:
    frame = pd.read_csv(dataset)
    features, y, groups = validate(frame)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_results, participant_results = [], []
    for name, estimator in model_candidates().items():
        summary, folds = evaluate(frame, features, y, groups, name, estimator, output_dir)
        model_results.append(summary)
        participant_results.extend(folds)

    ablation = run_ablation(frame, features, y, groups) if include_ablation else []
    report = {
        "dataset": "WESAD-derived 60-second wrist-sensor windows",
        "validation": "Leave-One-Participant-Out (LOSO)",
        "participant_leakage_check": "passed",
        "rows": int(len(frame)), "participants": int(groups.nunique()),
        "feature_count": len(features),
        "class_counts": {"baseline": int((y == 0).sum()), "stress": int((y == 1).sum())},
        "duplicate_subject_window_keys": int(frame.duplicated(["subject_id", "window_start_sec"]).sum()),
        "missing_feature_cells": int(frame[features].isna().sum().sum()),
        "model_results": model_results, "modality_ablation": ablation,
        "participant_results": participant_results,
        "limitations": [
            "WESAD-derived data only; not validation on physical NeuroSense hardware.",
            "The production backend's separate eight-feature Random Forest is not evaluated by this 63-feature report.",
            "WESAD BVP/EDA/TEMP/ACC sampling rates, units and placement do not automatically match MAX30102/GSR/temperature/MPU6050.",
            "ACC-only performance is high; investigate movement/task confounding before interpreting the model as stress-specific.",
            "Raw probabilities are assessed but not calibrated.",
            "No clinical or diagnostic validity is established.",
        ],
    }
    (output_dir / "wesad_window_loso_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(model_results).to_csv(output_dir / "wesad_window_loso_model_comparison.csv", index=False)
    pd.DataFrame(participant_results).to_csv(output_dir / "wesad_window_loso_participant_metrics.csv", index=False)
    if ablation:
        pd.DataFrame(ablation).to_csv(output_dir / "wesad_window_loso_modality_ablation.csv", index=False)

    print(json.dumps({
        "rows": report["rows"], "participants": report["participants"],
        "models": model_results, "modality_ablation": ablation,
        "output_dir": str(output_dir),
    }, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/local/wesad_loso"))
    parser.add_argument("--no-ablation", action="store_true")
    args = parser.parse_args()
    run(args.dataset, args.output_dir, include_ablation=not args.no_ablation)


if __name__ == "__main__":
    main()
