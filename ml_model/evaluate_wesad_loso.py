#!/usr/bin/env python3
"""Strict leave-one-subject-out evaluation for the NeuroSense WESAD model.

This evaluator never falls back to record-level splitting. Each participant is
held out once, so windows from the held-out participant cannot leak into the
training folds. It evaluates only; it does not overwrite the production model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import LeaveOneGroupOut

try:  # Supports both module execution and direct CLI use.
    from . import train_model as training
except ImportError:  # pragma: no cover - exercised by direct script execution.
    import train_model as training

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT_DIR / "data" / "local" / "wesad_loso_evaluation.json"


def evaluate_dataframe(frame: pd.DataFrame) -> dict[str, Any]:
    """Run complete LOSO evaluation over a validated WESAD-derived dataframe."""
    if "participant_id" not in frame.columns:
        raise ValueError(
            "Strict LOSO evaluation requires a participant_id column. "
            "Re-run WESAD preprocessing; record-level fallback is not allowed."
        )

    if frame["participant_id"].isna().any():
        raise ValueError(
            "participant_id contains missing values. Resolve subject identity "
            "before evaluating; unknown participants cannot be grouped safely."
        )

    participant_values = frame["participant_id"].astype(str).str.strip()
    if participant_values.eq("").any():
        raise ValueError(
            "participant_id contains empty values. Resolve subject identity "
            "before evaluating; unknown participants cannot be grouped safely."
        )
    if "stress_label" not in frame.columns:
        raise ValueError("Dataset is missing the stress_label target column.")

    cleaned = frame.loc[frame["stress_label"].notna()].copy()
    if cleaned.empty:
        raise ValueError("No labelled records are available for evaluation.")

    # Count only participants who contribute labelled records to this run.
    participant_count = int(cleaned["participant_id"].astype(str).nunique())
    if participant_count < 4:
        raise ValueError(
            f"Strict LOSO evaluation requires at least 4 labelled participants; found {participant_count}."
        )
    if cleaned["stress_label"].nunique() < 2:
        raise ValueError("LOSO evaluation requires at least two stress classes.")

    groups = cleaned["participant_id"].astype(str)
    X = training.prepare_features(cleaned).reset_index(drop=True)
    y = cleaned["stress_label"].reset_index(drop=True)
    groups = groups.reset_index(drop=True)

    classes = sorted(y.unique().tolist(), key=lambda value: str(value))
    class_names = [str(value) for value in classes]
    y_true = y.to_numpy()
    y_pred = np.empty(len(y), dtype=object)
    y_pred[:] = None
    y_probabilities = np.full((len(y), len(classes)), np.nan, dtype=float)
    fold_reports: list[dict[str, Any]] = []

    splitter = LeaveOneGroupOut()
    for fold_number, (train_indices, test_indices) in enumerate(
        splitter.split(X, y, groups), start=1
    ):
        train_groups = set(groups.iloc[train_indices].unique())
        test_groups = set(groups.iloc[test_indices].unique())
        if len(test_groups) != 1 or not train_groups.isdisjoint(test_groups):
            raise RuntimeError(
                "LOSO split integrity check failed; participant leakage detected."
            )

        y_train = y.iloc[train_indices]
        if y_train.nunique() < 2:
            raise ValueError(
                f"Fold {fold_number} cannot train because the remaining participants "
                "contain fewer than two classes. Collect more labelled subjects."
            )

        model = training.create_model()
        model.fit(X.iloc[train_indices], y_train)
        predictions = model.predict(X.iloc[test_indices])
        fold_probabilities = np.asarray(
            model.predict_proba(X.iloc[test_indices]), dtype=float
        )
        model_classes = list(model.classes_)
        if set(model_classes) != set(classes):
            raise ValueError(
                f"Fold {fold_number} probability classes do not match the full dataset classes."
            )
        aligned_probabilities = np.column_stack([
            fold_probabilities[:, model_classes.index(label)]
            for label in classes
        ])
        if (
            not np.isfinite(aligned_probabilities).all()
            or (aligned_probabilities < 0).any()
            or not np.allclose(aligned_probabilities.sum(axis=1), 1.0, atol=1e-6)
        ):
            raise ValueError(
                f"Fold {fold_number} produced invalid out-of-fold probabilities."
            )
        y_pred[test_indices] = predictions
        y_probabilities[test_indices] = aligned_probabilities

        held_out = sorted(test_groups)[0]
        y_test = y.iloc[test_indices]
        fold_reports.append({
            "fold": fold_number,
            "held_out_participant": held_out,
            "test_records": int(len(test_indices)),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(
                y_test, predictions, labels=classes, average="macro", zero_division=0
            )),
        })

    if any(value is None for value in y_pred) or not np.isfinite(y_probabilities).all():
        raise RuntimeError(
            "LOSO evaluation did not generate a prediction and probability vector for every record."
        )

    # Calibration is assessed on out-of-fold probabilities only. These metrics
    # describe the current Random Forest probabilities; they do not calibrate
    # the deployed model or prove that its confidence scores are reliable.
    class_indices = np.asarray([classes.index(value) for value in y_true], dtype=int)
    one_hot = np.eye(len(classes), dtype=float)[class_indices]
    multiclass_brier = float(np.mean(np.sum((y_probabilities - one_hot) ** 2, axis=1)))
    raw_log_loss = float(log_loss(y_true, y_probabilities, labels=classes))

    stress_candidates = [
        index for index, label in enumerate(classes)
        if str(label).strip().lower() in {"1", "stress", "stressed", "high"}
    ]
    calibration_assessment: dict[str, Any] = {
        "probability_source": "out-of-fold RandomForest predict_proba",
        "post_hoc_calibration_applied": False,
        "multiclass_brier_score": multiclass_brier,
        "log_loss": raw_log_loss,
        "stress_class": None,
        "stress_probability_brier_score": None,
        "expected_calibration_error": None,
        "reliability_bins": [],
        "note": (
            "These metrics assess raw out-of-fold probabilities. They do not "
            "establish probability calibration or authorize user-facing confidence claims."
        ),
    }
    if len(stress_candidates) == 1:
        stress_index = stress_candidates[0]
        stress_probability = y_probabilities[:, stress_index]
        stress_target = (y_true == classes[stress_index]).astype(float)
        calibration_assessment["stress_class"] = str(classes[stress_index])
        calibration_assessment["stress_probability_brier_score"] = float(
            np.mean((stress_probability - stress_target) ** 2)
        )

        reliability_bins = []
        expected_calibration_error = 0.0
        bin_count = 10
        for bin_index in range(bin_count):
            lower = bin_index / bin_count
            upper = (bin_index + 1) / bin_count
            if bin_index == bin_count - 1:
                selected = (stress_probability >= lower) & (stress_probability <= upper)
            else:
                selected = (stress_probability >= lower) & (stress_probability < upper)
            count = int(selected.sum())
            if count == 0:
                continue
            mean_probability = float(stress_probability[selected].mean())
            observed_frequency = float(stress_target[selected].mean())
            expected_calibration_error += (
                count / len(stress_target)
            ) * abs(mean_probability - observed_frequency)
            reliability_bins.append({
                "lower_probability": lower,
                "upper_probability": upper,
                "count": count,
                "mean_predicted_probability": mean_probability,
                "observed_stress_frequency": observed_frequency,
            })

        calibration_assessment["expected_calibration_error"] = float(
            expected_calibration_error
        )
        calibration_assessment["reliability_bins"] = reliability_bins

    overall = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        )),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=classes
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=classes,
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        ),
    }

    return {
        "project": "NeuroSense",
        "dataset": "WESAD-derived wearable physiological windows",
        "model": "RandomForestClassifier",
        "validation": "Leave-One-Subject-Out (LOSO)",
        "participant_count": participant_count,
        "record_count": int(len(cleaned)),
        "evaluated_record_count": int(len(y_pred)),
        "not_evaluated_record_count": 0,
        "participant_leakage_check": "passed",
        "feature_columns": list(training.FEATURE_COLUMNS),
        "class_distribution": {
            str(label): int((y == label).sum()) for label in classes
        },
        "overall": overall,
        "probability_calibration_assessment": calibration_assessment,
        "per_participant": fold_reports,
        "limitations": [
            "This measures cross-participant performance on WESAD-derived data only.",
            "It does not establish accuracy on NeuroSense ESP32 measurements.",
            "WESAD EDA units and the physical NeuroSense GSR ADC require a validated unit conversion before domain transfer.",
            "The evaluation does not establish clinical validity or diagnostic performance.",
        ],
    }


def run(dataset_path: Path, report_path: Path) -> dict[str, Any]:
    frame = training.load_dataset(dataset_path)
    report = evaluate_dataframe(frame)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "validation": report["validation"],
        "participants": report["participant_count"],
        "records": report["evaluated_record_count"],
        "overall": report["overall"],
        "report_path": str(report_path),
    }, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT_DIR / "data" / "stress_dataset.csv",
        help="Preprocessed WESAD-derived CSV containing participant_id.",
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run(args.dataset, args.report)
    except Exception as error:
        raise SystemExit(f"WESAD LOSO evaluation failed: {error}") from error
