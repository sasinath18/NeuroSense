#!/usr/bin/env python3
"""Audit whether WESAD window time/condition predicts the baseline-vs-stress label.

This is a dataset-design diagnostic, not a deployable model. Time metadata is
intentionally excluded from the 63-feature candidate. Near-perfect time-only
performance and non-overlapping time ranges indicate protocol-order confounding
that makes sensor-only stress-specific claims unsafe.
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


def _time_model() -> Pipeline:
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


def _evaluate(frame: pd.DataFrame, splitter: Any, protocol: str) -> dict[str, Any]:
    X = frame[["window_start_sec"]].astype(float)
    y = frame["target_stress"].astype(int).to_numpy()
    groups = frame["subject_id"].astype(str).to_numpy()
    pred = np.full(len(frame), -1, dtype=int)
    prob = np.full(len(frame), np.nan, dtype=float)
    folds = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), 1):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if train_groups.intersection(test_groups):
            raise RuntimeError("Participant leakage detected in time-only diagnostic.")
        model = _time_model().fit(X.iloc[train_idx], y[train_idx])
        pred[test_idx] = model.predict(X.iloc[test_idx])
        prob[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
        folds.append({
            "fold": fold,
            "held_out_participants": sorted(test_groups),
            "windows": int(len(test_idx)),
            "accuracy": float(accuracy_score(y[test_idx], pred[test_idx])),
            "balanced_accuracy": float(balanced_accuracy_score(y[test_idx], pred[test_idx])),
            "stress_f1": float(f1_score(y[test_idx], pred[test_idx], zero_division=0)),
            "roc_auc": (
                float(roc_auc_score(y[test_idx], prob[test_idx]))
                if len(np.unique(y[test_idx])) == 2 else None
            ),
        })

    if (pred < 0).any() or not np.isfinite(prob).all():
        raise RuntimeError("Each row must receive one finite held-out time-only score.")

    return {
        "protocol": protocol,
        "feature_used": "window_start_sec only (metadata; never part of the 63 model features)",
        "participant_leakage_check": "passed",
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "stress_f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "folds": folds,
    }


def analyze_frame(frame: pd.DataFrame) -> dict[str, Any]:
    required = {"subject_id", "target_stress", "window_start_sec"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if frame["subject_id"].isna().any():
        raise ValueError("Missing subject IDs.")
    if frame["window_start_sec"].isna().any():
        raise ValueError("Missing window timestamps.")

    labels = pd.to_numeric(frame["target_stress"], errors="coerce")
    times = pd.to_numeric(frame["window_start_sec"], errors="coerce")
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError("target_stress must contain exactly binary labels 0 and 1.")
    if times.isna().any() or not np.isfinite(times.to_numpy(dtype=float)).all():
        raise ValueError("Missing window timestamps or non-finite numeric values.")

    data = frame.copy()
    data["target_stress"] = labels.astype(int)
    data["window_start_sec"] = times.astype(float)
    data["subject_id"] = data["subject_id"].astype(str).str.strip()
    if data["subject_id"].eq("").any() or data["subject_id"].nunique() < 5:
        raise ValueError("At least five non-empty participant IDs are required.")
    if data.duplicated(["subject_id", "window_start_sec"]).any():
        raise ValueError("Duplicate subject/window timestamp keys are not allowed.")

    ranges = {}
    for label, name in ((0, "baseline"), (1, "stress")):
        subset = data.loc[data["target_stress"].eq(label), "window_start_sec"]
        ranges[name] = {
            "minimum_seconds": float(subset.min()),
            "maximum_seconds": float(subset.max()),
            "median_seconds": float(subset.median()),
            "windows": int(len(subset)),
        }
    baseline_before_stress = (
        ranges["baseline"]["maximum_seconds"] < ranges["stress"]["minimum_seconds"]
    )

    condition_is_label = None
    if "condition" in data.columns:
        normalized = data["condition"].astype(str).str.strip().str.lower()
        mapping = {"baseline": 0, "stress": 1}
        condition_is_label = bool(
            normalized.isin(mapping).all()
            and np.array_equal(normalized.map(mapping).to_numpy(), data["target_stress"].to_numpy())
        )

    groups = data["subject_id"].to_numpy()
    y = data["target_stress"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    loso = LeaveOneGroupOut()

    return {
        "dataset": "WESAD-derived 60-second wrist-sensor feature table",
        "rows": int(len(data)),
        "participants": int(data["subject_id"].nunique()),
        "class_counts": {
            "baseline": int((y == 0).sum()),
            "stress": int((y == 1).sum()),
        },
        "condition_column_is_direct_label_alias": condition_is_label,
        "class_time_ranges": ranges,
        "baseline_windows_all_precede_stress_windows": bool(baseline_before_stress),
        "time_only_cross_validation": {
            "five_fold_grouped": _evaluate(data, sgkf, "StratifiedGroupKFold 5-fold"),
            "leave_one_participant_out": _evaluate(data, loso, "Leave-One-Participant-Out 15-fold"),
        },
        "interpretation": (
            "CRITICAL PROTOCOL/TIME CONFOUND: baseline and stress windows occupy disjoint "
            "global time ranges and a model using window_start_sec alone separates the labels. "
            "The current feature-table evaluation cannot isolate stress physiology from the "
            "fixed experiment sequence. Do not claim stress-specific performance from the "
            "63-feature sensor model without counterbalanced/activity-matched data."
            if baseline_before_stress else
            "Time range overlaps exist; this diagnostic alone does not establish whether other confounds remain."
        ),
        "required_design_fix": [
            "Use counterbalanced or randomized condition order where scientifically appropriate.",
            "Collect repeated baseline/stress segments within participants rather than one globally ordered baseline-then-stress block.",
            "Match or model activity/task state and test on unseen participants and sessions.",
            "Keep timestamps, condition labels and participant IDs out of the deployed sensor feature vector.",
        ],
    }


def run(dataset: Path, output: Path) -> dict[str, Any]:
    frame = pd.read_csv(dataset)
    report = analyze_frame(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/local/wesad_protocol_confound.json"))
    args = parser.parse_args()
    run(args.dataset, args.output)


if __name__ == "__main__":
    main()
