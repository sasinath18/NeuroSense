"""Research-only late-fusion training for synchronized wearable + face stress predictions.

Input rows must contain participant-held-out (OOF) predictions from both
modalities, aligned to the same participant, session and time window, plus one
shared ground-truth binary stress label. This script never creates labels and
never treats model predictions as ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS = [
    "participant_id",
    "wearable_session_id",
    "face_session_id",
    "wearable_window_start_seconds",
    "wearable_window_end_seconds",
    "face_window_start_seconds",
    "face_window_end_seconds",
    "stress_label",
    "label_source",
    "wearable_stress_probability_oof",
    "face_stress_probability_oof",
    "wearable_held_out_participant",
    "face_held_out_participant",
    "face_window_count",
]
FEATURE_SETS = {
    "wearable_only": ["wearable_stress_probability_oof"],
    "face_only": ["face_stress_probability_oof"],
    "late_fusion": [
        "wearable_stress_probability_oof",
        "face_stress_probability_oof",
    ],
}
ALIGNMENT_TOLERANCE_SECONDS = 0.5
MIN_PARTICIPANTS = 4
SCHEMA_VERSION = "1.0.0"


def validate_paired_frame(
    frame: pd.DataFrame,
    *,
    alignment_tolerance_seconds: float = ALIGNMENT_TOLERANCE_SECONDS,
    min_participants: int = MIN_PARTICIPANTS,
) -> pd.DataFrame:
    """Validate paired OOF predictions and return a clean defensive copy."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Paired fusion dataset must be a non-empty DataFrame.")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Paired fusion dataset is missing required columns: {missing}")

    data = frame.loc[:, REQUIRED_COLUMNS].copy()
    text_columns = [
        "participant_id", "wearable_session_id", "face_session_id",
        "label_source", "wearable_held_out_participant",
        "face_held_out_participant",
    ]
    for column in text_columns:
        data[column] = data[column].astype("string").str.strip()
        if data[column].isna().any() or data[column].eq("").any():
            raise ValueError(f"{column} contains a blank value.")

    if not data["wearable_session_id"].equals(data["face_session_id"]):
        raise ValueError("Wearable and face rows must refer to the same session.")
    if not data["wearable_held_out_participant"].equals(data["participant_id"]):
        raise ValueError("Wearable OOF metadata must identify this participant as held out.")
    if not data["face_held_out_participant"].equals(data["participant_id"]):
        raise ValueError("Face OOF metadata must identify this participant as held out.")
    if data["label_source"].nunique() != 1:
        raise ValueError("Use one consistent, documented ground-truth label_source per dataset.")
    if data["label_source"].iloc[0] not in {"self_report", "validated_protocol_label"}:
        raise ValueError("label_source must be self_report or validated_protocol_label.")

    numeric_columns = [
        "wearable_window_start_seconds", "wearable_window_end_seconds",
        "face_window_start_seconds", "face_window_end_seconds",
        "stress_label", "wearable_stress_probability_oof",
        "face_stress_probability_oof", "face_window_count",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(data[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} contains a missing or non-finite value.")

    labels = data["stress_label"].to_numpy(dtype=float)
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("stress_label must be binary: 0=no stress, 1=stress.")
    for column in ("wearable_stress_probability_oof", "face_stress_probability_oof"):
        values = data[column].to_numpy(dtype=float)
        if ((values < 0.0) | (values > 1.0)).any():
            raise ValueError(f"{column} must contain probabilities in [0, 1].")

    for prefix in ("wearable", "face"):
        starts = data[f"{prefix}_window_start_seconds"].to_numpy(dtype=float)
        ends = data[f"{prefix}_window_end_seconds"].to_numpy(dtype=float)
        if (ends <= starts).any():
            raise ValueError(f"{prefix} windows must have positive duration.")
    start_delta = np.abs(
        data["wearable_window_start_seconds"].to_numpy(dtype=float)
        - data["face_window_start_seconds"].to_numpy(dtype=float)
    )
    end_delta = np.abs(
        data["wearable_window_end_seconds"].to_numpy(dtype=float)
        - data["face_window_end_seconds"].to_numpy(dtype=float)
    )
    if (start_delta > alignment_tolerance_seconds).any() or (
        end_delta > alignment_tolerance_seconds
    ).any():
        raise ValueError("Wearable and face windows are not time-aligned within tolerance.")

    counts = data["face_window_count"].to_numpy(dtype=float)
    if (counts < 1).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("face_window_count must be a positive integer for every paired window.")

    duplicate_key = [
        "participant_id", "wearable_session_id",
        "wearable_window_start_seconds", "wearable_window_end_seconds",
    ]
    if data.duplicated(duplicate_key).any():
        raise ValueError("Duplicate participant/session/time windows are not allowed.")

    participants = data["participant_id"].nunique()
    if participants < min_participants:
        raise ValueError(
            f"At least {min_participants} participants are required for participant-held-out evaluation; "
            f"found {participants}."
        )
    if set(data["stress_label"].astype(int).unique()) != {0, 1}:
        raise ValueError("The paired dataset must contain both no-stress and stress labels.")
    return data.reset_index(drop=True)


def _make_model() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42
        )),
    ])


def _metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float | None]:
    prediction = (probability >= 0.5).astype(int)
    auc = (
        float(roc_auc_score(y_true, probability))
        if len(np.unique(y_true)) == 2 else None
    )
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "stress_precision": float(precision_score(y_true, prediction, zero_division=0)),
        "stress_recall": float(recall_score(y_true, prediction, zero_division=0)),
        "stress_f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": auc,
        "mcc": float(matthews_corrcoef(y_true, prediction)),
    }


def evaluate_loso(
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Create participant-held-out predictions for every paired row."""
    x = frame[feature_columns].to_numpy(dtype=float)
    y = frame["stress_label"].to_numpy(dtype=int)
    groups = frame["participant_id"].to_numpy()
    splitter = LeaveOneGroupOut()
    probabilities = np.full(len(frame), np.nan, dtype=float)
    folds: list[dict[str, Any]] = []

    for train_indices, test_indices in splitter.split(x, y, groups):
        train_labels = np.unique(y[train_indices])
        if len(train_labels) != 2:
            held_out = str(groups[test_indices[0]])
            raise ValueError(
                f"LOSO fold for {held_out} has only one class in training. "
                "Collect more participant-diverse paired labels before training."
            )
        model = _make_model()
        model.fit(x[train_indices], y[train_indices])
        probabilities[test_indices] = model.predict_proba(x[test_indices])[:, 1]
        held_out = str(groups[test_indices[0]])
        folds.append({
            "held_out_participant": held_out,
            "test_windows": int(len(test_indices)),
            "metrics": _metrics(y[test_indices], probabilities[test_indices]),
        })

    if not np.isfinite(probabilities).all():
        raise RuntimeError("LOSO evaluation did not produce an OOF prediction for every row.")
    return {
        "validation": "Leave-One-Participant-Out (LOSO)",
        "participants": int(frame["participant_id"].nunique()),
        "windows": int(len(frame)),
        "evaluated_windows": int(np.isfinite(probabilities).sum()),
        "not_evaluated_windows": int((~np.isfinite(probabilities)).sum()),
        "metrics": _metrics(y, probabilities),
        "folds": folds,
    }


def train_paired_fusion(
    input_csv: str | Path,
    model_path: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    """Evaluate both unimodal baselines and late fusion, then save a research artifact."""
    input_csv = Path(input_csv)
    if not input_csv.is_file():
        raise FileNotFoundError(f"Paired OOF prediction CSV not found: {input_csv}")
    frame = validate_paired_frame(pd.read_csv(input_csv))

    comparisons = {
        name: evaluate_loso(frame, columns)
        for name, columns in FEATURE_SETS.items()
    }
    feature_columns = FEATURE_SETS["late_fusion"]
    final_model = _make_model()
    final_model.fit(
        frame[feature_columns].to_numpy(dtype=float),
        frame["stress_label"].to_numpy(dtype=int),
    )

    model_path = Path(model_path)
    report_path = Path(report_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": final_model,
        "artifact_type": "neurosense_research_late_fusion",
        "schema_version": SCHEMA_VERSION,
        "feature_columns": feature_columns,
        "class_names": {"0": "no_stress", "1": "stress"},
        "label_source": str(frame["label_source"].iloc[0]),
        "input_contract": {
            "paired_session_required": True,
            "participant_held_out_oof_predictions_required": True,
            "maximum_window_alignment_error_seconds": ALIGNMENT_TOLERANCE_SECONDS,
            "face_probability_definition": "P(low_stress) + P(high_stress), aggregated to the wearable window",
        },
        "deployment_status": "research_candidate_not_independently_validated",
        "probabilities_calibrated": False,
    }
    report = {
        "dataset": input_csv.name,
        "label_source": str(frame["label_source"].iloc[0]),
        "target": "binary ground-truth stress label (0=no stress, 1=stress)",
        "rows": int(len(frame)),
        "participants": int(frame["participant_id"].nunique()),
        "participants_list": sorted(frame["participant_id"].astype(str).unique().tolist()),
        "evaluation": comparisons,
        "deployment_status": "research_candidate_not_independently_validated",
        "probability_calibration": "not established; do not call raw outputs confidence",
        "limitations": [
            "OOF provenance is declared by input metadata and must be verified at data preparation.",
            "This is external paired-session evaluation, not proof of clinical validity.",
            "The final artifact is not integrated into the live backend or dashboard.",
        ],
    }
    joblib.dump(artifact, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def predict_fusion(
    wearable_stress_probability: float,
    face_stress_probability: float,
    *,
    model_path: str | Path,
) -> dict[str, Any]:
    """Run the research artifact; returned probability is explicitly uncalibrated."""
    values = np.asarray(
        [wearable_stress_probability, face_stress_probability], dtype=float
    )
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Both modality probabilities must be finite values in [0, 1].")
    artifact = joblib.load(Path(model_path))
    if (
        not isinstance(artifact, dict)
        or artifact.get("artifact_type") != "neurosense_research_late_fusion"
        or artifact.get("schema_version") != SCHEMA_VERSION
        or artifact.get("feature_columns") != FEATURE_SETS["late_fusion"]
    ):
        raise ValueError("Fusion model artifact does not match the research input contract.")
    probability = float(artifact["model"].predict_proba(values.reshape(1, -1))[0, 1])
    return {
        "label": "stress" if probability >= 0.5 else "no_stress",
        "stress_probability": probability,
        "probability_is_calibrated": False,
        "deployment_status": artifact["deployment_status"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a research-only late-fusion model from paired participant-held-out OOF predictions."
    )
    parser.add_argument("--input", required=True, type=Path, help="CSV of aligned paired OOF predictions and shared labels.")
    parser.add_argument("--model-out", type=Path, default=Path("ml_model/multimodal_fusion_model.joblib"))
    parser.add_argument("--report-out", type=Path, default=Path("ml_model/multimodal_fusion_evaluation.json"))
    args = parser.parse_args()
    report = train_paired_fusion(args.input, args.model_out, args.report_out)
    print(json.dumps({
        "status": report["deployment_status"],
        "rows": report["rows"],
        "participants": report["participants"],
        "comparisons": {
            name: result["metrics"]
            for name, result in report["evaluation"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
