#!/usr/bin/env python3
"""Package a validated face-only stress model for checksum-pinned deployment.

This command accepts only an authorised EmpathicSchool model whose complete
participant-held-out evaluation and three independent deployment gates have
already passed. It never creates or marks a validation report as passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT_DIR / "ml_model" / "face_stress_model.joblib"
DEFAULT_EVALUATION = ROOT_DIR / "ml_model" / "face_stress_evaluation.json"
DEFAULT_VALIDATION = ROOT_DIR / "ml_model" / "face_stress_validation.json"
DEFAULT_OUTPUT = ROOT_DIR / "data" / "local" / "face_stress_artifacts.zip"

MAX_SIZES = {
    "face_stress_model.joblib": 250 * 1024 * 1024,
    "face_stress_evaluation.json": 10 * 1024 * 1024,
    "face_stress_validation.json": 1 * 1024 * 1024,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise ValueError(f"{name} is not valid JSON.") from error
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain a JSON object.")
    return value


def validate_artifacts(
    model_path: Path,
    evaluation_path: Path,
    validation_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    paths = {
        "face_stress_model.joblib": Path(model_path),
        "face_stress_evaluation.json": Path(evaluation_path),
        "face_stress_validation.json": Path(validation_path),
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required artifact is missing: {name}")
        if path.stat().st_size <= 0 or path.stat().st_size > MAX_SIZES[name]:
            raise ValueError(f"Artifact is empty or exceeds its allowed size: {name}")

    # Only load a local artifact produced by the trusted training workflow.
    model_bundle = joblib.load(paths["face_stress_model.joblib"])
    if not isinstance(model_bundle, dict):
        raise ValueError("Face-stress model artifact has an unsupported format.")
    model = model_bundle.get("model")
    feature_columns = model_bundle.get("feature_columns")
    if (
        model_bundle.get("dataset") != "EmpathicSchool"
        or model_bundle.get("feature_extractor") != "MediaPipe Face Landmarker blendshapes"
        or model_bundle.get("feature_contract_version") != "1.0.0"
        or not isinstance(feature_columns, list)
        or not feature_columns
        or any(
            not isinstance(column, str)
            or not column.startswith("blendshape_")
            or not column.endswith(("_mean", "_std"))
            for column in feature_columns
        )
        or not hasattr(model, "predict_proba")
        or {int(value) for value in getattr(model, "classes_", [])} != {0, 1, 2}
    ):
        raise ValueError("Model artifact does not match the approved face-only stress contract.")

    evaluation = _read_json(Path(evaluation_path), "Evaluation report")
    evaluation_metrics = evaluation.get("evaluation", {})
    total = int(evaluation_metrics.get("windows", 0))
    evaluated = int(evaluation_metrics.get("evaluated_windows", 0))
    omitted = int(evaluation_metrics.get("not_evaluated_windows", total - evaluated))
    participants = int(evaluation_metrics.get("participants", evaluation.get("participant_count", 0)))
    folds = evaluation_metrics.get("folds")
    held_out_participants = [
        str(fold.get("held_out_participant", "")).strip()
        for fold in folds
        if isinstance(fold, dict)
    ] if isinstance(folds, list) else []
    folds_complete = (
        isinstance(folds, list)
        and len(folds) == participants
        and len(set(held_out_participants)) == participants
        and all(held_out_participants)
    )
    probability_diagnostics = evaluation_metrics.get("probability_diagnostics")
    try:
        diagnostic_values = (
            float(probability_diagnostics["multiclass_brier_score"]),
            float(probability_diagnostics["high_stress_probability_brier_score"]),
            float(probability_diagnostics["log_loss"]),
            float(probability_diagnostics["top_label_expected_calibration_error"]),
        )
        diagnostics_complete = (
            probability_diagnostics.get("probability_source")
            == "participant-held-out raw predict_proba"
            and probability_diagnostics.get("post_hoc_calibration_applied") is False
            and all(np.isfinite(value) for value in diagnostic_values)
            and 0 <= diagnostic_values[0] <= 2
            and 0 <= diagnostic_values[1] <= 1
            and diagnostic_values[2] >= 0
            and 0 <= diagnostic_values[3] <= 1
            and isinstance(probability_diagnostics.get("reliability_bins"), list)
        )
    except (KeyError, TypeError, ValueError):
        diagnostics_complete = False

    try:
        report_window_seconds = float(evaluation.get("window_seconds", -1))
        report_step_seconds = float(evaluation.get("step_seconds", -1))
        bundle_window_seconds = float(model_bundle.get("window_seconds", -2))
        bundle_step_seconds = float(model_bundle.get("step_seconds", -2))
        timing_contract_ok = (
            report_window_seconds == bundle_window_seconds == 20.0
            and report_step_seconds == bundle_step_seconds == 5.0
        )
    except (TypeError, ValueError):
        timing_contract_ok = False

    if (
        evaluation.get("dataset_name") != "EmpathicSchool"
        or evaluation.get("feature_columns") != feature_columns
        or evaluation.get("feature_contract_version") != model_bundle.get("feature_contract_version")
        or not timing_contract_ok
        or evaluation_metrics.get("validation") != "Leave-One-Subject-Out (LOSO)"
        or participants < 4
        or not folds_complete
        or not diagnostics_complete
        or total <= 0
        or evaluated != total
        or omitted != 0
    ):
        raise ValueError("Complete EmpathicSchool participant-held-out evaluation is required.")

    validation = _read_json(Path(validation_path), "Independent validation report")
    if validation.get("artifact_sha256") != sha256_file(Path(model_path)):
        raise ValueError("Validation report does not match the supplied model SHA-256.")
    required_gates = (
        "feature_parity",
        "independent_validation",
        "probability_calibration",
    )
    if any(
        not isinstance(validation.get(gate), dict)
        or validation[gate].get("status") != "passed"
        for gate in required_gates
    ):
        raise ValueError(
            "Feature parity, independent-user validation and probability calibration "
            "must all be independently marked passed before packaging."
        )

    return model_bundle, evaluation, validation


def package_artifacts(
    model_path: Path,
    evaluation_path: Path,
    validation_path: Path,
    output_path: Path,
) -> str:
    validate_artifacts(model_path, evaluation_path, validation_path)
    sources = (
        ("face_stress_model.joblib", Path(model_path)),
        ("face_stress_evaluation.json", Path(evaluation_path)),
        ("face_stress_validation.json", Path(validation_path)),
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with zipfile.ZipFile(
            temporary_output, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for archive_name, source_path in sources:
                archive.write(source_path, arcname=archive_name)
        if temporary_output.stat().st_size > 300 * 1024 * 1024:
            raise ValueError("Packaged artifact bundle exceeds 300 MB.")
        temporary_output.replace(output_path)
    finally:
        temporary_output.unlink(missing_ok=True)
    return sha256_file(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    checksum = package_artifacts(
        args.model, args.evaluation, args.validation, args.output
    )
    print(f"Artifact bundle: {args.output}")
    print(f"SHA-256: {checksum}")
    print("Upload this ZIP to Google Drive with Viewer access, then configure the URL and SHA-256 in Render.")
