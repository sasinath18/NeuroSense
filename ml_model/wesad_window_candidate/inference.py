"""Research-only inference helper for the NeuroSense WESAD window candidate.

This module is intentionally not imported by the live FastAPI backend. The
candidate expects aligned raw WESAD-domain signals for one 60-second window:
EDA 4 Hz, BVP 64 Hz, temperature 4 Hz and 3-axis acceleration 32 Hz.
NeuroSense hardware equivalence has not been established.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = HERE / "NeuroSense_WESAD_Stress_Model.joblib"
DEFAULT_SCHEMA_PATH = HERE / "feature_schema.json"
WINDOW_SECONDS = 60
EXPECTED_FS = {"EDA": 4, "BVP": 64, "TEMP": 4, "ACC": 32}
MIN_SAMPLE_COVERAGE = 0.80


def load_schema(schema_path: str | Path = DEFAULT_SCHEMA_PATH) -> list[str]:
    """Read and validate the ordered 63-feature input contract."""
    schema_path = Path(schema_path)
    if not schema_path.is_file():
        raise FileNotFoundError(f"WESAD feature schema not found: {schema_path}")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    columns = schema.get("feature_columns_in_order")
    if not isinstance(columns, list) or len(columns) != 63 or len(set(columns)) != 63:
        raise ValueError("Feature schema must declare 63 unique ordered feature names.")
    if schema.get("sampling_rates_hz") != EXPECTED_FS or schema.get("window_seconds") != WINDOW_SECONDS:
        raise ValueError("Feature schema sampling rates/window do not match this inference contract.")
    return columns


def load_artifacts(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
) -> tuple[Any, list[str]]:
    """Load the fitted pipeline and enforce model/schema compatibility."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"WESAD candidate model not found: {model_path}")
    columns = load_schema(schema_path)
    model = joblib.load(model_path)
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("WESAD candidate must expose predict_proba().")
    if getattr(model, "n_features_in_", None) != len(columns):
        raise ValueError("Model feature count does not match the feature schema.")
    model_columns = getattr(model, "feature_names_in_", None)
    if model_columns is not None and list(model_columns) != columns:
        raise ValueError("Model feature order does not match feature_schema.json.")
    if set(np.asarray(getattr(model, "classes_", [])).tolist()) != {0, 1}:
        raise ValueError("Model must contain baseline=0 and stress=1 classes.")
    return model, columns


def _validated_signal(name: str, values: Any) -> np.ndarray:
    """Validate one exact-length signal window while preserving dropout positions."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} input must be a one-dimensional signal array.")
    expected = WINDOW_SECONDS * EXPECTED_FS[name]
    if array.size != expected:
        raise ValueError(
            f"{name} has {array.size} samples; exactly {expected} are required "
            f"for a {WINDOW_SECONDS}-second window at {EXPECTED_FS[name]} Hz."
        )
    required = int(np.ceil(expected * MIN_SAMPLE_COVERAGE))
    finite_count = int(np.isfinite(array).sum())
    if finite_count < required:
        raise ValueError(
            f"{name} has {finite_count} finite samples; at least {required} are required "
            f"for a {WINDOW_SECONDS}-second window."
        )
    # Keep the original timeline. Removing missing samples would join samples
    # from opposite sides of a dropout and create artificial adjacent deltas.
    return array


def _add_stats(output: dict[str, float], prefix: str, values: np.ndarray) -> None:
    timeline = np.asarray(values, dtype=np.float64).reshape(-1)
    finite_mask = np.isfinite(timeline)
    finite_values = timeline[finite_mask]
    if finite_values.size < 5:
        raise ValueError(f"Not enough finite samples for {prefix}.")
    output[prefix + "_mean"] = float(np.mean(finite_values))
    output[prefix + "_std"] = float(np.std(finite_values))
    output[prefix + "_min"] = float(np.min(finite_values))
    output[prefix + "_max"] = float(np.max(finite_values))
    output[prefix + "_median"] = float(np.median(finite_values))
    output[prefix + "_q25"] = float(np.percentile(finite_values, 25))
    output[prefix + "_q75"] = float(np.percentile(finite_values, 75))
    output[prefix + "_rms"] = float(np.sqrt(np.mean(finite_values ** 2)))
    # Only calculate deltas across truly adjacent, finite samples. Never bridge
    # a dropout by compressing the signal timeline first.
    adjacent_pairs = finite_mask[:-1] & finite_mask[1:]
    adjacent_differences = np.diff(timeline)[adjacent_pairs]
    if adjacent_differences.size == 0:
        raise ValueError(f"Not enough adjacent finite samples for {prefix} deltas.")
    output[prefix + "_diff_std"] = float(np.std(adjacent_differences))


def extract_window_features(
    eda: Any,
    bvp: Any,
    temp: Any,
    acc_xyz: Any,
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, float]:
    """Extract the 63 schema-ordered features from one aligned 60s window.

    This function does not resample or calibrate signals. The signal units,
    sample rates, filtering and sensor placement must match WESAD training.
    Raw NeuroSense ADC counts must never be passed as calibrated conductance.
    """
    signals = {
        "EDA": _validated_signal("EDA", eda),
        "BVP": _validated_signal("BVP", bvp),
        "TEMP": _validated_signal("TEMP", temp),
    }
    acc = np.asarray(acc_xyz, dtype=np.float64)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("ACC input must have shape (samples, 3).")
    expected_acc = WINDOW_SECONDS * EXPECTED_FS["ACC"]
    if acc.shape[0] != expected_acc:
        raise ValueError(
            f"ACC has {acc.shape[0]} rows; exactly {expected_acc} are required "
            f"for a {WINDOW_SECONDS}-second window at {EXPECTED_FS['ACC']} Hz."
        )
    valid_acc_rows = np.isfinite(acc).all(axis=1)
    required_acc = int(np.ceil(expected_acc * MIN_SAMPLE_COVERAGE))
    finite_acc_rows = int(valid_acc_rows.sum())
    if finite_acc_rows < required_acc:
        raise ValueError(
            f"ACC has {finite_acc_rows} fully finite rows; at least {required_acc} are required."
        )

    features: dict[str, float] = {}
    for name in ("EDA", "BVP", "TEMP"):
        _add_stats(features, name, signals[name])
    for axis_index, axis_name in enumerate(("x", "y", "z")):
        _add_stats(features, f"ACC_{axis_name}", acc[:, axis_index])
    acc_magnitude = np.full(expected_acc, np.nan, dtype=np.float64)
    acc_magnitude[valid_acc_rows] = np.linalg.norm(acc[valid_acc_rows], axis=1)
    _add_stats(features, "ACC_magnitude", acc_magnitude)

    columns = load_schema(schema_path)
    if list(features) != columns:
        raise RuntimeError("Extracted feature order does not match the trained schema.")
    return features


def predict_features(
    feature_values: dict[str, Any],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    """Predict only from a complete, finite 63-feature vector.

    The returned probability is raw model output, not calibrated confidence.
    """
    model, columns = load_artifacts(model_path, schema_path)
    if not isinstance(feature_values, dict) or set(feature_values) != set(columns):
        raise ValueError("Input must contain exactly the 63 named training features.")
    try:
        values = [float(feature_values[name]) for name in columns]
    except (TypeError, ValueError) as exc:
        raise ValueError("Every model feature must be numeric.") from exc
    vector = np.asarray(values, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError("All 63 model features must be finite; incomplete modalities are not accepted.")

    frame = pd.DataFrame([vector], columns=columns)
    probabilities = np.asarray(model.predict_proba(frame), dtype=np.float64)
    stress_probability = float(probabilities[0, list(model.classes_).index(1)])
    return {
        "label": "stress" if stress_probability >= 0.5 else "baseline",
        "stress_probability": stress_probability,
        "probability_is_calibrated": False,
        "model": "LogisticRegression",
        "input_window_seconds": WINDOW_SECONDS,
        "feature_count": len(columns),
        "deployment_status": "research_candidate_not_hardware_validated",
    }


def predict_window(
    eda: Any,
    bvp: Any,
    temp: Any,
    acc_xyz: Any,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    features = extract_window_features(eda, bvp, temp, acc_xyz, schema_path=schema_path)
    return predict_features(features, model_path=model_path, schema_path=schema_path)
