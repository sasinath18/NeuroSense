"""Offline-only, fail-closed inference for a saved Transformer candidate."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import SmallTransformerEncoder


def load_artifact(path: str | Path):
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Transformer artifact not found: {artifact_path}")
    payload = torch.load(artifact_path, map_location="cpu", weights_only=True)
    if payload.get("artifact_type") != "neurosense_wesad_transformer_research_candidate":
        raise ValueError("Unrecognized Transformer artifact")
    columns = payload.get("feature_columns")
    if not isinstance(columns, list) or len(columns) != 63 or len(set(columns)) != 63:
        raise ValueError("Artifact must declare exactly 63 ordered features")
    if int(payload.get("sequence_length", 0)) != 4:
        raise ValueError("This candidate requires exactly four windows")
    model = SmallTransformerEncoder(
        n_features=63, sequence_length=4, **payload["model_config"]
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, payload


def predict_sequence(feature_sequence: Any, artifact_path: str | Path) -> dict:
    values = np.asarray(feature_sequence, dtype=np.float32)
    if values.shape != (4, 63):
        raise ValueError(f"Expected shape (4, 63), received {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Feature sequence contains non-finite values")
    model, payload = load_artifact(artifact_path)
    mean = payload["scaler_mean"].cpu().numpy()
    scale = payload["scaler_scale"].cpu().numpy()
    if mean.shape != (63,) or scale.shape != (63,) or np.any(scale <= 0):
        raise ValueError("Saved scaler metadata is invalid")
    scaled = (values - mean) / scale
    with torch.inference_mode():
        logit = model(torch.from_numpy(scaled[None, ...])).item()
        probability = float(torch.sigmoid(torch.tensor(logit)).item())
    return {
        "label": "stress" if probability >= 0.5 else "baseline",
        "stress_probability": probability,
        "probability_is_calibrated": False,
        "deployment_status": "research_candidate_not_hardware_validated",
    }
