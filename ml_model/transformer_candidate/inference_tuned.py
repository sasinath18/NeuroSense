"""Offline inference for the refined NeuroSense WESAD Transformer candidate."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn

class _Net(nn.Module):
    def __init__(self, cfg: dict[str, Any], sequence_length: int = 4):
        super().__init__()
        self.p = nn.Linear(63, int(cfg["d_model"]))
        self.pos = nn.Parameter(torch.zeros(1, sequence_length, int(cfg["d_model"])))
        layer = nn.TransformerEncoderLayer(
            d_model=int(cfg["d_model"]), nhead=int(cfg["n_heads"]),
            dim_feedforward=int(cfg["ff"]), dropout=float(cfg["drop"]),
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, int(cfg["n_layers"]), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(int(cfg["d_model"]))
        self.head = nn.Sequential(nn.Dropout(float(cfg["drop"])), nn.Linear(int(cfg["d_model"]), 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc(self.p(x) + self.pos)
        return self.head(self.norm(z.mean(1))).squeeze(-1)

def load_artifact(path: str | Path):
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Transformer artifact not found: {artifact_path}")
    payload = torch.load(artifact_path, map_location="cpu", weights_only=True)
    if payload.get("artifact_type") != "neurosense_wesad_transformer_research_candidate":
        raise ValueError("Unsupported Transformer artifact type")
    if int(payload.get("sequence_length", 0)) != 4:
        raise ValueError("This inference helper requires four consecutive windows")
    columns = payload.get("feature_columns")
    if not isinstance(columns, list) or len(columns) != 63 or len(set(columns)) != 63:
        raise ValueError("Artifact must contain 63 ordered feature names")
    model = _Net(payload["model_config"], 4)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    mean, scale = payload["scaler_mean"].cpu().numpy(), payload["scaler_scale"].cpu().numpy()
    if mean.shape != (63,) or scale.shape != (63,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Artifact scaler values are invalid")
    return model, payload

def predict_sequence(feature_sequence: Any, artifact_path: str | Path) -> dict[str, Any]:
    values = np.asarray(feature_sequence, dtype=np.float32)
    if values.shape != (4, 63):
        raise ValueError(f"Expected shape (4, 63), received {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Feature sequence contains missing or non-finite values")
    model, payload = load_artifact(artifact_path)
    mean, scale = payload["scaler_mean"].cpu().numpy(), payload["scaler_scale"].cpu().numpy()
    normalized = ((values - mean) / scale).astype(np.float32)
    with torch.inference_mode():
        logit = float(model(torch.from_numpy(normalized[None, ...])).item())
        probability = float(torch.sigmoid(torch.tensor(logit)).item())
    threshold = float(payload.get("decision_threshold", 0.5))
    return {
        "label": "stress" if probability >= threshold else "baseline",
        "stress_probability": probability,
        "decision_threshold": threshold,
        "probability_is_calibrated": False,
        "model": "TransformerEncoder",
        "deployment_status": "research_candidate_not_hardware_validated",
    }
