"""Train/evaluate the research-only WESAD Transformer sequence classifier.

Example:
  python -m ml_model.transformer_candidate.train --data /path/to/NeuroSense_WESAD_Stress_Features.csv
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from .data import build_sequences
from .model import SmallTransformerEncoder

HERE = Path(__file__).resolve().parent
MODEL_CONFIG = {"d_model": 16, "n_heads": 2, "n_layers": 1, "feedforward_dim": 32, "dropout": 0.20}
DEFAULT_SCHEMA = HERE.parent / "wesad_window_candidate" / "feature_schema.json"
DEFAULT_OUTPUT = HERE / "artifacts"
SEQ_LEN = 4
STEP_SECONDS = 30.0


def load_features(schema_path: Path) -> list[str]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    columns = schema.get("feature_columns_in_order")
    if not isinstance(columns, list) or len(columns) != 63 or len(set(columns)) != 63:
        raise ValueError("Expected exactly 63 unique ordered WESAD features")
    return columns


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def metrics(y_true: np.ndarray, probability: np.ndarray) -> dict:
    prediction = (probability >= 0.5).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision_stress": float(precision_score(y_true, prediction, zero_division=0)),
        "recall_stress": float(recall_score(y_true, prediction, zero_division=0)),
        "f1_stress": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if np.unique(y_true).size == 2 else None,
        "mcc": float(matthews_corrcoef(y_true, prediction)),
        "confusion_matrix_labels_0_1": confusion_matrix(y_true, prediction, labels=[0, 1]).tolist(),
        "n_sequences": int(len(y_true)),
    }


def fit_transformer(X_train, y_train, X_test, epochs, seed, device):
    set_seed(seed)
    n_features = X_train.shape[-1]
    scaler = StandardScaler().fit(X_train.reshape(-1, n_features))
    train_scaled = scaler.transform(X_train.reshape(-1, n_features)).reshape(X_train.shape).astype(np.float32)
    test_scaled = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape).astype(np.float32)

    model = SmallTransformerEncoder(n_features=n_features, sequence_length=X_train.shape[1], **MODEL_CONFIG).to(device)
    x_train = torch.from_numpy(train_scaled).to(device)
    y_tensor = torch.from_numpy(y_train.astype(np.float32)).to(device)
    x_test = torch.from_numpy(test_scaled).to(device)
    pos_weight = torch.tensor(
        [max(1, int((y_train == 0).sum())) / max(1, int((y_train == 1).sum()))],
        dtype=torch.float32, device=device,
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_tensor),
        batch_size=len(y_train), shuffle=True, generator=generator, num_workers=0,
    )
    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        probability = torch.sigmoid(model(x_test)).cpu().numpy().astype(np.float64)
    return model, scaler, probability


def run_loso(X, y, groups, starts, epochs, seed, device):
    participants = sorted(np.unique(groups).tolist())
    if len(participants) < 4:
        raise ValueError("At least four participants are required for LOSO evaluation")
    oof = []
    per_subject = {}
    for fold, held_out in enumerate(participants):
        test_mask = groups == held_out
        train_mask = ~test_mask
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        if np.unique(y_train).size != 2 or np.unique(y_test).size != 2:
            raise ValueError(f"LOSO fold for {held_out} does not contain both classes")

        _, _, transformer_p = fit_transformer(
            X_train, y_train, X_test, epochs, seed + fold, device
        )
        flat_train = X_train.reshape(len(X_train), -1)
        flat_test = X_test.reshape(len(X_test), -1)
        lr_scaler = StandardScaler().fit(flat_train)
        lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        lr.fit(lr_scaler.transform(flat_train), y_train)
        lr_p = lr.predict_proba(lr_scaler.transform(flat_test))[:, 1]

        rf = RandomForestClassifier(
            n_estimators=150, max_depth=10, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
        )
        rf.fit(flat_train, y_train)
        rf_p = rf.predict_proba(flat_test)[:, list(rf.classes_).index(1)]

        per_subject[str(held_out)] = {
            "sequences": int(test_mask.sum()),
            "transformer": metrics(y_test, transformer_p),
            "logistic_regression": metrics(y_test, lr_p),
            "random_forest": metrics(y_test, rf_p),
        }
        for local, global_i in enumerate(np.flatnonzero(test_mask)):
            oof.append({
                "subject_id": str(groups[global_i]),
                "sequence_start_sec": float(starts[global_i]),
                "actual_stress": int(y[global_i]),
                "transformer_stress_probability": float(transformer_p[local]),
                "transformer_predicted_stress": int(transformer_p[local] >= 0.5),
                "logistic_regression_stress_probability": float(lr_p[local]),
                "random_forest_stress_probability": float(rf_p[local]),
            })

    predictions = pd.DataFrame(oof).sort_values(["subject_id", "sequence_start_sec"]).reset_index(drop=True)
    overall = {}
    for name, column in [
        ("transformer", "transformer_stress_probability"),
        ("logistic_regression", "logistic_regression_stress_probability"),
        ("random_forest", "random_forest_stress_probability"),
    ]:
        overall[name] = metrics(
            predictions.actual_stress.to_numpy(dtype=np.int64),
            predictions[column].to_numpy(dtype=np.float64),
        )
    report = {
        "evaluation": "Leave-One-Subject-Out (LOSO)",
        "participant_count": len(participants),
        "sequence_length_windows": SEQ_LEN,
        "window_step_seconds": STEP_SECONDS,
        "sequence_span_seconds": 150,
        "epochs_per_fold": epochs,
        "device": str(device),
        "model_config": MODEL_CONFIG,
        "overall_oof_metrics": overall,
        "per_subject_metrics": per_subject,
        "probabilities_are_calibrated": False,
    }
    return report, predictions


def fit_final_artifact(X, y, features, epochs, seed, device, output_path):
    """Refit on all research participants; this artifact is not an external test."""
    set_seed(seed)
    scaler = StandardScaler().fit(X.reshape(-1, X.shape[-1]))
    scaled = scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32)
    model = SmallTransformerEncoder(n_features=X.shape[-1], sequence_length=X.shape[1], **MODEL_CONFIG).to(device)
    x = torch.from_numpy(scaled).to(device)
    target = torch.from_numpy(y.astype(np.float32)).to(device)
    weight = torch.tensor(
        [max(1, int((y == 0).sum())) / max(1, int((y == 1).sum()))],
        dtype=torch.float32, device=device,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, target),
        batch_size=len(y), shuffle=True, generator=generator, num_workers=0,
    )
    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "artifact_type": "neurosense_wesad_transformer_research_candidate",
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "scaler_mean": torch.tensor(scaler.mean_, dtype=torch.float32),
        "scaler_scale": torch.tensor(scaler.scale_, dtype=torch.float32),
        "feature_columns": list(features),
        "sequence_length": int(X.shape[1]),
        "model_config": MODEL_CONFIG,
        "labels": {"0": "baseline", "1": "stress"},
        "probabilities_are_calibrated": False,
        "deployment_status": "research_only_not_hardware_validated",
    }, output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local WESAD feature CSV; not bundled")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 500:
        parser.error("--epochs must be between 1 and 500")
    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    start = time.perf_counter()
    torch.set_num_threads(1)
    features = load_features(args.schema)
    frame = pd.read_csv(args.data)
    batch = build_sequences(frame, features, sequence_length=SEQ_LEN, step_seconds=STEP_SECONDS)
    device = torch.device(args.device)
    report, oof = run_loso(batch.X, batch.y, batch.groups, batch.start_seconds, args.epochs, args.seed, device)
    fit_final_artifact(batch.X, batch.y, batch.feature_columns, args.epochs, args.seed, device,
                       args.output_dir / "neurosense_wesad_transformer_candidate.pt")
    report.update({
        "dataset": args.data.name,
        "original_window_rows": int(len(frame)),
        "sequence_count": int(len(batch.y)),
        "feature_count": int(batch.X.shape[-1]),
        "class_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(batch.y, return_counts=True))},
        "participant_ids": sorted(np.unique(batch.groups).tolist()),
        "sequence_rule": "4 contiguous 60-second windows, 30-second step; same participant, condition and label",
        "scaling": "StandardScaler fitted on training participants only within each fold",
        "final_artifact_note": "The all-participant artifact is research-only and is not used to compute LOSO metrics.",
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    oof.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    print(json.dumps(report["overall_oof_metrics"], indent=2))
    print(f"Sequences: {len(batch.y)} | Participants: {len(np.unique(batch.groups))}")
    print(f"Artifacts: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
