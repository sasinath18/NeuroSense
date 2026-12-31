"""Nested participant-held-out Transformer tuning for NeuroSense WESAD.

Run from repository root:
  python -m ml_model.transformer_candidate.train_nested --data /path/to/NeuroSense_WESAD_Stress_Features.csv

PyTorch is an optional research dependency. This script does not touch live inference.
"""
from __future__ import annotations
import argparse, json, random, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from .data import build_sequences
from .model import SmallTransformerEncoder

HERE = Path(__file__).resolve().parent
SCHEMA = HERE.parent / "wesad_window_candidate" / "feature_schema.json"
CONFIGS = {
    "transformer_small": {"d_model": 16, "n_heads": 2, "n_layers": 1, "feedforward_dim": 64, "dropout": 0.20},
    "transformer_medium": {"d_model": 32, "n_heads": 4, "n_layers": 1, "feedforward_dim": 128, "dropout": 0.25},
}
SEQ_LEN, STEP_SECONDS = 4, 30.0

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_stress": float(precision_score(y, pred, zero_division=0)),
        "recall_stress": float(recall_score(y, pred, zero_division=0)),
        "f1_stress": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "n_sequences": int(len(y)),
    }

def scale_fit(X):
    scaler = StandardScaler().fit(X.reshape(-1, X.shape[-1]))
    scaled = scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32)
    return scaler, scaled

def train_inner(name, Xtr, ytr, Xv, yv, seed, args, device):
    set_seed(seed)
    scaler, train = scale_fit(Xtr)
    valid = scaler.transform(Xv.reshape(-1, 63)).reshape(Xv.shape).astype(np.float32)
    model = SmallTransformerEncoder(63, SEQ_LEN, **CONFIGS[name]).to(device)
    a, b = torch.from_numpy(train).to(device), torch.from_numpy(valid).to(device)
    ya = torch.from_numpy(ytr.astype(np.float32)).to(device)
    yb = torch.from_numpy(yv.astype(np.float32)).to(device)
    pos, neg = max(1, int((ytr == 1).sum())), max(1, int((ytr == 0).sum()))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-2)
    best, best_epoch, stale = float("inf"), 1, 0
    for epoch in range(1, args.max_epochs + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(a), ya); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.inference_mode(): val_loss = float(loss_fn(model(b), yb).item())
        if val_loss < best - 1e-5: best, best_epoch, stale = val_loss, epoch, 0
        else:
            stale += 1
            if stale >= args.patience: break
    return best_epoch, best

def fit_full(name, X, y, epochs, seed, device):
    set_seed(seed); scaler, scaled = scale_fit(X)
    model = SmallTransformerEncoder(63, SEQ_LEN, **CONFIGS[name]).to(device)
    a = torch.from_numpy(scaled).to(device); target = torch.from_numpy(y.astype(np.float32)).to(device)
    pos, neg = max(1, int((y == 1).sum())), max(1, int((y == 0).sum()))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-2)
    for _ in range(max(1, epochs)):
        model.train(); opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(a), target); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model, scaler

def predict(model, scaler, X, device):
    z = scaler.transform(X.reshape(-1, 63)).reshape(X.shape).astype(np.float32)
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(torch.from_numpy(z).to(device))).cpu().numpy().astype(float)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=SCHEMA)
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts" / "nested_transformer")
    parser.add_argument("--max-epochs", type=int, default=90)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if not args.data.is_file() or not args.schema.is_file(): parser.error("Dataset or feature schema path does not exist")
    if args.max_epochs < 1 or args.patience < 1: parser.error("max-epochs and patience must be positive")
    if args.device == "cuda" and not torch.cuda.is_available(): parser.error("CUDA is not available")
    started = time.perf_counter(); torch.set_num_threads(1); device = torch.device(args.device)
    features = json.loads(args.schema.read_text(encoding="utf-8")).get("feature_columns_in_order")
    if not isinstance(features, list) or len(features) != 63 or len(set(features)) != 63: raise ValueError("Schema must contain 63 unique ordered features")
    frame = pd.read_csv(args.data)
    batch = build_sequences(frame, features, sequence_length=SEQ_LEN, window_step_seconds=STEP_SECONDS)
    X, y, groups = batch.X, batch.y, batch.groups
    participants = sorted(np.unique(groups).tolist())
    if len(participants) < 4: raise ValueError("Need at least four participants for grouped validation")
    tx, lr_rows, rf_rows, folds = [], [], [], []
    for fold, held in enumerate(participants):
        test = groups == held; train = ~test
        Xtr, ytr, gtr, Xte, yte = X[train], y[train], groups[train], X[test], y[test]
        splitter = GroupShuffleSplit(n_splits=1, test_size=max(2, round(0.22 * len(np.unique(gtr)))), random_state=args.seed + fold)
        fit_idx, val_idx = next(splitter.split(Xtr, ytr, gtr))
        candidates = {name: train_inner(name, Xtr[fit_idx], ytr[fit_idx], Xtr[val_idx], ytr[val_idx], args.seed + fold * 20 + i, args, device) for i, name in enumerate(CONFIGS)}
        chosen = min(candidates, key=lambda name: candidates[name][1])
        epochs, val_loss = candidates[chosen]
        model, scaler = fit_full(chosen, Xtr, ytr, epochs, args.seed + fold * 20 + 10, device)
        prob = predict(model, scaler, Xte, device)
        for idx, p in zip(np.flatnonzero(test), prob):
            tx.append({"subject_id": str(groups[idx]), "sequence_start_sec": float(batch.start_seconds[idx]), "actual_stress": int(y[idx]), "stress_probability": float(p), "selected_config": chosen})
        flat_train, flat_test = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
        base_scaler = StandardScaler().fit(flat_train)
        lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed).fit(base_scaler.transform(flat_train), ytr)
        lp = lr.predict_proba(base_scaler.transform(flat_test))[:, list(lr.classes_).index(1)]
        rf = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=2, class_weight="balanced_subsample", random_state=args.seed, n_jobs=-1).fit(flat_train, ytr)
        rp = rf.predict_proba(flat_test)[:, list(rf.classes_).index(1)]
        for idx, p in zip(np.flatnonzero(test), lp): lr_rows.append({"subject_id": str(groups[idx]), "sequence_start_sec": float(batch.start_seconds[idx]), "actual_stress": int(y[idx]), "stress_probability": float(p)})
        for idx, p in zip(np.flatnonzero(test), rp): rf_rows.append({"subject_id": str(groups[idx]), "sequence_start_sec": float(batch.start_seconds[idx]), "actual_stress": int(y[idx]), "stress_probability": float(p)})
        folds.append({"held_out_subject": held, "selected_config": chosen, "selected_epochs": int(epochs), "inner_validation_weighted_bce": float(val_loss), "candidate_validation": {k: {"epochs": int(v[0]), "weighted_bce": float(v[1])} for k, v in candidates.items()}})
        print(f"LOSO {fold + 1}/{len(participants)} held={held} selected={chosen} epoch={epochs}", flush=True)
    dtx = pd.DataFrame(tx).sort_values(["subject_id", "sequence_start_sec"]).reset_index(drop=True)
    dlr = pd.DataFrame(lr_rows).sort_values(["subject_id", "sequence_start_sec"]).reset_index(drop=True)
    drf = pd.DataFrame(rf_rows).sort_values(["subject_id", "sequence_start_sec"]).reset_index(drop=True)
    report_metrics = {
        "transformer_nested": metrics(dtx.actual_stress.to_numpy(int), dtx.stress_probability.to_numpy(float)),
        "logistic_regression": metrics(dlr.actual_stress.to_numpy(int), dlr.stress_probability.to_numpy(float)),
        "random_forest": metrics(drf.actual_stress.to_numpy(int), drf.stress_probability.to_numpy(float)),
    }
    counts = Counter(f["selected_config"] for f in folds)
    final_config = counts.most_common(1)[0][0]
    final_epochs = int(np.median([f["selected_epochs"] for f in folds if f["selected_config"] == final_config]))
    final_model, final_scaler = fit_full(final_config, X, y, final_epochs, args.seed + 1000, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {"artifact_type": "neurosense_wesad_transformer_research_candidate", "selected_config": final_config, "sequence_length": SEQ_LEN,
        "feature_columns": features, "model_config": CONFIGS[final_config], "epochs": final_epochs,
        "model_state_dict": {k: v.detach().cpu() for k, v in final_model.state_dict().items()},
        "scaler_mean": torch.tensor(final_scaler.mean_, dtype=torch.float32), "scaler_scale": torch.tensor(final_scaler.scale_, dtype=torch.float32),
        "probabilities_are_calibrated": False, "deployment_status": "research_only_not_hardware_validated"}
    torch.save(artifact, args.output_dir / "neurosense_transformer_tuned_candidate.pt")
    dtx.to_csv(args.output_dir / "oof_transformer_nested.csv", index=False)
    dlr.to_csv(args.output_dir / "oof_logistic_regression.csv", index=False)
    drf.to_csv(args.output_dir / "oof_random_forest.csv", index=False)
    per_subject = {pid: metrics(g.actual_stress.to_numpy(int), g.stress_probability.to_numpy(float)) for pid, g in dtx.groupby("subject_id")}
    report = {"dataset": args.data.name, "original_window_count": int(len(frame)), "sequence_count": int(len(X)), "participant_count": len(participants),
        "feature_count_per_window": len(features), "sequence_length": SEQ_LEN, "window_step_seconds": STEP_SECONDS, "sequence_span_seconds": 150,
        "validation": "Nested 15-fold LOSO; configuration and early-stop epoch selected only with inner participant-held-out validation, then refit on outer training participants and scored on untouched participant.",
        "inner_selection_metric": "Minimum inner validation weighted BCE", "config_selection_counts": dict(counts),
        "final_full_data_config": final_config, "final_artifact_epochs": final_epochs, "overall_oof_metrics": report_metrics,
        "per_subject_transformer_metrics": per_subject, "threshold": 0.5, "probabilities_are_calibrated": False,
        "limitations": "Only 15 WESAD participants; overlapping 60-second windows use 30-second hops and derived sequences overlap. Not NeuroSense hardware, prospective user or clinical validation. Sensor-domain parity, GSR calibration, independent-user validation and probability calibration remain pending.",
        "elapsed_seconds": round(time.perf_counter() - started, 2), "fold_details": folds}
    (args.output_dir / "nested_transformer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report_metrics, indent=2)); print(f"Artifacts written to {args.output_dir.resolve()}")

if __name__ == "__main__":
    main()
