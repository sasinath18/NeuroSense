# NeuroSense WESAD Transformer candidate

This is an **offline research candidate**. It is not imported by FastAPI and does not change the live Random Forest, dashboard, Render deployment, or firmware.

## Dataset contract

Use the supplied `NeuroSense_WESAD_Stress_Features.csv` locally; the raw feature CSV is intentionally not committed. The inspected file has 883 rows, 15 pseudonymous participants, 63 numerical features, and binary baseline/stress labels. Each row represents a 60-second window with a 30-second start-time step.

The sequence builder creates four consecutive rows (150 seconds from the first start to the final window end). It never crosses participants, time gaps, condition changes, or label transitions. Metadata (`subject_id`, `window_start_sec`, `condition`) is not passed as a model feature. Scaling is fitted separately inside each training fold.

## Train and evaluate

Install the optional dependency:

```bash
python -m pip install -r ml_model/transformer_candidate/requirements-transformer.txt
```

Run from the repository root:

```bash
python -m ml_model.transformer_candidate.train \\
  --data /path/to/NeuroSense_WESAD_Stress_Features.csv \\
  --epochs 25
```

The command runs 15-fold Leave-One-Subject-Out (LOSO) evaluation and compares the Transformer with Logistic Regression and Random Forest on the **same sequence boundaries and held-out participants**. It writes a model artifact, OOF predictions, and a JSON report to the candidate's `artifacts/` directory.

## Experiment on the supplied data

With seed 42, the compact one-layer encoder (16-dimensional representation, 2 attention heads, 25 epochs) produced:

| Model | Balanced accuracy | Stress F1 | ROC-AUC | Accuracy |
|---|---:|---:|---:|---:|
| Transformer Encoder | 81.62% | 74.96% | 89.36% | 81.46% |
| Logistic Regression | **91.57%** | **86.82%** | **97.79%** | **90.16%** |
| Random Forest | 80.77% | 74.76% | 89.98% | 83.48% |

The Transformer did **not** beat Logistic Regression in this experiment. Keep it as a learning/research candidate; do not replace the stronger baseline based on model novelty. Metrics are WESAD sequence-level LOSO results, not live NeuroSense hardware or clinical validation. Per-participant results vary materially; inspect the generated report before drawing conclusions.

## Inference contract and restrictions

Inference accepts exactly one `(4, 63)` feature array, in the saved schema order, and returns a raw uncalibrated stress probability. The saved all-participant artifact is for offline experimentation only. Do not feed MAX30102/MPU6050 readings directly into it: WESAD signal domains, units, sensor placement, sampling rates, and preprocessing are not yet matched to NeuroSense hardware. GSR calibration, sensor parity, external-participant validation, and probability calibration remain blockers. No medical diagnostic claim is supported.
