# NeuroSense WESAD window model — research candidate

This folder packages the **Logistic Regression** model trained from the WESAD-derived 60-second feature table. It is a research candidate and is deliberately **not imported by the deployed FastAPI backend**.

## Reproduced 5-fold grouped evaluation

The packaged 883-row feature table was found in the user's Library package and rerun locally. The fold membership, per-fold metrics and pooled metrics reproduce the committed training report exactly with this pipeline:

- `SimpleImputer(strategy="median")`
- `RobustScaler()`
- `LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=42)`
- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`

| Metric | Reproduced result |
|---|---:|
| Windows / participants / features | 883 / 15 / 63 |
| Accuracy | **86.52%** |
| Balanced accuracy | **86.32%** |
| Stress precision | 78.36% |
| Stress recall | 85.62% |
| Stress F1 | 81.83% |
| ROC-AUC | 94.29% |
| MCC | 0.7133 |
| Raw OOF Brier score | 0.1004 |
| Raw OOF 10-bin ECE | 0.0562 |

Participant balanced accuracy from the reconstructed, report-consistent OOF predictions has mean 86.35%, sample SD 12.20 percentage points, and range **50%–100%** (S7 to S4). The fold-wise values also reproduce the five groups and fold metrics in the report. Brier/ECE are raw-probability diagnostics, not probability calibration.

### Supplied OOF export discrepancy

The Library package also contains an older `NeuroSense_WESAD_OOF_Predictions.csv` and `NeuroSense_WESAD_Subject_Performance.csv`. Their pooled confusion matrix happens to match the training report, but the row-level labels/predictions and subject-level metrics do not reproduce the supplied fold provenance when compared in row order with the feature table. The historical OOF rows have no window timestamp key for safe alignment. Do not use those exports for subject-level conclusions. The reproducible evaluator in `ml_model/evaluate_wesad_window_groupkfold.py` regenerates canonical OOF rows from the feature table and declared split/model recipe. Generated participant-level files remain local and are not committed.

## Exact input contract

One aligned 60-second window is required:

| Signal | Expected rate | Expected samples |
|---|---:|---:|
| EDA | 4 Hz | 240 |
| BVP | 64 Hz | 3,840 |
| Temperature | 4 Hz | 240 |
| 3-axis ACC | 32 Hz | 1,920 rows |

The 63 ordered features are documented in feature_schema.json. `inference.py` enforces exact 60-second sample counts (EDA 240, BVP 3,840, temperature 240, ACC 1,920 rows), at least 80% finite coverage and exact feature names/order. Missing samples retain their original positions; adjacent-difference features are calculated only across contiguous finite samples so a dropout is never compressed into a fake time step.

## Candidate-matched strict LOSO evaluation

The strict 15-fold LOSO evaluator is configured with the same `RobustScaler + LogisticRegression(C=0.5)` pipeline as the packaged 5-fold candidate. Its candidate-matched result is 84.94% accuracy, 85.02% balanced accuracy, 80.06% stress F1, 85.30% recall and 94.14% ROC-AUC. Participant balanced accuracy mean is 85.03%, sample SD 12.90 percentage points, range 50%–100%.

Under this exact LOSO protocol, ACC-only balanced accuracy is 85.52%, which is higher than the all-modality result (85.02%). That is a significant warning: movement or task/protocol information may dominate or confound the stress label. Do not describe the combined model as demonstrably stress-specific until this is investigated with activity-matched/held-out evidence.

The earlier `StandardScaler + LogisticRegression(C=1.0)` LOSO run is retained in the evaluator as a separately named reference (85.27% balanced accuracy). It is a different recipe and must not be compared as a same-model improvement or used as the candidate-matched result. Raw probabilities remain uncalibrated. The feature CSV is available in the user's Library package but is not committed to Git; generated OOF/personal metrics remain local.

## Critical dataset confound discovered

The condition metadata is an exact alias for the target (baseline=0, stress=1). All baseline windows occur between 30 and 1,770 seconds; all stress windows occur between 1,890 and 4,200 seconds, with no time overlap. A separate model using only window_start_sec (not the sensor features) reaches 99.89% accuracy / 99.91% balanced accuracy in 5-fold participant-grouped validation and 99.66% accuracy / 99.74% balanced accuracy in strict LOSO.

Therefore the 85–86% sensor-model metrics may reflect fixed session phase/activity patterns and cannot be claimed as stress-specific physiological accuracy. More hyperparameter tuning on these same windows is not appropriate. Use this package as a research/inference-contract candidate only; a counterbalanced and activity-matched dataset is needed before a stress-detection claim.

## Why it is not live yet

The current firmware branch enables GSR ADC acquisition on ESP32 GPIO34, but the values are raw 12-bit ADC counts, not calibrated conductance (µS); safe electrical range and sensor calibration still require bench verification. The wearable pipeline currently exposes derived MAX30102 HR/HRV rather than a validated 64 Hz WESAD-equivalent BVP stream. A calibrated temperature stream is not configured, and MPU6050 telemetry is not yet a synchronized 32 Hz three-axis ACC window. MAX30102 IR and MPU6050 values are **not automatically equivalent** to WESAD BVP/ACC units or signal distributions. Do not deploy this candidate until sampling, calibration, preprocessing parity and external validation on actual NeuroSense hardware are complete.

The deployed model remains the separate 8-feature Random Forest in ../neurosense_stress_model.joblib. This 63-feature Logistic Regression result does not replace or validate that model.

## Usage

```python
from ml_model.wesad_window_candidate.inference import predict_window

result = predict_window(
    eda=eda_60s_4hz,
    bvp=bvp_60s_64hz,
    temp=temp_60s_4hz,
    acc_xyz=acc_60s_32hz,
)
```

The helper does not resample, calibrate units or generate synthetic samples. Only feed it real, synchronized data that already satisfies the input contract.


## Runtime compatibility

The committed research-candidate pipeline was serialized with **scikit-learn 1.8.0**. Its tests run in the isolated environment defined by `requirements-wesad-candidate.txt`; this avoids loading the artifact under the production API's scikit-learn 1.9.1 runtime. Do not change the production dependency pin or re-save this artifact just to silence a version warning. A future retrain must use the intended candidate environment and repeat participant-held-out evaluation before the artifact is reconsidered.
