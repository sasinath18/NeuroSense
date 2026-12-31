# NeuroSense WESAD window model — research candidate

This folder packages the **Logistic Regression** model trained from the WESAD-derived 60-second feature table. It is a research candidate and is deliberately **not imported by the deployed FastAPI backend**.

## Supplied out-of-fold evaluation

- Data: 883 labelled windows from 15 WESAD participants (570 baseline, 313 stress).
- Validation: 5-fold StratifiedGroupKFold; participant groups were kept disjoint between training and validation folds.
- Out-of-fold accuracy: **86.52%**.
- Out-of-fold balanced accuracy: **86.32%**.
- Stress precision: **78.36%**; recall: **85.62%**; F1: **81.83%**.
- ROC-AUC: **94.29%**; MCC: **0.713**.
- Supplied out-of-fold predictions independently reproduce these reported metrics. Subject-level balanced accuracy ranges from **54.88% (S16)** to **100% (S8)**, so pooled performance hides a weak participant result.

The saved artifact was refitted on all 883 rows after cross-validation. Its performance on unseen NeuroSense users has **not** been independently established. Raw probabilities must not be described as calibrated confidence.

## Exact input contract

One aligned 60-second window is required:

| Signal | Expected rate | Expected samples |
|---|---:|---:|
| EDA | 4 Hz | 240 |
| BVP | 64 Hz | 3,840 |
| Temperature | 4 Hz | 240 |
| 3-axis ACC | 32 Hz | 1,920 rows |

The 63 ordered features are documented in feature_schema.json. `inference.py` enforces exact 60-second sample counts (EDA 240, BVP 3,840, temperature 240, ACC 1,920 rows), at least 80% finite coverage and exact feature names/order. Missing samples retain their original positions; adjacent-difference features are calculated only across contiguous finite samples so a dropout is never compressed into a fake time step.

## Validation protocols are separate

Two historical out-of-fold evaluations are recorded for this candidate:

- **5-fold StratifiedGroupKFold:** 883 windows / 15 participants; accuracy 86.52%, balanced accuracy 86.32%, stress F1 81.83%, ROC-AUC 94.29%.
- **15-fold Leave-One-Participant-Out:** 883 windows / 15 participants; accuracy 85.16%, balanced accuracy 85.27%, stress F1 0.804, ROC-AUC 0.941. Participant balanced accuracy ranged from 51.28% to 100%.

These are different outer validation protocols and must not be presented as a before/after improvement or as directly interchangeable estimates. Use the strict LOSO audit as the primary cross-participant summary. Its ACC-only ablation reached 84.34% balanced accuracy, close to the all-modality score; investigate movement/protocol confounding. The raw probabilities remain uncalibrated. The source feature CSV and OOF prediction files are not committed, so a fresh clone cannot currently reproduce these numerical reports.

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
