# WESAD 63-feature window model — validation audit

**Data:** 883 labelled 60-second WESAD-derived windows; 15 participants; 63 features; 570 baseline and 313 stress windows.  
**Data source:** the user's Library package. The feature table is not copied into the repository.  
**Scope:** research candidate only; not evaluated on NeuroSense physical hardware and not connected to production inference.

## 1. Packaged candidate: exact 5-fold reproduction

The packaged model recipe and report were reproduced from the available feature table:

- Median imputation
- RobustScaler
- LogisticRegression: C=0.5, class_weight=balanced, max_iter=2000, random_state=42
- StratifiedGroupKFold: 5 folds, shuffle enabled, random state 42
- Participant groups kept disjoint across each fold

| Metric | Result |
|---|---:|
| Accuracy | **86.52%** |
| Balanced accuracy | **86.32%** |
| Stress precision | 78.36% |
| Stress recall | 85.62% |
| Stress F1 | 81.83% |
| ROC-AUC | 94.29% |
| MCC | 0.7133 |
| Raw OOF Brier score | 0.1004 |
| Raw OOF 10-bin ECE | 0.0562 |

Participant balanced accuracy mean: 86.35%; sample SD: 12.20 percentage points; range: **50%–100%**. Weakest participant was S7; strongest was S4. The five test-fold participant groups and fold metrics reproduce the saved training report.

## 2. Candidate-matched strict 15-fold LOSO

The candidate-matched LOSO evaluator uses the same RobustScaler + LogisticRegression(C=0.5) recipe. Each of the 15 participants is held out once; all preprocessing is fitted inside each training fold.

| Metric | Result |
|---|---:|
| Accuracy | **84.94%** |
| Balanced accuracy | **85.02%** |
| Stress precision | 75.42% |
| Stress recall | 85.30% |
| Stress F1 | 80.06% |
| ROC-AUC | 94.14% |
| MCC | 0.6836 |
| Raw OOF Brier score | 0.1025 |
| Raw OOF 10-bin ECE | 0.0766 |

Participant balanced accuracy mean: 85.03%; sample SD: 12.90 percentage points; range: **50%–100%**. This is the strict cross-participant result for the packaged candidate. The 5-fold GroupKFold and 15-fold LOSO scores are separate validation protocols, not a before/after comparison.

## 3. Separate earlier LR reference recipe

An earlier LOSO run used StandardScaler + LogisticRegression(C=1.0, max_iter=3000). It reached 85.16% accuracy, 85.27% balanced accuracy, 80.36% stress F1, 85.62% recall and 94.07% ROC-AUC. The evaluator retains this under the distinct name LogisticRegression_C1_StandardScaler_reference.

This is a different model recipe. Do not present its slightly higher balanced-accuracy result as improvement from the packaged C=0.5 / RobustScaler candidate, and do not treat it as the artifact supplied in the Library package.

## 4. Modality ablation — candidate-matched LOSO

| Features | Balanced accuracy | ROC-AUC |
|---|---:|---:|
| EDA only | 64.25% | 0.7680 |
| BVP only | 81.46% | 0.8799 |
| Temperature only | 63.21% | 0.6515 |
| ACC only | **85.52%** | 0.9256 |
| All four modalities | 85.02% | 0.9414 |

ACC-only exceeds the all-modality balanced accuracy by about 0.50 percentage points in this strict LOSO run. The earlier C=1.0 / StandardScaler protocol also found ACC-only close to the all-modality model (84.34% vs 85.27%). This raises a serious possibility that movement, task, or protocol differences are predictive of the dataset label. The model is not yet demonstrated to isolate physiological stress. Required follow-up: inspect task/condition timing, run activity-matched or condition-controlled evaluations, and validate on independent participants with self-report labels.

## 5. Critical protocol/time confounding found

A dedicated time-only diagnostic was run with the same participant-grouped 5-fold and strict 15-fold LOSO splits. It used only window_start_sec metadata (not the 63 sensor features):

| Time-only diagnostic | Accuracy | Balanced accuracy | Stress F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| 5-fold StratifiedGroupKFold | 99.89% | 99.91% | 99.84% | 1.000 |
| 15-fold LOSO | 99.66% | 99.74% | 99.52% | 1.000 |

Baseline windows occupy 30–1,770 seconds and stress windows occupy 1,890–4,200 seconds. The time ranges do not overlap. The condition metadata column is also an exact alias of target_stress (baseline=0, stress=1).

This demonstrates severe protocol-order confounding: a classifier can almost perfectly infer the label from where a window occurs in the fixed experiment timeline, without using physiology. The sensor models do not include time or condition as input, but sensor features can still carry phase/activity drift associated with this fixed order. Their 85–86% scores therefore cannot be interpreted as stress-specific physiological discrimination. WESAD remains useful as an implementation/benchmark exercise, but it is not evidence that NeuroSense can identify stress in normal real-world conditions.

Required remedy is new evidence/design, not more hyperparameter tuning on these same windows: repeated/counterbalanced baseline and stress blocks, activity-matched comparisons, multiple sessions and independent participants. The time-only audit is reproducible with ml_model/analyze_wesad_protocol_confound.py.

## 6. Stored OOF export integrity warning

The user Library package contains a historical OOF CSV and subject-performance CSV. The pooled confusion matrix in that export matches the saved five-fold report, but the row-level labels/predictions and subject-level metrics do not reproduce the fold provenance against the feature table. The historical OOF rows have no window timestamp key for safe alignment. The report-consistent OOF predictions have been rebuilt from the feature table, declared model recipe and group splitter. Do not use the old exported subject metrics for per-person conclusions.

The reproducible commands are:

    python ml_model/evaluate_wesad_window_groupkfold.py --dataset data/local/NeuroSense_WESAD_Stress_Features.csv --output-dir data/local/wesad_groupkfold5

    python ml_model/evaluate_wesad_window_loso.py --dataset data/local/NeuroSense_WESAD_Stress_Features.csv --output-dir data/local/wesad_loso

Both commands write model reports and per-participant predictions locally. Do not commit the raw feature table, row-level predictions or participant metrics to Git.

## 6. Hardware and deployment limits

1. ESP32 GPIO34 GSR readings are raw ADC counts, not calibrated conductance in µS. Verify the exact GSR module, analog circuit, safe range and calibration.
2. MAX30102-derived HR/HRV is not automatically equivalent to WESAD's 64 Hz BVP signal. Validate against a reference.
3. Identify and integrate the actual temperature sensor and validate its units/rate.
4. MPU6050 telemetry is not yet a timestamp-aligned, calibrated 32 Hz ACC window with WESAD preprocessing parity.
5. Collect synchronized device data and timestamped participant self-reports from multiple consented participants.
6. Calibrate probability outputs using training participants only, then assess on an independent participant cohort.
7. Face Scan is an auxiliary input in combined Wearable + Face mode only. Genuine face-stress labels and browser feature parity are prerequisites before any fusion work.

The production backend still uses its separate 8-feature Random Forest. Neither 63-feature result replaces it. No WESAD model or artifact is promoted to production by this branch.
