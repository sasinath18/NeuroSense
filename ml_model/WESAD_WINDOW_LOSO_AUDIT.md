# WESAD 63-feature window model — strict LOSO audit

**Run date:** 2026-12-30  
**Input:** prepared WESAD-derived 60-second wrist-sensor feature table  
**Data:** 883 windows, 15 participants, 63 features; 570 baseline and 313 stress windows  
**Validation:** Leave-One-Participant-Out (15 folds). Each complete participant was held out. No held-out participant appeared in its fold's training data.

## Main result

| Candidate | Accuracy | Balanced accuracy | Stress F1 | Stress recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 85.16% | **85.27%** | **0.804** | **0.856** | **0.941** |
| Linear SVM | 83.58% | 83.39% | 0.781 | 0.827 | 0.930 |
| Extra Trees | 83.24% | 81.26% | 0.759 | 0.744 | 0.910 |
| Random Forest | 81.77% | 80.12% | 0.743 | 0.744 | 0.899 |
| Majority baseline | 64.55% | 50.00% | 0.000 | 0.000 | 0.500 |

Logistic Regression is the strongest research candidate in this strict comparison. It was **not** promoted to the live backend model.

## Participant spread and reliability

Logistic Regression participant-level balanced-accuracy mean: 85.28%; SD: 12.53 percentage points; range: 51.28%–100%. The lowest held-out participant score was 51.28%, showing that pooled performance hides significant cross-person variability.

Raw out-of-fold probability Brier score: 0.1065. Ten-bin ECE: 0.0785. These are diagnostics only; no probability calibration was fitted. Raw probabilities are not calibrated confidence.

## Modality ablation

| Features | Balanced accuracy | ROC-AUC |
|---|---:|---:|
| EDA only | 64.32% | 0.770 |
| BVP only | 81.72% | 0.881 |
| Temperature only | 63.03% | 0.651 |
| ACC only | 84.34% | 0.922 |
| EDA + BVP | 81.64% | 0.879 |
| EDA + BVP + temperature | 80.03% | 0.887 |
| All four modalities | **85.27%** | **0.941** |

ACC-only performance is unusually strong and close to the full model. Movement or protocol/activity differences may contribute to the label; this must be investigated before interpreting the classifier as stress-specific.

## Critical model distinction

This audit evaluates the **63-feature WESAD window model** from the prepared training package. The production backend currently loads a separate **8-feature Random Forest** (file: neurosense_stress_model.joblib) built around HR, HRV, GSR, temperature and baseline deltas. Its source training CSV is not present in the repository and that deployed artifact has **not** been evaluated by this 63-feature LOSO run.

## Remaining acceptance blockers

1. Validate the physical sensor domain on the actual NeuroSense device.
2. Calibrate ESP32 GSR ADC counts to verified conductance units before using the WESAD EDA feature.
3. Validate MAX30102 pulse/IBI/HRV against a reference; do not equate its raw IR waveform with WESAD BVP.
4. Confirm and integrate the actual skin-temperature sensor.
5. Collect synchronized device data plus timestamped participant self-reports across multiple participants.
6. Investigate movement/task confounding and calibrate probabilities using training participants only.
7. Genuine face-stress labels and valid aligned model outputs are still required before multimodal fusion.

## Reproduce

The raw WESAD archive and original signals are not committed. Supply the local feature CSV created from the authorized WESAD release:

~~~bash
python ml_model/evaluate_wesad_window_loso.py \
  --dataset data/local/NeuroSense_WESAD_Stress_Features.csv \
  --output-dir data/local/wesad_loso
~~~

Per-participant metrics and OOF predictions are written locally; the script does not upload or commit them.
