# QoL_Stress v1.1.0 independent wearable research

## Dataset

QoL_Stress is a public PhysioNet dataset with 66 participants, phase-specific STAI-S questionnaires, single-lead Fitbit ECG scans, EDA scans and partial Fitbit heart-rate exports. Version 1.1.0 is CC BY 4.0. Cite DOI 10.13026/77d1-qx05.

Official dataset: https://www.physionet.org/content/qol-stress/1.1.0/

## Target and scientific limits

The primary target is **high state anxiety by the dataset's STAI-S threshold (score >= 36)**, not a stress diagnosis. The four incomplete STAI-S forms flagged by the authors are excluded. The authors note that the STAI-S English version is their own non-validated translation. PSS-14 is a past-month perceived-stress questionnaire and is not used as a phase-specific acute target.

The separate RELAX/STRESS label identifies the experiment phase, not each participant's subjective stress state. The study uses fixed relaxation-then-stress order with no counterbalanced/control task; that phase label is not used as the primary target.

## Signals and feature contract

- ECG: one 30-second recording per participant/phase at 250 Hz. The complete waveform is stored in one CSV field. The release says 25 waveforms have 7,488–7,501 samples rather than exactly 7,500. Samples are device units, not calibrated millivolts. Features are descriptive statistics and broad Welch spectral bands; no R-peak/HRV estimate is claimed.
- ECG-associated vendor heart rate is used only from its own ECG row.
- EDA: phase-end SCL samples. The original time_sec values can repeat and normally advance by around 5–6 seconds; the code does not resample or invent a 1-second axis. valid_data=false rows are excluded. SCL values remain device units, not asserted to be calibrated µS.
- Continuous Fitbit heart-rate CSV is not joined. The authors document partial coverage (about 43%) and alignment problems: 17 of 132 ECG scans have no HR sample within 60 seconds of reading_time.
- Participant username and phase are join/group metadata only; they are never model features.

## Evaluation

The workflow compares ECG-only, EDA-only and paired ECG+EDA feature sets. Each model uses 5-fold StratifiedGroupKFold with participant IDs held out. Imputation/scaling is fit inside each training fold. Baselines are DummyClassifier, Logistic Regression and ExtraTrees. Hyperparameters are fixed before evaluation; no model selection is performed on held-out folds. OOF probabilities are not calibrated.

The paired ECG+EDA Logistic Regression artifact is saved for research reproducibility only. It is not wired into FastAPI, dashboard, firmware or Render and is not production eligible.

## Observed results (PhysioNet v1.1.0 run, 2026-12-31)

The official CSVs downloaded successfully and the participant-held-out evaluation completed:

- 132 ECG rows and 132 STAI-S rows in the source files.
- Four incomplete STAI forms excluded, leaving 128 phase rows from 66 participants.
- 124 EDA phase recordings, with 120 phase rows having paired ECG + EDA features; eight ECG/STAI phase rows had no usable EDA features.
- Complete target split: 71 low state-anxiety rows and 57 high state-anxiety rows (STAI-S >= 36).
- EDA-only and paired ECG+EDA modalities each cover 120 rows from 64 participants.

### Participant-held-out OOF results

| Modality | Model | Accuracy | Balanced accuracy | High-anxiety F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| ECG only | Dummy prior | 55.47% | 50.00% | 0.00% | 47.26% |
| ECG only | Logistic Regression | 57.03% | 55.56% | 46.60% | 57.89% |
| ECG only | ExtraTrees | **60.16%** | **60.28%** | **57.85%** | **61.06%** |
| EDA only | Logistic Regression | 45.83% | 45.24% | 39.25% | 39.94% |
| EDA only | ExtraTrees | 42.50% | 42.87% | 42.98% | 41.54% |
| ECG + EDA | Logistic Regression | 51.67% | 51.33% | 47.27% | 52.39% |
| ECG + EDA | ExtraTrees | 58.33% | 58.74% | 58.33% | 55.61% |

No modality demonstrates strong predictive validity. ECG-only ExtraTrees is only modestly above the dummy baseline; EDA-only is below chance in this run; adding EDA to ECG did not improve the paired ExtraTrees result. These are exploratory STAI-S high-state-anxiety results, not stress-detection metrics. Do not select or deploy a model from these scores.

The final artifact is a refit on all eligible paired rows for reproducibility, not an independently tested model. It is research-only, not calibrated and not production eligible.

## Known dataset limitations

The authors explicitly say QoL_Stress is not a validated stress-detection benchmark. ECG and EDA are collected at the end of each protocol phase, not continuously during the tasks. The fixed condition order can confound physiology with time/task/activity. The STAI-S English translation is not validated. Eight expected EDA phase recordings are missing. Results therefore support independent-domain exploratory analysis only, not real-world stress recognition or validation of NeuroSense hardware.

## Run locally

Install requirements-qol-stress.txt, download ecg.csv, eda.csv and stai.csv from the official v1.1.0 PhysioNet data directory, then run:

python -m ml_model.qol_stress_research.qol_stress_train --data-root ./qol_stress_data --output-dir ./qol_stress_results

Outputs:
- qol_stress_research_report.json
- qol_stress_oof_predictions.csv
- qol_stress_ecg_eda_state_anxiety_research.joblib

Raw files are never committed or uploaded as workflow artifacts. The GitHub Actions workflow fetches them at run time and uploads only aggregate report, OOF predictions and the research-only model artifact for 14 days.
