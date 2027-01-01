# NeuroSense AIML completion status

**Working branch:** `ml-engineering-completion-jan2027`  
**Base branch:** `backend-completion-jan2027`  
**Production branch:** `main` remains unchanged by this ML work

This record separates completed software/research work from tasks that need real participant data or physical hardware. Synthetic fixtures are used only for code-contract tests; they are never reported as model accuracy.

## 1. Wearable stress model

### Completed in this branch
- Added a separate WESAD 60-second Logistic Regression research candidate, its exact 63-feature schema and strict inference helper under `ml_model/wesad_window_candidate/`.
- Packaged the fitted model artifact.
- Added software-contract tests for feature order, artifact compatibility, prediction shape, missing/extra features, non-finite inputs and malformed signal windows.
- Reproduced the 883-window / 15-participant 5-fold report from the Library feature table using the packaged model recipe (median imputation, RobustScaler, LogisticRegression C=0.5, StratifiedGroupKFold seed 42):
  - Accuracy: 86.52%.
  - Balanced accuracy: 86.32%.
  - Stress precision: 78.36%.
  - Stress recall: 85.62%.
  - Stress F1: 81.83%.
  - ROC-AUC: 94.29%.
  - Raw OOF Brier: 0.1004; 10-bin ECE: 0.0562 (not calibrated).
  - Reproduced all five fold groups and fold scores. Rebuilt row-level OOF; the older supplied OOF and subject-performance exports do not align with feature-table labels/subject metrics and are not used for participant-level conclusions.
- Kept this candidate separate from the production 8-feature Random Forest. It is not imported by the backend and is not deployed.

### Still blocked on actual hardware
- Validate MAX30102 BVP/IBI/HRV against a reference and establish raw signal parity with WESAD BVP.
- The current ESP32 firmware enables GSR acquisition at GPIO34, but it reports raw 12-bit ADC counts only. Verify the exact module, electrode wiring, ADC input circuit and safe electrical range; calibrate readings to conductance (µS) before any WESAD-domain use.
- Confirm the exact temperature sensor and integrate a calibrated temperature stream.
- Capture synchronized EDA/BVP/TEMP/3-axis ACC windows at the required WESAD sampling rates, filter and preprocess them with training parity.
- Run an external participant-held-out test on NeuroSense hardware data and inspect participant-level error/calibration before considering a production switch.

The current firmware does not supply this 60-second raw-signal contract. Therefore the WESAD candidate remains research-only. GSR acquisition is enabled in this branch but remains uncalibrated; temperature is not yet a validated stream, MAX30102 output is not a WESAD-equivalent BVP waveform, and MPU6050 telemetry is not a synchronized 32 Hz ACC window. The existing 8-feature Random Forest remains the production backend model. Its original training CSV is absent from the repository, so its saved one-split report cannot be freshly reproduced from a clean checkout and is not a hardware validation.

### Transformer sequence experiment (research-only)
- Added `ml_model/transformer_candidate/` with a compact one-layer Transformer Encoder, contiguous sequence builder, participant-held-out LOSO trainer, and fail-closed offline inference helper.
- Evaluated four consecutive WESAD feature windows (63 features each; 30-second step; 150-second total span) using 15-fold Leave-One-Subject-Out validation. Sequences crossing a subject, timestamp gap, condition boundary, or label transition are excluded.
- Fold-specific StandardScaler fitting prevents information from the held-out participant entering preprocessing. Logistic Regression and Random Forest were compared on the exact same sequence boundaries and held-out participants.
- On 793 valid sequences, Transformer balanced accuracy was 81.62% (accuracy 81.46%, stress F1 74.96%, ROC-AUC 89.36%). Logistic Regression was stronger at 91.57% balanced accuracy (90.16% accuracy, 86.82% stress F1, 97.79% ROC-AUC); Random Forest reached 80.77% balanced accuracy.
- Decision: keep the Transformer as an educational/research candidate only; do not replace the stronger Logistic Regression or production Random Forest. The report and OOF predictions are reproducible from the local feature CSV with the optional PyTorch dependency. Probabilities are uncalibrated, participant results vary, and the all-participant saved artifact is not an external validation model.
- PyTorch is isolated in an optional research requirements file and is not added to production backend requirements. No API, firmware, dashboard, Render, or main-branch change is made.

- Added `train_nested.py` for nested participant-held-out tuning between small and medium Transformer Encoders. Each outer LOSO fold selects configuration and epoch only using an inner participant-held-out validation split, then refits on the outer training participants. The same outer splits are used for Logistic Regression and Random Forest references.
- Nested-tuned Transformer OOF results on the same 793 sequences: accuracy 83.98%, balanced accuracy 84.89%, stress F1 78.73%, ROC-AUC 92.23%. This improves the fixed 25-epoch Transformer balanced accuracy (81.62%) by 3.27 percentage points.
- Logistic Regression remains stronger on this dataset: 91.57% balanced accuracy, 86.82% stress F1, 97.79% ROC-AUC. Transformer participant-level balanced accuracy mean 85.14%, SD 16.25 percentage points, range 51.43%–100%; pooled metrics do not hide this variation.
- Added `train_architecture_search.py` to reproduce the nested comparison across Transformer small/medium, 1D-CNN, GRU and LSTM.
- Separate nested architecture search compared Transformer small/medium, 1D-CNN, GRU and LSTM. Inner validation selected Transformer variants in 10/15 outer folds, CNN in 4/15 and LSTM in 1/15 (GRU 0/15). The fold-wise selected-deep-learning strategy reached 88.95% balanced accuracy, 84.08% stress F1 and 95.24% ROC-AUC. This is a nested model-selection strategy, not a score for one fixed architecture.
- Final offline artifact uses the medium Transformer (32-dimensional representation, 4 heads, one encoder layer) at the median selected epoch count. It loads through the candidate inference helper and returns an uncalibrated research score; its all-participant fit is not an external-user test.
- Decision: Transformer is now a trained deep-learning research candidate suitable for academic demonstration, but the stronger Logistic Regression reference means it is not selected as the WESAD winner. Do not replace the production Random Forest based only on WESAD results; hardware-domain validation remains mandatory.

### Additional Transformer refinement attempt (31 Dec 2026)
- Re-trained and compared medium/deeper Transformer configurations on a separate 5-fold StratifiedGroupKFold outer evaluation, with participant-grouped inner validation and fold-only scaling.
- On the four-window sequence setup, tuned Transformer reached 83.95% balanced accuracy, 82.98% accuracy, 77.54% stress F1 and 87.07% ROC-AUC. Logistic Regression on the same five outer folds reached 89.98% balanced accuracy; Random Forest reached 78.15%.
- Longer 6- and 8-window histories scored 82.03% and 82.78% Transformer balanced accuracy; inner-validation threshold tuning did not improve the result. These distinct sequence-length runs are not directly comparable across identical test windows.
- Added `REFINEMENT_EXPERIMENT.md` and `inference_tuned.py`; the corresponding offline all-participant model artifact and OOF files are packaged separately. Model-load and inference smoke test passed; malformed shape and non-finite input checks reject as expected.
- This additional attempt did **not** demonstrate increased performance. The earlier 15-fold nested experiment (84.89% balanced accuracy) uses different outer folds; do not claim a direct score delta between protocols. Logistic Regression remains the stronger reference in the current 5-fold run.
- Production Random Forest, FastAPI inference, firmware, dashboard, Render deployment and main branch remain unchanged.
  
## 2. Face Scan auxiliary stress model (combined Wearable + Face mode only)

### Existing software
- The EmpathicSchool MediaPipe blendshape trainer and participant-held-out LOSO evaluation already exist.
- FaceStressService validates artifact contract and fails closed when a trained, evaluated and approved artifact is absent.
- Browser Face Scan currently prepares blendshape windows locally; they are not posted to the backend for stress inference.

### Blocker
No authorized EmpathicSchool face videos with aligned self-reported stress labels were present in the accessible Library or repository during this task. The accessible MP4 files have no verified matching participant/session stress labels. The AFFEC experiment predicts felt valence, not stress. The DevEmo+ experiment is Neutral-vs-Confusion expression classification, not stress. None of these may be relabelled as a face-stress model.

Required before completion:
1. Obtain the authorized EmpathicSchool release and comply with its Research Use License and consent/data-handling conditions.
2. Run the aggregate metadata preflight.
3. Extract MediaPipe blendshape windows using the existing trainer and participant/task label alignment.
4. Train and evaluate complete subject-held-out LOSO folds; publish per-subject results, class metrics and probability diagnostics.
5. Package the model, evaluation and validation manifests; verify exact feature-contract parity with browser-generated windows.
6. Only then enable the face-stress backend service and send derived features (not raw video frames) from the combined Wearable + Face flow. Wearable sensors remain the primary stress signal; Face Scan is auxiliary and must not be exposed as a standalone Face-only stress mode.

No trained face-stress artifact or face-stress accuracy is claimed here.

## 3. Wearable + face fusion

### Completed in this branch
- Added `ml_model/train_multimodal_fusion.py`, a research-only late-fusion training path.
- Added a strict paired-input contract requiring the same participant, session and aligned windows, shared binary ground truth, and both modality base-model probabilities generated out-of-fold with that participant held out.
- Added Leave-One-Participant-Out evaluation for wearable-only, face-only and late-fusion baselines.
- Added the paired-data schema, time-alignment rules and training command in `ml_model/MULTIMODAL_FUSION_DATA_CONTRACT.md`.
- Added synthetic software fixtures to test input validation and execution only; they do not represent model performance.
- Added the fusion tests to GitHub Actions.

### Still blocked on paired data
There are no verified aligned NeuroSense wearable+face stress-label sessions in the accessible project files. Therefore the fusion trainer has not been run on participant data and no fusion model or accuracy is claimed. Combining AFFEC valence, DevEmo expression classes, or unrelated WESAD stress labels would be invalid.

Required before training:
1. Create one paired dataset with both modalities from each same consented participant/session/time window.
2. Generate participant-held-out OOF probabilities for each base model; aggregate face windows to the matching wearable interval.
3. Attach one shared ground-truth label source and run the fusion trainer.
4. Compare wearable-only, face-only and fusion LOSO results, then perform independent-user validation and probability calibration before considering UI use.

## Deployment safety
This branch does not change `main`, Render configuration, backend production inference, or dashboard behaviour. Do not deploy the WESAD or fusion candidates until their hardware/domain and independent validation gates pass. NeuroSense remains a research/wellness prototype, not a medical diagnostic system.


## 4. Model comparison and current engineering close-out

The three wearable numbers in this repository describe different experiments and must not be ranked as though they were a single benchmark:

- **Production 8-feature Random Forest:** the committed report records 1,780 rows, one participant-held-out split (1,422 train / 358 test), 86.87% accuracy and 0.8564 macro F1. The original CSV and exact selected participant split are absent, so this report is historical evidence only; it is not a reproducible LOSO result.
- **63-feature WESAD Logistic Regression:** packaged C=0.5 / RobustScaler candidate reproduces 86.32% 5-fold GroupKFold balanced accuracy and 85.02% candidate-matched 15-fold LOSO balanced accuracy. Earlier C=1.0 / StandardScaler LOSO (85.27% BA) is a separate recipe/reference. Candidate-matched ACC-only LOSO reached 85.52% BA, exceeding all modalities; activity/task confounding is a serious open issue.
- **Transformer/deep candidates:** the previously run nested 15-fold and separate 5-fold comparisons both leave Logistic Regression ahead. Do not spend more effort tuning the Transformer on the same small WESAD cohort or describe the architecture-search result as one fixed model's score.

The WESAD candidate inference helper now enforces exact 60-second sample counts and preserves missing-sample positions when computing adjacent-difference features. Contract tests cover wrong-length windows, the 80% finite-sample threshold and dropout-safe differences. See `ml_model/ML_VALIDATION_MATRIX.md` for the full protocol matrix, implementation status and remaining external-data acceptance gates.


## 5. Final ML completion update — evidence reconciliation

- Added ml_model/evaluate_wesad_window_groupkfold.py to reproduce the packaged five-fold grouped report from the 883-row feature table. Participant-held-out splits are explicit; OOF outputs are generated locally and are not committed.
- Updated ml_model/evaluate_wesad_window_loso.py so its primary LogisticRegression entry exactly matches the packaged model recipe (RobustScaler / C=0.5). The earlier StandardScaler / C=1.0 run remains available as a separately named reference model.
- Candidate-matched strict 15-fold LOSO: accuracy 84.94%, balanced accuracy 85.02%, stress F1 80.06%, recall 85.30%, ROC-AUC 94.14%; participant BA mean 85.03%, SD 12.90 pp, range 50%–100%.
- Candidate-matched ACC-only ablation reached 85.52% balanced accuracy, higher than all modalities at 85.02%. This requires activity/condition confound investigation before stress-specific claims.
- The supplied five-fold report's fold metrics reproduce exactly from the feature table and packaged estimator. The old OOF and subject-performance exports have incompatible row-level provenance; their pooled confusion matrix alone is not enough to verify subject metrics. Rebuilt OOF is canonical.
- Updated production train_model.py: calculate holdout metrics using the participant-held-out training subset, then refit the final saved model/imputer on every labelled row. Its report differentiates holdout-training records from final-artifact fit records. This code has not been run because the original production stress_dataset.csv is not available; the existing production artifact was only load-/contract-tested.
- GitHub Actions on the current tested snapshot: 348 passed, 1 skipped in the backend suite and 10 passed in the isolated WESAD artifact suite. New grouped-evaluator and production refit tests are now included in the next CI run.
- No user dataset, raw windows, subject-level predictions or generated participant metrics are committed. No artifact is deployed, no Render service is changed, and main remains untouched.

## 6. Critical WESAD confounding diagnostic

The time-only audit in ml_model/analyze_wesad_protocol_confound.py found that condition metadata is an exact alias of target_stress. Baseline windows cover 30–1,770 seconds; stress windows cover 1,890–4,200 seconds, with no overlap. A logistic model using only window_start_sec gives:
- 5-fold participant-grouped CV: 99.89% accuracy, 99.91% balanced accuracy, 99.84% stress F1, ROC-AUC 1.000.
- 15-fold participant-held-out LOSO: 99.66% accuracy, 99.74% balanced accuracy, 99.52% stress F1, ROC-AUC 1.000.

This means WESAD labels are almost perfectly recoverable from the fixed protocol timeline alone. The sensor model does not consume timestamp or condition columns, but its feature signals may still encode task/phase drift. The 85–86% WESAD sensor scores are not evidence of stress-specific physiological detection. Do not tune further on this same dataset or integrate the WESAD candidate into production as a stress detector. Require repeated/counterbalanced conditions, activity-matched windows and independent participants/sessions.

The dedicated time-only audit has unit-tested validation guards and is included in CI. The dataset itself remains research-only; no participant rows or predictions are committed.
