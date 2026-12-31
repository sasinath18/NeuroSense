# NeuroSense ML validation matrix and close-out

**Working branch:** `ml-engineering-completion-jan2027`  
**Base:** `backend-completion-jan2027`  
**Production:** the `main` branch and live Render service are not changed by this ML work.

This document separates software readiness from evidence that can only come from authorized source data, synchronized participant sessions, or physical-device measurements. A passing unit test is not a model-accuracy result.

## 1. Wearable model comparison

| Model | Input | Existing evaluation | Current interpretation |
|---|---|---|---|
| Production Random Forest | 8 features: HR, HRV, GSR, skin temperature and four personal-baseline deltas | 1,780 rows; one participant-disjoint 80/20 holdout; 86.87% accuracy; 0.8564 macro F1 | This is the historical production artifact/report. The source CSV and exact selected participant split are not in the repository, so it cannot currently be retrained or independently reproduced from a clean checkout. |
| WESAD Logistic Regression candidate | 63 features from a synchronized 60-second EDA/BVP/TEMP/ACC window | 5-fold StratifiedGroupKFold: 883 windows / 15 participants; accuracy 86.52%, balanced accuracy 86.32%, stress F1 81.83%, ROC-AUC 94.29% | Research-only. Participant balanced-accuracy range was 54.88%–100%. |
| WESAD Logistic Regression candidate | Same 63-feature window contract | 15-fold LOSO: accuracy 85.16%, balanced accuracy 85.27%, stress F1 0.804, recall 0.856, ROC-AUC 0.941 | Prefer this strict LOSO result as the cross-participant summary. Participant balanced accuracy mean 85.28%, SD 12.53 percentage points, range 51.28%–100%. Raw probability Brier 0.1065 and ECE 0.0785 are diagnostics, not calibration. |
| Transformer / deep-learning research candidates | Four consecutive 63-feature windows | Nested 15-fold: tuned Transformer 84.89% balanced accuracy; Logistic Regression 91.57%. Separate 5-fold refinement: Transformer 83.95%; Logistic Regression 89.98%. | The validation protocols differ. Logistic Regression remains the stronger classical reference in both reported comparisons. Keep Transformer/CNN/GRU/LSTM experiments as research/academic work, not production replacements. |

**Do not rank these rows by raw percentage.** The production RF uses another feature contract and one grouped holdout. The 63-feature candidate uses two different grouped cross-validation protocols. The transformer reports use their own sequence construction and outer folds. These are not one shared benchmark.

The 63-feature LOSO audit also reports ACC-only balanced accuracy of 84.34%, close to the all-modality result of 85.27%. Movement, task or protocol information may be contributing to the label. A stress-specific interpretation requires that confounding be investigated.

## 2. Software work completed or present

- Production 8-feature RF training and a strict participant-held-out LOSO evaluation command exist. The LOSO evaluator reports participant-level scores, leakage checks and raw probability diagnostics without overwriting the production artifact.
- The 63-feature candidate has a packaged Logistic Regression artifact, ordered schema, isolated scikit-learn 1.8.0 runtime and offline inference helper. The helper now enforces exact sample counts for 60-second windows, at least 80% finite coverage, and dropout-safe adjacent-difference features.
- The Transformer sequence builder enforces participant/time/condition/label boundaries; nested LOSO and a separate grouped-fold refinement are documented.
- The EmpathicSchool MediaPipe blendshape trainer includes dataset preflight/audit, self-report label handling, LOSO training/evaluation gates and feature-contract checks.
- An EmoWork facial-feature-only trainer exists. It predicts that dataset's continuous 1–20 self-reported stress target, not the EmpathicSchool 0/1/2 classes; its simulated call-centre domain is not a substitute for student-domain validation.
- The late-fusion trainer validates shared labels, session/window alignment, and declared participant-held-out OOF provenance; it compares wearable-only, face-only and fusion under LOSO.
- CI contract tests cover the candidate inference helpers, face data preflight, fusion data contract, and model sequence construction. The production RF artifact/report consistency check is added in this branch.

These are code and contract deliverables only. They do not establish that a candidate is suitable for real users.

## 3. Remaining data-/hardware-gated acceptance

| Gate | Why it cannot be completed from code alone | Required evidence |
|---|---|---|
| Reproduce production RF | The original `data/stress_dataset.csv` and exact held-out participant IDs are absent | Authorized source CSV, pinned environment, deterministic split manifest, fresh report and artifact hash |
| WESAD-to-device parity | Current firmware GSR values are raw 12-bit ADC counts; no verified conversion to µS; MAX30102 HR/HRV is not a 64 Hz BVP stream; temperature is not calibrated; MPU6050 telemetry is not a synchronized 32 Hz ACC window | Safe GSR circuit verification/calibration, reference pulse validation, identified temperature sensor, timestamped 3-axis ACC, synchronized 60-second windows with training-equivalent preprocessing |
| External wearable validation | WESAD is not NeuroSense device/user validation | Multiple consented participants, pre-defined labels, participant-held-out test, per-person metrics and error review |
| Face Scan auxiliary model | No authorized video + matched self-reported stress-label pairs are present; AFFEC valence/arousal and DevEmo expression classes are not stress labels | Authorized EmpathicSchool access and video-sharing consent, matching task-level `V.mp4` + `Stress_level.csv`, MediaPipe extraction, complete LOSO and browser feature parity |
| Face model alternative | EmoWork is access-controlled and represents simulated customer-service work; its continuous target/domain differs | Accepted DUA, authorized facial-feature CSV + self-report labels, LOSO report, then independent student/study-context validation and live feature parity |
| Wearable + Face fusion | No paired, synchronized, same-participant/session windows with shared ground truth and both OOF base-model probabilities | Consent-compliant paired dataset; OOF predictions for each base model with the participant excluded; timestamp alignment; LOSO baseline comparison |
| Probability calibration | Current Brier/ECE values assess raw OOF probabilities only | Fit calibration inside training folds only, assess on held-out participants, then confirm on an external cohort |

GSR is a required NeuroSense sensor; it must not be removed from the architecture or treated as optional. It is enabled in the current firmware branch but remains raw and uncalibrated. Face Scan remains an auxiliary input in the combined Wearable + Face experience. Wearable sensors remain the primary stress signal; no standalone Face-only stress mode is authorized.

## 4. Exact work order once data becomes available

1. Restore the authorized production training CSV locally and reproduce the 8-feature RF report in the pinned production environment. Record the participant split and artifact SHA; do not commit participant data.
2. Restore the authorized WESAD feature CSV and OOF prediction exports locally. Re-run both grouped 5-fold and 15-fold LOSO reports separately; confirm feature order, fold provenance and model artifact compatibility.
3. Run the ACC/activity confound analysis and inspect per-participant errors. Do not tune against the same held-out folds.
4. Collect calibrated and synchronized NeuroSense hardware windows plus self-report labels. Verify the WESAD signal mapping before any model comparison.
5. Complete authorized face-only training and browser extractor parity; keep the face signal auxiliary.
6. Generate same-participant OOF wearable and face probabilities, then run paired late fusion. Compare it against both unimodal baselines using the same participants and windows.
7. Fit and assess probability calibration using training participants only; require a separate external participant test.
8. Only after all acceptance gates pass, consider a reviewed production change. Do not merge this branch, replace the production RF, or deploy a candidate based only on WESAD metrics.

## 5. Current deployment boundary

No ML candidate is wired into the production inference path by this branch. No model artifact is promoted, no frontend/firmware behavior is changed here, and no Render deployment is performed. NeuroSense remains a research/wellness prototype, not a medical diagnostic system.
