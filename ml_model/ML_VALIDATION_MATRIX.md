# NeuroSense ML validation matrix and close-out

**Working branch:** ml-engineering-completion-jan2027  
**Base:** backend-completion-jan2027  
**Production:** main and the live Render service remain unchanged.

This matrix separates code/test readiness from evidence requiring licensed data, real users or physical hardware. Unit tests are not model accuracy.

## 1. Wearable model comparison

| Model / recipe | Input and validation | Result | Interpretation |
|---|---|---|---|
| Production Random Forest | 8 features; 1,780 rows; one participant-disjoint 80/20 holdout | 86.87% accuracy; 0.8564 macro F1 | Existing production artifact/report. Original stress_dataset.csv and held-out split manifest are unavailable; saved result is not independently reproducible. |
| Packaged WESAD Logistic Regression, C=0.5 + RobustScaler | 63 features; 883 windows / 15 participants; 5-fold StratifiedGroupKFold, seed 42 | 86.52% accuracy; 86.32% balanced accuracy; 81.83% stress F1; 85.62% recall; 94.29% ROC-AUC | Report fold membership and aggregate metrics reproduced exactly from the Library feature table. Participant BA mean 86.35%, SD 12.20 pp, range 50%–100%. |
| Same packaged WESAD recipe, strict LOSO | Same 63-feature table; 15 Leave-One-Participant-Out folds | 84.94% accuracy; 85.02% balanced accuracy; 80.06% stress F1; 85.30% recall; 94.14% ROC-AUC | Candidate-matched cross-participant result. Participant BA mean 85.03%, SD 12.90 pp, range 50%–100%. |
| Earlier WESAD LR reference, C=1.0 + StandardScaler | Same feature table; 15-fold LOSO | 85.16% accuracy; 85.27% balanced accuracy; 80.36% stress F1; 85.62% recall; 94.07% ROC-AUC | Different estimator recipe retained as a separate reference. Do not call this an improvement over the packaged model. |
| Transformer / deep-learning research | 4-window sequences; separate nested 15-fold and 5-fold protocols | Tuned Transformer: 84.89% BA in one nested protocol and 83.95% BA in another; LR reference is higher in both | Retain for academic exploration only; further tuning on the same small cohort is not a production priority. |

**Do not rank these results as one shared benchmark.** Production RF uses another feature contract and one grouped holdout. The WESAD candidate uses 63 features and separate grouped cross-validation designs. Transformer experiments use sequence construction and different outer folds.

### Critical WESAD timeline/condition confounding

A dedicated time-only analysis found that the condition column is an exact alias of the target label. Baseline windows span 30–1,770 seconds; stress windows span 1,890–4,200 seconds; these ranges do not overlap. Using window_start_sec alone gives 99.89% accuracy / 99.91% balanced accuracy in grouped 5-fold CV and 99.66% accuracy / 99.74% balanced accuracy in strict LOSO.

This is a critical dataset-design confound. The sensor-only model excludes timestamp and condition fields, but sensor values may still encode protocol phase/activity. The 85–86% sensor metrics cannot be treated as evidence of stress-specific physiological detection. More tuning on this same table is not justified. A counterbalanced, repeated-condition, activity-matched dataset is required.

### Report and export integrity

- The 5-fold GroupKFold fold membership, per-fold metrics and aggregate metrics reproduce exactly using the packaged candidate recipe: median imputation, RobustScaler and LogisticRegression(C=0.5, balanced class weights, max_iter=2000), with StratifiedGroupKFold(shuffle=True, random_state=42).
- The supplied historical OOF and subject-performance CSVs do not reproduce participant-level metrics against the feature table. The old OOF file lacks timestamp keys for safe alignment. Use the newly rebuilt report-consistent OOF outputs from the evaluator; keep row-level files local and do not commit participant data.
- The feature table is available in the user's Library package but is intentionally not copied into Git.

### Activity confounding signal

The candidate-matched strict LOSO ablation reached **85.52% balanced accuracy using ACC-only**, compared with 85.02% for all four modalities. The older C=1.0 reference run also found ACC-only close to the all-modality model. Activity/task/protocol confounding must be investigated before interpreting these results as stress-specific.

## 2. Software deliverables completed or present

- Production 8-feature RF training, participant-grouped holdout evaluation and separate LOSO evaluation code.
- Production RF artifact loading/prediction contract and report-integrity CI tests.
- Production RF training script now evaluates the participant-held-out test split first, then refits a fresh final artifact on all labelled rows; the saved report explicitly separates holdout training rows from final artifact training rows. This code path has not been run on the missing production dataset.
- Packaged 63-feature WESAD Logistic Regression artifact, ordered schema, isolated scikit-learn 1.8.0 runtime and exact 60-second window inference contract.
- Reproducible 5-fold StratifiedGroupKFold evaluator and candidate-matched 15-fold LOSO evaluator. Both emit OOF predictions and participant metrics locally only.
- WESAD inference now enforces exact sample counts, 80% finite coverage and preserves missing-sample positions when calculating adjacent differences. This prevents the model helper from joining samples across dropped-out time spans.
- Transformer sequence boundaries and prior nested/grouped evaluation results are documented; stronger Logistic Regression remains the research reference.
- EmpathicSchool and EmoWork face-training pipelines exist with explicit label/domain gates.
- Late-fusion trainer validates shared stress labels, participant-held-out OOF base predictions and synchronized same-session windows.
- CI covers the existing production model, grouped evaluator contract, WESAD signal contract, face preflight, fusion contract and other backend/firmware/frontend tests.

These deliverables do not establish suitability for real users.

## 3. Remaining data-/hardware-gated acceptance

| Gate | Why it remains pending | Evidence required |
|---|---|---|
| Production RF reproduction | Original data/stress_dataset.csv is not in repository or accessible Library | Authorized source CSV, exact participant split manifest, pinned dependencies and fresh artifact/report |
| NeuroSense wearable-domain validation | WESAD data are not from the current physical device | Safe/calibrated GSR conversion to µS; MAX30102 reference comparison; verified temperature sensor; synchronized 3-axis ACC; training-equivalent 60-second windows |
| Activity/condition confounding | Time-only metadata reaches 99.66% LOSO balanced accuracy; condition exactly aliases target and baseline/stress time ranges do not overlap | Counterbalanced/repeated-condition sessions, activity-matched evaluation, independent cohorts and participant-level error analysis |
| External wearable validation | WESAD's 15 participants do not represent NeuroSense hardware users | Multiple consented participants, pre-defined self-report labels, independent held-out people, subgroup/error review |
| Face Scan stress model | No authorized matched video + self-reported stress labels found | Authorized EmpathicSchool video-sharing permissions and matching V.mp4 + Stress_level.csv; MediaPipe features; complete LOSO; browser feature parity |
| EmoWork face model alternative | Access-controlled data, continuous 1–20 self-report target and call-centre domain | Accepted DUA, authorized feature/label files, LOSO and then independent validation in NeuroSense context |
| Wearable + Face fusion | No paired aligned face/wearable windows with common stress ground truth and valid base-model OOF probabilities | Consent-compliant paired participants/sessions, alignment within contract tolerance, held-out OOF outputs, same-split unimodal vs fusion comparison |
| Probability calibration | Available Brier/ECE numbers are raw probability diagnostics only | Fit calibration inside training folds; test on held-out participants; confirm on external cohort |

GSR is a required sensor. It is enabled in the current firmware branch but remains raw ADC counts and uncalibrated. Face Scan remains auxiliary in the combined Wearable + Face mode; wearable sensors remain primary. No standalone Face-only stress mode is approved.

AFFEC predicts felt valence/arousal, not stress. DevEmo+ predicts expression categories (the available experiment is Neutral vs Confusion), not stress. QoL_Stress's task-phase label is not independently verified psychological stress. Do not relabel these datasets or integrate them as stress detectors.

## 4. Work sequence after pending evidence arrives

1. Restore the authorized production CSV and reproduce the 8-feature RF holdout; record the split and final artifact hash.
2. Investigate ACC/task confounding using condition-aware and activity-matched tests.
3. Bench-validate NeuroSense GSR, MAX30102, temperature and MPU6050, then collect synchronized participant-labelled windows.
4. Run external participant validation and training-fold-only probability calibration.
5. Obtain authorized face-stress data and verify browser feature parity; keep face as auxiliary.
6. Generate held-out wearable/face OOF probabilities for the same participants and sessions; only then evaluate fusion.
7. Consider any production model change only after independent acceptance review.

## 5. Deployment boundary

No ML candidate is wired into the production API by this branch. No artifact is promoted, no frontend/firmware behavior is changed by ML work, and no Render deployment is performed. The production model remains the existing separate 8-feature Random Forest. NeuroSense remains a research/wellness prototype, not a medical diagnostic system.
