# NeuroSense AIML completion status

**Working branch:** `aiml-completion-dec31-2026`  
**Base branch:** `main` (unchanged by this research work)

This record separates completed software/research work from tasks that need real participant data or physical hardware. Synthetic fixtures are used only for code-contract tests; they are never reported as model accuracy.

## 1. Wearable stress model

### Completed in this branch
- Added a separate WESAD 60-second Logistic Regression research candidate, its exact 63-feature schema and strict inference helper under `ml_model/wesad_window_candidate/`.
- Packaged the fitted model artifact.
- Added software-contract tests for feature order, artifact compatibility, prediction shape, missing/extra features, non-finite inputs and malformed signal windows.
- Independently reproduced the 883-window / 15-participant OOF metrics from the user-supplied report and predictions:
  - Accuracy: 86.52%.
  - Balanced accuracy: 86.32%.
  - Stress precision: 78.36%.
  - Stress recall: 85.62%.
  - Stress F1: 81.83%.
  - ROC-AUC: 94.29%.
- Kept this candidate separate from the production 8-feature Random Forest. It is not imported by the backend and is not deployed.

### Still blocked on actual hardware
- Validate MAX30102 BVP/IBI/HRV against a reference and establish raw signal parity with WESAD BVP.
- Enable the required GSR sensor only after verifying the exact module, electrode wiring, ADC input circuit and safe electrical range; calibrate ADC readings to conductance (µS).
- Confirm the exact temperature sensor and integrate a calibrated temperature stream.
- Capture synchronized EDA/BVP/TEMP/3-axis ACC windows at the required WESAD sampling rates, filter and preprocess them with training parity.
- Run an external participant-held-out test on NeuroSense hardware data and inspect participant-level error/calibration before considering a production switch.

The current firmware does not supply this 60-second raw-signal contract. Therefore the WESAD candidate remains research-only. The existing 8-feature Random Forest remains the live backend model; its original training CSV is not in the repository and the previous test-split score is not a hardware validation.

## 2. Face-only stress model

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
6. Only then enable the face-stress backend service and send derived features (not raw video frames) from the combined Face Scan flow.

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
