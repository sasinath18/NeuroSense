# CATSA wearable Transformer research experiment

## Dataset and use

- Dataset: CATSA: A Wrist-Worn Wearable Dataset for Stress Analysis
- Source: https://figshare.com/articles/dataset/CATSA_A_Wrist-Worn_Wearable_Dataset_for_Stress_Analysis/28690988/2
- DOI: https://doi.org/10.6084/m9.figshare.28690988
- Version used: Figshare version 2
- License: CC BY 4.0. Cite Motin et al., *A multi-modal wearable dataset for cognitive attention and task-based stress analysis*, Data in Brief 63 (2025), 112295, DOI 10.1016/j.dib.2025.112295.

CATSA provides 50 participants and wrist-worn Empatica E4 BVP, EDA, tri-axis ACC, skin TEMP and HR streams. The public version-2 archive contains Baseline, Stroop, Logic and Sudoku recordings for each participant. The training workflow downloads the archive from the public Figshare endpoint at run time; no source archive or raw participant signal files are committed to GitHub.

## Target and interpretation

The binary target is explicitly a **protocol-phase target**: Baseline/rest = 0 and researcher-designated stress-inducing cognitive-task blocks = 1. The dataset paper describes the protocol and signals but does not provide aligned per-window self-reported stress scores for these blocks. Therefore an evaluation score supports recognition of baseline versus task-induced phases only. It must not be presented as validated detection of a person's subjective or everyday stress state.

Task folder names, participant IDs, wall-clock timestamps and within-recording times are metadata only. They are not passed as model features. The sequence builder never joins windows across participants or task recordings. Fixed task order and task-specific physiology remain potential confounds; the additional stress-task-held-out evaluation measures whether a model transfers to one task type not seen during training.

## Preprocessing and model

- E4 channel rates are read from each file's own metadata when present; published rates are used only for metadata-free CSV exports.
- Five channels are checked for finite coverage and aligned by their recording start times.
- 60-second feature windows are generated every 15 seconds; four consecutive windows form one sequence (105-second total span).
- Each window contains summary, trend, derivative and BVP spectral features from BVP, EDA, TEMP, HR, and ACC x/y/z/magnitude.
- Transformer Encoder small/medium configurations are selected only on participant-held-out inner validation data. StandardScaler is fit inside each training partition.
- Primary evaluation uses 5-fold StratifiedGroupKFold with the participant held out. Logistic Regression and Random Forest are evaluated on the same folds and sequence rows.
- A second task-held-out test excludes one stress-task type from every training participant, then evaluates on that unseen task type and baseline recordings from held-out participants.

## Run locally

Install the requirements-catsa.txt optional dependencies and the optional PyTorch research dependency, then run:

\`\`\`bash
python -m pip install -r ml_model/transformer_candidate/requirements-catsa.txt
python -m pip install "torch>=2.2,<3"
python -m ml_model.transformer_candidate.catsa_train \\
  --dataset-root /path/to/CATSA.zip \\
  --output-dir ./catsa_transformer_results \\
  --max-epochs 35 --patience 7
\`\`\`

The CATSA Transformer research GitHub Actions workflow downloads the archive, runs the same pipeline on CPU and stores the report, OOF predictions and research artifact as a short-lived workflow artifact. No deployment, production model replacement, main-branch change, dashboard or firmware change is part of this experiment.

## Output and acceptance status

- catsa_transformer_report.json: dataset audit, nested grouped metrics, per-participant metrics, task-held-out results and interpretation restrictions.
- catsa_transformer_oof_predictions.csv: out-of-fold probabilities for each participant-held-out sequence.
- catsa_transformer_research.pt: all-participant research refit with model/scaler/feature contract. It is not an independent test artifact and is not enabled in FastAPI.

Production promotion is blocked pending independent-user validation, calibration, task/time confound analysis, and hardware-domain validation against NeuroSense MAX30102, calibrated GSR, temperature and MPU6050 streams. GSR remains a required NeuroSense sensor; CATSA EDA is only a research-domain analogue, not proof of hardware equivalence.


## Run results (2026-12-31)

The version-2 Figshare archive was loaded successfully: 50 participants, 200 participant-condition recordings, 1,000 participant-held-out sequences and 99 features. No recording folders were skipped. Each sequence contains four 60-second feature windows at 15-second spacing. The target remains baseline/rest versus a researcher-designated cognitive-task phase.

### Participant-held-out 5-fold OOF comparison

| Model | Accuracy | Balanced accuracy | Stress F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Transformer Encoder | 69.50% | 66.07% | 78.20% | 69.04% |
| Logistic Regression | 70.70% | **69.13%** | 78.72% | **78.07%** |
| Random Forest | **78.60%** | 64.13% | **86.71%** | 77.26% |

The Random Forest's higher raw accuracy/F1 comes with lower balanced accuracy and lower baseline specificity. Logistic Regression is the strongest balanced/ROC-AUC baseline in this run. The Transformer did not outperform it.

### Unseen stress-task plus unseen-participant evaluation

Each of the three task types was excluded from every training participant, then evaluated alongside baseline recordings for a participant-held-out fold. The table reports mean balanced accuracy across the five folds for each held-out task.

| Unseen task | Transformer | Logistic Regression | Random Forest |
|---|---:|---:|---:|
| Logic | 64.60% | **67.00%** | 65.20% |
| Stroop | 66.20% | **73.00%** | 67.20% |
| Sudoku | 67.00% | **68.00%** | 67.00% |

This is still protocol-phase generalization, not subjective stress recognition. Results vary materially by participant and task. Per-participant OOF balanced accuracy for the Transformer was below 50% for 7 of 50 participants; the small per-person sample makes these diagnostic summaries noisy.

### Research decision

Keep the CATSA Transformer as a reproducible research candidate only. Do not promote it to FastAPI or the deployed model. For CATSA feature baselines, Logistic Regression is currently stronger on balanced accuracy and ROC-AUC. All probabilities are uncalibrated. Independent-user validation, calibrated NeuroSense GSR, MAX30102 reference checks, temperature/MPU6050 parity and a dataset with more direct stress ground truth remain pending.

The first run emitted SciPy precision-loss warnings on nearly constant channel windows. The feature extractor now handles near-constant channels explicitly and the optional workflow runs regression tests before training.
