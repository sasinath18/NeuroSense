# Wearable Stress Model: Strict Participant Validation

The wearable stress training pipeline now requires participant identity. It does not fall back to a random record-level split.

## Run

First prepare the WESAD-derived dataset using the authorised WESAD release:

```bash
python ml_model/preprocess_wesad.py
```

Then train the deployable Random Forest using a participant-held-out split:

```bash
python ml_model/train_model.py
```

The trainer requires a valid `participant_id` column and at least four participants. It refuses missing or blank participant IDs and never falls back to a random record-level split. This prevents windows from the same person appearing in both training and the holdout set.

After training, evaluate each participant as a separate held-out fold:

```bash
python ml_model/evaluate_wesad_loso.py \
  --dataset data/stress_dataset.csv \
  --report data/local/wesad_loso_evaluation.json
```

The input CSV must include the participant identity column `participant_id`, all model feature and baseline columns, and `stress_label`. The evaluator requires at least four labelled participants and at least two classes. It fails closed if subject identities are missing, if a training fold cannot represent the classes, or if any record receives no out-of-fold prediction.

## What the evaluator reports

- Overall accuracy, balanced accuracy and macro F1.
- Confusion matrix and per-class precision/recall/F1.
- Per-participant held-out fold metrics.
- Out-of-fold probability diagnostics: multiclass/stress Brier scores, log-loss, expected calibration error and reliability bins.
- Number of participants and evaluated records.
- A participant-leakage integrity check.

The probability diagnostics describe raw Random Forest `predict_proba` values from held-out participants. They are not post-hoc calibration and do not prove confidence is reliable. The evaluator **does not retrain or replace** `neurosense_stress_model.joblib`. It writes the report only to the local output path. Keep generated datasets, participant-level predictions and evaluation artifacts out of Git unless there is a specific approved reason to publish them.

## Interpretation and limitations

LOSO estimates cross-participant generalization within the WESAD-derived dataset. It does not establish performance on the physical NeuroSense device. WESAD EDA is measured in microsiemens, whereas the current ESP32 GSR input is an uncalibrated ADC count; those units must not be treated as interchangeable. Live hardware-domain validation remains a separate acceptance step.
