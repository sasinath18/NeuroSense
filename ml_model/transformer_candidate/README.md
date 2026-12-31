# NeuroSense WESAD Transformer candidate

This is an **offline research candidate**. It is not imported by FastAPI and does not change the live Random Forest, dashboard, Render deployment, or firmware.

## Dataset contract

Use the supplied `NeuroSense_WESAD_Stress_Features.csv` locally; the raw feature CSV is intentionally not committed. The inspected file has 883 rows, 15 pseudonymous participants, 63 numerical features, and binary baseline/stress labels. Each row represents a 60-second window with a 30-second start-time step.

The sequence builder creates four consecutive rows (150 seconds from the first start to the final window end). It never crosses participants, time gaps, conditions, or label transitions. Metadata (`subject_id`, `window_start_sec`, `condition`) is not passed as a model feature.

## Training

Install the optional research dependency:

```bash
python -m pip install -r ml_model/transformer_candidate/requirements-transformer.txt
```

Run the fixed baseline experiment:

```bash
python -m ml_model.transformer_candidate.train \
  --data /path/to/NeuroSense_WESAD_Stress_Features.csv \
  --epochs 25
```

Run nested Transformer tuning (recommended experiment):

```bash
python -m ml_model.transformer_candidate.train_nested \
  --data /path/to/NeuroSense_WESAD_Stress_Features.csv \
  --max-epochs 90 --patience 12
```

The nested trainer compares a small (16-dimensional, 2-head) and medium (32-dimensional, 4-head) Transformer Encoder. In every outer Leave-One-Subject-Out (LOSO) fold, model configuration and stopping epoch are selected only with an inner participant-held-out validation split. The selected model is refit on all outer-training participants and evaluated once on the untouched participant. StandardScaler is fitted within each training partition. Logistic Regression and Random Forest are evaluated on the same sequences and outer subject splits.

Run the broader deep-learning architecture search (Transformer variants, 1D-CNN, GRU and LSTM):

```bash
python -m ml_model.transformer_candidate.train_architecture_search \
  --data /path/to/NeuroSense_WESAD_Stress_Features.csv \
  --output-dir ./architecture_search_results
```

This search uses the same nested participant-held-out protocol and chooses the deep architecture only from inner validation data in each outer fold. Its selected-deep-learning OOF score is a fold-wise selection strategy, not a single fixed network.


## Results on the supplied WESAD feature table

There are 793 valid four-window sequences from 15 participants (525 baseline, 268 stress). All metrics below are pooled out-of-fold results at a 0.5 threshold; probabilities are uncalibrated.

| Model | Accuracy | Balanced accuracy | Stress F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Fixed Transformer (16-dim, 25 epochs) | 81.46% | 81.62% | 74.96% | 89.36% |
| **Nested-tuned Transformer** | **83.98%** | **84.89%** | **78.73%** | **92.23%** |
| Logistic Regression reference | 90.16% | 91.57% | 86.82% | 97.79% |
| Random Forest reference | 83.48% | 80.77% | 74.76% | 89.98% |

Tuning improved Transformer balanced accuracy by 3.27 percentage points over the fixed 25-epoch run. However, Logistic Regression remains stronger on this dataset. Transformer per-subject balanced accuracy averages 85.14% (SD 16.25 percentage points) and ranges from 51.43% to 100%, so pooled metrics conceal substantial participant variation.

A separate nested architecture-selection experiment also compared Transformer variants, 1D-CNN, GRU and LSTM. The inner validation selected a Transformer in 10/15 outer folds, CNN in 4/15, and LSTM in 1/15 (GRU in 0/15). The resulting **selected-deep-learning strategy** reached 88.95% balanced accuracy, 84.08% stress F1 and 95.24% ROC-AUC. This is a fold-wise model-selection strategy, **not the score of one fixed architecture**. Logistic Regression still scored 91.57% balanced accuracy. Do not claim that every deep model beats the classical reference.

The final all-participant Transformer artifact uses the medium configuration (32-dimensional representation, 4 attention heads, one encoder layer) and the median selected epoch count. It is an offline research artifact; it is not an external-user test model.

## Inference contract and deployment restrictions

Inference accepts exactly one `(4, 63)` feature array in the saved schema order and returns a raw uncalibrated stress probability. Do not feed MAX30102/MPU6050 readings directly into it: WESAD signal domains, units, sensor placement, sampling rates and preprocessing have not been shown equivalent to NeuroSense hardware. GSR calibration, sensor parity, independent-user validation and probability calibration remain blockers.

**Decision:** retain Transformer as a trained deep-learning research candidate for the project and academic demonstration, but do not replace the existing production Random Forest on WESAD metrics alone. NeuroSense remains a research/wellness prototype, not a medical diagnostic system.


## Latest refinement attempt (31 Dec 2026)

A separate 5-fold StratifiedGroupKFold outer evaluation compared two Transformer configurations with Logistic Regression and Random Forest using the same participant-grouped folds. The best refined four-window Transformer reached 83.95% balanced accuracy, while Logistic Regression reached 89.98%. Longer 6- and 8-window histories scored 82.03% and 82.78% balanced accuracy for the Transformer, respectively. Inner-validation threshold tuning did not help.

These runs did **not** establish a performance increase. The 5-fold scores use different outer folds from the earlier 15-fold nested experiment and must not be treated as a direct score delta. See [REFINEMENT_EXPERIMENT.md](REFINEMENT_EXPERIMENT.md) for the full comparison, and `inference_tuned.py` for the refined artifact's strict `(4, 63)` offline inference helper. The packaged all-participant `.pt` artifact remains research-only and is not committed as a production model.
