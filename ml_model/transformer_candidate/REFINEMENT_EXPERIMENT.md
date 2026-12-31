# Transformer refinement experiment (31 December 2026)

## Data and validation
- Source: user-provided `NeuroSense_WESAD_Stress_Features.csv`.
- Original table: 883 60-second windows, 15 participants, 63 numerical features.
- Four-window sequences: 793 total (525 baseline, 268 stress); 30-second start-time step, 150-second span.
- Sequence construction rejects cross-participant, time-gap, condition-boundary and label-transition sequences.
- Outer evaluation: 5-fold StratifiedGroupKFold, participants grouped so none appear in both train and test within a fold.
- Inner participant-grouped validation chooses between medium (32-dim, 4 heads, 1 layer) and deeper (32-dim, 4 heads, 2 layers) Transformer configurations and selects early-stopping epoch. Scaling is fitted only on the relevant training fold.
- Logistic Regression and Random Forest use the same outer folds and sequence boundaries.

## Results (same five outer folds; 0.5 threshold)
| Model | Accuracy | Balanced accuracy | Stress precision | Stress recall | Stress F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Tuned Transformer | 82.98% | 83.95% | 69.97% | 86.94% | 77.54% | 87.07% |
| Logistic Regression | 89.03% | 89.98% | 78.55% | 92.91% | 85.13% | 96.97% |
| Random Forest | 81.46% | 78.15% | 74.90% | 67.91% | 71.23% | 87.78% |

Config selected by inner validation: medium Transformer in 3 outer folds, deeper Transformer in 2 folds. The saved all-participant research artifact uses the medium configuration and 50 epochs.

## Additional experiments (not adopted)
- Six-window sequences (210-second span): Transformer balanced accuracy 82.03%; Logistic Regression 90.64%.
- Eight-window sequences (270-second span): Transformer balanced accuracy 82.78%; Logistic Regression 90.81%.
- Inner-validation decision-threshold search did not improve Transformer balanced accuracy; threshold-tuned model not adopted.
- These results are from distinct five-fold grouped splits of different sequence lengths. Do not compare across sequence lengths as if they were the same evaluation rows.

## Interpretation
Further training and the additional sequence-length/threshold experiments did **not** establish a better Transformer result. The earlier separately run 15-fold nested experiment documented in the README reported 84.89% Transformer balanced accuracy; the current 5-fold grouped evaluation reports 83.95%, so their scores are not directly comparable because outer folds differ. In the same current 5-fold evaluation, Logistic Regression is substantially stronger (89.98% balanced accuracy).

The added model is therefore a refined offline learning/research candidate, not a demonstrated performance upgrade. Do not replace the production Random Forest based on this WESAD experiment alone.

## Limitations
Only 15 WESAD participants; adjacent source windows overlap. Probabilities are uncalibrated. WESAD sensor units, signal rates, placements and preprocessing have not been validated as equivalent to NeuroSense MAX30102/GSR/temperature/MPU6050 inputs. External NeuroSense participant testing, GSR calibration, sensor parity and probability calibration remain mandatory. Not a diagnostic model.
