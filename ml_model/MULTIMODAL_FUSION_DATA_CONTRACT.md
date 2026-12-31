# NeuroSense paired multimodal fusion data contract

The late-fusion trainer in `ml_model/train_multimodal_fusion.py` is a research-only intake and evaluation path. It does not train unless a real paired dataset is provided.

## One row per paired time window

Required CSV columns:

| Column | Meaning |
|---|---|
| `participant_id` | Stable pseudonymous participant ID |
| `wearable_session_id`, `face_session_id` | Must identify the same synchronized session |
| `wearable_window_start_seconds`, `wearable_window_end_seconds` | Wearable prediction interval |
| `face_window_start_seconds`, `face_window_end_seconds` | Face prediction interval represented by the aggregated probability |
| `stress_label` | Shared binary target: 0 = no stress, 1 = stress |
| `label_source` | `self_report` or `validated_protocol_label` |
| `wearable_stress_probability_oof` | Wearable model's out-of-fold P(stress) for this participant/window |
| `face_stress_probability_oof` | Face model's out-of-fold P(stress), aggregated to the same interval |
| `wearable_held_out_participant` | Participant excluded from wearable base-model fitting |
| `face_held_out_participant` | Participant excluded from face base-model fitting |
| `face_window_count` | Number of valid face windows used in the aggregation |

The wearable and face sessions must match. Their window start and end times must differ by no more than 0.5 seconds. Both base-model held-out-participant fields must equal `participant_id`. The same participant/session/time window must not appear more than once. At least four participants and both target classes are required.

## Label and probability rules

- Labels must come from one shared, documented source. Never use a wearable or face model prediction as the ground-truth label.
- Each probability must come from a base model that did not train on the participant named in that row. The trainer checks the declared held-out-participant metadata; the data-preparation process must preserve and audit the real fold provenance.
- For the existing three-class EmpathicSchool face model, derive binary P(stress) as P(low_stress) + P(high_stress). Aggregate valid 20-second face-window probabilities to the exact wearable interval before writing the paired CSV. Do not align unrelated datasets or participants.
- The current WESAD 60-second candidate and the face trainer's 20-second windows do not become paired merely because their sample counts or participant IDs look similar. Real session identity and time alignment are required.
- Use only consented data and pseudonymous participant/session IDs. Do not put names, contact details, raw face frames, or other direct identifiers in this training table.

## Training command

```bash
python -m ml_model.train_multimodal_fusion \
  --input data/paired_multimodal_oof_predictions.csv
```

The script compares wearable-only, face-only and late-fusion pipelines under Leave-One-Participant-Out evaluation, then saves a research artifact and JSON report. The final artifact is explicitly marked `research_candidate_not_independently_validated`; raw probabilities are not calibrated confidence. It is not connected to the live backend or dashboard.

## Current data status

As of this branch update, the accessible project Library contains WESAD wearable tables and several unlabelled MP4 files, but no verified face-video stress annotations or paired synchronized wearable+face session table. Therefore there is no valid dataset to train the face-only model or fusion model yet. The trainer and tests are software-only readiness work, not evidence of model accuracy.
