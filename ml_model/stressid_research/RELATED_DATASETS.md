# Alternative dataset access and modality comparison

**Purpose:** identify a legally usable, scientifically interpretable external dataset for NeuroSense's wearable and combined Wearable + Face research. Access requirements are separate from technical compatibility. A public paper or public GitHub baseline does not automatically grant rights to the underlying videos, raw signals or participant-level data.

| Dataset | Participants / signals | Labels and caveats | Access / licence | NeuroSense research fit |
|---|---|---|---|---|
| **Stress Dataset (FORTH / ggian)** | 58 adults; facial video, body-pose video, ECG, EDA, EMG, respiration, speech; STAI, PSS-10, HADS, DERS questionnaires | Neutral, relaxed and multiple stress-task phases. The README does not document a complete time-aligned continuous self-report target per video frame; confirm label granularity and alignment with authors before training. | Authors state non-commercial research/education use is free after signing a user agreement and emailing the dataset contact. The agreement form is marked “TBA” in the public repository; no raw archive URL is provided there. | **Best next access request** for paired face + physiology, if the agreement and detailed signal/label documentation are supplied. |
| **StressID** | 65 participants; synchronized face video/audio plus ECG, EDA and respiration; 11 tasks | Per-task subjective stress, relaxation, valence and arousal. Binary stress target derives from each task's 0–10 self-rating (<5 / >=5), not continuous momentary ground truth. | Credential-gated; signed EULA and approved credentials required. Identifiable video. | Strong paired multimodal research dataset; synthetic schema pipeline and grouped evaluator are ready in PR #33, but no raw data/model run yet. |
| **UBFC-Phys** | 56 participants; face video plus wrist BVP and EDA | Rest, speech and arithmetic phases; anxiety questionnaires before/after. Phase is not a per-window subjective stress score. | Public/Open Access record via IEEE DataPort and an author-listed alternate server. Actual download and current terms were not validated in this workflow. | Best direct match among public candidates for camera + PPG-like BVP + EDA; temperature and accelerometer channels are not part of the reported signal set. |
| **CATSA v2** | 50 participants; Empatica E4 BVP, EDA, 3-axis ACC, skin temperature, HR | Baseline vs cognitive task phases, not a direct momentary self-report label. | Public Figshare, CC BY 4.0. | Wearable-only research run completed. Transformer did not beat Logistic Regression; not eligible for production. |
| **QoL_Stress v1.1.0** | 66 participants; Fitbit ECG, EDA and partial HR export | Phase-specific STAI-S high-state-anxiety category (>=36); not a stress diagnosis. Fixed relaxation-then-stress order; four incomplete STAI forms excluded; eight phase rows have no EDA. | Public PhysioNet, CC BY 4.0. | Wearable-only exploratory grouped evaluation completed; results weak and ECG+EDA did not beat ECG-only. |
| **WESAD** | 15 participants; chest/wrist BVP, ECG, EDA, EMG, respiration, temperature and ACC | Neutral, stress and amusement protocol labels. Strong time/condition confounding documented in the current ML validation report. | Public research dataset, CC BY 4.0. | Wearable-only benchmark already audited; insufficient evidence for deployment and no face modality. |

## Official access routes

- FORTH Stress Dataset: https://github.com/ggian/stress_dataset
- StressID project: https://project.inria.fr/stressid/
- UBFC-Phys project / data portal: https://sites.google.com/view/ybenezeth/ubfc-phys and https://ieee-dataport.org/open-access/ubfc-phys-2
- CATSA v2: https://figshare.com/articles/dataset/CATSA_A_Wrist-Worn_Wearable_Dataset_for_Stress_Analysis/28690988/2
- QoL_Stress v1.1.0: https://physionet.org/content/qol-stress/1.1.0/
- WESAD: https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection

## Recommended research order

1. Ask FORTH authors for the signed non-commercial agreement, data download procedure, per-task self-report schema, and video/signal synchronization specification.
2. If FORTH cannot provide access or aligned labels, complete the free public UBFC-Phys signal download and review its data-use terms.
3. StressID remains an alternative if the signed EULA and credentials are approved.
4. Do not concatenate unrelated datasets into a synthetic multimodal sample. Face and physiology fusion must be trained and evaluated on the same participant, session, task window and common label.
5. Even after access, OpenFace features in the external dataset are not automatically compatible with NeuroSense's MediaPipe runtime. Verify exact feature parity or retrain/validate a corresponding runtime extractor. Wearable remains the primary modality; no standalone Face-only mode or separate face-only product score is permitted.

## Data-handling rule

No raw facial video/audio, source wearable streams, participant labels or row-level licensed feature tables belong in GitHub, Render, or chat. Use the approved research agreement, local encrypted storage and the dataset authors' retention/deletion conditions. Commit only code, synthetic tests and aggregate documentation where the applicable licence permits.
