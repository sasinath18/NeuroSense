# StressID multimodal research pipeline (credential-gated)

StressID is the strongest paired face+physiology candidate found during the alternative-dataset search. It contains synchronized facial video/audio and wearable ECG, EDA and respiration, plus task-level participant self-reports. The paper describes 65 participants and 11 tasks, with more than 39 hours of annotated data.

Access is restricted. Facial videos are identifiable. The paper states that users must sign an end-user licence agreement and receive approved credentials; the data uses a proprietary research licence. Request access only through the official project page: https://project.inria.fr/stressid/. Do not scrape, mirror, or redistribute files/features to bypass the EULA. Do not commit raw video, audio, participant labels, or derived participant-level tables.

Paper: Chaptoukaev et al., StressID: A Multimodal Dataset for Stress Identification, NeurIPS 2023 Datasets and Benchmarks. DOI: 10.52202/075280-1297.

## Ground-truth target

The authors' binary stress label comes from each task's self-reported stress rating on a 0-10 scale: below 5 = not stressed; 5 or above = stressed. This pipeline consumes the authors' labels.csv target; it does not infer stress from the task name. The label is task-level subjective self-report, not continuous momentary ground truth. The three-class relaxed/neutral/stressed label uses a separate rule over self-reported stress, relaxation, SAM valence and arousal; it is not used in the current binary run.

## Feature inputs

Run the official authors' feature preparation only after EULA approval. Supply:
- all_physiological_features.csv: author-exported ECG/EDA/respiration feature table, one row per subject_task.
- video11tasks_aus_gaze_mean_std.csv: OpenFace action-unit presence/intensity and eye-gaze summary features.
- labels.csv: subject/task and binary-stress fields.

The loader supports the authors' unnamed first-column physiological index and the video export's id column. It joins by exact subject_task, rejects duplicate keys, excludes missing labels, and leaves missing modalities outside the paired fusion subset.

OpenFace action units/gaze are not NeuroSense's current browser MediaPipe blendshapes. These data can support a research benchmark but cannot supply a model directly deployable in current Face Scan. Future product work requires authorized videos with the same MediaPipe runtime features and a fresh participant-held-out validation. Wearable remains primary; standalone Face-only mode is not in scope.

## Evaluation protocol

The pipeline reports physiology-only on all labelled physiological tasks, face-only on all labelled video tasks, and a paired comparison on exactly the intersection of physiological features, face features and labels: physiology-only, face-only and early concatenation fusion.

All evaluations use 5-fold StratifiedGroupKFold with participant IDs held out. Task names and participant IDs are join/group metadata only, never model inputs. The paired comparison uses the same rows and deterministic split seed across modalities. Imputation/scaling is fitted inside each training fold. Fixed baselines are Dummy prior, Logistic Regression and ExtraTrees. OOF probabilities are uncalibrated.

The all-record refit models are research artifacts, not independent test models. The GitHub Actions workflow runs synthetic tests only and never attempts to download credential-gated data. OOF predictions and model artifacts are local outputs only; they are not uploaded to CI.

## Run after access approval

Install requirements-stressid.txt, run the official authors' feature extraction using the licensed dataset, then:

python -m ml_model.stressid_research.stressid_train \
  --physiology-features /licensed/StressID/Features/all_physiological_features.csv \
  --face-features /licensed/StressID/Features/video11tasks_aus_gaze_mean_std.csv \
  --labels /licensed/StressID/labels.csv \
  --output-dir ./stressid_results

Outputs: stressid_research_report.json, stressid_oof_predictions.csv and stressid_multimodal_research.joblib.
