# UBFC-Phys local dataset audit (research-only)

This tool checks the expected UBFC-Phys file inventory without downloading the dataset or decoding videos. It does not train a model or change the production API, dashboard, firmware, Render service or production model. The default `signals` profile verifies the wearable-data package first; the `full` profile additionally requires all videos for later face/rPPG research.

## Expected local layout

The extracted dataset root may contain flat s1 through s56 folders or separately extracted s1_zip/s1 through s56_zip/s56 subject folders. Each subject folder should contain these signal-package files:
- info_sN.txt
- bvp_sN_T1.csv, bvp_sN_T2.csv, bvp_sN_T3.csv
- eda_sN_T1.csv, eda_sN_T2.csv, eda_sN_T3.csv
- selfReportedAnx_sN.csv

That is 8 required files per subject (448 for 56 participants) in the default `signals` profile. The later `full` profile also requires vid_sN_T1.avi, vid_sN_T2.avi and vid_sN_T3.avi: 11 files per subject, 616 total. This separation lets wearable research begin before acquiring the much larger video set. The dataset README specifies BVP at 64 Hz, EDA at 4 Hz and a 3-by-2 pre/post questionnaire matrix. Exact file names are preferred; if a name is mismatched, the audit accepts a fallback only when exactly one matching task file exists inside that same subject folder. Ambiguous candidates fail closed. The folder, not a filename prefix, defines the participant boundary.

## Run locally

From the repository root:

    python ml_model/ubfc_phys_research/audit_ubfc_phys.py "/path/to/extracted/UBFC-Phys" --profile signals --json-out "/path/outside/repo/ubfc-phys-signals-audit.json"

Use `--profile full` only after the video files are downloaded. Add --fail-on-incomplete to return exit code 2 when any expected subject folder is incomplete. The JSON report contains aggregate counts only; it does not list participant IDs, dates, gender, signal values, videos or row-level labels. Do not commit the source archive or report.

## Scientific and data-handling constraints

- T1 is rest, T2 speech, T3 arithmetic. These are protocol-phase proxies, not continuous self-reported stress labels.
- Pre/post CSAI scores are participant-level outcomes; do not duplicate them across windows as instantaneous labels.
- The README's file inventory lists BVP, EDA and video; do not assume raw temperature or accelerometer files are included merely because Empatica E4 can record them.
- Nominal 180-second counts are 11,520 BVP samples and 720 EDA samples. The tool reports observed counts as review information; confirm the actual CSV layout, timestamps and synchronization before alignment.
- This audit does not establish signal quality, wrist/video synchronization, licensing rights, participant-held-out performance or clinical validity.
- Keep source videos, signals, participant labels and row-level outputs local and access-controlled. Never commit or upload them to GitHub or Render.
- A future experiment must use participant-held-out splits, wearable-primary/face-auxiliary design and authorized aligned ground truth. Paper-reported accuracy is not NeuroSense performance.
