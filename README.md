# NeuroSense

Personalized wearable stress monitoring and recovery feedback prototype.

## Project preview

After deployment, open:

- Dashboard: `/dashboard`
- API health: `/health`
- API documentation: `/docs`

## Deploy with Render

This repository includes a Render Blueprint at `render.yaml`.

1. Open the [Render Blueprint dashboard](https://dashboard.render.com/blueprints).
2. Choose **New Blueprint Instance**.
3. Connect the GitHub repository `sasinath18/NeuroSense` and select the `main` branch.
4. Review the service settings from `render.yaml`, then apply the Blueprint.
5. When the service is live, open the service URL followed by `/dashboard`.

The Blueprint uses the free web-service plan, the Singapore region, and the repository Dockerfile. The image builds OpenFace and installs the pinned production Python dependencies from `requirements-render.txt`.

## Configure Firebase Authentication

The application code supports Firebase Google Sign-In. Configure the Firebase project and deploy credentials before enabling the production sign-in flow.

1. Create a Firebase project in the [Firebase Console](https://console.firebase.google.com/).
2. Add a Web App to that project. Copy its web configuration values.
3. In **Authentication → Sign-in method**, enable **Google**.
4. In **Authentication → Settings → Authorized domains**, add `neurosense-app.onrender.com`. Add `localhost` only if you also use local development.
5. Create a **Cloud Firestore** database in **Production mode** if you want cloud sync. This backend accesses Firestore through the server-side Admin SDK; the browser does not access Firestore directly.
6. In **Firestore → Rules**, keep direct client access denied. The Admin SDK uses service-account IAM permissions and bypasses client security rules:

   ```text
   rules_version = '2';
   service cloud.firestore {
     match /databases/{database}/documents {
       match /{document=**} {
         allow read, write: if false;
       }
     }
   }
   ```
7. In **Project settings → Service accounts**, generate a private key JSON. Keep this private file secret.
8. In Render, open the `neurosense-app` service → **Environment** and add the variables below. Save changes and redeploy.

| Render environment variable | Value |
|---|---|
| `FIREBASE_WEB_API_KEY` | Web app `apiKey` |
| `FIREBASE_WEB_AUTH_DOMAIN` | Web app `authDomain` |
| `FIREBASE_WEB_PROJECT_ID` | Web app `projectId` |
| `FIREBASE_WEB_APP_ID` | Web app `appId` |
| `FIREBASE_WEB_MESSAGING_SENDER_ID` | Web app `messagingSenderId` |
| `FIREBASE_SERVICE_ACCOUNT_JSON` | Complete service-account JSON, stored as a secret |
| `FIREBASE_STORAGE_BUCKET` | Firebase Storage bucket name for persistent per-user music uploads |
| `GOOGLE_DRIVE_API_KEY` | Google Picker API key; restrict it to your dashboard domains |
| `GOOGLE_DRIVE_APP_ID` | Google Cloud project number used by Google Picker |
| `TELEGRAM_BOT_TOKEN` | Telegram bot token, stored as a secret |
| `TELEGRAM_BOT_USERNAME` | Telegram bot username without `@` |
| `NEUROSENSE_FACE_VALENCE_MODEL_URL` | Optional Google Drive share URL for the model artifact (Viewer access) |
| `NEUROSENSE_FACE_VALENCE_MODEL_SHA256` | Optional model SHA-256 checksum |
| `NEUROSENSE_FACE_VALENCE_WEBCAM_EXPERIMENT_ENABLED` | Keep `false`; the AFFEC selfie inference path is disabled pending validation |

The web configuration is browser-visible by design. The service-account JSON is a private Admin credential and must remain only in Render's secret environment. Never commit it to GitHub or paste it into chat.

The backend exposes only the public Firebase Web App configuration from `/api/public-config`. It never returns the Admin service-account JSON. Google Sign-In activates only when both browser configuration and backend Firebase Admin verification are ready. The backend verifies the Firebase ID token on protected API routes.


## Firebase Security Rules

The browser does not access Firestore or Firebase Storage directly. It authenticates with Firebase
and calls the NeuroSense API with a Firebase ID token; the server uses Firebase Admin SDK and
service-account IAM. The repository therefore ships restrictive client rules that deny all direct
browser reads and writes while preserving server-side Admin SDK access.

Before applying rules, confirm the target Firebase project is `neurosense-d7f69`. Deploy both
rule sets with Firebase CLI:

```bash
npx --yes firebase-tools@15.36.0 deploy --project neurosense-d7f69 --only firestore:rules,storage
```

### Publish rules through GitHub Actions

The repository also has a manual-only workflow at
`.github/workflows/deploy-firebase-rules.yml`. It deploys only the two rules files above;
ordinary pushes and pull requests do not publish Firebase security policy.

1. In Google Cloud IAM for project `neurosense-d7f69`, create a dedicated service account for
   rules deployment. Grant it these two roles:
   - **Firebase Rules Admin** (`roles/firebaserules.admin`) to create and release rulesets.
   - **Service Usage Viewer** (`roles/serviceusage.serviceUsageViewer`) so Firebase CLI can
     check whether required Google APIs are enabled. This is read-only; it cannot enable APIs.
2. Using a project owner or another principal with API-enablement permission, enable
   [Firebase Rules API](https://console.cloud.google.com/apis/library/firebaserules.googleapis.com?project=neurosense-d7f69),
   [Cloud Firestore API](https://console.cloud.google.com/apis/library/firestore.googleapis.com?project=neurosense-d7f69),
   and [Cloud Storage for Firebase API](https://console.cloud.google.com/apis/library/firebasestorage.googleapis.com?project=neurosense-d7f69)
   if any is disabled. The deploy service account is deliberately not granted API-enablement
   privileges. The workflow checks all three APIs before deployment and reports a missing
   Service Usage Viewer role separately from a disabled API.
3. Create a service-account JSON key for that dedicated account. Treat it like a password.
   Prefer Workload Identity Federation instead of a long-lived key where that is already set up.
4. In GitHub, open **Settings → Secrets and variables → Actions** for this repository and add
   repository secret `NEUROSENSE_FIREBASE_RULES_DEPLOY_CREDENTIALS_JSON` with the full JSON
   contents. Never commit the key or paste it into chat.
5. Open **Actions → Deploy Firebase Security Rules → Run workflow** and select `main`.
   The workflow validates that the credential is for `neurosense-d7f69` before deploying.

Cloud Storage for Firebase requires the project's **Blaze** pay-as-you-go pricing
plan as of February 3, 2026; the no-cost Spark plan cannot access Firebase Storage buckets.
A new Google Cloud customer may qualify for a $300 Free Trial credit for 90 days, and Google says
usage covered by that trial credit is not billed. However, when the credit is exhausted or the
90-day trial ends without a manual upgrade to a paid billing account, trial resources are stopped;
Google provides a 30-day recovery period before trial resources are permanently deleted. A paid
upgrade can incur charges for usage beyond remaining credits and applicable Free Tier limits.
Check eligibility, billing status, usage and budget alerts before linking billing. Do not assume
Firebase Storage will remain available after the trial ends without an active paid billing account.

Do not reuse the Render runtime service-account key for this workflow. Keep the dedicated deploy
account limited to the two roles above. Firebase CLI deployment overwrites the corresponding
rules currently published in the Firebase Console, so keep the repository rule files as the
source of truth.

### Automated rules verification

The repository CI also runs the Firestore and Storage rules against the Firebase Local Emulator
Suite using the `demo-neurosense-rules` demo project. The tests exercise unauthenticated and
authenticated client reads, writes, uploads and deletes and expect every direct client request to
be denied. This is an emulator test only; it does not deploy or modify production Firebase rules.

Run the same check locally (Node.js 24.12.0+ and Java 21 are required):

```bash
npm install --prefix tests/firebase-rules --no-audit --no-fund
npx --yes firebase-tools@15.36.0 emulators:exec \
  --only firestore,storage \
  --project demo-neurosense-rules \
  "npm --prefix tests/firebase-rules test"
```

These rules are intentionally deny-all for untrusted clients. Do not add direct client access
unless the product architecture is deliberately changed and the rules are reviewed separately.

## Current prototype limitations

- The dashboard uses the FastAPI backend and does not fabricate sensor readings.
- Face Scan provides browser-local facial landmarks, blink metrics and an experimental camera rPPG pulse estimate. These are wellness research outputs, not medical measurements.
- The separate AFFEC research model targets **felt valence**, not stress. Its training data used stimulus-locked video-phase windows (variable duration; median 4.61 seconds, observed 3.53–about 5.3 seconds). An arbitrary 4.8-second webcam selfie is not the same input context. Therefore the live webcam inference endpoint is OFF by default and must remain disabled until numerical feature parity and new-user validation are completed. The existing browser-local rPPG/blink scan is independent and remains available. If an explicitly approved research experiment is enabled later, its clip and derived OpenFace CSV are handled in a temporary directory and deleted after processing.
- The main API keeps scikit-learn 1.9.1 for the existing wearable model. The research-only WESAD 63-feature candidate has its own pinned test environment (`requirements-wesad-candidate.txt`) matching its serialized scikit-learn 1.8.0 artifact. AFFEC runs in a separate `/opt/affec-venv` environment pinned to the model's serialized scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3 and joblib 1.6.0. The model is loaded only by this isolated worker, not by the wearable inference process.
- The AFFEC model's reported subject-wise cross-validation is weak (mean-fold R² around 0.08; high/low-valence balanced accuracy around 0.60). The metadata explicitly says numerical feature parity is still required, and new-user validation has not been performed. Do not interpret its output as a reliable emotion classification, stress score, diagnosis or treatment recommendation.
- ESP32 firmware includes authenticated one-time pairing and verified HTTPS transport. Physical sensor accuracy and end-to-end hardware operation remain to be validated on the actual device.
- The wearable stress model is experimental. GSR is a required primary sensor, but the `backend-completion-jan2027` staging firmware now keeps GPIO34 ADC acquisition disabled by default. It can only be enabled by setting the real Python boolean `GSR_SENSOR_ENABLED = True` in the private ESP32 `neurosense_secrets.py` file after the selected module, electrode wiring, output voltage and calibration have been checked on the actual board. Successful samples remain raw ADC counts, not calibrated conductance. Do not enable GSR-derived model features until the hardware is bench-verified. The temperature sensor model/interface is not confirmed and uploads remain `skin_temperature_c: null`. Missing inputs are disclosed through model input-coverage information. MPU6050 firmware/API/dashboard support is implemented on the backend-completion branch, but physical wiring, orientation and six-axis readings still require bench validation. MAX30102 signal quality/HRV, motor-driver wiring and physical end-to-end operation also require bench validation.
- Firebase Google Sign-In and Firestore cloud persistence require the project's Firebase Web App configuration and a valid server-side Firebase Admin service account.
- Firestore is the durable store for production user records. Production write endpoints return success only after Firestore confirms the write; when a cloud write cannot be confirmed, the API returns HTTP 503 instead of claiming the record was saved. SQLite under Render's `/tmp` is only a local cache/retry buffer and can disappear on restart or redeploy, so queued-but-unsynced writes are not durable. The `/readyz` probe also checks remote Firestore reachability.
- Telegram alerts require a configured bot token and a contact who explicitly accepts an invitation. The backend validates the Telegram webhook secret, transactionally binds the invite, global chat link and active contact record together, prevents one invite or chat from being reused by another account, records the emergency-alert cooldown transactionally in Firestore and supports `/stop`. Same-chat retries are idempotent; revocation conflicts with an in-flight invite claim rather than leaving a newly-created contact behind. These paths are covered by automated tests; actual Telegram delivery still requires a live bot and opted-in contact. This is a wellness check-in feature, not an emergency-response service.

## Face-derived auxiliary model (Combined Wearable + Face only)
This is an offline modality-specific candidate only; it does not create a separate monitoring mode.


The dedicated MediaPipe face-stress model is a separate modality-specific research candidate from the wearable model and the AFFEC felt-valence/arousal experiments. It may contribute only as an auxiliary camera feature inside the Combined Wearable + Face monitoring flow; wearable sensors remain the primary source of the stress score. It must never be exposed as a standalone Face-only monitoring mode or face-only user-facing stress score. It stays unavailable unless the training artifact, complete participant-held-out evaluation and private independent-validation report match the runtime feature contract.

After an authorised EmpathicSchool training run, complete browser/offline feature-parity testing, independent-user validation and probability calibration. Only a maintainer who has reviewed the evidence should mark all three validation gates as `passed` in the private `face_stress_validation.json`. Its `artifact_sha256` must be the SHA-256 of the exact `face_stress_model.joblib` artifact.

Package the three private files only after all gates pass:

```bash
python ml_model/package_face_stress_artifacts.py
```

The command validates the model contract, complete LOSO report, unique held-out participant folds, out-of-fold Brier/log-loss/ECE diagnostics, model checksum and all three validation gates. The raw probability diagnostics are not post-hoc calibration and do not prove confidence is reliable. It writes `data/local/face_stress_artifacts.zip` and prints the ZIP SHA-256. It does not train, validate or enable a model.

Upload that ZIP to a maintainer-controlled Google Drive location and create a Viewer sharing link. Configure these Render environment variables:

- `NEUROSENSE_FACE_STRESS_BUNDLE_URL`: HTTPS Google Drive Viewer link for the ZIP.
- `NEUROSENSE_FACE_STRESS_BUNDLE_SHA256`: exact SHA-256 printed by the packaging command.
- `NEUROSENSE_FACE_STRESS_ENABLED`: leave `false` until the combined Wearable + Face auxiliary-model validation and acceptance have been independently approved.

At startup, the backend downloads the bundle only from HTTPS Google Drive hosts, verifies the pinned SHA-256, and extracts only the three allow-listed files within size limits. Extra ZIP entries, traversal paths, missing files and checksum mismatches fail closed. The validation JSON must still match the extracted model artifact hash, and the backend independently rechecks LOSO coverage and the three gates.

A Drive Viewer link is link-accessible, not private access control. Use a maintainer-controlled folder and rotate/remove the link when it is no longer needed. SHA-256 protects artifact integrity against unexpected file changes; it does not prove the identity of whoever published the file. Only package and deploy a model artifact produced by a trusted maintainer, because loading a joblib/pickle artifact executes trusted serialized Python objects.

The feature remains disabled by default. Do not enable it for a demonstration simply because a model file exists or the trainer completed; all validation gates and the exact installed artifact must be independently approved first. If it is ever enabled, face-derived output may only be consumed as an auxiliary contribution within Combined Wearable + Face mode. Wearable signals remain primary, and no standalone Face-only mode or separate face-only stress score is permitted.

## Face Scan manual QA

Use the [Face Scan Manual QA Checklist](docs/FACESCAN_MANUAL_QA.md) to verify camera permission, the 120-second browser-local scan inside Combined Wearable + Face mode, blink tracking, wearable-primary stress display, the auxiliary face-model-pending state and stop/privacy behaviour before a prototype demonstration.

## Local development

Install dependencies from `requirements.txt`, then run:

```bash
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8001
```

Open `http://127.0.0.1:8001/dashboard` for the dashboard and `http://127.0.0.1:8001/docs` for API documentation.

For local Firebase testing, set the same `FIREBASE_WEB_*` variables and `FIREBASE_SERVICE_ACCOUNT_JSON` in an untracked `.env` file. Never commit `.env`.

## ESP32 firmware setup

The firmware targets an ESP32 DevKit V1 running a MicroPython build that supports
`ssl.SSLContext`, `SSLContext.load_verify_locations`, and verified client TLS.

1. Pair the device from the signed-in NeuroSense dashboard and copy its one-time device token.
2. Copy `firmware/neurosense_secrets.py.example` to `neurosense_secrets.py` on the ESP32 and enter the Wi-Fi SSID, Wi-Fi password and paired device token. Do not commit the real file.
3. On your computer, install the Mozilla CA bundle package and print its bundle path:

   ```bash
   python -m pip install certifi
   python -m certifi
   ```

   Open the printed PEM file and upload its contents to the ESP32 filesystem as `/render_ca_bundle.pem`. This is a public CA trust bundle, not a private key.
4. The firmware uses NTP to set the RTC before certificate validation. The network must permit NTP. Startup now stops immediately with a clear error when the Wi-Fi credentials, paired token, or secure transport settings are still placeholders.
5. The MPU6050 shares the I2C bus with the MAX30102: SDA GPIO21 and SCL GPIO22. Power the module only at a supply voltage supported by the exact breakout board, connect common GND, and keep ESP32 I2C logic at 3.3 V. The firmware detects the usual MPU6050 addresses (0x68/0x69) and verifies its WHO_AM_I identity; if it is absent or is a different I2C device, the wearable continues without motion telemetry.
6. The firmware uploads readings using X-Device-Token, polls authenticated haptic commands and acknowledges completed commands. Vibration durations are bounded to 100–3000 ms. Six-axis motion values are saved as telemetry and are not inputs to the current stress model.
7. Sensor uploads use a stable per-reading ID and UTC capture timestamp. The ESP32 writes every sample to a two-slot flash queue before attempting HTTPS, sends queued samples oldest-first, and removes them only after HTTP 200/201. The queue holds up to 720 readings (about one hour at the normal five-second interval), never evicts an older unacknowledged reading, and reports when full instead of silently deleting pending data. A lost response can therefore be retried with the same ID; the backend uses a Firestore create-only write and verifies that an existing ID has the same owner/device and sensor measurements before treating the retry as successful.
8. For isolated local bench testing only, set USE_HTTPS = False, use the laptop LAN IP and API port, and keep the board on the same trusted Wi-Fi network. The firmware blocks plain HTTP to the public Render hostname. Restore verified HTTPS before cloud use.

The firmware fails closed when verified TLS cannot be initialized. Do not use `CERT_NONE` or disable certificate checks for cloud connections.

On a socket/hardware `OSError`, the firmware checks the Wi-Fi station state. A healthy link is left untouched; when the station has disconnected, the device resets that interface, reconnects, refreshes time using NTP and recreates the certificate-verifying TLS context. Failed reconnects are reported and retried by the main loop while the motor remains OFF.

**Current sensor configuration (`backend-completion-jan2027` branch):** GSR remains a required primary sensor, but GPIO34 ADC acquisition is disabled by default (`GSR_SENSOR_ENABLED = False`). Only a real Python boolean opt-in in the private ESP32 `neurosense_secrets.py` file enables it, and only after the module, electrode wiring, safe ADC voltage, polarity and calibration are bench-verified. Samples are median-filtered raw 12-bit ADC counts, never treated as calibrated conductance. The temperature module's exact model/interface is still unconfirmed, so `TEMP_SENSOR_ENABLED = False` and `skin_temperature_c` remains `null`. The MPU6050 driver uses the shared I2C bus (SDA GPIO21, SCL GPIO22), auto-detects 0x68/0x69, checks WHO_AM_I 0x68, and uploads six-axis acceleration/gyroscope telemetry; motion data remains excluded from the stress model. Physical GSR wiring/ADC safety/calibration, MAX30102 signal quality/HRV, MPU6050 wiring/orientation, temperature sensor identification, motor-driver power path and actual device-to-Render behaviour still require bench testing.

## Safety and privacy

Do not commit `.env`, Firebase service-account files, device tokens, Wi-Fi credentials, private firmware secrets, CA bundles, personal data, or raw datasets. Keep secrets in the hosting provider's environment-variable/secret settings.


## NeuroSense recovery and personalization updates

- The existing Google Sign-In Firebase UID remains the sole account key. Sensor readings, baselines, recovery history, blink summaries, music metadata and emergency-contact settings are isolated by that UID.
- ESP32 pairing uses the one-time device token and verified HTTPS firmware path.
- Wearable sensor acquisition uploads readings on its existing cadence. My Monitoring supports per-user summaries and alert checks; the personal reference is preliminary and is not clinical validation.
- Face Scan calibrates left/right eye-aspect-ratio baselines and stores derived blink summaries only. Camera frames remain in the browser for the local rPPG/blink scan.
- Haptic vibration remains independently enabled/disabled. Manual/Automatic mode applies only to music. Turning haptics OFF is fail-closed: the backend saves the cloud OFF preference before checking/cancelling pending commands. If Firestore cannot confirm the pending-command read or cancellation writes, the API returns HTTP 503 and leaves the preference OFF; re-enabling retries command reconciliation before ON is allowed.
- Each Google UID can keep up to 10 saved music tracks (20 MB maximum per file). Durable hosted playback requires Firebase Storage. Drive tracks are streamed in the browser and must be selected again after refresh.
- Telegram replaces the legacy WhatsApp emergency-alert flow. Contacts must explicitly opt in through the invite flow, and the app exposes test-send and `/stop` controls.

### Telegram emergency-alert setup

NeuroSense uses **Telegram as its only emergency-contact notification channel**. Browser Web Push / Firebase Cloud Messaging endpoints and the old emergency-invite page are not part of the active application.

Configure `TELEGRAM_BOT_TOKEN` and `TELEGRAM_BOT_USERNAME` in Render's secret environment. The backend registers its HTTPS webhook at startup. Each emergency contact must open the invite link and press Start before receiving check-in alerts. Invite, chat-link and active contact records are committed together in a Firestore transaction, so a concurrent revoke cannot leave a newly-created contact behind. Use the in-app test message and explain the experimental nature of the underlying stress signal; this is not an emergency service.

### Google Drive music browsing

To enable the **Browse Google Drive · extra songs** button:

1. In the same Google Cloud project used by Firebase, enable **Google Drive API** and **Google Picker API**.
2. Create a browser API key and restrict it to the dashboard's allowed web origins and the Picker/Drive APIs.
3. Find the numeric Google Cloud project number and use it as `GOOGLE_DRIVE_APP_ID`.
4. Add `GOOGLE_DRIVE_API_KEY` and `GOOGLE_DRIVE_APP_ID` to Render's environment.
5. Sign in to NeuroSense, select **Browse Google Drive · extra songs**, and grant the optional read-only Drive permission when Google prompts.

Drive-selected tracks are fetched into browser memory for playback and queueing; they do not consume the 10 saved NeuroSense slots and are not copied into the account library. They must be selected again after a page refresh or a new browser session. A durable NeuroSense library requires Firebase Storage to be configured.
