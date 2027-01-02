# NeuroSense — Architecture and Implementation Handover

**Last reviewed:** 2026-12-31  
**Repository:** `sasinath18/NeuroSense`  
**Production service:** `neurosense-app` on Render

## 1. Purpose and scope

NeuroSense is a low-cost student/IT-worker stress-monitoring and recovery **prototype**. It combines an ESP32 sensor device, a browser dashboard, an experimental wearable stress model, camera-local measurements and recovery tools. It is not a medical device and must not be used for diagnosis, screening, treatment or emergency response.

The application has two intended monitoring paths:

1. **Sensors only:** ESP32 readings are sampled and uploaded on the device's configured cadence; the user-configurable summary interval controls how often the backend creates monitoring summaries.
2. **Combined Wearable + Face:** wearable sensors remain the primary stress signal; the user may start Face Scan as an auxiliary camera feature in the same monitoring session.

Face Scan is not a standalone Face-only monitoring mode. Camera-derived blink/rPPG values remain experimental and must not replace wearable measurements or be presented as validated stress estimates.

The current camera path does not produce a validated face-based stress score. The live backend exposes no independent face-only stress prediction route, and Face Assist does not upload its blendshape windows to a separate predictor. Any future face contribution must be evaluated only as a paired wearable-plus-face fusion model with shared participant-held-out ground truth.

## 2. System architecture

```text
ESP32 + attached sensors
  |  Wi-Fi, paired device token, verified HTTPS
  v
FastAPI backend  <---- Firebase ID token ----  Browser dashboard
  |                                            |
  |                                            +-- MediaPipe face landmarks
  |                                            +-- Local blink / rPPG processing
  |                                            +-- Recovery UI and music playback
  |
  +-- Wearable feature extraction / stress-model inference
  +-- Cloud Firestore (durable production user records)
  +-- SQLite (/tmp local cache and retry outbox; ephemeral)
  +-- Firebase Storage (optional durable music uploads)
  +-- Telegram Bot API (opt-in contact alerts)
  |
  +-- Haptic command queue -> ESP32
```

## 3. Main components

| Component | Location | Responsibility |
|---|---|---|
| Web dashboard | `frontend/index.html` | Single-page UI, themes, monitoring views, Face Scan, recovery, settings and client-side API calls |
| API server | `backend/main.py` | FastAPI routes, authentication, user data, sensor ingestion, model inference, alerts, history and haptic commands |
| Face-valence adapter | `backend/face_valence.py` | Separate experimental AFFEC felt-valence processing; it is not the face-stress model |
| Face-valence worker | `backend/face_valence_worker.py` | Isolated worker environment for the separate AFFEC artifact |
| ESP32 firmware | `firmware/esp32_firmware.py` | Wi-Fi connection, paired-device authentication, verified HTTPS sensor uploads and haptic command polling |
| Wearable ML | `ml_model/` | Existing wearable model and offline training/evaluation assets |
| Offline face-modality research trainer | `ml_model/train_face_stress_model.py` | EmpathicSchool video-to-blendshape research pipeline; not connected to a user-facing stress API |
| Alternative face-modality research trainer | `ml_model/train_emowork_face_stress_model.py` | Separate EmoWork facial-feature CSV experiment; offline research only, not a separate Face-only mode |

## 4. Data and request flows

### Wearable readings

1. The user pairs the ESP32 from the authenticated dashboard.
2. The API issues a one-time device token. The firmware uses that token in its device requests; real secrets remain in the ESP32's private secrets file.
3. The device uploads sensor readings over verified HTTPS.
4. The backend validates the device token, stores readings, derives available features and evaluates the wearable model when sufficient data are present.
5. The dashboard retrieves readings, model output, feature-coverage information, monitoring summaries and events for the signed-in user.
6. Haptic requests are queued by the backend, polled by the device and acknowledged by firmware.

**Haptic opt-out durability:** When the user turns haptics OFF, the backend writes the UID-scoped Firestore preference as OFF before reading and cancelling pending cloud commands. If the pending-command read or any cancellation write cannot be confirmed, the API returns HTTP 503 and keeps the preference OFF. Re-enabling first repeats pending-command reconciliation; it cannot switch the cloud preference ON while stale pending commands remain unresolved.

**Sensor upload durability and idempotency (firmware branch update, 2026-12-31):** Every ESP32 sample receives a stable hexadecimal reading ID and a UTC capture timestamp. The firmware persists the complete payload to alternating two-slot JSON snapshots on device flash *before* sending it over HTTPS. It retries pending readings oldest-first and deletes a reading only after an HTTP 200/201 acknowledgement. The queue is capped at 720 readings (about one hour at the normal five-second cadence); it never silently evicts an older unacknowledged sample. When full, it attempts to flush first and otherwise reports that the new sample could not be queued. If a response is lost after Firestore has committed, the ESP32 retries the same ID and payload; the backend uses a Firestore create-only document operation and compares owner, device and measurement fields before acknowledging an existing document. Reuse of an ID with different measurements returns HTTP 409. This protects against duplicate sensor documents and duplicate processing when the same request is retried. The local queue remains finite; actual flash persistence, power-loss recovery and endurance must still be bench-verified on the physical ESP32 before hardware acceptance.

When a socket/hardware `OSError` is handled by the main loop, the firmware checks whether the Wi-Fi station is still connected. It preserves a healthy station (for example, when only the backend is temporarily unavailable). If the station link is down, it deactivates the old interface, reconnects using the configured credentials, refreshes device time through NTP and rebuilds the certificate-verifying TLS context before retrying the normal loop. A failed reconnect is logged and retried on the next loop; motor output is forced LOW during the error path.

The wearable model defines eight features. The production API now withholds a numeric stress score unless all 8/8 are available in the expected units. In particular, raw ESP32 GSR ADC counts are not EDA in microsiemens, and the temperature channel is unavailable until a confirmed sensor driver is integrated. The backend also suppresses older cached scores when current coverage is incomplete. The model remains experimental and is not clinically or independently validated; this gate prevents imputed values from being presented as a current live estimate.

**Current hardware/firmware contract (updated 2026-12-31):** GSR is a required primary sensor in the NeuroSense design and remains present in the dashboard, reading history, personal baseline and analytics. Firmware now supports enabling GPIO34 ADC acquisition through the private, untracked `neurosense_secrets.py` setting `GSR_SENSOR_ENABLED = True`; the default remains safely disabled until the actual GSR module, electrode wiring, ADC-safe output range and calibration are verified on the board. Each enabled reading is the median of five 12-bit raw ADC samples. These values are telemetry only: they are not calibrated conductance in microsiemens and remain excluded from WESAD model features. Never enable the channel with a floating input or a module output that may exceed the ESP32 ADC-safe range. The dashboard reports a missing required channel as “not reporting,” not “not fitted.” The temperature sensor remains required by the design but its exact part/interface is still unconfirmed; `TEMP_SENSOR_ENABLED = False` and firmware sends `skin_temperature_c: null` until its model and driver are established. The firmware upload function now accepts a temperature value supplied by a future confirmed driver and forwards only numeric values in the backend's accepted 20–45 °C range; out-of-range/non-numeric samples are omitted. The backend already accepts, validates, stores, returns and charts `skin_temperature_c` when a confirmed sensor sends a valid measurement. The MPU6050 shares the ESP32 I2C bus (SDA GPIO21, SCL GPIO22), auto-detects 0x68/0x69 and verifies WHO_AM_I (0x68); six-axis telemetry is persisted and charted but excluded from stress inference. Physical wiring, orientation and measurement checks remain pending. MAX30102 signal quality/HRV, GSR calibration, temperature interface, the 5 V motor/MOSFET/power path and end-to-end operation still require physical validation.

### Camera Face Scan

- The camera is requested only after the user starts it.
- The 120-second blink/rPPG scan processes face landmarks and facial colour samples locally in the browser. Raw frames from this scan are not uploaded.
- The scan also prepares a separate local-only face-stress feature stream from MediaPipe blendshapes: 5 samples/second, 20-second windows, 5-second step, and per-feature mean/std with at least 60% sample coverage. The feature-window schema is aligned with the offline EmpathicSchool trainer.
- These blendshape samples/windows remain in browser memory; they are not posted to the backend, saved to account history, or used for inference. Manual scan stop clears the in-progress derived data. This is feature-extractor preparation only, not a stress estimate.
- Blink summaries are derived metrics. They can be saved to the authenticated user's history; blink rate is kept separate from wearable stress predictions.
- The rPPG pulse value is an experimental camera estimate, not a medical heart-rate measurement.
- The API's `/api/face-scan/status` response explicitly reports `stress_inference: false`.

The separate AFFEC path targets **felt valence**, not stress. It uses a short, explicitly initiated clip-upload experiment and is gated by the experiment opt-in, feature-parity verification, new-user validation, a loaded model and OpenFace availability. These gates default to off. Do not enable it as a FaceScan stress feature.

### Recovery and alerts

The dashboard provides guided breathing, recovery history, music selection/queueing, haptic controls and Telegram contact invites. Telegram contacts must opt in before receiving notifications. Telegram alerts are a check-in feature, not an emergency-response service.

## 5. ML status and validation boundary

### Wearable model

The existing wearable stress model is separate from the camera pipeline. Its output is experimental and should be shown with available-input coverage. Uncalibrated GSR and disabled temperature values must not be represented as real measurements.

### Offline face-stress research pipeline (not a monitoring mode)

The EmpathicSchool trainer uses only MediaPipe Face Landmarker blendshape features and documented self-reported stress labels. It creates fixed 20-second windows, uses participant-held-out Leave-One-Subject-Out (LOSO) evaluation, and writes the model, feature windows and evaluation report locally.

Before training, run the aggregate-only metadata audit:

```bash
python ml_model/train_face_stress_model.py --dataset-root data/empathicschool --audit-summary-only
```

A passing audit is only a structural preflight; it does not guarantee enough usable windows or acceptable model performance. Training requires the authorised dataset release, consented video files and documented labels. The dataset is access-restricted; the user must request access and accept its Research Use License. Do not place the archive, videos, participant labels or derived participant-level data in GitHub, Render or chat.

**Current verified status (2026-11-21): the FaceScan stress trainer has been code-reviewed, but no authorised EmpathicSchool dataset was available for an actual training run. No trained NeuroSense face-stress artifact or FaceScan stress accuracy result is being claimed.** The training code is offline only and is not integrated into the live Face Scan UI/API.

The EmoWork trainer is a separate face-derived feature experiment with a different data contract and call-centre context. Its published multimodal metrics are not face-only model results and must not be attributed to NeuroSense.

## 6. Authentication, storage and secrets

- Google Sign-In uses Firebase Authentication when the Firebase Web App configuration is supplied.
- Protected API routes verify Firebase ID tokens server-side.
- The Firebase Admin SDK accesses Cloud Firestore. Browser-side Firestore rules are intentionally deny-all; do not add direct client access without an architecture and security review.
- Firestore is the durable production store for user-owned readings, blink summaries, recovery records, music metadata, settings, device metadata and alert/contact state. User documents are scoped by the authenticated Firebase UID.
- Production write endpoints acknowledge a user-data mutation only after the corresponding Firestore write succeeds. If Firestore is unavailable or a write cannot be confirmed, the API returns HTTP 503; a queued local retry must not be represented as a durable save.
- SQLite under Render's `/tmp` is a local cache and retry buffer, not the production source of truth. It is ephemeral and pending unsynced outbox rows can disappear on restart or redeploy.
- The `/readyz` health check verifies remote Firestore reachability in addition to local SQLite and authentication configuration. It does not prove that every user workflow has passed manual acceptance.
- Firebase Storage requires checking the Firebase project's current billing eligibility and plan before enabling it.
- Keep Firebase service-account JSON, Telegram bot tokens, device tokens, Wi-Fi credentials, `.env` files and private firmware secrets out of Git and chat. Store server secrets in Render's secret environment and device secrets only on the device.

## 7. Deployment and operations

The production Render service is configured from the repository's `main` branch. The current backend reliability release is commit `1bc980506b2b5c5abc46bf2d5d2efdc484c71d49`; its Render deployment is live and the configured health-check path is `/readyz`. The 2026-11-22 details below are retained only as historical operational records.

**Historical operational verification (2026-11-22; before PR #29):**
- Render service `neurosense-app` is linked to `main`, uses the root Dockerfile and has `/health` configured.
- The MPU6050 application/runtime release `ae96449d7092f7005f321bc0b6d9a2a9f44fae1b` is live. The MPU6050 dashboard/history-chart frontend release `548c37be092f6eaf0c56722ca8905418fec3fed5` reached Render `live` (deploy `dep-dc1gffbbc2fs73eaf8sg`). The subsequent `6f5e867d` commit adds chart tests only; it does not change runtime logic.
- The live service's previous rollout was verified with application startup complete, Uvicorn bound to `0.0.0.0:10000`, and `GET /health 200 OK`.
- GitHub Actions backend run `45037580590` completed successfully on `6f5e867d455d53636847ef5101939973d9437843`: ESP32 firmware/frontend syntax checks passed; browser-local Node tests **15 passed, 0 failed**; backend pytest **248 passed in 19.23s**; Firebase Firestore/Storage Rules Emulator passed.
- Secret Scan run `45037580584` completed successfully on the same source commit. The conditional OpenFace Docker smoke job was skipped because its build inputs were unchanged.
- Tests cover MPU6050 address and WHO_AM_I checks, signed six-axis conversion, absent-sensor fallback, motion-only uploads, API bounds, SQLite additive migration, model-feature isolation, dashboard states, and aligned monitoring chart series.

Automated CI and deployment checks are complete for the merged backend release, but they do not replace acceptance on the physical board or signed-in browser. MPU6050 firmware/API/persistence/dashboard support is on `main`; sensor wiring, orientation and real-world readings still need bench validation. Google login/UID isolation, Telegram delivery to an opted-in contact, browser camera permission and complete user-facing flows still need owner-controlled manual acceptance. The latest ESP32 firmware must be flashed with private Wi-Fi/device-token/CA settings on the board. Temperature acquisition remains disabled until the exact sensor model/interface is confirmed.

### Production backend completion and deployment (2026-12-31)

- Backend reliability changes were integrated in PR #37 and merged to `main` as commit `1bc980506b2b5c5abc46bf2d5d2efdc484c71d49`. Render deployment `dep-dcr8nl2cdlas738a0j00` is confirmed `live`; the service is configured to use `/readyz`.
- The deployed backend exposes `/livez` and `/readyz`; production readiness fails closed when SQLite, Firebase Admin authentication, Firebase Web sign-in configuration or remote Firestore connectivity is unavailable. The Render health check uses `/readyz`; summary scheduler polling is bounded. Render application logs show repeated `/readyz 200 OK` responses on the new instance.
- GSR remains a required primary input; its ESP32 GPIO34 ADC path stays disabled by default and can be enabled only through the private boolean device setting after board safety checks. Failed samples remain null. Raw ADC counts are not calibrated conductance and are not model features.
- Firestore retry queues cover sensor readings, high-stress events, recovery sessions, personal baselines, haptic command state, paired-device metadata, user preferences, personal feedback, blink summaries, monitoring-summary checkpoints and user-owned music metadata. Outbox updates are UID/path validated, latest-snapshot upserts and compare-and-delete protected against overwriting newer queued state. Device pairing first rejects a conflicting local UID, then uses a Firestore transaction on the global `devices/{device_id}` ownership document before the local SQLite claim; this serializes ownership across Render instances as well as within one SQLite database.
- Haptic commands in `pending` or `delivered` state are re-sent to the ESP32 until ACK or their 60-second creation-time TTL. ACK is idempotent and can restore command state from the UID-scoped cloud record after a local DB reset. The ESP32 journals a processed command ID before motor activation; when the same ID is re-delivered it retries ACK without a second pulse. A hard power cut after journal write but before the pulse can suppress that one cue; exactly-once physical actuation cannot be guaranteed by an HTTP/flash protocol.
- Haptic opt-out is serialized with local command cancellation and marks cloud-only pending commands as cancelled when their cloud records are reachable. Cancelled commands are not replayed after re-enabling. A vibration already executing on the physical motor cannot be reversed by a server-side opt-out.
- Retry queues still use SQLite and are therefore only best-effort during a Firestore outage. Production user-write endpoints now fail with HTTP 503 unless Firestore confirms the write. The free Render service still uses `NEUROSENSE_DB_PATH=/tmp/neurosense.db`; queued-but-unsynced records can be lost on restart/redeploy. The service must not report these local-only records as durably saved.
- Telegram emergency-alert cooldown reservation uses a Firestore transaction so concurrent sensor requests for the same UID cannot both reserve and send the same six-hour check-in. The invitation claim transaction reads and writes the invite, global Telegram chat-link document and active UID-scoped contact record together: one invite cannot be accepted by multiple chats, one chat cannot be rebound to another UID/invite without removal, and a concurrent revoke conflicts with the in-flight claim instead of leaving a new contact behind. Same-chat retries are idempotent, and the contact-limit check runs before consuming the invite. The development SQLite fallback serializes invite claims with `BEGIN IMMEDIATE`. Automated tests cover webhook registration payload/secret, the three-event alert threshold, cooldown reservation, both invite/chat ownership directions, contact-limit rejection and atomic contact activation. Render application logs from the live `main` deployment on 2026-12-30 record successful Firebase Admin/Firestore initialization and Telegram webhook registration; this does not prove real Firebase user sign-in or delivery to an opted-in Telegram recipient.
- Restart-proof persistence requires an approved durable database or persistent disk. No paid resource or hosting-plan change is included or assumed.
- Main-branch GitHub Actions on commit `1bc9805` passed: backend test workflow run `53005417705` and secret scan `53005417617` both completed successfully. The integration PR validation also passed firmware/frontend syntax and behavior checks, Firebase rules emulator tests and isolated WESAD candidate inference. These checks do not replace authenticated user-flow testing or physical hardware validation.

## 8. Remaining acceptance checks

The backend reliability PR has been merged and the latest Render release is live. The remaining acceptance items below are limited to physical prototype tests, owner-controlled account workflows and manual browser checks; these cannot be honestly signed off from CI or hosting logs alone.

### Physical ESP32 / hardware work (user-side)
- Flash the latest `firmware/esp32_firmware.py` to the ESP32 and create the untracked `neurosense_secrets.py` from the example with the local Wi-Fi credentials and the one-time token generated by dashboard pairing.
- Install the matching Render CA bundle on the device and verify clock synchronization plus certificate-checked HTTPS on the actual MicroPython build.
- Bench-test MAX30102 placement, PPG signal quality and repeatability; integrate and verify the temperature sensor only after its exact model/pinout is confirmed.
- Wire the MPU6050 to the shared I2C bus (SDA GPIO21, SCL GPIO22, common GND and a module-compatible supply), flash the latest firmware, confirm the detected address and WHO_AM_I check, then verify six-axis readings. Motion values are telemetry only and are not part of stress prediction.
- Verify the 5 V vibration motor through the correct MOSFET/driver and power path. Never connect the motor directly to an ESP32 GPIO. Confirm motor-off behaviour at reset, loss of Wi-Fi and device shutdown.
- GSR is a required primary sensor and firmware supports GPIO34 acquisition behind a private safety-gated flag. Physical module/electrode wiring, ADC voltage range, polarity and calibration remain unverified. Do not report raw ADC counts as calibrated conductance.

### Owner-account and manual acceptance (user-side)
- Verify Google Sign-In with the intended Firebase Web App and Admin service account; confirm private readings/history persist only under the signed-in user's UID.
- Verify Telegram delivery only with a real bot token and an explicitly opted-in test contact. Do not treat the feature as an emergency-response service.
- Run the browser checklist in `docs/FACESCAN_MANUAL_QA.md` for camera permission, 120-second scan, stop controls, unavailable stress state and local processing.
- Manually exercise Sensors-only and Combined Wearable + Face modes, saved monitor history, breathing timer, music queue/playback, and mobile/responsive navigation in a signed-in browser.

### Deferred face-only stress estimate
The dedicated FaceScan stress estimate remains unavailable. Do not enable a user-facing percentage from blink rate, rPPG or the separate AFFEC felt-valence experiment. Model training and validation are deferred; existing feature-preparation code stays local-only and is not an inference pipeline.

Keep NeuroSense labelled as a research/college prototype, not a medical device, until the physical hardware, account-specific end-to-end and manual browser checks are complete.