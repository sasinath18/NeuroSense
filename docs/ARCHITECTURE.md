# NeuroSense — Architecture and Implementation Handover

**Last reviewed:** 2026-12-31  
**Repository:** `sasinath18/NeuroSense`  
**Production service:** `neurosense-app` on Render

## 1. Purpose and scope

NeuroSense is a low-cost student/IT-worker stress-monitoring and recovery **prototype**. It combines an ESP32 sensor device, a browser dashboard, an experimental wearable stress model, camera-local measurements and recovery tools. It is not a medical device and must not be used for diagnosis, screening, treatment or emergency response.

The application has two user-facing monitoring modes:

1. **Wearable only:** ESP32 readings are collected and analysed at the configured monitoring interval.
2. **Combined Wearable + Face:** wearable signals remain the primary stress input; Face Assist is an auxiliary, user-triggered blink tracker available only while the wearable is connected.

There is no standalone Face-only monitoring mode in the current dashboard. Face Assist does not generate an independent face-based stress score.

The current camera path does not produce a validated face-based stress score.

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
  +-- SQLite (local persistence)
  +-- Firebase Admin SDK -> Firestore (when configured)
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
| Face-only stress trainer | `ml_model/train_face_stress_model.py` | Offline EmpathicSchool video-to-blendshape stress-training pipeline |
| Face-only alternative trainer | `ml_model/train_emowork_face_stress_model.py` | Separate EmoWork facial-feature CSV experiment; not the same feature contract as the EmpathicSchool pipeline |

## 4. Data and request flows

### Wearable readings

1. The user pairs the ESP32 from the authenticated dashboard.
2. The API issues a one-time device token. The firmware uses that token in its device requests; real secrets remain in the ESP32's private secrets file.
3. The device uploads sensor readings over verified HTTPS.
4. The backend validates the device token, stores readings, derives available features and evaluates the wearable model when sufficient data are present.
5. The dashboard retrieves readings, model output, feature-coverage information, monitoring summaries and events for the signed-in user.
6. Haptic requests are queued by the backend, polled by the device and acknowledged by firmware.

When a socket/hardware `OSError` is handled by the main loop, the firmware checks whether the Wi-Fi station is still connected. It preserves a healthy station (for example, when only the backend is temporarily unavailable). If the station link is down, it deactivates the old interface, reconnects using the configured credentials, refreshes device time through NTP and rebuilds the certificate-verifying TLS context before retrying the normal loop. A failed reconnect is logged and retried on the next loop; motor output is forced LOW during the error path.

The wearable model input-coverage response reports how many of its eight configured input features are available. Missing values may be median-imputed; the dashboard must retain the limited-input warning rather than presenting an imputed result as a full sensor measurement.

**Current hardware/firmware contract (updated 2026-12-31):** GSR is a required primary sensor in the NeuroSense design and remains present in the dashboard, reading history, personal baseline and analytics. Firmware now supports enabling GPIO34 ADC acquisition through the private, untracked `neurosense_secrets.py` setting `GSR_SENSOR_ENABLED = True`; the default remains safely disabled until the actual GSR module, electrode wiring, ADC-safe output range and calibration are verified on the board. Each enabled reading is the median of five 12-bit raw ADC samples. These values are telemetry only: they are not calibrated conductance in microsiemens and remain excluded from WESAD model features. Never enable the channel with a floating input or a module output that may exceed the ESP32 ADC-safe range. The dashboard reports a missing required channel as “not reporting,” not “not fitted.” The temperature sensor remains required by the design but its exact part/interface is still unconfirmed; `TEMP_SENSOR_ENABLED = False` and firmware sends `skin_temperature_c: null` until its model and driver are established. The firmware upload function now accepts a temperature value supplied by a future confirmed driver and forwards only numeric values in the backend's accepted 20–45 °C range; out-of-range/non-numeric samples are omitted. The backend already accepts, validates, stores, returns and charts `skin_temperature_c` when a confirmed sensor sends a valid measurement. The MPU6050 shares the ESP32 I2C bus (SDA GPIO21, SCL GPIO22), auto-detects 0x68/0x69 and verifies WHO_AM_I (0x68); six-axis telemetry is persisted and charted but excluded from stress inference. Physical wiring, orientation and measurement checks remain pending. MAX30102 signal quality/HRV, GSR calibration, temperature interface, the 5 V motor/MOSFET/power path and end-to-end operation still require physical validation.

### Face Assist (combined mode only)

- Face Assist is available only within the combined Wearable + Face experience and requires an active connected ESP32 wearable. It cannot be used as a standalone face-only stress monitor.
- The camera starts only after an explicit user action through the camera on/off switch.
- The 120-second Face Assist scan uses MediaPipe Face Landmarker eye landmarks to count bilateral blinks locally in the browser. It does not run rPPG pulse extraction, face-stress prediction or AFFEC inference in the current dashboard flow.
- Raw camera frames and derived face frames are not uploaded. A completed blink summary may be saved through the authenticated `/api/face/blink-summary` endpoint under the signed-in user's UID.
- Blink count/rate are auxiliary observations only. They are not used as a wearable stress feature or as a standalone stress estimate.
- The backend retains separate gated research endpoints for face stress, felt valence and felt arousal. Their presence does not mean those outputs are active in Face Assist or validated for the current user-facing experience.

### Recovery and alerts

The dashboard provides guided breathing, recovery history, music selection/queueing, haptic controls and Telegram contact invites. Telegram contacts must opt in before receiving notifications. Telegram alerts are a check-in feature, not an emergency-response service.

## 5. ML status and validation boundary

### Wearable model

The existing wearable stress model is separate from the camera pipeline. Its output is experimental and should be shown with available-input coverage. Uncalibrated GSR and disabled temperature values must not be represented as real measurements.

### Face-only stress model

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
- The Firebase Admin SDK accesses Firestore. Browser-side Firestore rules are intentionally deny-all; do not add direct client access without an architecture and security review.
- User-owned readings, blink summaries, recovery records, music metadata and contact settings are scoped by the authenticated Firebase UID.
- Render's local filesystem (including `/tmp`) is ephemeral. Configure a suitable durable store before relying on local files for long-term music or other persistent user uploads.
- Firebase Storage requires checking the Firebase project's current billing eligibility and plan before enabling it.
- Keep Firebase service-account JSON, Telegram bot tokens, device tokens, Wi-Fi credentials, `.env` files and private firmware secrets out of Git and chat. Store server secrets in Render's secret environment and device secrets only on the device.

## 7. Deployment and operations

The application is deployed as a Docker-based Render web service from the repository's `main` branch. The configured health-check path is `/health`; the application also documents `/dashboard` and `/docs`.

**Operational verification (2026-12-31):**
- Render service `neurosense-app` is linked to `main`, uses the root Dockerfile and checks `/health`.
- Production commit `355debf70bf0fbfffb5e79e9dd9a36ecb359b58d` reached Render `live` at 2026-12-31 16:41 UTC. The instance logged Firebase Authentication/Firestore initialization, wearable stress-model loading, Telegram webhook configuration, production startup and two successful `GET /health 200 OK` probes.
- GitHub Actions backend run `53001163344` completed successfully on the production commit: firmware and frontend syntax validation, frontend regression tests, backend pytest and Firebase Firestore/Storage Rules Emulator all passed. Secret Scan run `53001163380` also passed. The conditional OpenFace Docker smoke job was skipped because its build inputs were unchanged.
- The production startup log reported AFFEC felt-valence and face-arousal artifacts as not configured. These are separate research features and are not required for the combined Wearable + Face Assist experience.
- The current Render service has one web instance on the Free plan. Its ephemeral local filesystem is not a durable store; user history backup uses Firestore when configured.

Automated CI and a healthy deployment do not replace acceptance on the physical board or signed-in browser. Firebase Admin/Auth and Firestore initialization were observed at startup, but a real Google sign-in and cross-user privacy test still require a real owner account. Telegram webhook configuration was observed, but outbound delivery to an explicitly opted-in contact still needs an owner-controlled test. Camera permission, Face Assist and responsive dashboard flows need a manual browser check. The physical ESP32 still needs its current firmware flashed, private Wi-Fi/device-token secrets installed and certificate-verified HTTPS checked on the board.

## 8. Remaining acceptance checks

The current software contracts and automated regression checks are in place. Physical sensor calibration, board flashing and owner-account manual acceptance remain outstanding. Use [the sensor integration acceptance protocol](SENSOR_INTEGRATION_ACCEPTANCE.md) as the bench and final sign-off checklist.



The assistant-side software, firmware source, regression tests, security scan, Firebase emulator suite and current Render deployment have been completed and verified as described above. The following items require access to the physical prototype, owner-controlled accounts or a manual browser session.

### Physical ESP32 / hardware work (user-side)
- Copy `firmware/neurosense_secrets.example.py` to the ESP32 as the private `neurosense_secrets.py`, fill Wi-Fi credentials and the one-time paired-device token locally, then flash the latest `firmware/esp32_firmware.py`. Do not commit or share the private file.
- Install the matching Render CA bundle on the device and verify clock synchronization plus certificate-checked HTTPS on the actual MicroPython build.
- Bench-test MAX30102 placement, PPG signal quality and repeatability; integrate and verify the temperature sensor only after its exact model/pinout is confirmed.
- Wire the MPU6050 to the shared I2C bus (SDA GPIO21, SCL GPIO22, common GND and a module-compatible supply), flash the latest firmware, confirm the detected address and WHO_AM_I check, then verify six-axis readings. Motion values are telemetry only and are not part of stress prediction.
- Verify the 5 V vibration motor through the correct MOSFET/driver and power path. Never connect the motor directly to an ESP32 GPIO. Confirm motor-off behaviour at reset, loss of Wi-Fi and device shutdown.
- GSR is a required primary sensor. Firmware supports a private `GSR_SENSOR_ENABLED = True` switch and median-of-five raw ADC sampling, but the switch must remain false until the exact module/electrode wiring, ADC-safe output voltage and calibration are verified. Raw counts are not microsiemens and are excluded from stress inference. Follow `docs/SENSOR_INTEGRATION_ACCEPTANCE.md`.

### Owner-account and manual acceptance (user-side)
- Verify Google Sign-In with the intended Firebase Web App and Admin service account; confirm private readings/history persist only under the signed-in user's UID.
- Verify Telegram delivery only with a real bot token and an explicitly opted-in test contact. Do not treat the feature as an emergency-response service.
- Run the browser checklist in `docs/FACESCAN_MANUAL_QA.md` for wearable-connected Face Assist, camera permission, 120-second blink tracking, stop controls and local processing.
- Manually exercise the two user-facing modes (Wearable only and combined Wearable + Face), saved monitor history, breathing timer, music queue/playback, and mobile/responsive navigation in a signed-in browser.

### Deferred face-only stress estimate
The dedicated FaceScan stress estimate remains unavailable. Do not enable a user-facing percentage from blink rate, rPPG or the separate AFFEC felt-valence experiment. Model training and validation are deferred; existing feature-preparation code stays local-only and is not an inference pipeline.

Keep NeuroSense labelled as a research/college prototype, not a medical device, until the physical hardware, account-specific end-to-end and manual browser checks are complete.