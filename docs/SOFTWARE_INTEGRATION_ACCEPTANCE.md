# NeuroSense software integration acceptance checklist

**Review date:** 2027-01-01  
**Purpose:** Complete software-side validation while the UBFC-Phys archive is downloading. This checklist does not replace real Firebase, Telegram, browser, dataset or hardware verification.

## 1. Face Assist browser QA

The existing [Face Scan Manual QA checklist](FACESCAN_MANUAL_QA.md) is the detailed procedure. Run it against the live dashboard after a real wearable is connected.

- [ ] Confirm the wearable is connected before Face Assist can start.
- [ ] Confirm camera permission is requested only after the user turns the camera ON.
- [ ] Confirm camera preview and tracking status appear, then turn camera OFF and confirm capture stops.
- [ ] Complete the full 120-second blink scan; check bilateral blink count/rate and behaviour when leaving/re-entering frame.
- [ ] Stop early and confirm the timer stops, camera turns OFF and no incomplete summary is incorrectly saved.
- [ ] Complete a scan and verify the authenticated blink summary appears only in the signed-in user's history.
- [ ] Confirm the UI does not present a face-only stress score, face pulse estimate, felt-valence/arousal prediction or blink-derived stress score.
- [ ] Confirm raw camera frames are not sent to the backend in the ordinary Face Assist flow.

Automated source/contract coverage exists in `backend/tests/test_frontend_face_scan.py`. A passing source test does not prove camera permissions, real-time tracking accuracy or a live ESP32 connection.

## 2. Telegram notification live-delivery QA

Backend tests cover invite creation, deep-link handling, webhook secret validation, chat binding, revocation, retries and test-send paths. A real delivery still requires the configured bot and a contact who knowingly opts in.

- [ ] Verify Render has `TELEGRAM_BOT_TOKEN` and `TELEGRAM_BOT_USERNAME` configured. Never copy either secret into a ticket, chat or commit.
- [ ] Confirm the latest Render startup log reports the Telegram webhook configured.
- [ ] From NeuroSense Settings, create an invite for a consenting test contact.
- [ ] Have that contact open the Telegram deep link and explicitly press **Start**.
- [ ] Refresh the contacts list and verify the contact becomes active.
- [ ] Use the in-app **Test message** and confirm the consenting contact receives it.
- [ ] Test `/stop` from the contact's Telegram chat and confirm the contact is no longer active.
- [ ] Revoke an invite/contact from the dashboard and confirm the backend reflects the revocation.
- [ ] Do not use a real high-stress episode as a test trigger; use the explicit test-send workflow.

Telegram alerts are a wellness check-in feature, not an emergency-response service. Never send messages to a person who has not opted in.

## 3. Google Drive Music Picker QA

The Drive integration is optional. The main Firebase Music Library already uses Firebase Storage and is separate from Drive browsing.

**Required external configuration:**
- [ ] Enable Google Drive API and Google Picker API in the Firebase project's associated Google Cloud project.
- [ ] Configure `GOOGLE_DRIVE_API_KEY` and `GOOGLE_DRIVE_APP_ID` in Render. The App ID is the Google Cloud project number, not the Firebase Web App ID.
- [ ] Restrict the browser API key to the NeuroSense HTTPS referrer and only the required APIs.
- [ ] Confirm the OAuth app's read-only Drive scope is approved for the intended test account.

**Browser test:**
- [ ] Sign in to NeuroSense with the Google account that owns the NeuroSense session.
- [ ] Open Recovery → Music Library → Browse Google Drive.
- [ ] Grant the read-only Drive scope using the same Google account already signed into NeuroSense.
- [ ] Confirm the Firebase UID and private dashboard data do not change after Drive authorization.
- [ ] Select one supported audio file and confirm it appears in the browser's current-session music list.
- [ ] Play it, then select multiple tracks and verify queue/next playback.
- [ ] Confirm empty files and files larger than 20 MB are rejected with a useful error.
- [ ] Refresh the page and confirm Drive tracks are gone; they are browser-session imports, not saved Firebase Music Library records.
- [ ] Confirm Drive tracks do not consume the 10 saved Firebase Music Library slots.

The Drive authorization flow must reauthenticate the existing Firebase user rather than call a second sign-in operation. The regression test `frontend/tests/google-drive-music.test.mjs` protects that account-ownership boundary.

## 4. ML pipeline readiness while UBFC-Phys downloads

Do not train on an incomplete or synthetic replacement for the dataset.

**After the archive is fully downloaded:**
- [ ] Keep the source archive and extracted participant data local and access-controlled; do not upload raw participant data to GitHub or Render.
- [ ] Extract the signal package and run `ml_model/ubfc_phys_research/audit_ubfc_phys.py <dataset-root> --profile signals`.
- [ ] Resolve missing, duplicated, ambiguous or corrupt subject/task files before preprocessing.
- [ ] Confirm the expected 56 participant folders and 448 required signal-package files.
- [ ] Inspect actual CSV shapes, timestamps, sample counts and subject/task alignment; nominal rates are BVP 64 Hz and EDA 4 Hz.
- [ ] Keep T1 rest, T2 speech and T3 arithmetic as protocol-phase labels/proxies. Do not turn pre/post questionnaire scores into repeated instant window labels.
- [ ] Define windowing, filtering, artifact rejection, synchronization and missing-data policy before model fitting.
- [ ] Use participant-held-out validation. Fit preprocessing and feature selection inside each training fold only.
- [ ] Keep an untouched participant-level test set until every model and hyperparameter choice is frozen.
- [ ] Compare wearable-only models first. Face data, if later researched, must be an auxiliary modality evaluated on the same held-out participants and labels.
- [ ] Record balanced accuracy, per-participant results, sensitivity/recall, specificity, calibration, confidence intervals and failure cases.
- [ ] Do not replace the production Random Forest or enable GSR model inputs until sensor units, sampling parity and independent evaluation are verified.
- [ ] Confirm the dashboard withholds a numeric stress score unless model input coverage is 8/8; a missing or uncalibrated input must show the missing sensors and no cached score.
- [ ] Verify calibrated GSR/EDA units and validated skin-temperature readings before any stress estimate is enabled. Do not substitute raw ADC counts or median-imputed values for these required live inputs.

The current WESAD window candidate and Transformer candidate are research assets, not proof of NeuroSense hardware performance or production model readiness.

## 5. Hardware hand-off (after January 5, 2027)

Run the ordered [ESP32 Physical End-to-End Acceptance](ESP32_PHYSICAL_E2E_ACCEPTANCE.md) protocol and save its dated evidence record. Do not mark physical acceptance complete from CI or API mock tests.

Use [Sensor Integration Acceptance Protocol](SENSOR_INTEGRATION_ACCEPTANCE.md). Keep physical acquisition gates disabled until the actual parts and circuits are measured.

- [ ] Follow [GSR + temperature acceptance gates](GSR_TEMPERATURE_CALIBRATION_ACCEPTANCE.md): identify both exact parts and schematics, obtain electrical safety review, bench-calibrate GSR against independent resistance/conductance standards, implement the exact temperature driver, and validate both against references. Keep both acquisition gates closed until their evidence is approved.
- [ ] Bench-check MAX30102 PPG quality and HR/HRV repeatability against a reference.
- [ ] Check MPU6050 I2C identity, axis orientation and six-axis telemetry.
- [ ] Verify the motor/MOSFET/diode and battery/regulator path before sending haptic commands.
- [ ] Verify ESP32 flash queue, Wi-Fi reconnect, NTP and TLS behaviour under power/network interruption.
- [ ] Complete an end-to-end physical run from sensor capture to Firestore, dashboard history, haptics and Telegram test delivery.

## 6. Definition of software acceptance

Software-side work is complete only when automated tests pass and the live manual checks above have been recorded with date, browser/device, result and evidence. Any item requiring missing credentials, a consenting Telegram contact, a completed dataset or physical hardware remains explicitly pending; it must not be marked as passed from code inspection alone.
