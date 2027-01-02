# ESP32 Physical End-to-End Acceptance

**Purpose:** Record an actual board-level test from ESP32 sensor acquisition through authenticated cloud storage, dashboard history and (only after electrical safety approval) haptic command acknowledgement.

**Status:** Preparation only. No physical ESP32 acceptance is claimed by this document or by CI tests.

## Preconditions

- Complete the Google/Firebase browser sign-in acceptance first. Use the same account for device pairing and dashboard inspection.
- Use the exact ESP32 board revision, sensor module part numbers, power supply and driver circuit intended for the project. Record them in the test report.
- Flash the current `firmware/esp32_firmware.py` from the repository. Keep `neurosense_secrets.py` private and untracked.
- Keep `GSR_SENSOR_ENABLED = False` until the GSR module's output range, electrode circuit and GPIO34 safety have been measured and approved under the separate [Sensor Integration Acceptance Protocol](SENSOR_INTEGRATION_ACCEPTANCE.md).
- Keep temperature acquisition disabled until its exact sensor part number and driver are confirmed. Do not send a constant or guessed reading.
- Do not connect a vibration motor directly to an ESP32 GPIO. Verify its MOSFET/driver, flyback protection, supply path and common ground before any pulse test.
- Never paste Wi-Fi passwords, Firebase credentials, one-time device tokens or private participant data into logs, screenshots or GitHub.

## Test sequence

### 1. Power and safe boot

- [ ] Verify the regulated ESP32 input voltage and common ground against the board and module specifications.
- [ ] With the motor driver disconnected or independently verified safe, power the board.
- [ ] Confirm GPIO25 is LOW at boot and the motor does not pulse.
- [ ] Confirm the board starts without repeated resets or brownouts.
- [ ] Confirm the firmware reports the expected board/network setup and MAX30102 detection at I2C address `0x57`.
- [ ] Confirm MPU6050 detection and plausible stationary readings if that module is fitted. Record the detected I2C address.
- [ ] Confirm an absent optional MPU6050 does not prevent the PPG firmware from starting.

**Pass:** Stable boot, expected I2C devices detected, no unintended motor activation.  
**Fail/stop:** Brownout, hot component, unexpected motor movement, over-voltage, repeated reset or unexplained I2C failure. Disconnect power and inspect wiring before retrying.

### 2. Owner pairing and device authentication

- [ ] Sign in to NeuroSense with the intended Firebase account.
- [ ] Open the device setup/pairing flow and pair the ESP32 using its stable device ID.
- [ ] Copy the one-time device token directly into the board's private `neurosense_secrets.py`; do not save it in a public issue or commit.
- [ ] Confirm the dashboard lists the device as active.
- [ ] Confirm the device list does not expose the token or token hash.
- [ ] Confirm a missing token, wrong token and Authorization-header substitution are rejected; only the `X-Device-Token` header should authenticate device uploads.

**Pass:** The paired owner sees the active device; the board can authenticate with its private token; no plaintext token is exposed in device metadata.

### 3. Verified Wi-Fi, clock and HTTPS

- [ ] Confirm the ESP32 joins the configured Wi-Fi network.
- [ ] Confirm NTP time synchronization succeeds before TLS setup.
- [ ] Confirm the firmware loads `/render_ca_bundle.pem` and creates a certificate-verifying TLS context.
- [ ] Confirm requests reach `neurosense-app.onrender.com:443` over HTTPS.
- [ ] Confirm invalid/missing CA configuration fails closed; do not work around certificate errors by disabling TLS for the public service.

**Pass:** Verified HTTPS works with certificate checking enabled.  
**Fail:** DNS, NTP, certificate or handshake error. Record the exact serial error and stop; do not downgrade the public endpoint to HTTP.

### 4. Sensor capture to dashboard and cloud history

- [ ] Place the MAX30102 correctly and keep the wrist/finger still during the initial signal-quality check.
- [ ] Allow the rolling PPG buffer to fill; do not expect a valid HR/HRV estimate immediately after boot.
- [ ] Confirm valid HR/IBI/HRV values appear only when the signal-quality checks pass.
- [ ] Confirm the MPU6050 six-axis values change plausibly when the device is moved and remain stable when stationary.
- [ ] Confirm the firmware creates a unique reading ID and UTC timestamp for every captured upload payload.
- [ ] Confirm sensor upload attempts use the paired device endpoint and the `X-Device-Token` header.
- [ ] Confirm the API acknowledges accepted readings and the dashboard shows the matching device, timestamp and measurements.
- [ ] Confirm the reading appears in that user's history after a dashboard refresh and after a Render service restart.
- [ ] Confirm a different signed-in user cannot read the first user's device history.
- [ ] Record GSR and temperature as unavailable/null in this base test unless their separate safety, identification and calibration gates have passed.

**Pass:** Real board readings are traceable by ID/timestamp from serial output to the authenticated user's dashboard/history and durable Firestore record.  
**Important:** A passing upload test is not proof of calibrated EDA, validated skin temperature, correct HRV, stress-model accuracy or clinical validity. Do not expect a numerical stress score while required inputs remain uncalibrated or missing.

### 5. Offline queue and recovery

- [ ] With the board running, interrupt Wi-Fi or make the backend temporarily unreachable in a controlled test.
- [ ] Confirm new readings are written to the ESP32's alternating local queue snapshots before network transmission.
- [ ] Confirm failed uploads remain queued and older unacknowledged readings are not evicted.
- [ ] Restore Wi-Fi/backend connectivity.
- [ ] Confirm queued readings retry oldest-first and are removed only after HTTP 200/201 acknowledgement.
- [ ] Confirm the same reading ID is reused during retries and no duplicate history rows appear.
- [ ] Power-cycle the ESP32 with queued data still present and confirm it recovers the latest valid queue snapshot and resumes delivery.

**Pass:** No acknowledged reading is lost; failed readings remain recoverable; retries are idempotent and FIFO.

### 6. Haptic command path — only after electrical approval

- [ ] Verify motor rating, driver/MOSFET, flyback protection and power source before connecting the motor.
- [ ] Confirm dashboard haptic preference is OFF by default and the device motor output remains LOW.
- [ ] Enable the preference only for the consenting test user after the hardware path is checked.
- [ ] Queue one short test vibration from the dashboard; verify the ESP32 polls the command, clamps duration to 100–3000 ms, persists the command ID before pulsing and returns the acknowledgement.
- [ ] Confirm the command status changes to acknowledged and the command is not replayed after a retry or reboot.
- [ ] Turn haptics OFF and confirm queued commands are cancelled/not delivered and GPIO25 returns/remains LOW.

**Pass:** One user-approved, bounded vibration occurs once, is acknowledged, and opt-out prevents later delivery.  
**Skip/blocked:** If the driver circuit has not been electrically checked, do not connect or pulse the motor; mark this subsection blocked rather than passing it.

### 7. Final acceptance

The ESP32 end-to-end item is **PASS** only when steps 1–5 pass on the real board and step 6 passes when the approved haptic hardware is part of the deployed build. Any skipped physical channel must be named in the report. CI, API mocks and firmware AST tests are supporting evidence only; they do not replace a real board run.

## Test report template

| Field | Record |
|---|---|
| Test date/time (IST) | |
| Tester | |
| ESP32 board/revision | |
| Firmware commit SHA | |
| MAX30102 module/revision | |
| MPU6050 module/revision | |
| GSR module/revision and safety approval | |
| Temperature sensor part number | |
| Motor + driver + protection | |
| Power source/regulator | |
| Firmware serial log evidence location (redacted) | |
| Example reading ID and UTC timestamp | |
| Dashboard/history evidence location (redacted) | |
| Offline/retry result | |
| Haptic result or reason skipped | |
| Overall result: PASS / FAIL / BLOCKED | |
| Defects and follow-up commit | |

Do not include secrets or raw identifying participant data in the report.
