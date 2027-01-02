# NeuroSense Sensor and Device Acceptance Protocol

**P0-3 detail:** Follow [GSR Electrical Safety, EDA Calibration and Skin-Temperature Integration](GSR_TEMPERATURE_CALIBRATION_ACCEPTANCE.md) before enabling GSR or temperature acquisition. That procedure records the required hardware identification, measurement gates and independent calibration evidence.

**Purpose:** Close the remaining physical and owner-account acceptance work without fabricating sensor readings or treating uncalibrated values as measurements.

## 1. GSR — required primary sensor

### Firmware/software contract
- ESP32 GPIO34 (ADC1) is the configured GSR input.
- GSR acquisition is opt-in through the private, untracked `neurosense_secrets.py` setting `GSR_SENSOR_ENABLED = True`.
- Firmware takes five 12-bit ADC samples and reports their median as `gsr_raw` (0–4095).
- ADC failures and out-of-range values are omitted; they must not stop MAX30102 acquisition or the upload loop.
- The backend validates, stores, returns and charts `gsr_raw`; personal baseline may retain a raw-count reference.
- Raw ADC counts are not conductance in microsiemens. They remain excluded from wearable model features until a documented module-specific ADC-to-EDA calibration is implemented and independently checked.

### Physical acceptance
- Record the exact GSR module make/model and its supply/output specifications.
- Confirm electrode type, placement, wiring and the module's analog output behaviour.
- Measure/confirm that the module output remains within the ESP32 GPIO34 ADC-safe voltage range for all operating conditions. Add an appropriate signal-conditioning circuit if needed; do not connect an over-voltage output directly.
- Keep `GSR_SENSOR_ENABLED = False` until the above checks pass.
- With the correct circuit connected, enable the flag privately, flash the firmware and record stable raw ADC samples at rest and during a repeatable test.
- Confirm no floating-input readings, clipping at 0/4095, intermittent disconnects or unexplained large jumps.
- Document the calibration equation, reference resistors/known conductance points, polarity and expected error before converting raw counts to microsiemens.
- Only after calibration validation, change the server feature adapter and model pipeline together; retrain/evaluate on participant-wise splits before using calibrated GSR in stress inference.

## 2. Temperature sensor

- Record the exact part number, datasheet, interface (I2C, 1-Wire, analog or other), supply and pinout.
- Select and implement the corresponding MicroPython driver only after the part is identified.
- Validate readings against a suitable reference at multiple stable temperatures and record accuracy, response time and sensor placement.
- The backend already accepts and stores `skin_temperature_c` in the validated 20–45 °C range. Firmware currently sends `null` because no confirmed driver has been selected.
- Do not enable a guessed sensor driver or send a fabricated constant.

## 3. MAX30102 and PPG/HRV

- Confirm I2C address/part identification and stable contact/placement.
- Record raw-signal quality, valid beat intervals, heart-rate stability and HRV repeatability at rest.
- Compare against a suitable reference device; record conditions and error.
- Treat current firmware HR/HRV as prototype estimates until the bench comparison passes.

## 4. MPU6050 motion channel

- Confirm shared I2C wiring (SDA GPIO21, SCL GPIO22), common ground and module-compatible supply.
- Confirm address discovery and WHO_AM_I response.
- Record stationary offsets and each axis response under controlled rotations.
- Verify the six values persist to history and align on dashboard charts. Motion telemetry remains excluded from stress-model inference.

## 5. Haptic output and power path

- Confirm the selected motor and its rated voltage/current.
- Verify MOSFET/driver, flyback protection and supply path against the motor datasheet.
- Never connect the vibration motor directly to an ESP32 GPIO.
- Confirm GPIO25 remains LOW at boot/reset, Wi-Fi loss, backend failure and shutdown.
- Test only short, user-opted-in, server-queued commands after the driver circuit is checked.

## 6. Device, cloud and owner-account acceptance

- Pair the ESP32 from the authenticated dashboard and place the one-time device token only in the board's private `neurosense_secrets.py`.
- Install the current Render CA bundle on the device and verify NTP time plus certificate-checked HTTPS on the actual MicroPython build.
- Upload a reading and confirm it is linked to the paired user/device; verify another user cannot read it.
- Sign in through Google/Firebase in a real browser and verify UID-scoped history survives a Render restart via Firestore.
- Verify Telegram delivery using an explicitly opted-in test contact; confirm opt-out/revocation prevents later messages.
- Verify camera permission, Face Assist, saved history, recovery flow, dashboard navigation and responsive layout in a signed-in browser.

## 7. Acceptance record

For each test, record date, hardware revision, exact sensor/module part number, firmware commit, board pin mapping, test conditions, raw observations, reference instrument and pass/fail result. Do not upload real credentials, Firebase service-account data, device tokens, private participant videos or raw personal datasets to GitHub.
