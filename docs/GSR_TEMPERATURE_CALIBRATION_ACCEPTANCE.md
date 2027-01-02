# P0-3 — GSR Electrical Safety, EDA Calibration and Skin-Temperature Integration

**Status:** Preparation and acceptance procedure only. No physical circuit has been measured and no sensor-specific calibration or temperature driver is approved yet.

This procedure is intentionally sensor-model-specific. Do not infer a GSR transfer equation or select a temperature driver from the generic names "GSR sensor" or "skin temperature sensor".

## Current implementation facts

- Firmware targets ESP32 DevKit V1 and reads the GSR analogue channel on GPIO34 (ADC1).
- GSR acquisition is disabled by default. It can only be enabled through the private `neurosense_secrets.py` boolean after the module and circuit pass electrical inspection.
- When enabled, firmware takes five 12-bit ADC samples and reports their median as `gsr_raw` (0–4095). This is a raw count, not conductance in microsiemens.
- The backend stores `gsr_raw` and the dashboard can display it as raw ADC data. It must not be relabelled as µS or used as a calibrated EDA model feature before a module-specific calibration is approved.
- Temperature acquisition is disabled. Firmware uploads `skin_temperature_c: null` until an identified sensor driver supplies a real, validated value. The API currently validates 20–45 °C.
- No confirmed GSR module make/model, electrode-board schematic or GSR calibration network is recorded. The updated shopping list names MAX30205 as an optional skin-temperature candidate but explicitly says to confirm the exact breakout/interface; a later review slide lists an indicative LM35 price, which is not a confirmed selection. MAX30205 is therefore supported by a disabled firmware candidate driver only; the purchased module, pinout and strapped I²C address remain unverified.

## Gate A — Identify the exact hardware (blocking)

### GSR module/circuit record

Record all fields before powering the circuit:

| Required detail | Value / evidence |
|---|---|
| GSR module manufacturer and exact part number | |
| Module / PCB revision and schematic link | |
| Datasheet revision/link | |
| Supply voltage range and actual supply used | |
| Analog output type (voltage/current/differential) | |
| Output minimum/maximum and reference/offset | |
| Electrode type, material and connector | |
| Excitation method and resistor values | |
| Amplifier / op-amp part number and gain | |
| Output polarity (does ADC rise or fall as conductance rises?) | |
| ESP32 board revision / chip variant | |
| Signal-conditioning / protection components | |

A board described only as "GSR sensor" is not enough to select a conversion equation.

### Temperature sensor record

| Required detail | Value / evidence |
|---|---|
| Manufacturer and exact sensor part number | |
| Breakout module / PCB revision | |
| Datasheet revision/link | |
| Interface (I2C / 1-Wire / analogue / other) | |
| Supply voltage and logic-level compatibility | |
| Pinout and proposed ESP32 pins | |
| I2C address or 1-Wire ROM ID, where applicable | |
| Expected skin-contact / surface measurement range | |
| Package, probe and insulation details | |
| Manufacturer accuracy and response-time specification | |

Do not choose a DS18B20, MLX90614, TMP117 or other device based only on the phrase "skin temperature". Those sensors have different interfaces, packages, thermal contact behaviour and measurement semantics.

**Gate A pass:** Both exact part numbers and relevant datasheets/schematics are recorded and match the physical modules in hand.

## Gate B — GSR electrical safety inspection (bench only)

1. Keep `GSR_SENSOR_ENABLED = False` and do not attach electrodes to a person.
2. Inspect the module, cable, electrode connector, PCB traces, insulation, exposed conductors and power input for damage or unexpected connections.
3. Confirm the manufacturer's supply range and current requirements. Use a regulated source that is inside the module and ESP32 board specifications.
4. Review the complete electrode-to-ESP32 signal path. Identify any direct electrical path from the electrodes to USB, charger, external supply or other equipment.
5. For any eventual human-contact test, the complete system must be battery-powered and reviewed by the project supervisor / qualified electronics reviewer. Do not wear electrodes while the ESP32 is connected to a mains-powered USB computer, charger, oscilloscope or non-isolated instrument. A battery alone does not prove patient/electrode safety.
6. On the bench, use a multimeter and a safe test source to measure the module output across its documented operating conditions. Do not use a human body as an electrical test load.
7. Compare the measured minimum, maximum, transient and fault output with the ESP32 chip's documented ADC input limits for the exact board/chip and configured attenuation. Add suitable buffering, attenuation, series protection or isolation only after reviewing the actual circuit; never assume the ESP32 ADC is 5-V tolerant.
8. Check power-up, power-down, disconnected-electrode and open/short fault behaviour. Make sure no output can exceed the ADC-safe range.
9. Record the measurements, instrument ID, circuit revision, power source and reviewer sign-off.

**Gate B pass:** A reviewer signs off the whole electrode-to-ADC path for the intended use, and measured output stays within the actual ESP32 ADC specification in normal and fault conditions. Otherwise keep GSR disabled and stop.

## Gate C — GSR bench calibration (no human subject)

Calibration method must follow the identified module schematic and datasheet:

1. Confirm the output topology, excitation voltage, fixed resistors, amplifier gain, offset and output polarity from the actual circuit.
2. Select known precision resistance / conductance standards across the module's documented useful range. Record their measured resistance and tolerance. Conductance in microsiemens is `G(µS) = 1,000,000 / R(Ω)`; this arithmetic does not by itself validate the module circuit.
3. Connect standards using the documented calibration interface only. Do not improvise by injecting a voltage into the ESP32 ADC or bypassing the module's protection.
4. At each standard, record at least five raw ADC samples per capture, the median, supply voltage, temperature, instrument, and circuit/module revision. Repeat the complete ascending and descending sequence at least three times.
5. Check ADC clipping at 0 and 4095, non-monotonic response, unstable readings, hysteresis and repeatability. A monotonic mapping must be demonstrated, not assumed.
6. Derive a module-specific calibration curve only from the measured data. Prefer a documented lookup / piecewise mapping when the transfer is nonlinear; use a linear equation only if residuals demonstrate that linearity is adequate across the intended range.
7. Reserve independent standards not used to fit the curve. Report absolute and relative error across these standards, repeatability and valid range. Do not extrapolate outside the calibrated range; return "unavailable" for out-of-range values.
8. Save the raw observations and curve version in a calibration record. Have the calibration independently reviewed before using it in firmware or model features.

### Required calibration report

| Standard / reference | Reference R (Ω) | Reference G (µS) | Raw ADC runs | Median ADC | Converted µS | Error |
|---|---:|---:|---|---:|---:|---:|
| Point 1 | | | | | | |
| Point 2 | | | | | | |
| Point 3 | | | | | | |
| Independent check 1 | | | | | | |
| Independent check 2 | | | | | | |

Also report: curve equation/table, polarity, calibration date, valid raw ADC interval, valid µS interval, repeatability, maximum independent-check error, reviewer and approval.

**Gate C pass:** Calibration is repeatable and validated against independent standards over the declared operating range. Until then, keep the stream labelled `gsr_raw`; do not call it EDA µS and do not feed it into the stress model as calibrated EDA.

## Gate D — Temperature driver and reference validation

Current project documents list MAX30205 as an optional candidate, but the physical breakout is not verified. The Dec 30 review slide's LM35 cost is marked indicative only and does not establish the selected sensor.

1. For a MAX30205 candidate, confirm the exact breakout/module, A0/A1/A2 address straps, power rail and pull-up voltage against the physical board. The IC datasheet specifies 2.7–3.3 V and an I²C-compatible two-wire interface; its address depends on A0/A1/A2. Do not assume an address.
2. The firmware now has a MAX30205 candidate driver. It remains OFF unless private configuration explicitly sets `TEMP_SENSOR_ENABLED = True`, `TEMP_SENSOR_MODEL = "MAX30205"` and a measured 7-bit `TEMP_SENSOR_I2C_ADDRESS`. It rejects 0x57 because the MAX30102 already uses that address on this bus.
3. The driver reads the signed 16-bit temperature register and converts its 1/256 °C fixed-point value. It rejects missing devices and values outside the IC's 0–50 °C operating range. This does not prove skin-contact accuracy.
4. Keep `TEMP_SENSOR_ENABLED = False` by default. Missing sensor, bus error, disconnected probe or non-finite value must return unavailable (`None`), never a fabricated constant or previous value presented as current.
5. Validate against a suitable calibrated reference at multiple stable points spanning the intended use range. Record reference uncertainty, offset, repeatability, settling time and placement.
6. Evaluate the actual package/contact method. A nearby ambient sensor or an infrared sensor without validated skin-surface placement must not automatically be called skin temperature.
7. Verify open/short/disconnected behaviour, I²C bus recovery, stale-reading timeout and upload timestamps. Upload only fresh, validated values within the API's accepted 20–45 °C range; do not clamp invalid readings.
8. Save the reference comparison and reviewer sign-off.

Manufacturer data sheet: https://www.analog.com/media/en/technical-documentation/data-sheets/max30205.pdf

**Gate D pass:** Identified driver works on the actual MicroPython build, and reference comparison meets a documented acceptance tolerance chosen from the sensor datasheet and project requirements.

## Gate E — Software/model integration after both channels pass

- Keep raw capture and calibrated values distinguishable in field names and history. Do not silently change the meaning of `gsr_raw`.
- Add a versioned calibrated EDA field only after the conversion curve is approved; include calibration version, valid-range status and acquisition timestamp.
- Keep raw ADC for traceability, but exclude it from model features unless the training contract explicitly uses the same raw circuit, ADC and sampling path.
- Update firmware, API schemas, storage, dashboard labels, feature extraction and training preprocessing together. Add unit tests for missing values, out-of-range values, stale data, calibration version mismatch and conversion boundaries.
- Retrain and re-evaluate with participant-wise splits and an untouched external participant set. Do not compare a calibrated live feature against a differently defined training feature.
- Do not release stress estimates until all required inputs are present in validated units and the model has passed the agreed external validation and probability calibration.

## Current gate status

| Gate | Status |
|---|---|
| A — exact GSR and temperature parts identified | **BLOCKED — GSR board unknown; MAX30205 is only a candidate, its physical breakout/address is unverified** |
| B — GSR electrical safety sign-off | **PENDING — physical measurement required** |
| C — GSR conductance calibration | **PENDING — requires Gate A and B** |
| D — temperature driver + reference validation | **PARTIAL — MAX30205 candidate driver and tests added; physical breakout/address and reference validation pending** |
| E — live/model integration | **PENDING — requires Gates A–D and model parity validation** |

## Test evidence template

- Date/time and location:
- GSR module make/model/revision:
- Temperature sensor make/model/revision:
- ESP32 board/chip revision:
- Circuit/schematic revision:
- Firmware commit:
- Instrument make/model/ID and calibration status:
- Power source and measured voltage:
- Electrical review/sign-off:
- Calibration standards and raw observations:
- Independent calibration results:
- Temperature reference points and readings:
- Photographs / serial logs / report path (redacted):
- Gate result: PASS / FAIL / BLOCKED:
- Defects and follow-up commit:

Never commit device tokens, Wi-Fi passwords, Firebase secrets, identifiable participant data or unredacted personal video.
