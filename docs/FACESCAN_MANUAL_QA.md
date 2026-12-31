# Face Assist Manual QA Checklist

Use this checklist to verify the auxiliary blink-tracking feature in the combined Wearable + Face experience.

## Preconditions

- Open the NeuroSense dashboard over HTTPS: https://neurosense-app.onrender.com/dashboard
- Sign in with the intended test account.
- Pair and connect the ESP32 wearable; the wearable must be shown as connected.
- Use a supported desktop browser in a well-lit room.
- Allow camera access only after selecting the camera on/off switch.
- Face Assist is not a standalone monitoring mode and must not be tested without the wearable.

## Wearable and camera gating

- [ ] Open the main dashboard and confirm the wearable status is visible.
- [ ] With the wearable disconnected, attempt to start Face Assist and confirm the UI explains that a connected wearable is required.
- [ ] Connect the wearable and confirm Face Assist becomes available.
- [ ] Confirm there is one accessible camera on/off switch and its initial state is OFF.
- [ ] Turn the camera ON and confirm the browser permission prompt appears when required.
- [ ] Confirm the live preview and face-landmark tracking status behave correctly.
- [ ] Turn the camera OFF and confirm the preview stops and the switch reports OFF.

## 120-second blink tracking

- [ ] With the wearable connected and camera ON, start Face Assist.
- [ ] Confirm the same control changes to the Stop Face Assist action.
- [ ] Keep both eyes visible during the initial eye-open calibration.
- [ ] Allow the scan to reach 120 seconds.
- [ ] Confirm the bilateral blink count and blink rate update when valid eye tracking is available.
- [ ] Move out of frame and return; confirm tracking resumes without fabricating additional blinks.
- [ ] Stop early and confirm the timer stops, the camera turns OFF and the completed summary is handled safely.
- [ ] Complete a full scan and confirm the authenticated blink-summary API saves the derived summary to the signed-in account.

## Stress-score and privacy guardrails

- [ ] Confirm wearable stress remains the primary stress estimate.
- [ ] Confirm Face Assist displays blink information only; it must not display a face-only stress percentage, face pulse estimate, rPPG result, felt-valence result or felt-arousal result.
- [ ] Confirm blink rate is not fed into wearable stress-model inference.
- [ ] Confirm raw camera frames are not uploaded as part of the ordinary Face Assist flow.
- [ ] Confirm that camera permission denial is handled as an unavailable camera state rather than a successful scan.
- [ ] Do not enable gated research face models or infer stress from blink rate alone.

## Record the result

Record browser/version, date, wearable connection state, camera permission outcome, scan completion, blink count/rate behaviour, and visible errors. Do not record or upload participant raw video as part of this QA report.

A passing manual QA check validates only the tested local blink-tracking interaction. It does not validate face-based stress inference, clinical accuracy or wearable sensor accuracy.
