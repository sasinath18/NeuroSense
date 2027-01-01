"""Regression tests for the compact wearable-assisted Face Assist UI.

The face feature counts blinks only. It requires an active ESP32 wearable,
does not produce an independent face-only stress prediction, and turns the
camera off when a scan ends.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HTML_PATH = ROOT / "frontend" / "index.html"


def application_source() -> tuple[str, str]:
    html = HTML_PATH.read_text(encoding="utf-8")
    scripts = re.findall(
        r"<script>(.*?)</script>", html, flags=re.IGNORECASE | re.DOTALL
    )
    if len(scripts) != 1:
        raise AssertionError(
            f"Expected one inline application script, found {len(scripts)}."
        )
    return html, scripts[0]


def source_between(script: str, start_marker: str, end_marker: str) -> str:
    start = script.find(start_marker)
    end = script.find(end_marker, start)
    if start < 0 or end <= start:
        raise AssertionError(f"Could not isolate {start_marker!r}.")
    return script[start:end]


def test_face_assist_is_compact_and_positioned_below_wearable_stress_score():
    html, _ = application_source()
    stress_position = html.find('<article class="card stress-card">')
    face_slot_position = html.find('id="dashboardFaceAnalysisSlot"')
    assert stress_position >= 0
    assert face_slot_position > stress_position

    card_start = html.find('<article class="card face-analysis-card face-assist-card">')
    card_end = html.find("</article>", card_start)
    assert card_start >= 0 and card_end > card_start
    card = html[card_start:card_end]

    assert "<h3>Face Assist</h3>" in card
    assert "Total blinks" in card
    assert 'id="blinkCountValue" aria-live="polite">0</strong>' in card
    assert 'id="startFaceOnlyScanBtn"' in card
    assert "Start Face Assist" in card
    assert "120-second blink tracking" in card

    for removed in (
        "Camera pulse estimate",
        "Pulse signal quality",
        "Face arousal estimate",
        "Eye tracking quality",
        "Extracted pulse signal",
        "AFFEC Felt-Valence Test",
        "Enable experimental arousal estimate",
        "Stop Analysis",
    ):
        assert removed not in card

    assert 'data-page="face"' not in html
    assert 'face: "Face Scan"' not in html


def test_camera_preview_has_one_visible_accessible_on_off_switch():
    html, script = application_source()
    assert 'id="faceCameraCard"' in html
    assert 'id="cameraVideo"' in html
    assert 'id="cameraStatus"' in html
    assert 'id="cameraToggleBtn"' in html
    assert 'role="switch"' in html
    assert 'aria-checked="false"' in html
    assert 'id="cameraToggleLabel">OFF</span>' in html
    assert 'id="startCameraBtn"' in html
    assert 'id="stopCameraBtn"' in html

    start = source_between(
        script,
        "async function startCamera()",
        "function stopCamera()",
    )
    stop = source_between(
        script,
        "function stopCamera()",
        '$("cameraToggleBtn").addEventListener',
    )
    assert "updateCameraToggle(true)" in start
    assert "updateCameraToggle(false)" in start
    assert "updateCameraToggle(false)" in stop
    assert '$("cameraToggleBtn").addEventListener("click"' in script


def test_face_assist_requires_camera_switch_to_be_on_before_tracking():
    html, script = application_source()
    body = source_between(
        script,
        "async function startFaceOnlyScan()",
        "function finishFaceOnlyScan()",
    )
    assert "if (!cameraStream || !faceProcessingActive)" in body
    assert "Turn the camera on first" in body
    assert "await startCamera()" not in body


def test_blink_counter_uses_both_eyes_and_normalized_open_eye_calibration():
    _, script = application_source()
    body = source_between(
        script,
        "function updateBlinkCounter(landmarks, now)",
        "async function saveBlinkSummary(",
    )
    assert "eyeAspectRatio(landmarks, [33, 160, 158, 133, 153, 144])" in body
    assert "eyeAspectRatio(landmarks, [362, 385, 387, 263, 373, 380])" in body
    assert "calibration.leftOpen" in body
    assert "calibration.rightOpen" in body
    assert "meanOpenRatio" in body
    assert "leastOpenRatio" in body
    assert "blinkClosing" in body
    assert "faceBlinkCount += 1" in body


def test_face_assist_requires_a_connected_wearable_and_camera_switch():
    _, script = application_source()
    body = source_between(
        script,
        "async function startFaceOnlyScan()",
        "function finishFaceOnlyScan()",
    )
    assert 'apiRequest("/api/device/status")' in body
    assert "if (!wearableStatus?.connected)" in body
    assert "if (!cameraStream || !faceProcessingActive)" in body
    assert "await startCamera()" not in body
    assert "beginFaceOnlyScan()" in body


def test_face_assist_scan_tracks_blinks_without_running_face_pulse_or_stress_models():
    _, script = application_source()
    detection = source_between(
        script,
        "function runFaceDetectionLoop()",
        "function setFaceRppgStatus(",
    )
    assert "updateBlinkCounter(landmarks, now)" in detection
    assert "collectFaceRppgSample(video, landmarks, now)" not in detection

    finish = source_between(
        script,
        "function finishFaceOnlyScan()",
        "function stopFaceOnlyScan()",
    )
    assert "saveBlinkSummary(trackedSeconds)" in finish
    assert "completedBlinkCount = faceBlinkCount" in finish
    assert "stopCamera()" in finish
    assert "requestFaceStressPrediction(" not in finish


def test_one_face_assist_button_toggles_between_start_and_stop():
    html, script = application_source()
    assert script.count('$("startFaceOnlyScanBtn").addEventListener("click"') == 1
    assert '$("startFaceOnlyScanBtn").textContent = "Stop Face Assist";' in script
    assert '$("startFaceOnlyScanBtn").textContent = "Start Face Assist";' in script
    assert '$("startFaceOnlyScanBtn").setAttribute("aria-pressed", "true")' in script
    assert 'stopCamera();' in script
    assert 'id="stopFaceOnlyScanBtn"' in html  # hidden compatibility hook only



def test_retired_face_stress_settings_are_absent_from_deployment_and_local_templates():
    """The removed face-only API must not reappear in deployment or local setup."""
    render_yaml = (ROOT / "render.yaml").read_text(encoding="utf-8")
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")

    retired_settings = (
        "NEUROSENSE_FACE_STRESS_BUNDLE_URL",
        "NEUROSENSE_FACE_STRESS_BUNDLE_SHA256",
        "NEUROSENSE_FACE_STRESS_ENABLED",
        "NEUROSENSE_FACE_STRESS_MIN_CONFIDENCE",
    )
    for setting in retired_settings:
        assert setting not in render_yaml
        assert setting not in env_example
