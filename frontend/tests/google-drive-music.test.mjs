import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const html = readFileSync("frontend/index.html", "utf8");
const scripts = [...html.matchAll(/<script>([\\s\\S]*?)<\\/script>/gi)];
assert.equal(scripts.length, 1, "Expected one inline NeuroSense application script.");
const script = scripts[0][1];

function sourceBetween(startMarker, endMarker) {
    const start = script.indexOf(startMarker);
    const end = script.indexOf(endMarker, start);
    assert.ok(start >= 0 && end > start, `Could not isolate ${startMarker}.`);
    return script.slice(start, end);
}

const driveAuthorization = sourceBetween(
    "async function authorizeGoogleDrive()",
    "async function importDriveDocument(",
);
const driveImport = sourceBetween(
    "async function importDriveDocument(",
    "async function openDriveMusicPicker()",
);
const drivePicker = sourceBetween(
    "async function openDriveMusicPicker()",
    "function updateMusicModeUI()",
);

test("Drive authorization reauthenticates the current NeuroSense user instead of switching Firebase accounts", () => {
    assert.match(driveAuthorization, /reauthenticateWithPopup\\(currentUser, provider\\)/);
    assert.doesNotMatch(driveAuthorization, /signInWithPopup\\s*\\(/);
    assert.match(driveAuthorization, /const expectedUid = currentUser\\?\\.uid/);
    assert.match(driveAuthorization, /firebaseAuth\\.currentUser\\?\\.uid !== expectedUid/);
    assert.match(driveAuthorization, /result\\.user\\.uid !== expectedUid/);
    assert.match(driveAuthorization, /https:\\/\\/www\\.googleapis\\.com\\/auth\\/drive\\.readonly/);
});

test("Drive imports are read-only, bounded, and held only in browser memory", () => {
    assert.match(driveImport, /drive\\/v3\\/files\\/.*alt=media/);
    assert.match(driveImport, /Authorization: "Bearer " \\+ driveAccessToken/);
    assert.match(driveImport, /response\\.status === 401 \\|\\| response\\.status === 403/);
    assert.match(driveImport, /blob\\.size > 20 \\* 1024 \\* 1024/);
    assert.match(driveImport, /URL\\.createObjectURL\\(blob\\)/);
    assert.match(driveImport, /driveSource: true/);
    assert.doesNotMatch(driveImport, /apiRequest\\(|\\/api\\/music\\/upload/);
});

test("Drive Picker restricts selection to supported audio files and keeps imports outside the saved library", () => {
    assert.match(drivePicker, /setMimeTypes\\("audio\\/mpeg,audio\\/wav/);
    assert.match(drivePicker, /setIncludeFolders\\(false\\)/);
    assert.match(drivePicker, /setSelectMultiple\\(true\\)/);
    assert.match(drivePicker, /setDeveloperKey\\(googleDrivePickerConfig\\.apiKey\\)/);
    assert.match(drivePicker, /setAppId\\(googleDrivePickerConfig\\.appId\\)/);
    assert.match(drivePicker, /Saved library songs were not changed/);
});
