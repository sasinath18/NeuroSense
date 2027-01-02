import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const html = readFileSync("frontend/index.html", "utf8");
const scriptStart = html.indexOf("<script>");
const scriptEnd = html.indexOf("</script>", scriptStart);
assert.ok(scriptStart >= 0 && scriptEnd > scriptStart, "Inline application script was not found.");
assert.equal(html.indexOf("<script>", scriptEnd + 9), -1, "Expected one inline application script.");
const script = html.slice(scriptStart + "<script>".length, scriptEnd);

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
    assert.ok(driveAuthorization.includes("reauthenticateWithPopup(currentUser, provider)"));
    assert.ok(!driveAuthorization.includes("signInWithPopup("));
    assert.ok(driveAuthorization.includes("const expectedUid = currentUser?.uid"));
    assert.ok(driveAuthorization.includes("firebaseAuth.currentUser?.uid !== expectedUid"));
    assert.ok(driveAuthorization.includes("result.user.uid !== expectedUid"));
    assert.ok(driveAuthorization.includes("https://www.googleapis.com/auth/drive.readonly"));
});

test("Drive imports are read-only, bounded, and held only in browser memory", () => {
    assert.ok(driveImport.includes("https://www.googleapis.com/drive/v3/files/"));
    assert.ok(driveImport.includes('Authorization: "Bearer " + driveAccessToken'));
    assert.ok(driveImport.includes("response.status === 401 || response.status === 403"));
    assert.ok(driveImport.includes("blob.size > 20 * 1024 * 1024"));
    assert.ok(driveImport.includes("URL.createObjectURL(blob)"));
    assert.ok(driveImport.includes("driveSource: true"));
    assert.ok(driveImport.includes("blob,"));
    assert.ok(!driveImport.includes('/api/music/upload'));
});

test("Drive Picker restricts selection to supported audio files and keeps imports outside the saved library", () => {
    assert.ok(drivePicker.includes('setMimeTypes("audio/mpeg,audio/wav'));
    assert.ok(drivePicker.includes("setIncludeFolders(false)"));
    assert.ok(drivePicker.includes("pickerBuilder.setDeveloperKey(googleDrivePickerConfig.apiKey)"));
    assert.ok(drivePicker.includes('typeof pickerBuilder.setAppId === "function"'));
    assert.ok(drivePicker.includes("pickerBuilder.enableFeature(multiSelectFeature)"));
    assert.ok(drivePicker.includes("window.google.picker.Feature?.MULTISELECT_ENABLED"));
    assert.ok(!drivePicker.includes("setSelectMultiple("));
    assert.ok(drivePicker.includes("Saved library songs were not changed"));
});


test("Drive browsing remains unavailable until both Picker configuration values and the signed-in user are present", () => {
    const availability = sourceBetween(
        "function updateDriveImportAvailability()",
        "function loadGooglePickerApi()",
    );
    assert.ok(availability.includes("button.disabled = !(googleDrivePickerConfig && firebaseCurrentUser)"));
    assert.ok(availability.includes("Drive browsing needs sign-in plus Google Picker API configuration."));
    assert.ok(script.includes("configResponse.google_drive_picker_configured"));
    assert.ok(script.includes("googleDrivePickerConfig = configResponse.google_drive_picker_configured"));
});

test("Selected Drive session songs can be saved permanently through the existing UID-scoped music upload endpoint", () => {
    const driveSave = sourceBetween(
        "async function saveSelectedDriveSongsToLibrary()",
        "function updateMusicChooseSelection()",
    );
    assert.ok(html.includes('id="saveDriveSongsBtn"'));
    assert.ok(html.includes("permanent library supports up to 10 songs, 20 MB each"));
    assert.ok(driveSave.includes('API_BASE_URL + "/api/music/upload"'));
    assert.ok(driveSave.includes('form.append("file", uploadBlob, driveTrack.file_name'));
    assert.ok(driveSave.includes("firebaseCurrentUser.getIdToken()"));
    assert.ok(driveSave.includes("const slotsAvailable = Math.max(0, musicLibraryLimit - savedCount)"));
    assert.ok(driveSave.includes("20 * 1024 * 1024"));
    assert.ok(driveSave.includes("await loadMusicLibrary()"));
    assert.ok(driveSave.includes("musicQueue = musicQueue.map"));
});

test("Spotify integration is a manual external link and does not control playback or read Spotify account data", () => {
    const spotifyMarkupStart = html.indexOf('id="spotifySearchForm"');
    const spotifyMarkupEnd = html.indexOf("</section>", spotifyMarkupStart);
    assert.ok(spotifyMarkupStart >= 0 && spotifyMarkupEnd > spotifyMarkupStart);
    const spotifyMarkup = html.slice(spotifyMarkupStart, spotifyMarkupEnd);
    assert.ok(spotifyMarkup.includes('id="spotifySearchInput"'));
    assert.ok(spotifyMarkup.includes("Open Spotify"));
    assert.ok(html.includes("Playback stays in Spotify. NeuroSense does not connect to your Spotify account."));
    assert.ok(spotifyMarkup.includes("does not control Spotify playback"));

    const handlerStart = script.indexOf('$("spotifySearchForm").addEventListener("submit"');
    const handlerEnd = script.indexOf('\n});', handlerStart) + 4;
    assert.ok(handlerStart >= 0 && handlerEnd > handlerStart);
    const handler = script.slice(handlerStart, handlerEnd);
    assert.ok(handler.includes('"https://open.spotify.com/search/" + encodeURIComponent(query)'));
    assert.ok(handler.includes('"https://open.spotify.com/"'));
    assert.ok(handler.includes('link.target = "_blank"'));
    assert.ok(handler.includes('link.rel = "noopener noreferrer"'));
    assert.ok(!handler.includes("fetch("));
    assert.ok(!handler.includes("firebaseCurrentUser"));
    assert.ok(!handler.includes("driveAccessToken"));
});


test("Recovery Music uses a compact three-source tab layout without removing existing music features", () => {
    assert.ok(html.includes('data-music-tab="library"'));
    assert.ok(html.includes('data-music-tab="drive"'));
    assert.ok(html.includes('data-music-tab="spotify"'));
    assert.ok(html.includes('id="musicPanel-library"'));
    assert.ok(html.includes('id="musicPanel-drive"'));
    assert.ok(html.includes('id="musicPanel-spotify"'));

    for (const id of [
        "musicModeSelect",
        "musicFileInput",
        "musicFileName",
        "musicChooseList",
        "selectAllMusicToPlayBtn",
        "saveDriveSongsBtn",
        "playSelectedMusicBtn",
        "saveDefaultMusicBtn",
        "musicQueueList",
        "addMusicToQueueBtn",
        "playMusicNextBtn",
        "playMusicQueueBtn",
        "clearMusicQueueBtn",
        "musicAutoNextToggle",
        "relaxationAudio",
        "removeMusicTrackSelect",
        "removeSelectedMusicBtn",
        "importDriveMusicBtn",
        "driveImportStatus",
        "spotifySearchForm",
        "spotifySearchInput"
    ]) {
        assert.ok(html.includes('id="' + id + '"'), "Existing music feature is missing: " + id);
    }

    assert.ok(html.includes('id="musicLibrarySearch"'));
    assert.ok(script.includes("function setMusicSourceTab(tabName)"));
    assert.ok(script.includes('button.addEventListener("click", () => setMusicSourceTab(button.dataset.musicTab))'));
    assert.ok(script.includes('if (imported) setMusicSourceTab("library")'));
    assert.ok(script.includes('$("musicLibrarySearch").addEventListener("input"'));
});

test("Recovery Music redesign leaves the right-side recovery panels in place", () => {
    const recoveryGridStart = html.indexOf('<div class="recovery-grid">');
    const rightColumnStart = html.indexOf('<div class="recovery-right-column">', recoveryGridStart);
    assert.ok(recoveryGridStart >= 0 && rightColumnStart > recoveryGridStart);
    const rightColumn = html.slice(rightColumnStart, html.indexOf("<!-- ==============================================\n             PAGE: HISTORY", rightColumnStart));
    assert.ok(rightColumn.includes("Breathing Exercise"));
    assert.ok(rightColumn.includes('id="breathOrb"'));
    assert.ok(html.includes('id="hapticToggle"'));
    assert.ok(html.includes("Before and After Comparison"));
});


test("Custom music transport exposes working previous, play/pause, next, and seek controls", () => {
    for (const id of [
        "prevMusicTrackBtn",
        "toggleMusicPlaybackBtn",
        "nextMusicTrackBtn",
        "musicSeekSlider",
        "musicElapsedTime",
        "musicDurationTime",
        "musicCurrentTrackTitle"
    ]) {
        assert.ok(html.includes('id="' + id + '"'), "Custom player control is missing: " + id);
    }

    assert.ok(html.includes('class="music-transport-controls"'));
    assert.ok(html.includes('class="music-audio-engine"'));
    assert.ok(!html.includes('<audio id="relaxationAudio" controls'));
    assert.ok(script.includes("function syncCustomMusicPlayer()"));
    assert.ok(script.includes("async function toggleCustomMusicPlayback()"));
    assert.ok(script.includes("async function playPreviousMusicTrack()"));
    assert.ok(script.includes("async function playNextMusicTrack()"));
    assert.ok(script.includes("function seekCustomMusic(value)"));
    assert.ok(script.includes('audio.currentTime > 3'));
    assert.ok(script.includes("musicQueueIndex >= musicQueue.length - 1"));
    assert.ok(script.includes('["loadedmetadata", "durationchange", "timeupdate", "play", "pause", "ended", "emptied", "seeked"]'));

    for (const id of [
        "toggleMusicPlaybackBtn",
        "prevMusicTrackBtn",
        "nextMusicTrackBtn",
        "musicSeekSlider"
    ]) {
        assert.ok(script.includes('$("' + id + '").addEventListener('), "No interaction handler for " + id);
    }
    assert.ok(script.includes("audio.controls = false;"));
});


test("Manual music library lets the user play an individual selected song or a selected playlist", () => {
    assert.ok(html.includes('Choose a song and press Play, or select several songs to build a playlist.'));
    assert.ok(script.includes('playButton.dataset.playLibraryTrack = track.track_id'));
    assert.ok(script.includes('playButton.textContent = "Play"'));
    assert.ok(script.includes('$("musicChooseList").addEventListener("click"'));
    assert.ok(script.includes('event.target.closest("[data-play-library-track]")'));
    assert.ok(script.includes("function playMusicTrackNow(track)"));
    assert.ok(script.includes('input.checked = input.value === track.track_id'));
    assert.ok(script.includes("musicQueue = [track]"));
    assert.ok(script.includes("await playMusicQueue(selected)"));
    assert.ok(script.includes("const selectedPlaylistDiffers = selected.length > 0"));
    const playToggleStart = script.indexOf("async function toggleCustomMusicPlayback()");
    const playToggleEnd = script.indexOf("async function playPreviousMusicTrack()", playToggleStart);
    const playToggle = script.slice(playToggleStart, playToggleEnd);
    assert.ok(playToggle.indexOf("if (selectedPlaylistDiffers)") < playToggle.indexOf("if (audio.getAttribute(\"src\") && !audio.paused"));
    assert.ok(script.includes('setText("musicCurrentTrackTitle"'));
    assert.ok(script.includes('button.textContent = isPlaying ? "Playing" : "Play"'));
});


test("Sign-in screen distinguishes private Google access from demo preview and displays auth errors inline", () => {
    assert.ok(html.includes("<h2>Sign in to NeuroSense</h2>"));
    assert.ok(html.includes("Your personal data is shown only after successful Google sign-in."));
    assert.ok(html.includes("Dashboard preview does not create an account or access private records."));
    assert.ok(script.includes("function getGoogleSignInErrorMessage(error)"));
    assert.ok(script.includes('const signInMessage = getGoogleSignInErrorMessage(error)'));
    assert.ok(script.includes('$("googleLoginStatus").textContent = signInMessage'));
});


test("Rapid music switching cancels stale downloads, caches audio blobs, and preloads the next queued song", () => {
    const cacheStart = script.indexOf("function getCachedMusicObjectUrl(trackId)");
    const cacheEnd = script.indexOf("async function startAutomaticMusic()", cacheStart);
    assert.ok(cacheStart >= 0 && cacheEnd > cacheStart);
    const loader = script.slice(cacheStart, cacheEnd);

    assert.ok(loader.includes("musicAudioObjectUrlCache"));
    assert.ok(loader.includes("MUSIC_AUDIO_CACHE_MAX_BYTES"));
    assert.ok(loader.includes("new AbortController()"));
    assert.ok(loader.includes("signal"));
    assert.ok(loader.includes("musicPrefetchTask"));
    assert.ok(loader.includes("fetchMusicTrackObjectUrl(nextTrack, controller.signal)"));
    assert.ok(loader.includes("requestId !== musicLoadRequestId"));
    assert.ok(loader.includes("musicLoadAbortController.abort()"));
    assert.ok(loader.includes("audio.pause()"));
    assert.ok(loader.includes("audio.src = objectUrl"));
    assert.ok(loader.includes("prefetchNextMusicTrack()"));
    assert.ok(loader.includes("Loading "));

    const errorHandlerStart = script.indexOf('$("relaxationAudio").addEventListener("error"');
    const errorHandlerEnd = script.indexOf("\n});", errorHandlerStart) + 4;
    assert.ok(errorHandlerStart >= 0 && errorHandlerEnd > errorHandlerStart);
    const errorHandler = script.slice(errorHandlerStart, errorHandlerEnd);
    assert.ok(errorHandler.includes("if (code === 1) return"));
    assert.ok(!errorHandler.includes('1: "Playback was aborted."'));

    const clearQueueStart = script.indexOf('$("clearMusicQueueBtn").addEventListener("click"');
    const clearQueueEnd = script.indexOf("\n});", clearQueueStart) + 4;
    assert.ok(clearQueueStart >= 0 && clearQueueEnd > clearQueueStart);
    assert.ok(script.slice(clearQueueStart, clearQueueEnd).includes("cancelMusicLoad(true)"));

    const removeTrackStart = script.indexOf("async function removeSelectedMusicTracks()");
    const removeTrackEnd = script.indexOf('$("musicChooseList").addEventListener("change"', removeTrackStart);
    assert.ok(removeTrackStart >= 0 && removeTrackEnd > removeTrackStart);
    assert.ok(script.slice(removeTrackStart, removeTrackEnd).includes("cancelMusicLoad()"));
    assert.ok(loader.includes("The preloaded song could not be downloaded"));
});


test("Google Sign-In supports mobile redirects and falls back to redirect when a desktop popup is blocked", () => {
    const initializer = sourceBetween(
        "async function configureFirebaseAuthentication()",
        "function getGoogleSignInErrorMessage(error)",
    );
    const errorMessages = sourceBetween(
        "function getGoogleSignInErrorMessage(error)",
        "function setApiBanner(",
    );
    const signIn = sourceBetween(
        "async function signInWithGoogle()",
        "function setApiBanner(",
    );

    assert.ok(initializer.includes("authSdk.getRedirectResult(firebaseAuth)"));
    assert.ok(initializer.includes("onIdTokenChanged(firebaseAuth"));
    assert.ok(initializer.includes("firebaseAuth.currentUser?.uid !== user.uid"));
    assert.ok(errorMessages.includes("/Android|iPhone|iPad|iPod|IEMobile|Opera Mini/i"));
    assert.ok(signIn.includes("signInWithRedirect(firebaseAuth, provider)"));
    assert.ok(signIn.includes("signInWithPopup(firebaseAuth, provider)"));
    assert.ok(signIn.includes('popupError?.code === "auth/popup-blocked"'));
    assert.ok(signIn.includes('popupError?.code === "auth/operation-not-supported-in-this-environment"'));
});

test("Google Sign-In reports actionable Firebase configuration errors", () => {
    const errorMessages = sourceBetween(
        "function getGoogleSignInErrorMessage(error)",
        "function shouldUseGoogleSignInRedirect()",
    );
    for (const code of [
        "auth/unauthorized-domain",
        "auth/operation-not-allowed",
        "auth/invalid-api-key",
        "auth/app-not-authorized",
        "auth/invalid-oauth-client-id",
        "auth/network-request-failed",
        "auth/too-many-requests",
        "auth/web-storage-unsupported",
    ]) {
        assert.ok(errorMessages.includes('"' + code + '"'), "Missing user guidance for " + code);
    }
    assert.ok(errorMessages.includes("neurosense-app.onrender.com"));
    assert.ok(errorMessages.includes("Firebase Console"));
});
