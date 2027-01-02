"""Tests for the nine-phase NeuroSense recovery and personalization features."""

from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit
import json
import re

import pytest
from fastapi.testclient import TestClient

from backend import main as api


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DB_PATH", tmp_path / "neurosense_features.db")
    # Recovery tests call summary generation directly. Disable the lifespan
    # loop to avoid concurrent writes to the same temporary SQLite database.
    async def idle_summary_scheduler():
        return None
    monkeypatch.setattr(api, "summary_scheduler", idle_summary_scheduler)
    monkeypatch.setattr(api, "MUSIC_STORAGE_DIR", tmp_path / "music")
    monkeypatch.setattr(api, "APP_ENV", "development")
    monkeypatch.setattr(api, "FIREBASE_APP", None)
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", None)
    monkeypatch.setattr(api, "STRESS_MODEL", None)
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "")
    monkeypatch.setattr(api, "initialize_firebase", lambda: None)
    monkeypatch.setattr(api, "initialize_ml_model", lambda: None)
    previous_overrides = dict(api.app.dependency_overrides)
    api.app.dependency_overrides.clear()
    try:
        with TestClient(api.app) as test_client:
            yield test_client
    finally:
        api.app.dependency_overrides.clear()
        api.app.dependency_overrides.update(previous_overrides)


def auth(user_id="phase-test-user"):
    return {"X-Demo-User": user_id}


def test_health_reports_firebase_storage_configuration(client, monkeypatch):
    """Health exposes config presence without claiming bucket connectivity."""
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["firebase_storage_configured"] is False

    monkeypatch.setattr(api, "FIREBASE_APP", object())
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "neurosense-test-bucket")

    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["firebase_storage_configured"] is True
    assert "neurosense-test-bucket" not in response.text


class FakeStorageBlob:
    def __init__(self, bucket, path):
        self.bucket = bucket
        self.path = path

    def upload_from_string(self, content, content_type=None):
        self.bucket.objects[self.path] = (bytes(content), content_type)

    def download_as_bytes(self):
        return self.bucket.objects[self.path][0]

    def exists(self):
        return self.path in self.bucket.objects

    def delete(self):
        self.bucket.objects.pop(self.path, None)


class FakeStorageBucket:
    def __init__(self):
        self.objects = {}

    def blob(self, path):
        return FakeStorageBlob(self, path)


def test_firebase_cli_config_uses_deny_by_default_rules_for_client_sdks():
    """Firestore and Storage browser clients must remain denied; backend uses Admin SDK."""
    project_config_path = api.BASE_DIR / "firebase.json"
    assert project_config_path.is_file()
    project_config = json.loads(project_config_path.read_text(encoding="utf-8"))
    assert project_config["firestore"]["rules"] == "firestore.rules"
    assert project_config["storage"]["rules"] == "storage.rules"

    expected_rules = {
        "firestore.rules": (
            "service cloud.firestore {",
            "match /databases/{database}/documents {",
            "match /{document=**} {",
        ),
        "storage.rules": (
            "service firebase.storage {",
            "match /b/{bucket}/o {",
            "match /{allPaths=**} {",
        ),
    }

    for filename, required_fragments in expected_rules.items():
        rules_path = api.BASE_DIR / filename
        assert rules_path.is_file()
        rules = rules_path.read_text(encoding="utf-8")
        assert "rules_version = '2';" in rules
        for fragment in required_fragments:
            assert fragment in rules
        allow_statements = [
            line.strip()
            for line in rules.splitlines()
            if line.strip().startswith("allow ")
        ]
        assert allow_statements == ["allow read, write: if false;"]


def test_firebase_rules_deploy_workflow_is_manual_and_project_scoped():
    """A normal source push must never auto-publish production Firebase rules."""
    workflow_path = (
        api.BASE_DIR / ".github" / "workflows" / "deploy-firebase-rules.yml"
    )
    assert workflow_path.is_file()
    workflow = workflow_path.read_text(encoding="utf-8")

    assert "workflow_dispatch:" in workflow
    assert "push:" not in workflow
    assert "pull_request:" not in workflow
    assert "if: github.ref == 'refs/heads/main'" in workflow
    assert "project_id: neurosense-d7f69" in workflow
    assert "--project neurosense-d7f69" in workflow
    assert "--only firestore:rules,storage" in workflow
    assert "NEUROSENSE_FIREBASE_RULES_DEPLOY_CREDENTIALS_JSON" in workflow
    assert "token_format: access_token" in workflow
    assert "serviceusage.googleapis.com/v1/projects/neurosense-d7f69/services/$api" in workflow
    assert "for api in firebaserules.googleapis.com firestore.googleapis.com firebasestorage.googleapis.com; do" in workflow
    assert "npm install --global firebase-tools@15.36.0" in workflow

    readme = (api.BASE_DIR / "README.md").read_text(encoding="utf-8")
    assert "roles/firebaserules.admin" in readme
    assert "roles/serviceusage.serviceUsageViewer" in readme
    assert "firebaserules.googleapis.com" in readme
    assert "firestore.googleapis.com" in readme
    assert "firebasestorage.googleapis.com" in readme
    assert "30-day recovery period" in readme

    firebase_config = json.loads(
        (api.BASE_DIR / "firebase.json").read_text(encoding="utf-8")
    )
    assert firebase_config["emulators"]["firestore"]["port"] == 8080
    assert firebase_config["emulators"]["storage"]["port"] == 9199

    emulator_workflow = (
        api.BASE_DIR / ".github" / "workflows" / "backend-tests.yml"
    ).read_text(encoding="utf-8")
    assert "firebase-rules-emulator:" in emulator_workflow
    assert 'node-version: "24.12.0"' in emulator_workflow
    assert "--engine-strict" in emulator_workflow
    assert "demo-neurosense-rules" in emulator_workflow
    assert "emulators:exec" in emulator_workflow

    emulator_package = json.loads(
        (api.BASE_DIR / "tests" / "firebase-rules" / "package.json")
        .read_text(encoding="utf-8")
    )
    assert emulator_package["devDependencies"]["@firebase/rules-unit-testing"] == "6.0.0"
    assert emulator_package["devDependencies"]["firebase"] == "13.4.0"

    emulator_test = (
        api.BASE_DIR / "tests" / "firebase-rules" / "test-rules.mjs"
    ).read_text(encoding="utf-8")
    for required in ("unauthenticatedContext", "authenticatedContext", "assertFails",
                     "uploadBytes", "getBytes", "deleteObject"):
        assert required in emulator_test


def test_dashboard_api_request_paths_are_registered_by_backend():
    """Catch dashboard/backend route drift for literal API paths and URL templates."""
    frontend_path = api.BASE_DIR / "frontend" / "index.html"
    frontend = frontend_path.read_text(encoding="utf-8")

    call_pattern = re.compile(
        r"""apiRequest\s*\(\s*(?:"([^"]+)"|'([^']+)'|\x60([^\x60]+)\x60)\s*[,)]""",
    )
    raw_paths = [
        next(group for group in match.groups() if group is not None)
        for match in call_pattern.finditer(frontend)
    ]
    assert raw_paths, "No dashboard API request paths were discovered."

    registered_paths = {
        str(route.path).rstrip("/") or "/"
        for route in api.app.routes
        if getattr(route, "path", None)
    }

    missing = []
    for raw_path in raw_paths:
        path = urlsplit(raw_path).path
        path = re.sub(r"\$\{[^}]+\}", "{param}", path)
        path = path.rstrip("/") or "/"
        segments = path.split("/")

        matched = False
        for route_path in registered_paths:
            route_segments = route_path.split("/")
            if len(segments) != len(route_segments):
                continue
            if all(
                route_segment == request_segment
                or (
                    route_segment.startswith("{")
                    and route_segment.endswith("}")
                    and bool(request_segment)
                )
                for request_segment, route_segment in zip(segments, route_segments)
            ):
                matched = True
                break

        if not matched:
            missing.append(raw_path)

    assert not missing, (
        "Dashboard calls API paths that are not registered by FastAPI: "
        + ", ".join(sorted(set(missing)))
    )


def test_dashboard_has_mobile_viewport_and_unique_static_ids():
    """Keep the active NeuroSense dashboard usable on narrow mobile screens."""
    dashboard = (
        api.BASE_DIR / "frontend" / "index.html"
    ).read_text(encoding="utf-8")

    assert re.search(
        r"""<meta\s+name=["']viewport["']""",
        dashboard,
        flags=re.IGNORECASE,
    ), "Dashboard page is missing its mobile viewport declaration."

    ids = re.findall(r"""id\s*=\s*["']([^"']+)["']""", dashboard)
    duplicates = sorted({element_id for element_id in ids if ids.count(element_id) > 1})
    assert not duplicates, f"Dashboard page has duplicate IDs: {duplicates}"

    assert re.search(r"@media\s*\(max-width\s*:", dashboard)


def test_music_mode_does_not_change_haptic_preference(client):
    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=auth(),
    )
    assert enabled.status_code == 200

    music = client.put(
        "/api/settings/recovery",
        json={
            "music_mode": "automatic",
            "warning_sound_enabled": True,
            "notifications_enabled": False,
        },
        headers=auth(),
    )
    assert music.status_code == 200

    settings = client.get("/api/settings", headers=auth()).json()
    assert settings["music_mode"] == "automatic"
    assert settings["haptic_enabled"] is True
    assert settings["warning_sound_enabled"] is True
    assert settings["notifications_enabled"] is False

    # Changing haptic after music preferences must preserve music/alert settings.
    haptic_off = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": False},
        headers=auth(),
    )
    assert haptic_off.status_code == 200
    settings_after_haptic = client.get("/api/settings", headers=auth()).json()
    assert settings_after_haptic["haptic_enabled"] is False
    assert settings_after_haptic["music_mode"] == "automatic"
    assert settings_after_haptic["warning_sound_enabled"] is True


def test_music_library_upload_default_and_playback_are_user_scoped(client):
    first = client.post(
        "/api/music/upload",
        files={"file": ("calm.mp3", b"fake-mp3-audio", "audio/mpeg")},
        headers=auth("music-user-one"),
    )
    assert first.status_code == 201
    track_id = first.json()["track"]["track_id"]

    listed = client.get("/api/music", headers=auth("music-user-one"))
    assert listed.status_code == 200
    assert listed.json()["tracks"][0]["file_name"] == "calm.mp3"

    selected = client.put(
        f"/api/music/{track_id}/default",
        headers=auth("music-user-one"),
    )
    assert selected.status_code == 200

    audio = client.get(
        f"/api/music/{track_id}/audio",
        headers=auth("music-user-one"),
    )
    assert audio.status_code == 200
    assert audio.content == b"fake-mp3-audio"

    other_user = client.get(
        f"/api/music/{track_id}/audio",
        headers=auth("music-user-two"),
    )
    assert other_user.status_code == 404


def test_music_library_delete_is_user_scoped_and_removes_audio_file(client):
    uploaded = client.post(
        "/api/music/upload",
        files={"file": ("replace-me.mp3", b"old-song-content", "audio/mpeg")},
        headers=auth("music-delete-owner"),
    )
    assert uploaded.status_code == 201
    track_id = uploaded.json()["track"]["track_id"]

    with api.db_connection() as db:
        row = db.execute(
            "SELECT storage_path FROM music_tracks WHERE track_id = ? AND user_id = ?",
            (track_id, "music-delete-owner"),
        ).fetchone()
    assert row is not None
    audio_path = api.Path(row["storage_path"])
    assert audio_path.is_file()

    forbidden = client.delete(
        f"/api/music/{track_id}",
        headers=auth("different-user"),
    )
    assert forbidden.status_code == 404
    assert audio_path.is_file()

    deleted = client.delete(
        f"/api/music/{track_id}",
        headers=auth("music-delete-owner"),
    )
    assert deleted.status_code == 200
    assert deleted.json()["deleted_track_id"] == track_id
    assert not audio_path.exists()

    remaining = client.get("/api/music", headers=auth("music-delete-owner"))
    assert remaining.status_code == 200
    assert all(item["track_id"] != track_id for item in remaining.json()["tracks"])

    missing_audio = client.get(
        f"/api/music/{track_id}/audio",
        headers=auth("music-delete-owner"),
    )
    assert missing_audio.status_code == 404


def test_music_library_allows_ten_saved_tracks_and_rejects_the_eleventh(client):
    user_headers = auth("ten-song-limit-user")
    for index in range(10):
        response = client.post(
            "/api/music/upload",
            files={
                "file": (
                    f"track-{index + 1}.mp3",
                    f"audio-content-{index + 1}".encode(),
                    "audio/mpeg",
                )
            },
            headers=user_headers,
        )
        assert response.status_code == 201

    library = client.get("/api/music", headers=user_headers)
    assert library.status_code == 200
    assert len(library.json()["tracks"]) == 10
    assert library.json()["library_limit"] == 10
    assert library.json()["remaining_slots"] == 0

    rejected = client.post(
        "/api/music/upload",
        files={"file": ("track-11.mp3", b"eleventh-track", "audio/mpeg")},
        headers=user_headers,
    )
    assert rejected.status_code == 409
    assert "10/10" in rejected.json()["detail"]

    after_rejection = client.get("/api/music", headers=user_headers)
    assert len(after_rejection.json()["tracks"]) == 10
    assert after_rejection.json()["remaining_slots"] == 0


def test_blink_summaries_are_saved_per_google_uid(client):
    saved = client.post(
        "/api/face/blink-summary",
        json={"blink_count": 36, "duration_seconds": 120},
        headers=auth("blink-user-one"),
    )
    assert saved.status_code == 201
    assert saved.json()["summary"]["blinks_per_minute"] == 18.0

    own_history = client.get(
        "/api/face/blink-history",
        headers=auth("blink-user-one"),
    )
    other_history = client.get(
        "/api/face/blink-history",
        headers=auth("blink-user-two"),
    )
    assert own_history.json()["total"] == 1
    assert other_history.json()["total"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"blink_count": -1, "duration_seconds": 120},
        {"blink_count": 2001, "duration_seconds": 120},
        {"blink_count": 20, "duration_seconds": 9},
        {"blink_count": 20, "duration_seconds": 3601},
    ],
)
def test_blink_summary_rejects_out_of_range_values_without_saving_history(client, payload):
    response = client.post(
        "/api/face/blink-summary",
        json=payload,
        headers=auth("blink-validation-user"),
    )

    assert response.status_code == 422
    history = client.get(
        "/api/face/blink-history",
        headers=auth("blink-validation-user"),
    )
    assert history.status_code == 200
    assert history.json()["total"] == 0


def test_personalization_profile_uses_distinct_days_and_is_preliminary(client):
    now = datetime.now(timezone.utc)
    # Insert historical rows directly: the public sensor-ingest API correctly
    # rejects device packets older than 24 hours.
    with api.db_connection() as db:
        for day_offset in (1, 2):
            for index in range(5):
                timestamp = (now - timedelta(days=day_offset, minutes=index)).isoformat()
                db.execute(
                    """
                    INSERT INTO sensor_readings (
                        id, user_id, device_id, timestamp, received_at,
                        heart_rate_bpm, hrv_ms, gsr_raw, skin_temperature_c,
                        signal_quality, source, ibi_ms_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'good', 'wearable', NULL)
                    """,
                    (
                        f"learning-{day_offset}-{index}", "learning-user",
                        "test-device", timestamp, now.isoformat(),
                        70 + index, 40 + index, 1700 + index, 33.0,
                    ),
                )

    profile = client.get(
        "/api/personalization/profile",
        headers=auth("learning-user"),
    )
    assert profile.status_code == 200
    assert profile.json()["days_observed"] == 2
    assert profile.json()["ready_for_preliminary_profile"] is True
    assert profile.json()["recommended_profile_ready"] is False


def test_production_music_upload_refuses_ephemeral_storage(client, monkeypatch):
    """Production must not accept music that would vanish with Render's filesystem."""
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", None)
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "")
    client.app.dependency_overrides[api.current_user_id] = lambda: "production-music-user"

    response = client.post(
        "/api/music/upload",
        files={"file": ("calm.mp3", b"test-audio", "audio/mpeg")},
    )

    assert response.status_code == 503
    assert "Durable music storage is not configured" in response.json()["detail"]
    with api.db_connection() as db:
        assert db.execute("SELECT COUNT(*) FROM music_tracks").fetchone()[0] == 0


def test_firebase_storage_music_upload_download_delete_round_trip(client, monkeypatch):
    """Cloud audio and its per-UID Firestore metadata must both persist."""
    bucket = FakeStorageBucket()
    firebase_app = object()
    writes = []
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", firebase_app)
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "neurosense-test.firebasestorage.app")
    monkeypatch.setattr(
        api.firebase_storage,
        "bucket",
        lambda name, app: bucket if name == api.FIREBASE_STORAGE_BUCKET and app is firebase_app else None,
    )
    monkeypatch.setattr(
        api,
        "firestore_write",
        lambda path, document_id, payload: writes.append((path, document_id, dict(payload))) or "synced",
    )
    monkeypatch.setattr(api, "firestore_read_collection", lambda *args, **kwargs: [])
    monkeypatch.setattr(api, "firestore_delete_document", lambda *args, **kwargs: "synced")
    client.app.dependency_overrides[api.current_user_id] = lambda: "firebase-music-owner"

    uploaded = client.post(
        "/api/music/upload",
        files={"file": ("calm.mp3", b"firebase-audio-bytes", "audio/mpeg")},
    )
    assert uploaded.status_code == 201
    track = uploaded.json()["track"]
    assert track["storage_backend"] == "firebase_storage"
    assert len(bucket.objects) == 1
    assert len(writes) == 1
    assert writes[0][0] == ("users", "firebase-music-owner", "music_tracks")
    assert writes[0][2]["storage_path"] in bucket.objects

    playback = client.get(f"/api/music/{track['track_id']}/audio")
    assert playback.status_code == 200
    assert playback.content == b"firebase-audio-bytes"

    client.app.dependency_overrides[api.current_user_id] = lambda: "different-music-user"
    forbidden = client.get(f"/api/music/{track['track_id']}/audio")
    assert forbidden.status_code == 404

    client.app.dependency_overrides[api.current_user_id] = lambda: "firebase-music-owner"
    deleted = client.delete(f"/api/music/{track['track_id']}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_track_id"] == track["track_id"]
    assert bucket.objects == {}


def test_firebase_storage_upload_rolls_back_when_firestore_metadata_fails(client, monkeypatch):
    """An audio blob must be removed when its durable UID-scoped metadata write fails."""
    bucket = FakeStorageBucket()
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", object())
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "neurosense-test.firebasestorage.app")
    monkeypatch.setattr(api.firebase_storage, "bucket", lambda name, app: bucket)
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")
    client.app.dependency_overrides[api.current_user_id] = lambda: "firebase-metadata-failure-user"

    response = client.post(
        "/api/music/upload",
        files={"file": ("calm.mp3", b"test-audio", "audio/mpeg")},
    )

    assert response.status_code == 503
    assert "metadata could not be backed up" in response.json()["detail"]
    assert bucket.objects == {}
    with api.db_connection() as db:
        assert db.execute("SELECT COUNT(*) FROM music_tracks").fetchone()[0] == 0


def test_public_firebase_config_reports_storage_readiness_without_bucket_name(client, monkeypatch):
    """Public configuration may expose a readiness boolean but never bucket or Admin secrets."""
    bucket = FakeStorageBucket()
    firebase_app = object()
    monkeypatch.setattr(api, "FIREBASE_APP", firebase_app)
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "private-bucket-name")
    monkeypatch.setattr(api.firebase_storage, "bucket", lambda name, app: bucket)

    response = client.get("/api/public-config")

    assert response.status_code == 200
    body = response.json()
    assert body["firebase_storage_configured"] is True
    assert "private-bucket-name" not in response.text
    assert "FIREBASE_SERVICE_ACCOUNT_JSON" not in response.text



def test_firebase_music_metadata_and_playback_restore_after_sqlite_reset(
    client,
    monkeypatch,
):
    """A refreshed library must recover its Firestore metadata and Storage audio."""
    user_id = "firebase-music-refresh-user"
    firebase_app = object()
    bucket = FakeStorageBucket()
    cloud_documents = {}

    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", firebase_app)
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "neurosense-test.firebasestorage.app")
    monkeypatch.setattr(
        api.firebase_storage,
        "bucket",
        lambda name, app: bucket if name == api.FIREBASE_STORAGE_BUCKET and app is firebase_app else None,
    )

    def write_cloud_document(path, document_id, payload):
        if path == ("users", user_id, "music_tracks"):
            cloud_documents[document_id] = dict(payload)
        return "synced"

    def read_cloud_collection(path, **kwargs):
        if path == ("users", user_id, "music_tracks"):
            return [dict(item) for item in cloud_documents.values()]
        return []

    monkeypatch.setattr(api, "firestore_write", write_cloud_document)
    monkeypatch.setattr(api, "firestore_read_collection", read_cloud_collection)
    client.app.dependency_overrides[api.current_user_id] = lambda: user_id

    uploaded = client.post(
        "/api/music/upload",
        files={"file": ("after-refresh.mp3", b"persistent-firebase-audio", "audio/mpeg")},
    )
    assert uploaded.status_code == 201
    track_id = uploaded.json()["track"]["track_id"]
    assert track_id in cloud_documents
    storage_path = cloud_documents[track_id]["storage_path"]
    assert bucket.objects[storage_path][0] == b"persistent-firebase-audio"

    # Simulate Render's ephemeral SQLite metadata disappearing on restart.
    with api.db_connection() as db:
        db.execute(
            "DELETE FROM music_tracks WHERE track_id = ? AND user_id = ?",
            (track_id, user_id),
        )
        assert db.execute(
            "SELECT COUNT(*) FROM music_tracks WHERE user_id = ?",
            (user_id,),
        ).fetchone()[0] == 0

    refreshed_library = client.get("/api/music")
    assert refreshed_library.status_code == 200
    recovered = next(
        item for item in refreshed_library.json()["tracks"]
        if item["track_id"] == track_id
    )
    assert recovered["storage_backend"] == "firebase_storage"

    with api.db_connection() as db:
        restored = db.execute(
            "SELECT storage_path FROM music_tracks WHERE track_id = ? AND user_id = ?",
            (track_id, user_id),
        ).fetchone()
    assert restored is not None
    assert restored["storage_path"] == storage_path

    playback = client.get(f"/api/music/{track_id}/audio")
    assert playback.status_code == 200
    assert playback.content == b"persistent-firebase-audio"



def test_firebase_music_delete_after_sqlite_reset_removes_cloud_metadata_and_audio(
    client,
    monkeypatch,
):
    """Delete must find and remove a user's cloud-only song after an SQLite reset."""
    user_id = "firebase-music-delete-reset-user"
    firebase_app = object()
    bucket = FakeStorageBucket()
    cloud_documents = {}
    delete_paths = []

    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", firebase_app)
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "neurosense-test.firebasestorage.app")
    monkeypatch.setattr(
        api.firebase_storage,
        "bucket",
        lambda name, app: bucket if name == api.FIREBASE_STORAGE_BUCKET and app is firebase_app else None,
    )
    monkeypatch.setattr(api, "firestore_read_collection", lambda path, **kwargs: (
        [dict(item) for item in cloud_documents.values()]
        if path == ("users", user_id, "music_tracks") else []
    ))

    def write_cloud_document(path, document_id, payload):
        if path == ("users", user_id, "music_tracks"):
            cloud_documents[document_id] = dict(payload)
        return "synced"

    def read_cloud_document(path, document_id):
        if path == ("users", user_id, "music_tracks"):
            return dict(cloud_documents[document_id]) if document_id in cloud_documents else None
        return None

    def delete_cloud_document(path, document_id):
        delete_paths.append((path, document_id))
        cloud_documents.pop(document_id, None)
        return "synced"

    monkeypatch.setattr(api, "firestore_write", write_cloud_document)
    monkeypatch.setattr(api, "firestore_read_document", read_cloud_document)
    monkeypatch.setattr(api, "firestore_delete_document", delete_cloud_document)
    client.app.dependency_overrides[api.current_user_id] = lambda: user_id

    uploaded = client.post(
        "/api/music/upload",
        files={"file": ("remove-after-reset.mp3", b"delete-cloud-audio", "audio/mpeg")},
    )
    assert uploaded.status_code == 201
    track_id = uploaded.json()["track"]["track_id"]
    storage_path = cloud_documents[track_id]["storage_path"]
    assert storage_path in bucket.objects

    # Simulate a Render restart that removed only the ephemeral SQLite metadata.
    with api.db_connection() as db:
        db.execute(
            "DELETE FROM music_tracks WHERE track_id = ? AND user_id = ?",
            (track_id, user_id),
        )

    # A different authenticated user must not see or delete a cloud-only track.
    client.app.dependency_overrides[api.current_user_id] = lambda: "different-cloud-music-user"
    forbidden = client.delete(f"/api/music/{track_id}")
    assert forbidden.status_code == 404
    assert track_id in cloud_documents
    assert storage_path in bucket.objects

    client.app.dependency_overrides[api.current_user_id] = lambda: user_id
    deleted = client.delete(f"/api/music/{track_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_track_id"] == track_id
    assert deleted.json()["cloud_sync"] == "synced"
    assert delete_paths == [
        (("users", user_id, "music_tracks"), track_id)
    ]
    assert track_id not in cloud_documents
    assert bucket.objects == {}

    remaining = client.get("/api/music")
    assert remaining.status_code == 200
    assert all(item["track_id"] != track_id for item in remaining.json()["tracks"])



def test_cloud_music_delete_keeps_firestore_record_when_storage_delete_fails(
    client,
    monkeypatch,
):
    """A failed blob delete must leave cloud metadata available so deletion can be retried."""
    user_id = "firebase-music-storage-delete-retry-user"
    firebase_app = object()
    bucket = FakeStorageBucket()
    cloud_documents = {}
    delete_calls = []
    original_delete = FakeStorageBlob.delete

    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", firebase_app)
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "neurosense-test.firebasestorage.app")
    monkeypatch.setattr(
        api.firebase_storage,
        "bucket",
        lambda name, app: bucket if name == api.FIREBASE_STORAGE_BUCKET and app is firebase_app else None,
    )
    monkeypatch.setattr(api, "firestore_read_collection", lambda path, **kwargs: [])
    monkeypatch.setattr(
        api,
        "firestore_write",
        lambda path, document_id, payload: cloud_documents.setdefault(
            document_id, dict(payload)
        ) and "synced",
    )
    monkeypatch.setattr(
        api,
        "firestore_read_document",
        lambda path, document_id: (
            dict(cloud_documents[document_id])
            if path == ("users", user_id, "music_tracks") and document_id in cloud_documents
            else None
        ),
    )

    def delete_cloud_document(path, document_id):
        delete_calls.append((path, document_id))
        cloud_documents.pop(document_id, None)
        return "synced"

    monkeypatch.setattr(api, "firestore_delete_document", delete_cloud_document)
    client.app.dependency_overrides[api.current_user_id] = lambda: user_id

    uploaded = client.post(
        "/api/music/upload",
        files={"file": ("retry-storage.mp3", b"retry-storage-audio", "audio/mpeg")},
    )
    assert uploaded.status_code == 201
    track_id = uploaded.json()["track"]["track_id"]
    storage_path = cloud_documents[track_id]["storage_path"]

    # Model an ephemeral SQLite reset: deletion must now rely on Firestore.
    with api.db_connection() as db:
        db.execute("DELETE FROM music_tracks WHERE track_id = ?", (track_id,))

    def fail_blob_delete(self):
        raise OSError("simulated Firebase Storage delete failure")

    monkeypatch.setattr(FakeStorageBlob, "delete", fail_blob_delete)
    failed = client.delete(f"/api/music/{track_id}")
    assert failed.status_code == 503
    assert track_id in cloud_documents
    assert storage_path in bucket.objects
    assert delete_calls == []

    # Once Storage recovers, the same cloud-only item can be deleted cleanly.
    monkeypatch.setattr(FakeStorageBlob, "delete", original_delete)
    retried = client.delete(f"/api/music/{track_id}")
    assert retried.status_code == 200
    assert track_id not in cloud_documents
    assert bucket.objects == {}
    assert delete_calls == [
        (("users", user_id, "music_tracks"), track_id)
    ]


def test_cloud_music_delete_keeps_firestore_metadata_when_metadata_delete_fails(
    client,
    monkeypatch,
):
    """If Firestore fails after blob deletion, a retry can finish metadata cleanup."""
    user_id = "firebase-music-metadata-delete-retry-user"
    firebase_app = object()
    bucket = FakeStorageBucket()
    cloud_documents = {}
    delete_attempts = 0

    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", firebase_app)
    monkeypatch.setattr(api, "FIREBASE_STORAGE_BUCKET", "neurosense-test.firebasestorage.app")
    monkeypatch.setattr(
        api.firebase_storage,
        "bucket",
        lambda name, app: bucket if name == api.FIREBASE_STORAGE_BUCKET and app is firebase_app else None,
    )
    monkeypatch.setattr(api, "firestore_read_collection", lambda path, **kwargs: [])
    monkeypatch.setattr(
        api,
        "firestore_write",
        lambda path, document_id, payload: cloud_documents.setdefault(
            document_id, dict(payload)
        ) and "synced",
    )
    monkeypatch.setattr(
        api,
        "firestore_read_document",
        lambda path, document_id: (
            dict(cloud_documents[document_id])
            if path == ("users", user_id, "music_tracks") and document_id in cloud_documents
            else None
        ),
    )

    def flaky_cloud_delete(path, document_id):
        nonlocal delete_attempts
        delete_attempts += 1
        if delete_attempts == 1:
            return "failed"
        cloud_documents.pop(document_id, None)
        return "synced"

    monkeypatch.setattr(api, "firestore_delete_document", flaky_cloud_delete)
    client.app.dependency_overrides[api.current_user_id] = lambda: user_id

    uploaded = client.post(
        "/api/music/upload",
        files={"file": ("retry-metadata.mp3", b"retry-metadata-audio", "audio/mpeg")},
    )
    assert uploaded.status_code == 201
    track_id = uploaded.json()["track"]["track_id"]
    storage_path = cloud_documents[track_id]["storage_path"]

    with api.db_connection() as db:
        db.execute("DELETE FROM music_tracks WHERE track_id = ?", (track_id,))

    failed = client.delete(f"/api/music/{track_id}")
    assert failed.status_code == 503
    assert track_id in cloud_documents
    assert storage_path not in bucket.objects

    # The missing blob is treated as already deleted; retry removes metadata.
    retried = client.delete(f"/api/music/{track_id}")
    assert retried.status_code == 200
    assert track_id not in cloud_documents
    assert bucket.objects == {}
    assert delete_attempts == 2


def test_personalization_profile_restores_cloud_sensor_and_blink_history(client, monkeypatch):
    """Personal reference progress must survive an ephemeral SQLite reset."""
    now = datetime.now(timezone.utc)
    cloud_sensor_rows = []
    for day_offset in (1, 2):
        for index in range(5):
            timestamp = (now - timedelta(days=day_offset, minutes=index)).isoformat()
            cloud_sensor_rows.append({
                "id": f"cloud-reading-{day_offset}-{index}",
                "timestamp": timestamp,
                "heart_rate_bpm": 70 + index,
                "hrv_ms": 40 + index,
                "gsr_raw": 1700 + index,
                "source": "wearable",
                "signal_quality": "good",
            })

    cloud_blink_rows = [
        {
            "summary_id": f"cloud-blink-{day_offset}",
            "blink_count": 30 + day_offset,
            "duration_seconds": 120,
            "blinks_per_minute": 15.0 + day_offset,
            "recorded_at": (now - timedelta(days=day_offset)).isoformat(),
        }
        for day_offset in (1, 2)
    ]

    def fake_firestore_read_collection(path, **kwargs):
        if path == ("users", "cloud-learning-user", "sensor_readings"):
            return cloud_sensor_rows
        if path == ("users", "cloud-learning-user", "blink_summaries"):
            return cloud_blink_rows
        return []

    monkeypatch.setattr(api, "firestore_read_collection", fake_firestore_read_collection)

    response = client.get(
        "/api/personalization/profile",
        headers=auth("cloud-learning-user"),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["days_observed"] == 2
    assert payload["reading_count"] == 10
    assert payload["ready_for_preliminary_profile"] is True
    assert payload["recommended_profile_ready"] is False
    assert payload["personalized_model_ready"] is False
    assert payload["blink_reference"]["summary_count"] == 2
    assert payload["blink_reference"]["days_observed"] == 2
    assert payload["blink_reference"]["median_blinks_per_minute"] == 16.5
    assert payload["blink_reference"]["ready_for_preliminary_reference"] is True
    assert payload["blink_reference"]["recommended_reference_ready"] is False


def test_personalization_profile_deduplicates_local_and_cloud_blink_summaries(client, monkeypatch):
    """A Firestore backup of a local scan must not count as a second scan."""
    now = datetime.now(timezone.utc)
    recorded_at = (now - timedelta(days=1)).isoformat()
    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO blink_summaries (
                summary_id, user_id, blink_count, duration_seconds,
                blinks_per_minute, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("same-blink-id", "dedupe-user", 30, 120, 15.0, recorded_at),
        )

    monkeypatch.setattr(
        api,
        "firestore_read_collection",
        lambda path, **kwargs: (
            [{
                "summary_id": "same-blink-id",
                "blink_count": 30,
                "duration_seconds": 120,
                "blinks_per_minute": 15.0,
                "recorded_at": recorded_at,
            }]
            if path == ("users", "dedupe-user", "blink_summaries")
            else []
        ),
    )

    response = client.get(
        "/api/personalization/profile",
        headers=auth("dedupe-user"),
    )

    assert response.status_code == 200
    assert response.json()["blink_reference"]["summary_count"] == 1
    assert response.json()["blink_reference"]["days_observed"] == 1
    assert response.json()["blink_reference"]["ready_for_preliminary_reference"] is False



def test_personalization_profile_deduplicates_local_and_cloud_sensor_readings(client, monkeypatch):
    """A cloud copy of a SQLite wearable reading must count only once."""
    now = datetime.now(timezone.utc)
    timestamp = (now - timedelta(days=1)).isoformat()
    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO sensor_readings (
                id, user_id, device_id, timestamp, received_at,
                heart_rate_bpm, hrv_ms, gsr_raw, signal_quality, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "same-reading-id", "sensor-dedupe-user", "device-1",
                timestamp, timestamp, 75.0, 42.0, 1700,
                "good", "wearable",
            ),
        )

    cloud_sensor_rows = [
        {
            "id": "same-reading-id",
            "timestamp": timestamp,
            "heart_rate_bpm": 999.0,
            "hrv_ms": 999.0,
            "gsr_raw": 9999,
            "source": "wearable",
            "signal_quality": "good",
        },
        {
            "id": "cloud-only-reading",
            "timestamp": timestamp,
            "heart_rate_bpm": 80.0,
            "hrv_ms": 44.0,
            "gsr_raw": 1800,
            "source": "wearable",
            "signal_quality": "moderate",
        },
    ]

    def fake_firestore_read_collection(path, **kwargs):
        if path == ("users", "sensor-dedupe-user", "sensor_readings"):
            return cloud_sensor_rows
        return []

    monkeypatch.setattr(api, "firestore_read_collection", fake_firestore_read_collection)

    response = client.get(
        "/api/personalization/profile",
        headers=auth("sensor-dedupe-user"),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["reading_count"] == 2
    assert payload["personal_reference"]["heart_rate_bpm"] == 77.5
    assert payload["days_observed"] == 1
    assert payload["ready_for_preliminary_profile"] is False


def test_recovery_history_rebuilds_cloud_only_before_after_comparison(client, monkeypatch):
    """Recovery comparison must survive a Render restart with Firestore-only data."""
    now = datetime.now(timezone.utc)
    started = now - timedelta(seconds=120)
    completed = now - timedelta(seconds=60)
    before_at = started - timedelta(seconds=10)
    after_at = completed + timedelta(seconds=10)

    cloud_session = {
        "session_id": "cloud-recovery-session",
        "user_id": "cloud-recovery-user",
        "activity": "breathing",
        "started_at": started.isoformat(),
        "completed_at": completed.isoformat(),
        "duration_seconds": 60,
        "completed": True,
    }
    cloud_readings = [
        {
            "id": "cloud-before-reading",
            "timestamp": before_at.isoformat(),
            "heart_rate_bpm": 84,
            "hrv_ms": 30,
            "gsr_raw": 2000,
            "skin_temperature_c": 33.4,
            "source": "wearable",
            "signal_quality": "good",
        },
        {
            "id": "cloud-after-reading",
            "timestamp": after_at.isoformat(),
            "heart_rate_bpm": 76,
            "hrv_ms": 39,
            "gsr_raw": 1650,
            "skin_temperature_c": 33.1,
            "source": "wearable",
            "signal_quality": "good",
        },
    ]

    def fake_firestore_read_collection(path, **kwargs):
        if path == ("users", "cloud-recovery-user", "recovery_sessions"):
            return [cloud_session]
        if path == ("users", "cloud-recovery-user", "sensor_readings"):
            return cloud_readings
        return []

    monkeypatch.setattr(api, "firestore_read_collection", fake_firestore_read_collection)

    response = client.get(
        "/api/recovery/history",
        headers=auth("cloud-recovery-user"),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 1
    recovered = payload["sessions"][0]
    assert recovered["session_id"] == "cloud-recovery-session"
    comparison = recovered["comparison"]
    assert comparison["heart_rate_bpm"]["before"] == 84
    assert comparison["heart_rate_bpm"]["after"] == 76
    assert comparison["heart_rate_bpm"]["change"] == -8
    assert comparison["hrv_ms"]["change"] == 9
    assert comparison["gsr_raw"]["change"] == -350
    assert comparison["skin_temperature_c"]["change"] == -0.3


def test_latest_dashboard_and_stress_endpoints_prefer_newer_cloud_readings(client, monkeypatch):
    """A newer Firestore reading must not be hidden by an older local SQLite row."""
    user_id = "latest-cloud-reading-user"
    now = datetime.now(timezone.utc)
    local_at = (now - timedelta(minutes=6)).isoformat()
    cloud_wearable_at = (now - timedelta(minutes=3)).isoformat()
    cloud_simulated_at = (now - timedelta(minutes=1)).isoformat()

    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO sensor_readings (
                id, user_id, device_id, timestamp, received_at,
                heart_rate_bpm, hrv_ms, gsr_raw, skin_temperature_c,
                signal_quality, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "local-wearable-reading", user_id, "device-1",
                local_at, local_at, 82.0, 31.0, 1950, 33.4,
                "good", "wearable",
            ),
        )

    cloud_rows = [
        {
            "id": "cloud-newer-wearable",
            "timestamp": cloud_wearable_at,
            "heart_rate_bpm": 76.0,
            "hrv_ms": 42.0,
            "gsr_raw": 1700,
            "skin_temperature_c": 33.1,
            "signal_quality": "good",
            "source": "wearable",
        },
        {
            "id": "cloud-newest-simulated",
            "timestamp": cloud_simulated_at,
            "heart_rate_bpm": 90.0,
            "hrv_ms": 25.0,
            "gsr_raw": 2200,
            "skin_temperature_c": 34.0,
            "signal_quality": "moderate",
            "source": "simulated",
        },
    ]

    def fake_firestore_read_collection(path, **kwargs):
        return cloud_rows if path == (
            "users", user_id, "sensor_readings"
        ) else []

    predicted_readings = []
    def fake_stored_or_predicted_stress(received_user_id, reading):
        predicted_readings.append((received_user_id, reading))
        return {"status": "test_prediction", "stress_score": None}

    monkeypatch.setattr(api, "firestore_read_collection", fake_firestore_read_collection)
    monkeypatch.setattr(api, "firestore_read_document", lambda *args, **kwargs: None)
    monkeypatch.setattr(api, "stored_or_predicted_stress", fake_stored_or_predicted_stress)

    headers = auth(user_id)
    stress = client.get("/api/stress/latest", headers=headers)
    assert stress.status_code == 200
    assert stress.json()["reading_id"] == "cloud-newer-wearable"
    assert stress.json()["reading_timestamp"] == cloud_wearable_at
    assert predicted_readings[-1][1]["source"] == "wearable"

    latest = client.get("/api/sensors/latest", headers=headers)
    assert latest.status_code == 200
    assert latest.json()["data"]["id"] == "cloud-newest-simulated"
    assert latest.json()["data"]["heart_rate_bpm"] == 90.0

    dashboard = client.get("/api/dashboard/overview", headers=headers)
    assert dashboard.status_code == 200
    assert dashboard.json()["latest_reading"]["id"] == "cloud-newest-simulated"
    assert dashboard.json()["latest_reading"]["heart_rate_bpm"] == 90.0
    assert dashboard.json()["stress"]["status"] == "waiting_for_wearable_data"


def test_summary_scheduler_rebuilds_periods_from_cloud_history_after_restart(client, monkeypatch):
    """A fresh local row should rehydrate and summarize the user's older cloud history."""
    user_id = "cloud-summary-recovery-user"
    now = datetime.now(timezone.utc)
    first_at = now - timedelta(hours=2, minutes=20)
    second_at = now - timedelta(hours=2, minutes=10)
    third_at = now - timedelta(hours=1, minutes=10)
    local_at = now - timedelta(minutes=2)

    # This new post-restart row lets the scheduler discover the UID; the older
    # readings are deliberately cloud-only to simulate Render's lost SQLite file.
    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO sensor_readings (
                id, user_id, device_id, timestamp, received_at,
                heart_rate_bpm, hrv_ms, gsr_raw, skin_temperature_c,
                signal_quality, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "fresh-local-reading", user_id, "device-1",
                local_at.isoformat(), local_at.isoformat(),
                72.0, 45.0, 1600, 33.0, "good", "wearable",
            ),
        )

    cloud_sensor_rows = [
        {
            "id": "cloud-reading-1",
            "timestamp": first_at.isoformat(),
            "heart_rate_bpm": 80.0,
            "hrv_ms": 35.0,
            "gsr_raw": 1800,
            "skin_temperature_c": 33.2,
            "signal_quality": "good",
            "source": "wearable",
            "stress_score": 70.0,
        },
        {
            "id": "cloud-reading-2",
            "timestamp": second_at.isoformat(),
            "heart_rate_bpm": 84.0,
            "hrv_ms": 31.0,
            "gsr_raw": 1900,
            "skin_temperature_c": 33.3,
            "signal_quality": "moderate",
            "source": "wearable",
            "stress_score": 80.0,
        },
        {
            "id": "cloud-reading-3",
            "timestamp": third_at.isoformat(),
            "heart_rate_bpm": 76.0,
            "hrv_ms": 42.0,
            "gsr_raw": 1700,
            "skin_temperature_c": 33.1,
            "signal_quality": "good",
            "source": "wearable",
            "stress_score": 60.0,
        },
    ]
    cloud_events = [
        {
            "event_id": "cloud-high-stress-event",
            "reading_id": "cloud-reading-2",
            "stress_probability": 0.8,
            "occurred_at": second_at.isoformat(),
        }
    ]
    writes = []

    def fake_firestore_read_document(path, document_id):
        return None

    def fake_firestore_read_collection(path, **kwargs):
        if path == ("users", user_id, "sensor_readings"):
            return cloud_sensor_rows
        if path == ("users", user_id, "high_stress_events"):
            return cloud_events
        if path == ("users", user_id, "summaries"):
            return []
        return []

    def fake_firestore_write(path, document_id, payload):
        writes.append((path, document_id, dict(payload)))
        return "synced"

    monkeypatch.setattr(api, "DEFAULT_MONITORING_INTERVAL_SECONDS", 3600)
    monkeypatch.setattr(api, "MAX_SUMMARY_WINDOWS_PER_PASS", 10)
    monkeypatch.setattr(api, "firestore_read_document", fake_firestore_read_document)
    monkeypatch.setattr(api, "firestore_read_collection", fake_firestore_read_collection)
    monkeypatch.setattr(api, "firestore_write", fake_firestore_write)

    created = api.create_due_summaries()
    assert created == 2

    with api.db_connection() as db:
        summaries = [
            dict(row) for row in db.execute(
                """
                SELECT * FROM summaries
                WHERE user_id = ?
                ORDER BY period_start ASC
                """,
                (user_id,),
            ).fetchall()
        ]
        checkpoint = db.execute(
            """
            SELECT last_period_end
            FROM monitoring_summary_state
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()

    assert len(summaries) == 2
    first_summary = summaries[0]
    assert first_summary["reading_count"] == 2
    assert first_summary["reliable_reading_count"] == 2
    assert first_summary["avg_heart_rate"] == 82.0
    assert first_summary["avg_hrv"] == 33.0
    assert first_summary["avg_gsr"] == 1850.0
    assert first_summary["avg_stress_score"] == 75.0
    assert first_summary["peak_stress_score"] == 80.0
    assert first_summary["high_stress_event_count"] == 1
    assert checkpoint is not None
    assert any(path == ("users", user_id, "summaries") for path, _, _ in writes)
    assert any(
        path == ("users", user_id, "monitoring_summary_state")
        for path, _, _ in writes
    )

    first_write_count = len(writes)
    assert api.create_due_summaries() == 0
    assert len(writes) == first_write_count


def _seed_haptic_restart_state(client, user_id, device_id, now):
    """Seed the one post-restart local reading and its paired device."""
    current_at = now - timedelta(seconds=5)
    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO devices (
                device_id, user_id, device_name, token_hash,
                created_at, last_seen, active
            ) VALUES (?, ?, ?, ?, ?, ?, 1)
            """,
            (
                device_id, user_id, "Restart test ESP32", "a" * 64,
                api.iso(now - timedelta(days=1)), api.iso(now),
            ),
        )
        db.execute(
            """
            INSERT INTO sensor_readings (
                id, user_id, device_id, timestamp, received_at,
                heart_rate_bpm, hrv_ms, gsr_raw, skin_temperature_c,
                signal_quality, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "post-restart-local-reading", user_id, device_id,
                current_at.isoformat(), current_at.isoformat(),
                92.0, 20.0, 1800, 33.0, "good", "wearable",
            ),
        )
    return {
        "id": "post-restart-local-reading",
        "source": "wearable",
        "signal_quality": "good",
        "timestamp": current_at.isoformat(),
    }


def _cloud_haptic_history(now):
    return [
        {
            "id": "cloud-good-reading-1",
            "timestamp": (now - timedelta(seconds=125)).isoformat(),
            "heart_rate_bpm": 92.0,
            "hrv_ms": 20.0,
            "signal_quality": "good",
            "source": "wearable",
        },
        {
            "id": "cloud-good-reading-2",
            "timestamp": (now - timedelta(seconds=65)).isoformat(),
            "heart_rate_bpm": 94.0,
            "hrv_ms": 19.0,
            "signal_quality": "good",
            "source": "wearable",
        },
    ]


def _enable_haptic_test_guards(monkeypatch):
    monkeypatch.setattr(
        api, "get_settings",
        lambda _user_id: {"haptic_enabled": True},
    )
    monkeypatch.setattr(
        api, "baseline_for_user",
        lambda _user_id: {"heart_rate_bpm": 70.0, "hrv_ms": 40.0},
    )


def test_haptic_nudge_restores_cloud_readings_and_cooldown_after_restart(client, monkeypatch):
    """A cloud-only recent command must retain the 15-minute anti-repeat guard."""
    user_id = "cloud-haptic-cooldown-user"
    device_id = "cloud-haptic-cooldown-device"
    now = datetime.now(timezone.utc)
    current = _seed_haptic_restart_state(client, user_id, device_id, now)
    cloud_readings = _cloud_haptic_history(now)
    cloud_command = {
        "command_id": "recent-cloud-haptic-command",
        "created_at": (now - timedelta(minutes=10)).isoformat(),
        "command_status": "acknowledged",
    }
    writes = []

    def fake_firestore_read_collection(path, **kwargs):
        if path == ("users", user_id, "sensor_readings"):
            return cloud_readings
        if path == ("users", user_id, "haptic_commands"):
            return [cloud_command]
        return []

    monkeypatch.setattr(api, "firestore_read_collection", fake_firestore_read_collection)
    monkeypatch.setattr(
        api, "firestore_write",
        lambda path, document_id, payload: writes.append((path, document_id, dict(payload))) or "synced",
    )
    _enable_haptic_test_guards(monkeypatch)

    result = api.maybe_queue_personal_haptic_nudge(user_id, device_id, current)
    assert result == {"queued": False, "reason": "cooldown"}
    assert writes == []


def test_haptic_nudge_restores_cloud_activity_label_after_restart(client, monkeypatch):
    """A recent active label remains an override even after local SQLite is reset."""
    user_id = "cloud-haptic-activity-user"
    device_id = "cloud-haptic-activity-device"
    now = datetime.now(timezone.utc)
    current = _seed_haptic_restart_state(client, user_id, device_id, now)
    cloud_readings = _cloud_haptic_history(now)
    cloud_feedback = {
        "reading_id": "cloud-good-reading-2",
        "label": "active",
        "created_at": (now - timedelta(minutes=5)).isoformat(),
    }

    def fake_firestore_read_collection(path, **kwargs):
        if path == ("users", user_id, "sensor_readings"):
            return cloud_readings
        if path == ("users", user_id, "reading_feedback"):
            return [cloud_feedback]
        return []

    monkeypatch.setattr(api, "firestore_read_collection", fake_firestore_read_collection)
    monkeypatch.setattr(
        api, "firestore_write",
        lambda *_args, **_kwargs: "synced",
    )
    _enable_haptic_test_guards(monkeypatch)

    result = api.maybe_queue_personal_haptic_nudge(user_id, device_id, current)
    assert result == {"queued": False, "reason": "recent_activity_label"}


def test_haptic_nudge_can_use_three_cloud_backed_readings_after_restart(client, monkeypatch):
    """A restart does not permanently disable a valid haptic check-in sequence."""
    user_id = "cloud-haptic-history-user"
    device_id = "cloud-haptic-history-device"
    now = datetime.now(timezone.utc)
    current = _seed_haptic_restart_state(client, user_id, device_id, now)
    cloud_readings = _cloud_haptic_history(now)
    writes = []

    def fake_firestore_read_collection(path, **kwargs):
        if path == ("users", user_id, "sensor_readings"):
            return cloud_readings
        return []

    monkeypatch.setattr(api, "firestore_read_collection", fake_firestore_read_collection)
    monkeypatch.setattr(
        api, "firestore_write",
        lambda path, document_id, payload: writes.append((path, document_id, dict(payload))) or "synced",
    )
    _enable_haptic_test_guards(monkeypatch)

    result = api.maybe_queue_personal_haptic_nudge(user_id, device_id, current)
    assert result["queued"] is True
    assert result["reason"] == "sustained_personal_hr_hrv_deviation"
    assert len(writes) == 1
    assert writes[0][0] == ("users", user_id, "haptic_commands")
    assert writes[0][2]["command_id"] == result["command_id"]
    assert writes[0][2]["duration_ms"] == 300


def test_high_stress_prediction_uses_telegram_only(client, monkeypatch):
    """High-probability wearable predictions use Telegram, never legacy FCM."""
    user_id = "automatic-telegram-only-user"
    telegram_calls = []

    class HighStressModel:
        classes_ = [0, 1]

        def predict_proba(self, _matrix):
            return api.np.asarray([[0.08, 0.92]], dtype=float)

    monkeypatch.setattr(api, "STRESS_MODEL", HighStressModel())
    # This alert-wiring test supplies a complete, training-compatible vector;
    # calibrated GSR/temperature hardware validation is covered separately.
    monkeypatch.setattr(
        api,
        "build_model_features",
        lambda _reading, _baseline: {
            name: float(index + 1)
            for index, name in enumerate(api.STRESS_MODEL_FEATURES)
        },
    )
    monkeypatch.setattr(
        api,
        "baseline_for_user",
        lambda _user_id: {
            "heart_rate_bpm": 70.0,
            "hrv_ms": 42.0,
            "gsr_raw": 1500.0,
            "skin_temperature_c": 33.0,
        },
    )
    monkeypatch.setattr(api, "firestore_write", lambda *_args, **_kwargs: "synced")
    monkeypatch.setattr(
        api,
        "maybe_send_emergency_telegram_alert",
        lambda received_user, probability: (
            telegram_calls.append((received_user, probability)) or "sent"
        ),
    )
    reading = {
        "id": "automatic-telegram-only-reading",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "heart_rate_bpm": 98.0,
        "hrv_ms": 24.0,
        "gsr_raw": 2200,
        "skin_temperature_c": 33.8,
        "signal_quality": "good",
        "source": "wearable",
    }

    # The production prediction path receives readings after they have been
    # persisted by sensor ingestion. Seed the parent row for the stress event.
    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO sensor_readings (
                id, user_id, device_id, timestamp, received_at,
                heart_rate_bpm, hrv_ms, gsr_raw, skin_temperature_c,
                signal_quality, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                reading["id"],
                user_id,
                "automatic-telegram-test-device",
                reading["timestamp"],
                reading["timestamp"],
                reading["heart_rate_bpm"],
                reading["hrv_ms"],
                reading["gsr_raw"],
                reading["skin_temperature_c"],
                reading["signal_quality"],
                reading["source"],
            ),
        )

    result = api.predict_stress(user_id, reading)

    assert result["status"] == "prediction_available"
    assert result["stress_probability"] == 0.92
    assert result["telegram_alert"] == "sent"
    assert "push_alert" not in result
    assert telegram_calls == [(user_id, 0.92)]
    assert not hasattr(api, "maybe_send_emergency_push_alert")

    with api.db_connection() as db:
        event = db.execute(
            """
            SELECT reading_id, stress_probability
            FROM high_stress_events
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    assert event is not None
    assert event["reading_id"] == reading["id"]
    assert event["stress_probability"] == 0.92

def test_telegram_alert_recovers_cloud_history_and_cooldown_after_restart(client, monkeypatch):
    """Telegram's repeated-reading alert remains deduplicated after SQLite is lost."""
    user_id = "telegram-cloud-alert-recovery-user"
    now = datetime.now(timezone.utc)
    cloud_events = [
        {
            "event_id": f"telegram-cloud-event-{index}",
            "reading_id": f"telegram-cloud-reading-{index}",
            "stress_probability": 0.9,
            "occurred_at": (now - timedelta(minutes=index + 1)).isoformat(),
        }
        for index in range(3)
    ]
    alert_state = {}
    deliveries = []

    class Snapshot:
        def __init__(self, data, document_id=""):
            self._data = dict(data) if data is not None else None
            self.id = document_id
            self.exists = data is not None

        def to_dict(self):
            return dict(self._data or {})

    class Query:
        def order_by(self, *_args, **_kwargs):
            return self

        def limit(self, _value):
            return self

        def stream(self):
            return [
                Snapshot(item, str(item["event_id"]))
                for item in cloud_events
            ]

    class Document:
        def get(self):
            return Snapshot(alert_state if alert_state else None, "current")

        def set(self, payload):
            alert_state.clear()
            alert_state.update(dict(payload))

    class Collection:
        def __init__(self, name):
            self.name = name

        def order_by(self, *_args, **_kwargs):
            return Query()

        def document(self, _document_id):
            return Document()

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "telegram_configured", lambda: True)

    def reserve_cooldown(_user_id, _now):
        last_attempt = alert_state.get("last_attempt_at")
        if last_attempt and api.utc_now() - api.parse_iso(last_attempt) < timedelta(hours=6):
            return "cooldown", dict(alert_state)
        reserved = {
            **alert_state,
            "user_id": user_id,
            "last_attempt_at": api.iso(),
            "last_attempt_id": "telegram-test-reservation",
            "last_attempt_status": "pending",
        }
        alert_state.clear()
        alert_state.update(reserved)
        return "reserved", reserved

    monkeypatch.setattr(
        api,
        "reserve_telegram_alert_cooldown",
        reserve_cooldown,
    )
    monkeypatch.setattr(
        api,
        "telegram_user_collection",
        lambda _user_id, name: Collection(name),
    )
    monkeypatch.setattr(
        api,
        "telegram_firestore_active_chat_ids",
        lambda _user_id: ["telegram-chat-123"],
    )
    monkeypatch.setattr(
        api,
        "send_user_telegram_alert",
        lambda received_user, title, body: (
            deliveries.append((received_user, title)) or ("sent", 1)
        ),
    )

    first = api.maybe_send_emergency_telegram_alert(user_id, 0.9)

    assert first == "sent"
    assert len(deliveries) == 1
    assert alert_state["last_attempt_status"] == "sent"
    assert alert_state["last_alert_at"]
    assert alert_state["last_attempt_at"]

    # A new invocation represents a Render restart with no usable SQLite
    # history. The cloud history still qualifies, but the cloud cooldown wins.
    second = api.maybe_send_emergency_telegram_alert(user_id, 0.9)

    assert second == "cooldown"
    assert len(deliveries) == 1

def test_summary_scheduler_retries_after_cloud_summary_write_failure(client, monkeypatch):
    """A failed Firestore summary write must not advance the durable checkpoint."""
    user_id = "cloud-summary-retry-user"
    now = datetime.now(timezone.utc)
    first_at = now - timedelta(hours=2, minutes=20)
    second_at = now - timedelta(hours=2, minutes=10)
    third_at = now - timedelta(hours=1, minutes=10)
    local_at = now - timedelta(minutes=2)

    # A post-restart local reading discovers the UID; earlier readings exist only
    # in Firestore, matching the ephemeral Render SQLite reset scenario.
    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO sensor_readings (
                id, user_id, device_id, timestamp, received_at,
                heart_rate_bpm, hrv_ms, gsr_raw, skin_temperature_c,
                signal_quality, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "summary-retry-local", user_id, "device-summary-retry",
                api.iso(local_at), api.iso(local_at),
                72.0, 45.0, 1600, 33.0, "good", "wearable",
            ),
        )

    cloud_sensor_rows = [
        {
            "id": "summary-retry-cloud-1",
            "timestamp": api.iso(first_at),
            "heart_rate_bpm": 80.0,
            "hrv_ms": 35.0,
            "gsr_raw": 1800,
            "skin_temperature_c": 33.2,
            "signal_quality": "good",
            "source": "wearable",
            "stress_score": 70.0,
        },
        {
            "id": "summary-retry-cloud-2",
            "timestamp": api.iso(second_at),
            "heart_rate_bpm": 84.0,
            "hrv_ms": 31.0,
            "gsr_raw": 1900,
            "skin_temperature_c": 33.3,
            "signal_quality": "moderate",
            "source": "wearable",
            "stress_score": 80.0,
        },
        {
            "id": "summary-retry-cloud-3",
            "timestamp": api.iso(third_at),
            "heart_rate_bpm": 76.0,
            "hrv_ms": 42.0,
            "gsr_raw": 1700,
            "skin_temperature_c": 33.1,
            "signal_quality": "good",
            "source": "wearable",
            "stress_score": 60.0,
        },
    ]
    summary_attempts = []

    def fake_firestore_read_document(_path, _document_id):
        return None

    def fake_firestore_read_collection(path, **_kwargs):
        if path == ("users", user_id, "sensor_readings"):
            return cloud_sensor_rows
        return []

    def fake_firestore_write(path, document_id, payload):
        if path == ("users", user_id, "summaries"):
            summary_attempts.append((document_id, dict(payload)))
            return "failed" if len(summary_attempts) == 1 else "synced"
        return "synced"

    monkeypatch.setattr(api, "DEFAULT_MONITORING_INTERVAL_SECONDS", 3600)
    monkeypatch.setattr(api, "MAX_SUMMARY_WINDOWS_PER_PASS", 10)
    monkeypatch.setattr(api, "firestore_read_document", fake_firestore_read_document)
    monkeypatch.setattr(api, "firestore_read_collection", fake_firestore_read_collection)
    monkeypatch.setattr(api, "firestore_write", fake_firestore_write)

    # First pass: no local summary is committed and the checkpoint stays at the
    # start of the failed interval, allowing the following pass to retry it.
    assert api.create_due_summaries() == 0
    assert len(summary_attempts) == 1
    with api.db_connection() as db:
        summaries = db.execute(
            "SELECT COUNT(*) FROM summaries WHERE user_id = ?", (user_id,)
        ).fetchone()[0]
        checkpoint = db.execute(
            "SELECT last_period_end FROM monitoring_summary_state WHERE user_id = ?",
            (user_id,),
        ).fetchone()

    assert summaries == 0
    assert checkpoint is not None
    assert api.parse_iso(checkpoint["last_period_end"]) == api.parse_iso(api.iso(first_at))

    # Second pass: the cloud write succeeds, so both overdue windows are saved.
    assert api.create_due_summaries() == 2
    assert len(summary_attempts) == 3
    with api.db_connection() as db:
        summaries = db.execute(
            "SELECT COUNT(*) FROM summaries WHERE user_id = ?", (user_id,)
        ).fetchone()[0]
    assert summaries == 2

