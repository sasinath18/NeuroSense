"""

NeuroSense - Backend API Tests

Run from the project root:
    python -m pytest backend/tests/test_main.py -v

Tests use an isolated temporary SQLite database. They do not modify
the developer's local NeuroSense database or require real hardware.
"""

import json

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from backend import main as api


class FakeFirestoreSnapshot:
    def __init__(self, document_id, payload):
        self.id = document_id
        self._payload = payload

    def to_dict(self):
        return dict(self._payload)


class FakeFirestoreCollection:
    def __init__(self, documents, operations):
        self.documents = documents
        self.operations = operations

    def collection(self, name):
        self.operations.append(("collection", name))
        return self

    def document(self, name):
        self.operations.append(("document", name))
        return self

    def order_by(self, field, direction=None):
        self.operations.append(("order_by", field, direction))
        return self

    def limit(self, count):
        self.operations.append(("limit", count))
        return self

    def stream(self):
        self.operations.append(("stream",))
        return self.documents


class FakeFirestoreClient:
    def __init__(self, documents):
        self.documents = documents
        self.operations = []

    def collection(self, name):
        self.operations.append(("collection", name))
        return FakeFirestoreCollection(
            self.documents,
            self.operations
        )


class FakeStorageBlob:
    def __init__(self, bucket, path):
        self.bucket = bucket
        self.path = path

    def upload_from_string(self, content, content_type=None):
        self.bucket.objects[self.path] = {
            "content": bytes(content),
            "content_type": content_type,
        }

    def exists(self):
        return self.path in self.bucket.objects

    def delete(self):
        self.bucket.objects.pop(self.path, None)

    def download_as_bytes(self):
        return self.bucket.objects[self.path]["content"]


class FakeStorageBucket:
    def __init__(self):
        self.objects = {}

    def blob(self, path):
        return FakeStorageBlob(self, path)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Start the API with an isolated test database and no cloud services."""
    monkeypatch.setattr(api, "DB_PATH", tmp_path / "neurosense_test.db")
    # These tests exercise summary generation directly. Disable the background
    # loop so it cannot contend for the same isolated SQLite file.
    async def idle_summary_scheduler():
        return None
    monkeypatch.setattr(api, "summary_scheduler", idle_summary_scheduler)
    monkeypatch.setattr(api, "APP_ENV", "development")
    monkeypatch.setattr(api, "FIREBASE_APP", None)
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", None)
    monkeypatch.setattr(api, "STRESS_MODEL", None)

    # Keep API tests independent from external Firebase credentials
    # and from loading a locally trained model into the test process.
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


def test_application_starts(client):
    """Check that the FastAPI application responds."""
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_independent_face_stress_routes_are_not_registered(client):
    """There must be no separate face-only stress prediction API."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json().get("paths", {})
    assert "/api/face/stress/status" not in paths
    assert "/api/face/stress/predict" not in paths


def test_face_scan_status_explicitly_disables_independent_stress(client):
    """Face Assist only reports supplementary local signals, never its own score."""
    response = client.get("/api/face-scan/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["stress_inference"] is False
    assert payload["face_stress"]["status"] == "disabled"
    assert payload["face_stress"]["inference_available"] is False
    assert "wearable model remains the source" in payload["face_stress"]["message"]


def test_health_endpoint(client):
    """Check backend and isolated database health."""
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "healthy"
    assert body["database"] == "healthy"
    assert isinstance(body["firebase_configured"], bool)
    assert isinstance(body["firebase_sign_in_ready"], bool)
    assert isinstance(body["firebase_storage_configured"], bool)
    assert isinstance(body["telegram_alerts_configured"], bool)


def test_system_status_endpoint(client):
    """Check system status endpoint."""
    response = client.get("/api/system/status")

    assert response.status_code == 200
    body = response.json()

    assert body["backend"] == "online"
    assert body["database"] == "sqlite"


def test_firestore_collection_reader_accepts_user_subcollection_path(monkeypatch):
    """Firestore collection paths have odd segment counts: collection/document/collection."""
    payload = {
        "id": "cloud-reading-1",
        "timestamp": "2026-11-08T10:00:00+00:00",
        "source": "wearable",
        "heart_rate_bpm": 74.0,
    }
    fake_document = FakeFirestoreSnapshot("cloud-reading-1", payload)
    fake_client = FakeFirestoreClient([fake_document])
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", fake_client)

    rows = api.firestore_read_collection(
        ("users", "firebase-user-1", "sensor_readings"),
        limit=25,
    )

    assert rows == [{**payload, "document_id": "cloud-reading-1"}]
    assert fake_client.operations[:3] == [
        ("collection", "users"),
        ("document", "firebase-user-1"),
        ("collection", "sensor_readings"),
    ]
    assert ("limit", 25) in fake_client.operations
    assert ("stream",) in fake_client.operations


def test_sensor_history_restores_firestore_backup_when_sqlite_is_empty(
    client,
    monkeypatch,
):
    """Sensor history should return a user's Firestore backup after an empty SQLite store."""
    user_id = "firestore-backup-history-user"
    cloud_reading = {
        "id": "firestore-reading-1",
        "timestamp": "2026-11-08T10:00:00+00:00",
        "received_at": "2026-11-08T10:00:01+00:00",
        "source": "wearable",
        "signal_quality": "good",
        "heart_rate_bpm": 73.0,
        "hrv_ms": 41.0,
        "gsr_raw": 1800,
        "skin_temperature_c": 33.1,
        "ibi_ms": [810.0, 820.0],
    }
    fake_document = FakeFirestoreSnapshot(
        "firestore-reading-1",
        cloud_reading,
    )
    fake_client = FakeFirestoreClient([fake_document])
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", fake_client)

    response = client.get(
        "/api/sensors/history?limit=10",
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["readings"][0]["id"] == "firestore-reading-1"
    assert body["readings"][0]["heart_rate_bpm"] == 73.0
    assert ("document", user_id) in fake_client.operations
    assert ("collection", "sensor_readings") in fake_client.operations


def test_sensor_cloud_backup_is_scoped_to_each_authenticated_user(client, monkeypatch):
    """Sensor writes must use the authenticated UID as the Firestore parent document."""
    writes = []

    def record_write(collection_path, document_id, payload):
        writes.append((collection_path, document_id, dict(payload)))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", record_write)
    users = ("firebase-user-a", "firebase-user-b")

    for index, user_id in enumerate(users):
        response = client.post(
            "/api/sensors",
            json={
                "heart_rate_bpm": 72 + index,
                "hrv_ms": 40 + index,
                "gsr_raw": 1800 + index,
                "skin_temperature_c": 33.0,
                "signal_quality": "moderate",
                "source": "simulated",
            },
            headers={"X-Demo-User": user_id},
        )
        assert response.status_code == 201
        body = response.json()
        assert body["cloud_sync"] == "synced"
        assert body["reading"]["user_id"] == user_id

    assert [entry[0] for entry in writes] == [
        ("users", "firebase-user-a", "sensor_readings"),
        ("users", "firebase-user-b", "sensor_readings"),
    ]
    assert all(
        write[1] == write[2]["id"] and write[2]["user_id"] == user_id
        for write, user_id in zip(writes, users)
    )


def test_failed_sensor_firestore_backup_is_retried_and_cleared(client, monkeypatch):
    """A transient cloud write failure is queued locally and later replayed."""
    user_id = "sensor-outbox-retry-user"
    writes = []
    monkeypatch.setattr(
        api,
        "firestore_write",
        lambda *args, **kwargs: "failed",
    )

    response = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 75,
            "hrv_ms": 41,
            "gsr_raw": 1820,
            "signal_quality": "good",
            "source": "simulated",
        },
        headers={"X-Demo-User": user_id},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    reading_id = body["reading"]["id"]
    assert body["cloud_sync"] == "failed"

    with api.db_connection() as db:
        queued = db.execute(
            "SELECT reading_id, user_id, payload_json FROM sensor_firestore_outbox"
        ).fetchall()
    assert len(queued) == 1
    assert queued[0]["reading_id"] == reading_id
    assert queued[0]["user_id"] == user_id

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())

    def successful_write(path, document_id, payload):
        writes.append((path, document_id, dict(payload)))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", successful_write)
    assert api.retry_sensor_firestore_outbox() == 1
    assert writes[0][0] == ("users", user_id, "sensor_readings")
    assert writes[0][1] == reading_id
    assert writes[0][2]["gsr_raw"] == 1820

    with api.db_connection() as db:
        remaining = db.execute(
            "SELECT COUNT(*) AS total FROM sensor_firestore_outbox"
        ).fetchone()["total"]
    assert remaining == 0


def test_sensor_firestore_outbox_keeps_failed_retry_for_later(client, monkeypatch):
    """A retry failure must retain the item and increment its attempt counter."""
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")
    response = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 77,
            "gsr_raw": 1700,
            "signal_quality": "moderate",
            "source": "simulated",
        },
        headers={"X-Demo-User": "sensor-outbox-persistent-user"},
    )
    assert response.status_code == 201, response.text

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    assert api.retry_sensor_firestore_outbox() == 0

    with api.db_connection() as db:
        queued = db.execute(
            "SELECT attempts, last_error FROM sensor_firestore_outbox"
        ).fetchone()
    assert queued["attempts"] == 1
    assert queued["last_error"] == "failed"


def test_sensor_reading_idempotency_key_returns_existing_record_without_duplicate_row(
    client, monkeypatch
):
    user_id = "sensor-idempotency-user"
    reading_id = "a1b2c3d4e5f607182736455667788990"
    cloud_writes = []

    def create_sensor_document(payload):
        cloud_writes.append(dict(payload))
        return "synced", None

    monkeypatch.setattr(api, "firestore_create_sensor_reading", create_sensor_document)
    payload = {
        "reading_id": reading_id,
        "timestamp": api.iso(),
        "heart_rate_bpm": 74,
        "hrv_ms": 42,
        "gsr_raw": 1820,
        "signal_quality": "moderate",
        "source": "simulated",
    }
    headers = {"X-Demo-User": user_id}

    first = client.post("/api/sensors", json=payload, headers=headers)
    second = client.post("/api/sensors", json=payload, headers=headers)

    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text
    assert first.json()["reading"]["id"] == reading_id
    assert second.json()["reading"]["id"] == reading_id
    assert second.json()["duplicate"] is True
    assert second.json()["haptic_nudge"]["reason"] == "duplicate_reading"

    with api.db_connection() as db:
        total = db.execute(
            "SELECT COUNT(*) AS total FROM sensor_readings WHERE id = ? AND user_id = ?",
            (reading_id, user_id),
        ).fetchone()["total"]
    assert total == 1
    assert len(cloud_writes) == 2


def test_sensor_reading_idempotency_key_rejects_changed_payload(
    client, monkeypatch
):
    reading_id = "b1b2c3d4e5f607182736455667788990"
    timestamp = api.iso()
    monkeypatch.setattr(
        api,
        "firestore_create_sensor_reading",
        lambda payload: ("synced", None),
    )
    headers = {"X-Demo-User": "sensor-idempotency-conflict-user"}

    first = client.post(
        "/api/sensors",
        json={
            "reading_id": reading_id,
            "timestamp": timestamp,
            "heart_rate_bpm": 74,
            "gsr_raw": 1820,
            "signal_quality": "moderate",
            "source": "simulated",
        },
        headers=headers,
    )
    changed = client.post(
        "/api/sensors",
        json={
            "reading_id": reading_id,
            "timestamp": timestamp,
            "heart_rate_bpm": 91,
            "gsr_raw": 1900,
            "signal_quality": "moderate",
            "source": "simulated",
        },
        headers=headers,
    )

    assert first.status_code == 201, first.text
    assert changed.status_code == 409
    assert "different sensor payload" in changed.json()["detail"]


def test_sensor_reading_idempotency_key_must_be_hexadecimal():
    with pytest.raises(Exception):
        api.SensorReadingIn(
            reading_id="not-a-valid-reading-id",
            heart_rate_bpm=75,
            signal_quality="moderate",
            source="wearable",
        )


def test_firestore_sensor_document_create_is_idempotent_after_lost_response(
    monkeypatch,
):
    documents = {}
    reading_id = "c1b2c3d4e5f607182736455667788990"

    class Snapshot:
        def __init__(self, payload):
            self.exists = payload is not None
            self.payload = payload

        def to_dict(self):
            return dict(self.payload or {})

    class Document:
        def __init__(self, key):
            self.key = key

        def collection(self, key):
            return Collection(self.key + "/" + key)

        def create(self, payload):
            if self.key in documents:
                raise RuntimeError("document already exists")
            documents[self.key] = dict(payload)

        def get(self, timeout=None):
            assert timeout == 3
            return Snapshot(documents.get(self.key))

    class Collection:
        def __init__(self, prefix):
            self.prefix = prefix

        def document(self, key):
            return Document(self.prefix + "/" + key)

        def collection(self, key):
            return Collection(self.prefix + "/" + key)

    class Client:
        def collection(self, key):
            return Collection(key)

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", Client())
    payload = {
        "id": reading_id,
        "user_id": "sensor-cloud-idempotency-user",
        "device_id": "neurosense-esp32-01",
        "timestamp": "2026-12-31T10:00:00+00:00",
        "received_at": "2026-12-31T10:00:01+00:00",
        "heart_rate_bpm": 74.0,
        "hrv_ms": 42.0,
        "gsr_raw": 1820,
        "skin_temperature_c": None,
        "accel_x_g": 0.1,
        "accel_y_g": None,
        "accel_z_g": None,
        "gyro_x_dps": None,
        "gyro_y_dps": None,
        "gyro_z_dps": None,
        "signal_quality": "moderate",
        "source": "wearable",
        "ibi_features": None,
        "stress_score": None,
        "stress_probability": None,
        "stress_status": "model_not_available",
    }

    first_status, first_existing = api.firestore_create_sensor_reading(payload)
    retry_status, retry_existing = api.firestore_create_sensor_reading(payload)

    assert first_status == "synced"
    assert first_existing is None
    assert retry_status == "exists"
    assert retry_existing == payload
    assert len(documents) == 1


def test_sensor_reading_retry_after_sqlite_reset_reuses_existing_firestore_document(
    client, monkeypatch
):
    user_id = "sensor-restart-idempotency-user"
    reading_id = "d1b2c3d4e5f607182736455667788990"
    cloud_documents = {}

    def create_or_confirm(payload):
        key = (payload["user_id"], payload["id"])
        if key in cloud_documents:
            return "exists", dict(cloud_documents[key])
        cloud_documents[key] = dict(payload)
        return "synced", None

    monkeypatch.setattr(api, "firestore_create_sensor_reading", create_or_confirm)
    request = {
        "reading_id": reading_id,
        "timestamp": api.iso(),
        "heart_rate_bpm": 74,
        "hrv_ms": 42,
        "gsr_raw": 1820,
        "signal_quality": "moderate",
        "source": "simulated",
    }
    headers = {"X-Demo-User": user_id}

    first = client.post("/api/sensors", json=request, headers=headers)
    assert first.status_code == 201, first.text

    # Model a Render restart: cloud data survives while the local SQLite cache
    # and its retry outbox are cleared.
    with api.db_connection() as db:
        db.execute("DELETE FROM sensor_firestore_outbox WHERE user_id = ?", (user_id,))
        db.execute("DELETE FROM sensor_readings WHERE user_id = ?", (user_id,))

    retried = client.post("/api/sensors", json=request, headers=headers)
    assert retried.status_code == 201, retried.text
    assert retried.json()["reading"]["id"] == reading_id
    assert retried.json()["cloud_sync"] == "synced"
    assert len(cloud_documents) == 1

    with api.db_connection() as db:
        total = db.execute(
            "SELECT COUNT(*) AS total FROM sensor_readings WHERE id = ? AND user_id = ?",
            (reading_id, user_id),
        ).fetchone()["total"]
    assert total == 1


def test_sensor_history_reads_only_the_matching_users_firestore_subcollection(
    client,
    monkeypatch,
):
    """Cloud history reads must remain isolated to the requesting Firebase UID."""
    queried_paths = []

    def read_user_collection(collection_path, **kwargs):
        queried_paths.append(collection_path)
        user_id = collection_path[1]
        return [{
            "id": f"{user_id}-cloud-reading",
            "timestamp": api.iso(),
            "received_at": api.iso(),
            "source": "wearable",
            "signal_quality": "good",
            "heart_rate_bpm": 74.0,
            "hrv_ms": 42.0,
            "gsr_raw": 1750,
            "skin_temperature_c": None,
            "ibi_ms": [810.0, 820.0],
            "user_id": user_id,
        }]

    monkeypatch.setattr(api, "firestore_read_collection", read_user_collection)
    users = ("firebase-history-user-a", "firebase-history-user-b")

    for user_id in users:
        response = client.get(
            "/api/sensors/history?limit=10",
            headers={"X-Demo-User": user_id},
        )
        assert response.status_code == 200
        readings = response.json()["readings"]
        assert len(readings) == 1
        assert readings[0]["id"] == f"{user_id}-cloud-reading"
        assert readings[0]["user_id"] == user_id

    assert queried_paths == [
        ("users", "firebase-history-user-a", "sensor_readings"),
        ("users", "firebase-history-user-b", "sensor_readings"),
    ]


def test_firebase_storage_upload_saves_audio_and_uid_scoped_metadata(client, monkeypatch):
    """A cloud upload must store the audio object and metadata under the caller UID."""
    user_id = "music-storage-user-a"
    bucket = FakeStorageBucket()
    writes = []

    monkeypatch.setattr(api, "configured_music_bucket", lambda: bucket)
    monkeypatch.setattr(api, "firestore_read_collection", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        api,
        "firestore_write",
        lambda path, document_id, payload: (
            writes.append((path, document_id, dict(payload))) or "synced"
        ),
    )

    response = client.post(
        "/api/music/upload",
        files={"file": ("demo-song.mp3", b"neurosense-audio-bytes", "audio/mpeg")},
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 201
    body = response.json()
    track = body["track"]
    assert track["storage_backend"] == "firebase_storage"
    assert body["cloud_sync"] == "synced"
    assert len(bucket.objects) == 1
    assert writes[0][0] == ("users", user_id, "music_tracks")
    assert writes[0][1] == track["track_id"]
    assert writes[0][2]["storage_path"] in bucket.objects
    assert bucket.objects[writes[0][2]["storage_path"]]["content"] == (
        b"neurosense-audio-bytes"
    )



def test_firebase_storage_audio_download_round_trip(client, monkeypatch):
    """An uploaded cloud track must stream the exact bytes back to its owner."""
    user_id = "music-storage-download-user"
    audio_bytes = b"neurosense-firebase-download-check"
    bucket = FakeStorageBucket()
    monkeypatch.setattr(api, "configured_music_bucket", lambda: bucket)
    monkeypatch.setattr(api, "firestore_read_collection", lambda *args, **kwargs: [])
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "synced")

    upload = client.post(
        "/api/music/upload",
        files={"file": ("round-trip.wav", audio_bytes, "audio/wav")},
        headers={"X-Demo-User": user_id},
    )
    assert upload.status_code == 201, upload.text
    track_id = upload.json()["track"]["track_id"]

    download = client.get(
        f"/api/music/{track_id}/audio",
        headers={"X-Demo-User": user_id},
    )
    assert download.status_code == 200, download.text
    assert download.content == audio_bytes
    assert download.headers["content-type"].startswith("audio/wav")
    assert "round-trip.wav" in download.headers["content-disposition"]
    assert download.headers["cache-control"] == "private, no-store"

    wrong_user = client.get(
        f"/api/music/{track_id}/audio",
        headers={"X-Demo-User": "different-user"},
    )
    assert wrong_user.status_code == 404


def test_firebase_storage_delete_removes_blob_firestore_metadata_and_local_row(
    client, monkeypatch
):
    """Deleting a cloud track must remove both durable objects and its local cache."""
    user_id = "music-storage-delete-user"
    bucket = FakeStorageBucket()
    deleted_documents = []
    monkeypatch.setattr(api, "configured_music_bucket", lambda: bucket)
    monkeypatch.setattr(api, "firestore_read_collection", lambda *args, **kwargs: [])
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "synced")

    upload = client.post(
        "/api/music/upload",
        files={"file": ("delete-check.wav", b"delete-me", "audio/wav")},
        headers={"X-Demo-User": user_id},
    )
    assert upload.status_code == 201, upload.text
    track = upload.json()["track"]
    storage_path = next(iter(bucket.objects))
    assert bucket.objects[storage_path]["content"] == b"delete-me"

    def record_delete(path, document_id):
        deleted_documents.append((path, document_id))
        return "synced"

    monkeypatch.setattr(api, "firestore_delete_document", record_delete)
    response = client.delete(
        f"/api/music/{track['track_id']}",
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    assert response.json()["deleted_track_id"] == track["track_id"]
    assert response.json()["cloud_sync"] == "synced"
    assert bucket.objects == {}
    assert deleted_documents == [
        (("users", user_id, "music_tracks"), track["track_id"])
    ]
    with api.db_connection() as db:
        row = db.execute(
            "SELECT track_id FROM music_tracks WHERE track_id = ? AND user_id = ?",
            (track["track_id"], user_id),
        ).fetchone()
    assert row is None


def test_firebase_storage_delete_keeps_retry_metadata_when_firestore_delete_fails(
    client, monkeypatch
):
    """A cloud delete failure must retain local metadata for a safe retry."""
    user_id = "music-storage-delete-retry-user"
    bucket = FakeStorageBucket()
    monkeypatch.setattr(api, "configured_music_bucket", lambda: bucket)
    monkeypatch.setattr(api, "firestore_read_collection", lambda *args, **kwargs: [])
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "synced")

    upload = client.post(
        "/api/music/upload",
        files={"file": ("retry-check.wav", b"retry-delete", "audio/wav")},
        headers={"X-Demo-User": user_id},
    )
    assert upload.status_code == 201, upload.text
    track_id = upload.json()["track"]["track_id"]

    monkeypatch.setattr(
        api, "firestore_delete_document", lambda *args, **kwargs: "failed"
    )
    response = client.delete(
        f"/api/music/{track_id}",
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 503
    assert "Could not remove the song from your cloud library" in response.json()["detail"]
    assert bucket.objects == {}
    with api.db_connection() as db:
        row = db.execute(
            "SELECT track_id, storage_backend FROM music_tracks WHERE track_id = ? AND user_id = ?",
            (track_id, user_id),
        ).fetchone()
    assert row is not None
    assert row["storage_backend"] == "firebase_storage"


def test_firebase_storage_upload_cleans_orphan_when_firestore_metadata_fails(
    client,
    monkeypatch,
):
    """A cloud audio object must be removed if its Firestore metadata cannot sync."""
    bucket = FakeStorageBucket()
    monkeypatch.setattr(api, "configured_music_bucket", lambda: bucket)
    monkeypatch.setattr(api, "firestore_read_collection", lambda *args, **kwargs: [])
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")

    response = client.post(
        "/api/music/upload",
        files={"file": ("orphan-test.mp3", b"temporary-audio", "audio/mpeg")},
        headers={"X-Demo-User": "music-storage-user-b"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Music metadata could not be backed up to Firestore. "
        "The upload was not saved; please retry."
    )
    assert bucket.objects == {}


def test_production_music_upload_fails_closed_without_firebase_storage(
    client,
    monkeypatch,
):
    """Production must not report durable upload success using ephemeral local disk."""
    user_id = "music-storage-user-c"
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", object())
    monkeypatch.setattr(
        api.firebase_auth,
        "verify_id_token",
        lambda *args, **kwargs: {"uid": user_id},
    )
    monkeypatch.setattr(api, "configured_music_bucket", lambda: None)
    monkeypatch.setattr(api, "firestore_read_collection", lambda *args, **kwargs: [])

    response = client.post(
        "/api/music/upload",
        files={"file": ("no-cloud.mp3", b"audio", "audio/mpeg")},
        headers={"Authorization": "Bearer valid-mocked-firebase-token"},
    )

    assert response.status_code == 503
    assert "Durable music storage is not configured" in response.json()["detail"]


def test_public_firebase_config_is_unavailable_without_configuration(client):
    """Public config must not expose unconfigured or private Firebase credentials."""
    response = client.get("/api/public-config")

    assert response.status_code == 200
    body = response.json()

    assert body["firebase_web_configured"] is False
    assert body["firebase_auth_backend_ready"] is False
    assert body["firebase_sign_in_ready"] is False
    assert body["firebase"] is None
    assert "FIREBASE_SERVICE_ACCOUNT_JSON" not in response.text


def test_public_firebase_config_exposes_only_browser_fields_when_ready(client, monkeypatch):
    """Browser config is public, but Admin service-account credentials never are."""
    monkeypatch.setattr(
        api,
        "FIREBASE_WEB_CONFIG",
        {
            "apiKey": "public-web-key",
            "authDomain": "neurosense-test.firebaseapp.com",
            "projectId": "neurosense-test",
            "appId": "1:123:web:abc",
            "messagingSenderId": "123",
        },
    )
    monkeypatch.setattr(api, "FIREBASE_APP", object())

    response = client.get("/api/public-config")

    assert response.status_code == 200
    body = response.json()
    assert body["firebase_web_configured"] is True
    assert body["firebase_auth_backend_ready"] is True
    assert body["firebase_sign_in_ready"] is True
    assert body["firebase"]["apiKey"] == "public-web-key"
    assert set(body["firebase"]) == {
        "apiKey", "authDomain", "projectId", "appId", "messagingSenderId"
    }
    assert "serviceAccount" not in response.text
    assert "private_key" not in response.text


@pytest.mark.parametrize(
    ("path", "method"),
    [
        ("/", "get"),
        ("/health", "get"),
        ("/api/system/status", "get"),
        ("/api/public-config", "get"),
        ("/api/devices/pair", "post"),
        ("/api/devices", "get"),
        ("/api/devices/{device_id}", "delete"),
        ("/api/sensors", "post"),
        ("/api/devices/{device_id}/readings", "post"),
        ("/api/sensors/latest", "get"),
        ("/api/sensors/history", "get"),
        ("/api/device/status", "get"),
        ("/api/baseline/calibrate", "post"),
        ("/api/baseline", "get"),
        ("/api/stress/latest", "get"),
        ("/api/dashboard/overview", "get"),
        ("/api/settings", "get"),
        ("/api/settings/haptic", "put"),
        ("/api/haptic/commands", "post"),
        ("/api/devices/{device_id}/commands", "get"),
        ("/api/devices/{device_id}/commands/{command_id}/ack", "post"),
        ("/api/recovery/sessions", "post"),
        ("/api/recovery/history", "get"),
        ("/api/summaries", "get"),
        ("/api/events/high-stress", "get"),
        ("/api/face-scan/status", "get"),
    ],
)
def test_core_api_routes_are_registered(client, path, method):
    """Verify that the expected API routes exist in FastAPI."""
    response = client.get("/openapi.json")

    assert response.status_code == 200
    paths = response.json().get("paths", {})

    assert path in paths, f"API route is missing: {path}"
    assert method in paths[path], (
        f"HTTP method {method.upper()} is missing for {path}"
    )


def test_sensor_endpoint_rejects_empty_payload(client):
    """An empty sensor payload should fail Pydantic validation."""
    response = client.post(
        "/api/sensors",
        json={},
        headers={"X-Demo-User": "neurosense-test-user"},
    )

    assert response.status_code == 422


def test_sensor_post_accepts_valid_simulated_reading_and_persists_it(client):
    """API Test 1: valid sensor POST returns 201 and stores the reading."""
    headers = {"X-Demo-User": "neurosense-api-test-user"}
    payload = {
        "heart_rate_bpm": 76,
        "hrv_ms": 42,
        "gsr_raw": 1850,
        "skin_temperature_c": 33.2,
        "signal_quality": "moderate",
        "source": "simulated",
    }

    # The isolated database should start empty for this test.
    before = client.get("/api/sensors/latest", headers=headers)
    assert before.status_code == 200
    assert before.json()["data"] is None

    response = client.post(
        "/api/sensors",
        json=payload,
        headers=headers,
    )

    assert response.status_code == 201
    body = response.json()

    assert body["success"] is True
    assert body["reading"]["heart_rate_bpm"] == 76
    assert body["reading"]["hrv_ms"] == 42
    assert body["reading"]["gsr_raw"] == 1850
    assert body["reading"]["skin_temperature_c"] == 33.2
    assert body["reading"]["source"] == "simulated"
    assert body["stress"]["status"] == "simulated_data"

    # Confirm the same reading can be retrieved from SQLite.
    latest = client.get("/api/sensors/latest", headers=headers)
    assert latest.status_code == 200
    saved = latest.json()["data"]

    assert saved is not None
    assert saved["id"] == body["reading"]["id"]
    assert saved["heart_rate_bpm"] == 76
    assert saved["gsr_raw"] == 1850

    history = client.get("/api/sensors/history", headers=headers)
    assert history.status_code == 200
    assert history.json()["total"] == 1
    assert history.json()["readings"][0]["id"] == saved["id"]


def test_recovery_session_rejects_completion_before_start(client):
    """Recovery sessions must not complete before their start time."""
    response = client.post(
        "/api/recovery/sessions",
        json={
            "activity": "breathing",
            "started_at": "2026-11-08T09:00:00+00:00",
            "completed_at": "2026-11-08T08:59:00+00:00",
            "duration_seconds": 60,
            "completed": True,
        },
        headers={"X-Demo-User": "api-test-recovery-invalid-time"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "completed_at cannot be earlier than started_at."


def test_failed_recovery_session_firestore_backup_is_retried_and_cleared(client, monkeypatch):
    """A locally saved recovery session survives a temporary Firestore outage."""
    user_id = "recovery-session-cloud-retry-user"
    headers = {"X-Demo-User": user_id}
    now = datetime.now(timezone.utc)
    started = now - timedelta(minutes=2)
    completed = now - timedelta(minutes=1)

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")
    response = client.post(
        "/api/recovery/sessions",
        json={
            "activity": "breathing",
            "started_at": started.isoformat(),
            "completed_at": completed.isoformat(),
            "duration_seconds": 60,
            "completed": True,
        },
        headers=headers,
    )
    assert response.status_code == 201
    session_id = response.json()["session"]["session_id"]

    with api.db_connection() as db:
        pending = db.execute(
            """
            SELECT session_id, user_id, attempts
            FROM recovery_session_firestore_outbox
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
    assert pending is not None
    assert pending["user_id"] == user_id
    assert pending["attempts"] == 0

    writes = []

    def successful_write(path, document_id, payload):
        writes.append((path, document_id, dict(payload)))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", successful_write)
    assert api.retry_recovery_session_firestore_outbox() == 1
    assert writes[0][0] == ("users", user_id, "recovery_sessions")
    assert writes[0][1] == session_id
    assert writes[0][2]["session_id"] == session_id

    with api.db_connection() as db:
        remaining = db.execute(
            "SELECT COUNT(*) AS total FROM recovery_session_firestore_outbox WHERE session_id = ?",
            (session_id,),
        ).fetchone()["total"]
    assert remaining == 0


def test_recovery_session_firestore_outbox_retains_failed_retry(client, monkeypatch):
    """A second cloud failure increments attempts instead of dropping the session."""
    user_id = "recovery-session-cloud-retry-failure-user"
    now = datetime.now(timezone.utc)
    response = client.post(
        "/api/recovery/sessions",
        json={
            "activity": "breathing",
            "started_at": (now - timedelta(minutes=2)).isoformat(),
            "completed_at": (now - timedelta(minutes=1)).isoformat(),
            "duration_seconds": 60,
            "completed": True,
        },
        headers={"X-Demo-User": user_id},
    )
    assert response.status_code == 201
    session_id = response.json()["session"]["session_id"]

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")
    api.enqueue_recovery_session_firestore_sync(
        user_id, session_id, response.json()["session"]
    )
    assert api.retry_recovery_session_firestore_outbox() == 0

    with api.db_connection() as db:
        pending = db.execute(
            """
            SELECT attempts, last_error
            FROM recovery_session_firestore_outbox
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
    assert pending["attempts"] == 1
    assert pending["last_error"] == "failed"


def test_recovery_session_returns_before_after_comparison(client):
    """Recovery API should compare wearable readings around the session."""
    headers = {"X-Demo-User": "api-test-recovery-comparison"}
    now = datetime.now(timezone.utc)
    started = now - timedelta(seconds=90)
    completed = now - timedelta(seconds=30)
    before_time = started - timedelta(seconds=15)
    after_time = completed + timedelta(seconds=15)

    before = client.post(
        "/api/sensors",
        json={
            "timestamp": before_time.isoformat(),
            "heart_rate_bpm": 82,
            "hrv_ms": 32,
            "gsr_raw": 1900,
            "skin_temperature_c": 33.2,
            "signal_quality": "good",
            "source": "wearable",
        },
        headers=headers,
    )
    after = client.post(
        "/api/sensors",
        json={
            "timestamp": after_time.isoformat(),
            "heart_rate_bpm": 75,
            "hrv_ms": 40,
            "gsr_raw": 1600,
            "skin_temperature_c": 33.0,
            "signal_quality": "good",
            "source": "wearable",
        },
        headers=headers,
    )
    assert before.status_code == 201
    assert after.status_code == 201

    response = client.post(
        "/api/recovery/sessions",
        json={
            "activity": "breathing",
            "started_at": started.isoformat(),
            "completed_at": completed.isoformat(),
            "duration_seconds": 60,
            "completed": True,
        },
        headers=headers,
    )

    assert response.status_code == 201
    comparison = response.json()["comparison"]
    assert comparison is not None
    assert comparison["heart_rate_bpm"]["before"] == 82
    assert comparison["heart_rate_bpm"]["after"] == 75
    assert comparison["heart_rate_bpm"]["change"] == -7
    assert comparison["hrv_ms"]["change"] == 8
    assert comparison["gsr_raw"]["change"] == -300


def test_due_summary_generation_is_visible_in_summary_history(client):
    """A completed three-hour window should appear through the summaries API."""
    headers = {"X-Demo-User": "api-test-three-hour-summary"}
    old_timestamp = datetime.now(timezone.utc) - timedelta(hours=7)

    reading = client.post(
        "/api/sensors",
        json={
            "timestamp": old_timestamp.isoformat(),
            "heart_rate_bpm": 80,
            "hrv_ms": 36,
            "gsr_raw": 1700,
            "skin_temperature_c": 33.1,
            "signal_quality": "good",
            "source": "wearable",
        },
        headers=headers,
    )
    assert reading.status_code == 201

    created_count = api.create_due_summaries()
    assert created_count >= 1

    response = client.get("/api/summaries", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] >= 1
    assert body["summaries"][0]["reading_count"] == 1
    assert body["summaries"][0]["reliable_reading_count"] == 1
    assert body["summaries"][0]["avg_heart_rate"] == 80
    assert body["summaries"][0]["avg_hrv"] == 36
    assert body["summaries"][0]["avg_gsr"] == 1700




def test_sensor_post_rejects_out_of_range_heart_rate(client):
    """API Test 2a: reject physiological values outside the schema range."""
    response = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 221,
            "source": "simulated",
            "signal_quality": "good",
        },
        headers={"X-Demo-User": "neurosense-validation-user"},
    )

    assert response.status_code == 422


def test_sensor_post_rejects_timestamp_too_far_in_future(client):
    """API Test 2b: reject readings more than five minutes ahead."""
    from datetime import datetime, timedelta, timezone

    future_timestamp = (
        datetime.now(timezone.utc) + timedelta(minutes=10)
    ).isoformat()

    response = client.post(
        "/api/sensors",
        json={
            "timestamp": future_timestamp,
            "heart_rate_bpm": 72,
            "source": "simulated",
            "signal_quality": "good",
        },
        headers={"X-Demo-User": "neurosense-validation-user"},
    )

    assert response.status_code == 422
    assert "future" in response.json()["detail"].lower()


def test_sensor_post_rejects_reading_older_than_24_hours(client):
    """API Test 2c: reject stale sensor readings."""
    from datetime import datetime, timedelta, timezone

    old_timestamp = (
        datetime.now(timezone.utc) - timedelta(hours=25)
    ).isoformat()

    response = client.post(
        "/api/sensors",
        json={
            "timestamp": old_timestamp,
            "heart_rate_bpm": 72,
            "source": "simulated",
            "signal_quality": "good",
        },
        headers={"X-Demo-User": "neurosense-validation-user"},
    )

    assert response.status_code == 422
    assert "24-hour" in response.json()["detail"]


def test_sensor_readings_are_isolated_between_demo_users(client):
    """API Test 2d: one demo user must not see another user's readings."""
    alice_headers = {"X-Demo-User": "neurosense-alice"}
    bob_headers = {"X-Demo-User": "neurosense-bob"}

    created = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 74,
            "hrv_ms": 40,
            "gsr_raw": 1700,
            "source": "simulated",
            "signal_quality": "moderate",
        },
        headers=alice_headers,
    )

    assert created.status_code == 201

    alice_latest = client.get(
        "/api/sensors/latest",
        headers=alice_headers,
    )
    bob_latest = client.get(
        "/api/sensors/latest",
        headers=bob_headers,
    )

    assert alice_latest.status_code == 200
    assert alice_latest.json()["data"] is not None
    assert bob_latest.status_code == 200
    assert bob_latest.json()["data"] is None



def pair_test_device(client, user_id, device_id="neurosense-test-esp32"):
    """Pair a test device and return its one-time token without logging it."""
    response = client.post(
        "/api/devices/pair",
        json={
            "device_id": device_id,
            "device_name": "NeuroSense Test Wearable",
        },
        headers={"X-Demo-User": user_id},
    )
    assert response.status_code == 201
    return response.json()


def test_device_pairing_returns_one_time_token_and_lists_device(client):
    """API Test 3a: pairing creates an active device and returns a token."""
    user_id = "neurosense-device-pair-user"
    paired = pair_test_device(client, user_id)

    assert paired["success"] is True
    assert paired["device_id"] == "neurosense-test-esp32"
    assert isinstance(paired["device_token"], str)
    assert len(paired["device_token"]) >= 24

    listed = client.get(
        "/api/devices",
        headers={"X-Demo-User": user_id},
    )
    assert listed.status_code == 200
    devices = listed.json()["devices"]

    assert len(devices) == 1
    assert devices[0]["device_id"] == paired["device_id"]
    assert devices[0]["active"] == 1
    # The list endpoint must never return the device token or its hash.
    assert "device_token" not in devices[0]
    assert "token_hash" not in devices[0]


def test_device_reading_requires_valid_x_device_token(client):
    """API Test 3b: missing/invalid token is rejected; valid token is accepted."""
    user_id = "neurosense-device-auth-user"
    device_id = "neurosense-test-esp32"
    paired = pair_test_device(client, user_id, device_id)

    payload = {
        "heart_rate_bpm": 78,
        "hrv_ms": 38,
        "gsr_raw": 1760,
        "skin_temperature_c": 33.1,
        "signal_quality": "good",
        "source": "wearable",
    }
    path = f"/api/devices/{device_id}/readings"

    missing_token = client.post(path, json=payload)
    assert missing_token.status_code == 401

    wrong_token = client.post(
        path,
        json=payload,
        headers={"X-Device-Token": "not-a-valid-device-token-000"},
    )
    assert wrong_token.status_code == 401

    # The backend requires X-Device-Token, not Authorization.
    wrong_header = client.post(
        path,
        json=payload,
        headers={"Authorization": paired["device_token"]},
    )
    assert wrong_header.status_code == 401

    accepted = client.post(
        path,
        json=payload,
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert accepted.status_code == 201
    body = accepted.json()

    assert body["success"] is True
    assert body["reading"]["device_id"] == device_id
    assert body["reading"]["source"] == "wearable"

    status_response = client.get(
        "/api/device/status",
        headers={"X-Demo-User": user_id},
    )
    assert status_response.status_code == 200
    assert status_response.json()["connected"] is True


def test_device_reading_preserves_partial_sample_when_gsr_acquisition_fails(client):
    """A transient GSR acquisition failure is represented as null, not fabricated."""

    user_id = "neurosense-no-gsr-device-user"
    device_id = "neurosense-no-gsr-device"
    paired = pair_test_device(client, user_id, device_id)

    response = client.post(
        f"/api/devices/{device_id}/readings",
        json={
            "heart_rate_bpm": 76,
            "hrv_ms": 35,
            "gsr_raw": None,
            "skin_temperature_c": None,
            "ibi_ms": [800, 835, 800],
            "signal_quality": "moderate",
            "source": "wearable",
        },
        headers={"X-Device-Token": paired["device_token"]},
    )

    assert response.status_code == 201, response.text
    reading = response.json()["reading"]
    assert reading["heart_rate_bpm"] == 76
    assert reading["hrv_ms"] == 35
    assert reading["gsr_raw"] is None
    assert reading["skin_temperature_c"] is None


@pytest.mark.parametrize("gsr_raw", [-1, 4096])
def test_device_reading_rejects_gsr_outside_12_bit_adc_range(client, gsr_raw):
    """GSR ADC input must remain within the ESP32's 0..4095 raw-count range."""
    user_id = f"neurosense-invalid-gsr-user-{gsr_raw}"
    device_id = f"neurosense-invalid-gsr-device-{abs(gsr_raw)}"
    paired = pair_test_device(client, user_id, device_id)

    response = client.post(
        f"/api/devices/{device_id}/readings",
        json={
            "heart_rate_bpm": 76,
            "gsr_raw": gsr_raw,
            "source": "wearable",
        },
        headers={"X-Device-Token": paired["device_token"]},
    )

    assert response.status_code == 422, response.text


@pytest.mark.parametrize("gsr_raw", [0, 4095])
def test_device_reading_accepts_gsr_adc_boundary_values(client, gsr_raw):
    """Both endpoints of the 12-bit ADC range are valid raw measurements."""
    user_id = f"neurosense-valid-gsr-user-{gsr_raw}"
    device_id = f"neurosense-valid-gsr-device-{gsr_raw}"
    paired = pair_test_device(client, user_id, device_id)

    response = client.post(
        f"/api/devices/{device_id}/readings",
        json={
            "heart_rate_bpm": 76,
            "gsr_raw": gsr_raw,
            "source": "wearable",
        },
        headers={"X-Device-Token": paired["device_token"]},
    )

    assert response.status_code == 201, response.text
    assert response.json()["reading"]["gsr_raw"] == gsr_raw


def test_pair_device_fails_closed_when_cloud_ownership_cannot_be_checked(client, monkeypatch):
    """A Firestore outage must not look like an unowned device after SQLite loss."""
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())

    response = client.post(
        "/api/devices/pair",
        json={
            "device_id": "neurosense-pairing-read-outage-device",
            "device_name": "NeuroSense ESP32",
        },
        headers={"X-Demo-User": "neurosense-pairing-read-outage-user"},
    )

    assert response.status_code == 503
    assert "ownership could not be verified" in response.json()["detail"].lower()
    with api.db_connection() as db:
        stored = db.execute(
            "SELECT device_id FROM devices WHERE device_id = ?",
            ("neurosense-pairing-read-outage-device",),
        ).fetchone()
    assert stored is None


def test_firestore_device_ownership_claim_is_transactional_across_users(monkeypatch):
    """The Firestore index serializes device claims across multiple API instances."""
    device_id = "neurosense-firestore-transaction-device"
    now = api.iso()

    class FakeSnapshot:
        def __init__(self, payload):
            self.exists = payload is not None
            self.payload = dict(payload or {})

        def to_dict(self):
            return dict(self.payload)

    class FakeTransaction:
        def __init__(self):
            self.reads = 0
            self.writes = 0

        def set(self, reference, payload):
            self.writes += 1
            reference.payload = dict(payload)

    class FakeDocument:
        def __init__(self):
            self.payload = None
            self.transactions = []

        def get(self, transaction=None):
            assert transaction is not None
            transaction.reads += 1
            return FakeSnapshot(self.payload)

    class FakeCollection:
        def __init__(self, reference):
            self.reference = reference

        def document(self, name):
            assert name == device_id
            return self.reference

    class FakeFirestore:
        def __init__(self):
            self.reference = FakeDocument()
            self.transactions = []

        def collection(self, name):
            assert name == "devices"
            return FakeCollection(self.reference)

        def transaction(self):
            transaction = FakeTransaction()
            self.transactions.append(transaction)
            return transaction

    fake = FakeFirestore()
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", fake)
    monkeypatch.setattr(api.firestore, "transactional", lambda function: function)

    def record(owner):
        return {
            "device_id": device_id,
            "user_id": owner,
            "device_name": "NeuroSense ESP32",
            "token_hash": (owner[0] * 64),
            "created_at": now,
            "last_seen": None,
            "active": 1,
        }

    first = api.claim_firestore_device_ownership(record("owner-a"))
    second = api.claim_firestore_device_ownership(record("owner-b"))
    same_owner = api.claim_firestore_device_ownership(record("owner-a"))

    assert first == "claimed"
    assert second == "already_owned"
    assert same_owner == "claimed"
    assert fake.reference.payload["user_id"] == "owner-a"
    assert [tx.writes for tx in fake.transactions] == [1, 0, 1]
    assert all(tx.reads == 1 for tx in fake.transactions)


def test_pair_device_rejects_cloud_owned_device_after_sqlite_reset(client, monkeypatch):
    """The cloud ownership index must stop a different UID claiming a lost local device."""
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    owner_record = {
        "device_id": "neurosense-cloud-owned-device",
        "user_id": "neurosense-original-owner",
        "active": True,
        "token_hash": "a" * 64,
    }
    monkeypatch.setattr(
        api,
        "claim_firestore_device_ownership",
        lambda record: (
            "already_owned"
            if record["device_id"] == owner_record["device_id"]
            and record["user_id"] != owner_record["user_id"]
            else "claimed"
        ),
    )

    response = client.post(
        "/api/devices/pair",
        json={
            "device_id": owner_record["device_id"],
            "device_name": "Attempted reassignment",
        },
        headers={"X-Demo-User": "neurosense-new-owner"},
    )

    assert response.status_code == 409
    with api.db_connection() as db:
        stored = db.execute(
            "SELECT device_id FROM devices WHERE device_id = ?",
            (owner_record["device_id"],),
        ).fetchone()
    assert stored is None


def test_concurrent_pairing_cannot_assign_one_device_to_two_users(client, monkeypatch):
    """Only one account may win a simultaneous first-pair operation."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", None)
    monkeypatch.setattr(api, "APP_ENV", "development")
    device_id = "neurosense-concurrent-first-pair-device"
    payload = SimpleNamespace(
        device_id=device_id,
        device_name="Concurrent Pair Test",
    )

    def attempt_pair(user_id):
        try:
            api.pair_device(payload, user_id)
            return "success", user_id
        except api.HTTPException as error:
            return error.status_code, user_id

    user_ids = ["neurosense-racing-owner-a", "neurosense-racing-owner-b"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt_pair, user_ids))

    assert [result[0] for result in results].count("success") == 1
    assert [result[0] for result in results].count(409) == 1
    winner = next(user_id for status, user_id in results if status == "success")

    with api.db_connection() as db:
        stored = db.execute(
            "SELECT user_id FROM devices WHERE device_id = ?",
            (device_id,),
        ).fetchone()
    assert stored is not None
    assert stored["user_id"] == winner


def test_device_cannot_be_paired_to_two_different_users(client):
    """API Test 3c: a device already owned by one user cannot be reassigned."""
    device_id = "neurosense-shared-test-device"

    first = pair_test_device(
        client,
        "neurosense-device-owner-a",
        device_id,
    )
    assert first["success"] is True

    second = client.post(
        "/api/devices/pair",
        json={
            "device_id": device_id,
            "device_name": "Attempted second owner",
        },
        headers={"X-Demo-User": "neurosense-device-owner-b"},
    )

    assert second.status_code == 409


def test_unpaired_device_token_can_no_longer_upload_readings(client):
    """API Test 3d: unpairing deactivates the device token."""
    user_id = "neurosense-device-unpair-user"
    device_id = "neurosense-unpair-test-device"
    paired = pair_test_device(client, user_id, device_id)

    removed = client.delete(
        f"/api/devices/{device_id}",
        headers={"X-Demo-User": user_id},
    )
    assert removed.status_code == 200
    assert removed.json()["active"] is False

    upload = client.post(
        f"/api/devices/{device_id}/readings",
        json={
            "heart_rate_bpm": 75,
            "gsr_raw": 1650,
            "source": "wearable",
            "signal_quality": "good",
        },
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert upload.status_code == 401

    device_status = client.get(
        "/api/device/status",
        headers={"X-Demo-User": user_id},
    )
    assert device_status.status_code == 200
    assert device_status.json()["connected"] is False



def post_wearable_reading(
    client,
    user_id,
    heart_rate_bpm=72,
    hrv_ms=40,
    gsr_raw=1600,
    skin_temperature_c=33.0,
    signal_quality="good",
    timestamp=None,
):
    """Create one clearly labelled wearable test reading."""
    from datetime import datetime, timezone

    payload = {
        "heart_rate_bpm": heart_rate_bpm,
        "hrv_ms": hrv_ms,
        "gsr_raw": gsr_raw,
        "skin_temperature_c": skin_temperature_c,
        "signal_quality": signal_quality,
        "source": "wearable",
    }
    if timestamp is not None:
        payload["timestamp"] = timestamp
    else:
        payload["timestamp"] = datetime.now(timezone.utc).isoformat()

    return client.post(
        "/api/sensors",
        json=payload,
        headers={"X-Demo-User": user_id},
    )


def add_ten_wearable_readings(client, user_id):
    """Provide the minimum 10 recent reliable samples for baseline tests."""
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    responses = []

    for index in range(10):
        timestamp = (now - timedelta(seconds=index)).isoformat()
        response = post_wearable_reading(
            client,
            user_id,
            heart_rate_bpm=70 + index,
            hrv_ms=40 + index,
            gsr_raw=1500 + (index * 10),
            skin_temperature_c=33.0 + (index * 0.1),
            timestamp=timestamp,
        )
        responses.append(response)

    assert all(response.status_code == 201 for response in responses)


def test_baseline_calibration_rejects_fewer_than_ten_readings(client):
    """API Test 4a: baseline requires at least 10 reliable wearable readings."""
    user_id = "neurosense-baseline-insufficient"
    post_wearable_reading(client, user_id)

    response = client.post(
        "/api/baseline/calibrate",
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 422
    assert "at least 10" in response.json()["detail"].lower()


def test_failed_baseline_firestore_backup_is_retried_and_cleared(client, monkeypatch):
    """A calibrated baseline remains durable locally and retries cloud backup."""
    user_id = "neurosense-baseline-cloud-retry"
    add_ten_wearable_readings(client, user_id)
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")

    calibrated = client.post(
        "/api/baseline/calibrate",
        headers={"X-Demo-User": user_id},
    )
    assert calibrated.status_code == 200
    baseline = calibrated.json()["baseline"]
    assert baseline["gsr_raw"] is not None

    with api.db_connection() as db:
        pending = db.execute(
            "SELECT user_id, attempts FROM baseline_firestore_outbox WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    assert pending is not None
    assert pending["attempts"] == 0

    writes = []

    def successful_write(path, document_id, payload):
        writes.append((path, document_id, dict(payload)))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", successful_write)
    assert api.retry_baseline_firestore_outbox() == 1
    assert writes[0][0] == ("users", user_id, "baselines")
    assert writes[0][1] == "current"
    assert writes[0][2]["gsr_raw"] == baseline["gsr_raw"]

    with api.db_connection() as db:
        remaining = db.execute(
            "SELECT COUNT(*) AS total FROM baseline_firestore_outbox WHERE user_id = ?",
            (user_id,),
        ).fetchone()["total"]
    assert remaining == 0


def test_baseline_cloud_retry_retains_failure_and_increments_attempts(client, monkeypatch):
    """A repeated cloud failure keeps the latest per-user baseline pending."""
    user_id = "neurosense-baseline-cloud-retry-failure"
    payload = {
        "user_id": user_id,
        "calibrated_at": api.iso(),
        "sample_count": 10,
        "heart_rate_bpm": 72,
        "hrv_ms": 40,
        "gsr_raw": 1600,
        "skin_temperature_c": 33.0,
    }
    api.enqueue_baseline_firestore_sync(user_id, payload)
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")

    assert api.retry_baseline_firestore_outbox() == 0
    with api.db_connection() as db:
        pending = db.execute(
            "SELECT attempts, last_error FROM baseline_firestore_outbox WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    assert pending["attempts"] == 1
    assert pending["last_error"] == "failed"


def test_baseline_calibration_saves_and_returns_personal_baseline(client):
    """API Test 4b: ten recent readings produce a retrievable baseline."""
    user_id = "neurosense-baseline-success"
    add_ten_wearable_readings(client, user_id)

    calibrated = client.post(
        "/api/baseline/calibrate",
        headers={"X-Demo-User": user_id},
    )

    assert calibrated.status_code == 200
    assert calibrated.json()["success"] is True
    baseline = calibrated.json()["baseline"]
    assert baseline["sample_count"] == 10
    assert baseline["heart_rate_bpm"] is not None
    assert baseline["hrv_ms"] is not None
    assert baseline["gsr_raw"] is not None

    fetched = client.get(
        "/api/baseline",
        headers={"X-Demo-User": user_id},
    )
    assert fetched.status_code == 200
    assert fetched.json()["available"] is True
    assert fetched.json()["baseline"]["sample_count"] == 10


def test_stress_prediction_api_uses_baseline_and_records_high_stress_event(
    client,
    monkeypatch,
):
    """API Test 4c: exercise stress API contract with deterministic mock inference."""
    user_id = "neurosense-stress-api-user"
    add_ten_wearable_readings(client, user_id)

    calibrated = client.post(
        "/api/baseline/calibrate",
        headers={"X-Demo-User": user_id},
    )
    assert calibrated.status_code == 200

    class DeterministicStressModel:
        classes_ = ["baseline", "stress"]

        def predict_proba(self, matrix):
            assert matrix.shape == (1, 8)
            return [[0.20, 0.80]]

    monkeypatch.setattr(
        api,
        "STRESS_MODEL",
        DeterministicStressModel(),
    )

    # This event-path test supplies a fully calibrated feature vector so it
    # exercises inference/event delivery rather than the missing-sensor gate.
    monkeypatch.setattr(
        api,
        "build_model_features",
        lambda _reading, _baseline: {
            name: float(index + 1)
            for index, name in enumerate(api.STRESS_MODEL_FEATURES)
        },
    )
    event_writes = []

    def fail_event_cloud_write(path, document_id, payload):
        if path[-1] == "high_stress_events":
            event_writes.append((path, document_id, dict(payload)))
            return "failed"
        return "synced"

    monkeypatch.setattr(api, "firestore_write", fail_event_cloud_write)

    reading = post_wearable_reading(
        client,
        user_id,
        heart_rate_bpm=92,
        hrv_ms=24,
        gsr_raw=2300,
        skin_temperature_c=33.5,
    )
    assert reading.status_code == 201

    stress = client.get(
        "/api/stress/latest",
        headers={"X-Demo-User": user_id},
    )
    assert stress.status_code == 200
    body = stress.json()

    assert body["status"] == "prediction_available"
    assert body["stress_score"] == 80.0
    assert body["stress_probability"] == 0.8
    assert body["model_validated"] is False
    assert body["model_input_coverage"]["available_count"] == 8
    assert body["model_input_coverage"]["expected_count"] == 8
    assert body["model_input_coverage"]["coverage_percent"] == 100.0
    assert body["model_input_coverage"]["imputed_features"] == []
    assert body["model_input_warnings"] == []

    events = client.get(
        "/api/events/high-stress",
        headers={"X-Demo-User": user_id},
    )
    assert events.status_code == 200
    assert events.json()["total"] == 1
    assert events.json()["events"][0]["stress_probability"] == 0.8
    assert len(event_writes) == 1
    event_id = event_writes[0][1]
    assert event_id == f"stress-{reading.json()['reading']['id']}"

    with api.db_connection() as db:
        queued = db.execute(
            "SELECT event_id, user_id, payload_json FROM stress_event_firestore_outbox"
        ).fetchall()
    assert len(queued) == 1
    assert queued[0]["event_id"] == event_id
    assert queued[0]["user_id"] == user_id

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    successful_writes = []

    def sync_event_cloud_write(path, document_id, payload):
        successful_writes.append((path, document_id, dict(payload)))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", sync_event_cloud_write)
    assert api.retry_stress_event_firestore_outbox() == 1
    assert successful_writes[0][0] == ("users", user_id, "high_stress_events")
    assert successful_writes[0][1] == event_id

    with api.db_connection() as db:
        remaining = db.execute(
            "SELECT COUNT(*) AS total FROM stress_event_firestore_outbox"
        ).fetchone()["total"]
    assert remaining == 0


def test_stress_prediction_is_withheld_when_required_sensor_inputs_are_missing(monkeypatch):
    """An incomplete sensor vector must not produce a user-facing stress score."""
    class DeterministicStressModel:
        classes_ = ["baseline", "stress"]

        def predict_proba(self, matrix):
            assert matrix.shape == (1, 8)
            return [[0.80, 0.20]]

    monkeypatch.setattr(api, "STRESS_MODEL", DeterministicStressModel())
    monkeypatch.setattr(
        api,
        "baseline_for_user",
        lambda _user_id: {
            "heart_rate_bpm": 70.0,
            "hrv_ms": 45.0,
            "gsr_raw": None,
            "skin_temperature_c": None,
        },
    )

    result = api.predict_stress(
        "neurosense-missing-temperature-user",
        {
            "signal_quality": "moderate",
            "heart_rate_bpm": 82.0,
            "hrv_ms": 38.0,
            "gsr_raw": 2300,
            "skin_temperature_c": None,
        },
    )

    assert result["status"] == "insufficient_input_coverage"
    assert result["stress_score"] is None
    assert result["stress_probability"] is None
    assert result["model_validated"] is False
    assert result["model_input_coverage"]["available_count"] == 4
    assert result["model_input_coverage"]["expected_count"] == 8
    assert result["model_input_coverage"]["coverage_percent"] == 50.0
    assert result["model_input_coverage"]["imputed_features"] == [
        "gsr_raw",
        "skin_temperature_c",
        "gsr_delta",
        "skin_temperature_delta",
    ]
    assert any("GSR was excluded" in warning for warning in result["model_input_warnings"])
    assert any(
        "Skin temperature is unavailable" in warning
        for warning in result["model_input_warnings"]
    )





def test_stored_stress_score_is_suppressed_when_required_inputs_are_missing(monkeypatch):
    """Do not keep showing a cached score after sensor coverage becomes insufficient."""
    monkeypatch.setattr(
        api,
        "baseline_for_user",
        lambda _user_id: {
            "heart_rate_bpm": 70.0,
            "hrv_ms": 45.0,
            "gsr_raw": None,
            "skin_temperature_c": None,
        },
    )
    reading = {
        "stress_status": "prediction_available",
        "stress_score": 88.0,
        "stress_probability": 0.88,
        "signal_quality": "good",
        "heart_rate_bpm": 82.0,
        "hrv_ms": 38.0,
        "gsr_raw": 2300,
        "skin_temperature_c": None,
    }

    result = api.stored_or_predicted_stress(
        "neurosense-stale-score-user",
        reading,
    )

    assert result["status"] == "insufficient_input_coverage"
    assert result["stress_score"] is None
    assert result["stress_probability"] is None
    assert result["model_input_coverage"]["available_count"] == 4
    assert result["model_input_coverage"]["expected_count"] == 8

def test_haptic_setting_can_be_enabled_disabled_and_retrieved(client):
    """API Test 5a: haptic preference is saved per user."""
    user_id = "neurosense-haptic-settings-user"
    headers = {"X-Demo-User": user_id}

    initial = client.get("/api/settings", headers=headers)
    assert initial.status_code == 200
    assert initial.json()["haptic_enabled"] is False

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=headers,
    )
    assert enabled.status_code == 200
    assert enabled.json()["haptic_enabled"] is True
    assert "cloud_sync" in enabled.json()

    fetched_enabled = client.get("/api/settings", headers=headers)
    assert fetched_enabled.status_code == 200
    assert fetched_enabled.json()["haptic_enabled"] is True

    disabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": False},
        headers=headers,
    )
    assert disabled.status_code == 200
    assert disabled.json()["haptic_enabled"] is False

    fetched_disabled = client.get("/api/settings", headers=headers)
    assert fetched_disabled.status_code == 200
    assert fetched_disabled.json()["haptic_enabled"] is False


def test_haptic_command_is_rejected_when_preference_is_off(client):
    """API Test 5b: the server must not queue haptics while setting is OFF."""
    user_id = "neurosense-haptic-off-user"
    device_id = "neurosense-haptic-off-device"
    pair_test_device(client, user_id, device_id)

    response = client.post(
        "/api/haptic/commands",
        json={
            "device_id": device_id,
            "duration_ms": 500,
        },
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 409
    assert "OFF" in response.json()["detail"]


def test_haptic_command_can_be_polled_and_acknowledged(client):
    """API Test 5c: enabled haptic command follows pending-delivered-acknowledged."""
    user_id = "neurosense-haptic-command-user"
    device_id = "neurosense-haptic-command-device"
    paired = pair_test_device(client, user_id, device_id)
    token = paired["device_token"]

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers={"X-Demo-User": user_id},
    )
    assert enabled.status_code == 200
    assert enabled.json()["haptic_enabled"] is True

    queued = client.post(
        "/api/haptic/commands",
        json={
            "device_id": device_id,
            "duration_ms": 650,
        },
        headers={"X-Demo-User": user_id},
    )
    assert queued.status_code == 201
    queued_body = queued.json()

    assert queued_body["success"] is True
    assert queued_body["status"] == "pending"
    assert queued_body["duration_ms"] == 650

    command_path = f"/api/devices/{device_id}/commands"

    unauthorized = client.get(command_path)
    assert unauthorized.status_code == 401

    polled = client.get(
        command_path,
        headers={"X-Device-Token": token},
    )
    assert polled.status_code == 200
    commands = polled.json()["commands"]
    assert len(commands) == 1
    assert commands[0]["command_id"] == queued_body["command_id"]
    assert commands[0]["duration_ms"] == 650

    ack = client.post(
        f"{command_path}/{queued_body['command_id']}/ack",
        headers={"X-Device-Token": token},
    )
    assert ack.status_code == 200
    assert ack.json()["success"] is True
    assert ack.json()["status"] == "acknowledged"

    polled_again = client.get(
        command_path,
        headers={"X-Device-Token": token},
    )
    assert polled_again.status_code == 200
    assert polled_again.json()["commands"] == []


def test_haptic_command_rejects_duration_outside_safe_api_range(client):
    """API Test 5d: haptic command duration is limited by request validation."""
    user_id = "neurosense-haptic-duration-user"
    device_id = "neurosense-haptic-duration-device"
    pair_test_device(client, user_id, device_id)

    client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers={"X-Demo-User": user_id},
    )

    response = client.post(
        "/api/haptic/commands",
        json={
            "device_id": device_id,
            "duration_ms": 50,
        },
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 422


def test_dashboard_overview_returns_latest_device_reading(client):
    """Dashboard API should surface a recently uploaded wearable reading."""
    user_id = "neurosense-dashboard-integration-user"
    device_id = "neurosense-dashboard-esp32"
    paired = pair_test_device(client, user_id, device_id)

    upload = client.post(
        f"/api/devices/{device_id}/readings",
        json={
            "heart_rate_bpm": 79,
            "hrv_ms": 41,
            "gsr_raw": 1810,
            "skin_temperature_c": 33.1,
            "signal_quality": "good",
            "source": "wearable",
        },
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert upload.status_code == 201

    response = client.get(
        "/api/dashboard/overview",
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["device_connected"] is True
    assert body["latest_reading"]["device_id"] == device_id
    assert body["latest_reading"]["heart_rate_bpm"] == 79
    assert body["latest_reading"]["hrv_ms"] == 41
    assert body["stress"]["status"] == "model_not_available"
    assert body["stress"]["stress_score"] is None
    assert body["haptic_enabled"] is False


def test_haptic_setting_can_be_enabled_and_disabled(client):
    """Haptic preference should persist both ON and OFF states."""
    headers = {"X-Demo-User": "neurosense-haptic-settings-user"}

    initial = client.get("/api/settings", headers=headers)
    assert initial.status_code == 200
    assert initial.json()["haptic_enabled"] is False

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=headers,
    )
    assert enabled.status_code == 200
    assert enabled.json()["haptic_enabled"] is True

    fetched_enabled = client.get("/api/settings", headers=headers)
    assert fetched_enabled.status_code == 200
    assert fetched_enabled.json()["haptic_enabled"] is True

    disabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": False},
        headers=headers,
    )
    assert disabled.status_code == 200
    assert disabled.json()["haptic_enabled"] is False

    fetched_disabled = client.get("/api/settings", headers=headers)
    assert fetched_disabled.status_code == 200
    assert fetched_disabled.json()["haptic_enabled"] is False


def test_haptic_command_is_created_polled_and_acknowledged(client):
    """Verify the complete backend command queue lifecycle for a paired device."""
    user_id = "neurosense-haptic-command-user"
    device_id = "neurosense-haptic-esp32"
    paired = pair_test_device(client, user_id, device_id)
    user_headers = {"X-Demo-User": user_id}

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=user_headers,
    )
    assert enabled.status_code == 200

    created = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 600},
        headers=user_headers,
    )
    assert created.status_code == 201
    command = created.json()
    assert command["success"] is True
    assert command["status"] == "pending"
    assert command["duration_ms"] == 600

    polled = client.get(
        f"/api/devices/{device_id}/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled.status_code == 200
    assert any(
        item["command_id"] == command["command_id"]
        and item["duration_ms"] == 600
        for item in polled.json()["commands"]
    )

    # The first response may be lost after the backend marks this command
    # delivered; it must remain visible until device ACK or expiry.
    polled_again = client.get(
        f"/api/devices/{device_id}/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled_again.status_code == 200
    assert any(
        item["command_id"] == command["command_id"]
        for item in polled_again.json()["commands"]
    )

    acknowledged = client.post(
        f"/api/devices/{device_id}/commands/{command['command_id']}/ack",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert acknowledged.status_code == 200
    assert acknowledged.json()["success"] is True
    assert acknowledged.json()["status"] == "acknowledged"
    assert acknowledged.json()["already_acknowledged"] is False

    retried_acknowledgement = client.post(
        f"/api/devices/{device_id}/commands/{command['command_id']}/ack",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert retried_acknowledgement.status_code == 200
    assert retried_acknowledgement.json()["already_acknowledged"] is True

    polled_after_ack = client.get(
        f"/api/devices/{device_id}/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled_after_ack.status_code == 200
    assert polled_after_ack.json()["commands"] == []


def test_haptic_ack_rehydrates_pending_command_after_local_database_loss(client, monkeypatch):
    """A device ACK must retire a cloud-pending command after a server restart."""
    user_id = "neurosense-haptic-pending-ack-restore-user"
    device_id = "neurosense-haptic-pending-ack-restore-device"
    paired = pair_test_device(client, user_id, device_id)
    client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers={"X-Demo-User": user_id},
    )
    created = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 500},
        headers={"X-Demo-User": user_id},
    )
    assert created.status_code == 201
    command_id = created.json()["command_id"]

    # Simulate the cloud snapshot staying at "pending" because the delivered
    # state write failed just before the ephemeral SQLite database was lost.
    cloud_command = {
        "command_id": command_id,
        "user_id": user_id,
        "device_id": device_id,
        "duration_ms": 500,
        "command_status": "pending",
        "created_at": api.iso(),
        "delivered_at": None,
        "acknowledged_at": None,
    }
    with api.db_connection() as db:
        db.execute("DELETE FROM haptic_commands WHERE command_id = ?", (command_id,))

    monkeypatch.setattr(
        api,
        "firestore_read_document",
        lambda path, document_id: cloud_command
        if path == ("users", user_id, "haptic_commands") and document_id == command_id
        else None,
    )

    def successful_write(path, document_id, payload):
        if path == ("users", user_id, "haptic_commands") and document_id == command_id:
            cloud_command.update(dict(payload))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", successful_write)

    acknowledged = client.post(
        f"/api/devices/{device_id}/commands/{command_id}/ack",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert acknowledged.status_code == 200
    assert acknowledged.json()["status"] == "acknowledged"
    assert acknowledged.json()["cloud_sync"] == "synced"
    assert cloud_command["command_status"] == "acknowledged"

    with api.db_connection() as db:
        stored = db.execute(
            "SELECT command_status FROM haptic_commands WHERE command_id = ?",
            (command_id,),
        ).fetchone()
    assert stored["command_status"] == "acknowledged"

    # After another local reset, cloud recovery must not redeliver the ACKed cue.
    with api.db_connection() as db:
        db.execute("DELETE FROM haptic_commands WHERE command_id = ?", (command_id,))
    monkeypatch.setattr(
        api,
        "firestore_read_collection",
        lambda path, **kwargs: [dict(cloud_command)]
        if path == ("users", user_id, "haptic_commands") else [],
    )
    polled = client.get(
        f"/api/devices/{device_id}/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled.status_code == 200
    assert polled.json()["commands"] == []


def test_haptic_cloud_recovery_reads_newest_command_history_first(client, monkeypatch):
    user_id = "neurosense-haptic-newest-first-user"
    device_id = "neurosense-haptic-newest-first-device"
    paired = pair_test_device(client, user_id, device_id)
    client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers={"X-Demo-User": user_id},
    )
    captured = {}

    def read_cloud(path, **kwargs):
        if path == ("users", user_id, "haptic_commands"):
            captured.update(kwargs)
        return []

    monkeypatch.setattr(api, "firestore_read_collection", read_cloud)
    polled = client.get(
        f"/api/devices/{device_id}/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled.status_code == 200
    assert captured["limit"] == 100
    assert captured["order_by"] == "created_at"
    assert captured["descending"] is True


def test_haptic_ack_rehydrates_delivered_command_after_local_database_loss(client, monkeypatch):
    user_id = "neurosense-haptic-ack-restore-user"
    device_id = "neurosense-haptic-ack-restore-device"
    paired = pair_test_device(client, user_id, device_id)
    client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers={"X-Demo-User": user_id},
    )
    created = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 500},
        headers={"X-Demo-User": user_id},
    )
    assert created.status_code == 201
    command_id = created.json()["command_id"]

    polled = client.get(
        f"/api/devices/{device_id}/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled.status_code == 200
    assert any(item["command_id"] == command_id for item in polled.json()["commands"])

    cloud_document = {
        "command_id": command_id,
        "user_id": user_id,
        "device_id": device_id,
        "duration_ms": 500,
        "command_status": "delivered",
        "created_at": api.iso(),
        "delivered_at": api.iso(),
        "acknowledged_at": None,
    }
    with api.db_connection() as db:
        db.execute("DELETE FROM haptic_commands WHERE command_id = ?", (command_id,))

    monkeypatch.setattr(
        api, "firestore_read_document",
        lambda path, document_id: cloud_document
        if path == ("users", user_id, "haptic_commands") and document_id == command_id
        else None,
    )
    acknowledged = client.post(
        f"/api/devices/{device_id}/commands/{command_id}/ack",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert acknowledged.status_code == 200
    assert acknowledged.json()["status"] == "acknowledged"

    with api.db_connection() as db:
        stored = db.execute(
            "SELECT command_status FROM haptic_commands WHERE command_id = ?",
            (command_id,),
        ).fetchone()
    assert stored["command_status"] == "acknowledged"


def test_haptic_command_is_rejected_when_preference_is_off(client):
    """No haptic command should be queued when the user preference is OFF."""
    user_id = "neurosense-haptic-disabled-user"
    device_id = "neurosense-haptic-disabled-esp32"
    pair_test_device(client, user_id, device_id)

    response = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 500},
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Haptic feedback is OFF in user settings."


def test_recovery_history_returns_saved_completed_session(client):
    """Completed recovery session should appear in the user's history endpoint."""
    user_id = "neurosense-recovery-history-user"
    headers = {"X-Demo-User": user_id}
    now = datetime.now(timezone.utc)
    started = now - timedelta(seconds=90)
    completed = now - timedelta(seconds=30)

    created = client.post(
        "/api/recovery/sessions",
        json={
            "activity": "breathing",
            "started_at": started.isoformat(),
            "completed_at": completed.isoformat(),
            "duration_seconds": 60,
            "completed": True,
        },
        headers=headers,
    )
    assert created.status_code == 201

    history = client.get("/api/recovery/history", headers=headers)
    assert history.status_code == 200
    body = history.json()
    assert body["total"] == 1
    assert body["sessions"][0]["session_id"] == created.json()["session"]["session_id"]
    assert body["sessions"][0]["activity"] == "breathing"
    assert body["sessions"][0]["completed"] == 1


def test_recovery_history_adds_after_reading_received_after_session_save(client):
    """History should find the first wearable reading received after a session completes."""
    headers = {"X-Demo-User": "api-test-recovery-late-after"}
    now = datetime.now(timezone.utc)
    started = now - timedelta(seconds=120)
    completed = now - timedelta(seconds=60)

    before_time = started - timedelta(seconds=10)
    after_time = completed + timedelta(seconds=10)

    before = client.post(
        "/api/sensors",
        json={
            "timestamp": before_time.isoformat(),
            "heart_rate_bpm": 84,
            "hrv_ms": 30,
            "gsr_raw": 2000,
            "skin_temperature_c": 33.4,
            "signal_quality": "good",
            "source": "wearable",
        },
        headers=headers,
    )
    assert before.status_code == 201

    created = client.post(
        "/api/recovery/sessions",
        json={
            "activity": "breathing",
            "started_at": started.isoformat(),
            "completed_at": completed.isoformat(),
            "duration_seconds": 60,
            "completed": True,
        },
        headers=headers,
    )
    assert created.status_code == 201
    assert created.json()["comparison"] is None

    after = client.post(
        "/api/sensors",
        json={
            "timestamp": after_time.isoformat(),
            "heart_rate_bpm": 76,
            "hrv_ms": 39,
            "gsr_raw": 1650,
            "skin_temperature_c": 33.1,
            "signal_quality": "good",
            "source": "wearable",
        },
        headers=headers,
    )
    assert after.status_code == 201

    history = client.get("/api/recovery/history", headers=headers)
    assert history.status_code == 200

    comparison = history.json()["sessions"][0]["comparison"]
    assert comparison["heart_rate_bpm"]["before"] == 84
    assert comparison["heart_rate_bpm"]["after"] == 76
    assert comparison["heart_rate_bpm"]["change"] == -8
    assert comparison["hrv_ms"]["change"] == 9
    assert comparison["gsr_raw"]["change"] == -350


def test_face_scan_status_reports_browser_local_landmark_privacy(client):
    """Face Scan API discloses local landmark processing without stress inference."""
    response = client.get("/api/face-scan/status")

    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["status"] == "browser_local_scan_affec_validation_pending"
    assert body["processing"] == "browser_local_rppg_and_blink_only"
    assert body["rppg_frames_uploaded"] is False
    assert body["valence_clip_uploaded_on_explicit_action"] is False
    assert body["valence_clip_retained"] is False
    assert body["felt_valence_inference"] is False
    assert body["stress_inference"] is False
    assert "stimulus-locked video-phase windows" in body["message"]
    assert "OFF by default" in body["camera_policy"]




def test_dashboard_overview_has_safe_empty_state(client):
    """API Test 6a: dashboard does not invent readings when no sensor data exists."""
    user_id = "neurosense-dashboard-empty-user"
    response = client.get(
        "/api/dashboard/overview",
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["device_connected"] is False
    assert body["latest_reading"] is None
    assert body["stress"]["status"] == "waiting_for_wearable_data"
    assert body["stress"]["stress_score"] is None
    assert body["haptic_enabled"] is False


def test_recovery_session_is_saved_and_returned_in_history(client):
    """API Test 6b: recovery session POST is visible through recovery history GET."""
    from datetime import datetime, timedelta, timezone

    user_id = "neurosense-recovery-history-user"
    now = datetime.now(timezone.utc)
    started = now - timedelta(seconds=75)

    saved = client.post(
        "/api/recovery/sessions",
        json={
            "activity": "breathing",
            "started_at": started.isoformat(),
            "completed_at": now.isoformat(),
            "duration_seconds": 75,
            "completed": True,
        },
        headers={"X-Demo-User": user_id},
    )

    assert saved.status_code == 201
    session_id = saved.json()["session"]["session_id"]

    history = client.get(
        "/api/recovery/history",
        headers={"X-Demo-User": user_id},
    )
    assert history.status_code == 200
    assert history.json()["total"] == 1
    assert history.json()["sessions"][0]["session_id"] == session_id
    assert history.json()["sessions"][0]["activity"] == "breathing"


def test_face_scan_status_enforces_local_landmark_privacy_contract(client):
    """API Test 6c: backend reports local landmarks and does not store images."""
    response = client.get("/api/face-scan/status")

    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["status"] == "browser_local_scan_affec_validation_pending"
    assert body["processing"] == "browser_local_rppg_and_blink_only"
    assert body["rppg_frames_uploaded"] is False
    assert body["valence_clip_uploaded_on_explicit_action"] is False
    assert body["valence_clip_retained"] is False
    assert body["felt_valence_inference"] is False
    assert body["stress_inference"] is False
    assert "stimulus-locked video-phase windows" in body["message"]
    assert "OFF by default" in body["camera_policy"]


def test_invalid_demo_user_id_is_rejected(client):
    """API Test 6d: development user IDs cannot contain spaces or unsafe characters."""
    response = client.get(
        "/api/settings",
        headers={"X-Demo-User": "invalid user id"},
    )

    assert response.status_code == 400


def test_haptic_preferences_are_isolated_between_users(client):
    """API Test 6e: one user's haptic preference must not alter another's."""
    user_a = {"X-Demo-User": "neurosense-haptic-user-a"}
    user_b = {"X-Demo-User": "neurosense-haptic-user-b"}

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=user_a,
    )
    assert enabled.status_code == 200

    a_settings = client.get("/api/settings", headers=user_a)
    b_settings = client.get("/api/settings", headers=user_b)

    assert a_settings.status_code == 200
    assert b_settings.status_code == 200
    assert a_settings.json()["haptic_enabled"] is True
    assert b_settings.json()["haptic_enabled"] is False


def test_sensor_post_rejects_too_few_ibi_intervals(client):
    """API Test 6f: HRV input must include at least three IBI intervals."""
    response = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 75,
            "ibi_ms": [800, 810],
            "source": "simulated",
            "signal_quality": "good",
        },
        headers={"X-Demo-User": "neurosense-ibi-validation-user"},
    )

    assert response.status_code == 422


def test_haptic_command_rejects_unpaired_device(client):
    """API Test 6g: haptic commands can only target an active paired device."""
    user_id = "neurosense-haptic-unpaired-user"

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers={"X-Demo-User": user_id},
    )
    assert enabled.status_code == 200

    response = client.post(
        "/api/haptic/commands",
        json={
            "device_id": "neurosense-never-paired",
            "duration_ms": 500,
        },
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 404


def test_sensor_latest_returns_the_last_saved_reading(client):
    """GET /api/sensors/latest should return the user's most recent saved reading."""
    headers = {"X-Demo-User": "neurosense-sensor-latest-user"}

    first = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 70,
            "hrv_ms": 45,
            "gsr_raw": 1500,
            "signal_quality": "good",
            "source": "simulated",
        },
        headers=headers,
    )
    second = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 84,
            "hrv_ms": 35,
            "gsr_raw": 1900,
            "signal_quality": "moderate",
            "source": "simulated",
        },
        headers=headers,
    )
    assert first.status_code == 201
    assert second.status_code == 201

    latest = client.get("/api/sensors/latest", headers=headers)
    assert latest.status_code == 200
    body = latest.json()
    assert body["data"] is not None
    assert body["data"]["id"] == second.json()["reading"]["id"]
    assert body["data"]["heart_rate_bpm"] == 84
    assert body["data"]["hrv_ms"] == 35
    assert body["data"]["gsr_raw"] == 1900


def test_sensor_history_returns_saved_records_only_for_current_user(client):
    """GET /api/sensors/history should list saved readings for one user only."""
    user_a = {"X-Demo-User": "neurosense-sensor-history-a"}
    user_b = {"X-Demo-User": "neurosense-sensor-history-b"}

    first = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 71,
            "gsr_raw": 1510,
            "source": "simulated",
            "signal_quality": "good",
        },
        headers=user_a,
    )
    second = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 82,
            "gsr_raw": 1860,
            "source": "simulated",
            "signal_quality": "moderate",
        },
        headers=user_a,
    )
    other_user = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 90,
            "gsr_raw": 2100,
            "source": "simulated",
            "signal_quality": "good",
        },
        headers=user_b,
    )
    assert first.status_code == 201
    assert second.status_code == 201
    assert other_user.status_code == 201

    history_a = client.get(
        "/api/sensors/history?limit=10",
        headers=user_a,
    )
    assert history_a.status_code == 200
    body_a = history_a.json()
    assert body_a["total"] == 2
    returned_ids = {item["id"] for item in body_a["readings"]}
    assert returned_ids == {
        first.json()["reading"]["id"],
        second.json()["reading"]["id"],
    }

    history_b = client.get(
        "/api/sensors/history?limit=10",
        headers=user_b,
    )
    assert history_b.status_code == 200
    body_b = history_b.json()
    assert body_b["total"] == 1
    assert body_b["readings"][0]["id"] == other_user.json()["reading"]["id"]


def test_sensor_history_rejects_limit_above_maximum(client):
    """History pagination must enforce the API maximum limit."""
    response = client.get(
        "/api/sensors/history?limit=501",
        headers={"X-Demo-User": "neurosense-sensor-history-limit"},
    )

    assert response.status_code == 422




def test_demo_authentication_is_disabled_outside_development(client, monkeypatch):
    """API Test 7a: X-Demo-User must not authenticate production requests."""
    monkeypatch.setattr(api, "APP_ENV", "production")

    response = client.get(
        "/api/settings",
        headers={"X-Demo-User": "neurosense-production-user"},
    )

    assert response.status_code == 503
    assert "Firebase authentication" in response.json()["detail"]


def test_firebase_initialization_rejects_web_admin_project_mismatch(monkeypatch):
    """Do not wire browser sign-in to an Admin SDK for a different Firebase project."""
    admin_project_id = "neurosense-admin-project"
    web_project_id = "different-web-project"

    monkeypatch.setattr(
        api,
        "FIREBASE_SERVICE_ACCOUNT_JSON",
        '{"project_id": "neurosense-admin-project"}',
    )
    monkeypatch.setattr(api, "FIREBASE_SERVICE_ACCOUNT_PATH", "")
    monkeypatch.setattr(
        api,
        "FIREBASE_WEB_CONFIG",
        {"projectId": web_project_id},
    )
    monkeypatch.setattr(api, "FIREBASE_APP", None)
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", None)
    monkeypatch.setattr(
        api.credentials,
        "Certificate",
        lambda source: type("FakeCredential", (), {"project_id": admin_project_id})(),
    )

    def no_existing_app():
        raise ValueError("No Firebase app exists.")

    initialize_calls = []
    monkeypatch.setattr(api.firebase_admin, "get_app", no_existing_app)
    monkeypatch.setattr(
        api.firebase_admin,
        "initialize_app",
        lambda credential: initialize_calls.append(credential),
    )

    api.initialize_firebase()

    assert api.FIREBASE_APP is None
    assert api.FIRESTORE_CLIENT is None
    assert initialize_calls == []


def test_firebase_bearer_token_uses_verified_uid(client, monkeypatch):
    """API Test 7b: Firebase Bearer auth maps verified claims to the user ID."""
    fake_firebase_app = object()
    monkeypatch.setattr(api, "FIREBASE_APP", fake_firebase_app)

    def fake_verify_id_token(token, check_revoked, app):
        assert token == "unit-test-firebase-id-token"
        assert check_revoked is True
        assert app is fake_firebase_app
        return {"uid": "firebase-user-from-claims"}

    monkeypatch.setattr(
        api.firebase_auth,
        "verify_id_token",
        fake_verify_id_token,
    )

    response = client.get(
        "/api/settings",
        headers={
            "Authorization": "Bearer unit-test-firebase-id-token",
            "X-Demo-User": "must-not-override-firebase-uid",
        },
    )

    assert response.status_code == 200
    assert response.json()["haptic_enabled"] is False


def test_invalid_firebase_bearer_token_is_rejected(client, monkeypatch):
    """API Test 7c: failed Firebase token verification returns 401."""
    monkeypatch.setattr(api, "FIREBASE_APP", object())

    def reject_token(*args, **kwargs):
        raise ValueError("Invalid test token")

    monkeypatch.setattr(
        api.firebase_auth,
        "verify_id_token",
        reject_token,
    )

    response = client.get(
        "/api/settings",
        headers={"Authorization": "Bearer invalid-unit-test-token"},
    )

    assert response.status_code == 401
    assert "Invalid or expired" in response.json()["detail"]


def test_device_token_is_stored_as_sha256_digest_not_plaintext(client):
    """API Test 7d: device pairing must persist only a token digest."""
    user_id = "neurosense-device-token-storage-user"
    paired = pair_test_device(
        client,
        user_id,
        "neurosense-token-hash-device",
    )
    token = paired["device_token"]

    with api.db_connection() as db:
        row = db.execute(
            "SELECT token_hash FROM devices WHERE device_id = ?",
            ("neurosense-token-hash-device",),
        ).fetchone()

    assert row is not None
    stored_digest = row["token_hash"]
    assert stored_digest != token
    assert len(stored_digest) == 64


def test_firebase_auth_rejects_missing_bearer_token(client, monkeypatch):
    """When Firebase is configured, demo headers must not bypass authentication."""
    monkeypatch.setattr(api, "FIREBASE_APP", object())

    response = client.get(
        "/api/settings",
        headers={"X-Demo-User": "should-not-bypass-firebase"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Firebase Bearer token required."


def test_firebase_auth_accepts_verified_bearer_token(client, monkeypatch):
    """A verified Firebase ID token should resolve the Firebase UID."""
    fake_app = object()
    monkeypatch.setattr(api, "FIREBASE_APP", fake_app)

    def fake_verify(token, check_revoked, app):
        assert token == "unit-test-firebase-token"
        assert check_revoked is True
        assert app is fake_app
        return {"uid": "firebase-test-user-123"}

    monkeypatch.setattr(api.firebase_auth, "verify_id_token", fake_verify)

    response = client.get(
        "/api/settings",
        headers={"Authorization": "Bearer unit-test-firebase-token"},
    )

    assert response.status_code == 200
    assert response.json()["haptic_enabled"] is False


@pytest.mark.parametrize(
    "authorization",
    [
        "unit-test-token-without-scheme",
        "Basic unit-test-token",
        "Bearer",
        "Bearer token extra-part",
    ],
)
def test_firebase_auth_rejects_malformed_authorization_header(
    client,
    monkeypatch,
    authorization,
):
    """Firebase mode only accepts a correctly formatted Bearer header."""
    monkeypatch.setattr(api, "FIREBASE_APP", object())

    response = client.get(
        "/api/settings",
        headers={"Authorization": authorization},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Use Authorization: Bearer <Firebase ID token>."
    )


def test_firebase_auth_rejects_invalid_or_expired_token(client, monkeypatch):
    """Invalid Firebase ID tokens must return 401."""
    monkeypatch.setattr(api, "FIREBASE_APP", object())

    def reject_token(*args, **kwargs):
        raise ValueError("invalid token")

    monkeypatch.setattr(api.firebase_auth, "verify_id_token", reject_token)

    response = client.get(
        "/api/settings",
        headers={"Authorization": "Bearer invalid-firebase-token"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or expired Firebase ID token."


def test_production_mode_fails_closed_without_firebase(client, monkeypatch):
    """Production mode must not silently fall back to development demo auth."""
    monkeypatch.setattr(api, "FIREBASE_APP", None)
    monkeypatch.setattr(api, "APP_ENV", "production")

    response = client.get(
        "/api/settings",
        headers={"X-Demo-User": "production-demo-user"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Firebase authentication is not configured."


def test_stress_api_returns_no_score_when_model_is_unavailable(client, monkeypatch):
    """Stress API must not fabricate a score when there is no loaded model."""
    monkeypatch.setattr(api, "STRESS_MODEL", None)
    user_id = "neurosense-stress-model-missing"
    reading = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 76,
            "hrv_ms": 42,
            "gsr_raw": 1700,
            "signal_quality": "good",
            "source": "wearable",
        },
        headers={"X-Demo-User": user_id},
    )
    assert reading.status_code == 201

    response = client.get(
        "/api/stress/latest",
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "model_not_available"
    assert response.json()["stress_score"] is None


def test_stress_api_requires_baseline_before_prediction(client, monkeypatch):
    """A loaded model cannot infer stress until a personal baseline exists."""
    monkeypatch.setattr(api, "STRESS_MODEL", object())
    user_id = "neurosense-stress-baseline-required"
    reading = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 76,
            "hrv_ms": 42,
            "gsr_raw": 1700,
            "signal_quality": "good",
            "source": "wearable",
        },
        headers={"X-Demo-User": user_id},
    )
    assert reading.status_code == 201

    response = client.get(
        "/api/stress/latest",
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "baseline_required"
    assert response.json()["stress_score"] is None


def test_stress_api_excludes_poor_quality_readings(client, monkeypatch):
    """Poor-quality wearable readings must not be passed to model inference."""
    monkeypatch.setattr(api, "STRESS_MODEL", object())
    user_id = "neurosense-stress-poor-quality"
    reading = client.post(
        "/api/sensors",
        json={
            "heart_rate_bpm": 76,
            "hrv_ms": 42,
            "gsr_raw": 1700,
            "signal_quality": "poor",
            "source": "wearable",
        },
        headers={"X-Demo-User": user_id},
    )
    assert reading.status_code == 201

    response = client.get(
        "/api/stress/latest",
        headers={"X-Demo-User": user_id},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "poor_signal_quality"
    assert response.json()["stress_score"] is None




def test_root_endpoint_reports_neurosense_identity(client):
    """API Test 8a: the root endpoint returns the expected service identity."""
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["project"] == "NeuroSense"
    assert body["version"] == "3.0.0"
    assert body["status"] == "online"


def test_summary_firestore_failure_does_not_commit_window_and_retry_recovers(client, monkeypatch):
    """A failed cloud summary write leaves its window available for the next pass."""
    user_id = "summary-cloud-retry-user"
    old_timestamp = (datetime.now(timezone.utc) - timedelta(hours=4)).isoformat()
    reading = post_wearable_reading(
        client,
        user_id,
        heart_rate_bpm=79,
        hrv_ms=39,
        gsr_raw=1740,
        timestamp=old_timestamp,
    )
    assert reading.status_code == 201

    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")
    first = api.create_due_summaries()
    assert first == 0

    with api.db_connection() as db:
        summaries = db.execute(
            "SELECT COUNT(*) AS total FROM summaries WHERE user_id = ?",
            (user_id,),
        ).fetchone()["total"]
        state = db.execute(
            "SELECT last_period_end FROM monitoring_summary_state WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    assert summaries == 0
    assert state is not None
    assert api.parse_iso(state["last_period_end"]) <= api.parse_iso(old_timestamp)

    writes = []

    def successful_write(path, document_id, payload):
        writes.append((path, document_id, dict(payload)))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", successful_write)
    recovered = api.create_due_summaries()
    assert recovered == 1
    assert writes
    assert writes[0][0] == ("users", user_id, "summaries")

    with api.db_connection() as db:
        summaries = db.execute(
            "SELECT COUNT(*) AS total FROM summaries WHERE user_id = ?",
            (user_id,),
        ).fetchone()["total"]
    assert summaries == 1


def test_three_hour_summary_generation_is_idempotent(client):
    """API Test 8b: the same three-hour summary window is not duplicated."""
    from datetime import datetime, timedelta, timezone

    user_id = "neurosense-summary-idempotency-user"
    timestamp = (
        datetime.now(timezone.utc) - timedelta(hours=7)
    ).isoformat()

    reading = post_wearable_reading(
        client,
        user_id,
        heart_rate_bpm=77,
        hrv_ms=41,
        gsr_raw=1680,
        timestamp=timestamp,
    )
    assert reading.status_code == 201

    first_creation = api.create_due_summaries()
    second_creation = api.create_due_summaries()

    assert first_creation == 1
    assert second_creation == 0

    history = client.get(
        "/api/summaries",
        headers={"X-Demo-User": user_id},
    )
    assert history.status_code == 200
    assert history.json()["total"] == 1


def test_paired_device_cloud_backup_never_stores_plaintext_token(client, monkeypatch):
    """Device ownership is backed up globally and per-user using only a token hash."""
    writes = []
    monkeypatch.setattr(
        api,
        "firestore_write",
        lambda path, document_id, payload: writes.append((path, document_id, dict(payload))) or "synced",
    )
    user_id = "neurosense-cloud-device-user"
    paired = pair_test_device(client, user_id, "neurosense-cloud-backup-device")

    assert paired["cloud_sync"] == {"global": "synced", "user": "synced"}
    assert len(writes) == 2
    assert writes[0][0] == ("devices",)
    assert writes[1][0] == ("users", user_id, "devices")
    stored = writes[0][2]
    assert len(stored["token_hash"]) == 64
    assert "device_token" not in stored
    assert paired["device_token"] not in repr(stored)


def test_cloud_device_records_restore_after_local_database_reset(client, monkeypatch):
    """A user's paired device metadata can be restored from Firestore."""
    user_id = "neurosense-cloud-device-restore-user"
    cloud_device = {
        "device_id": "neurosense-restored-device",
        "user_id": user_id,
        "device_name": "Restored ESP32",
        "token_hash": "a" * 64,
        "created_at": api.iso(),
        "last_seen": None,
        "active": True,
    }
    monkeypatch.setattr(
        api,
        "firestore_read_collection",
        lambda path, **kwargs: [dict(cloud_device)]
        if path == ("users", user_id, "devices") else [],
    )
    response = client.get(
        "/api/devices",
        headers={"X-Demo-User": user_id},
    )
    assert response.status_code == 200
    assert response.json()["devices"][0]["device_id"] == cloud_device["device_id"]
    assert response.json()["devices"][0]["device_name"] == "Restored ESP32"


def test_haptic_queue_is_cancelled_when_user_disables_preference(client):
    """An OFF/ON toggle must not replay a command queued before opt-out."""
    user_id = "neurosense-haptic-opt-out-user"
    device_id = "neurosense-haptic-opt-out-device"
    paired = pair_test_device(client, user_id, device_id)
    headers = {"X-Demo-User": user_id}
    token_headers = {"X-Device-Token": paired["device_token"]}

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=headers,
    )
    assert enabled.status_code == 200

    queued = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 500},
        headers=headers,
    )
    assert queued.status_code == 201
    command_id = queued.json()["command_id"]

    disabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": False},
        headers=headers,
    )
    assert disabled.status_code == 200
    assert disabled.json()["cancelled_commands"] == 1

    state = client.get(
        "/api/haptic/commands/" + command_id,
        headers=headers,
    )
    assert state.status_code == 200
    assert state.json()["status"] == "cancelled"

    # Turning haptics ON again must not resurrect the old cue.
    reenabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=headers,
    )
    assert reenabled.status_code == 200
    polled = client.get(
        "/api/devices/{}/commands".format(device_id),
        headers=token_headers,
    )
    assert polled.status_code == 200
    assert polled.json()["commands"] == []


def test_haptic_opt_out_persists_cloud_off_before_pending_command_read(
    client, monkeypatch
):
    user_id = "neurosense-haptic-read-outage-user"
    operations = []

    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(
        api,
        "firestore_write",
        lambda path, document_id, payload: (
            operations.append(("write", path, document_id, dict(payload))) or "synced"
        ),
    )

    def failed_read(path, **kwargs):
        operations.append(("read", path))
        return [], False

    monkeypatch.setattr(api, "firestore_read_collection_checked", failed_read)

    api.app.dependency_overrides[api.current_user_id] = lambda: user_id
    try:
        response = client.put(
            "/api/settings/haptic",
            json={"haptic_enabled": False},
            headers={"X-Demo-User": user_id},
        )
    finally:
        api.app.dependency_overrides.pop(api.current_user_id, None)

    assert response.status_code == 503
    assert operations[0][0] == "write"
    assert operations[0][1] == ("users", user_id, "settings")
    assert operations[0][2] == "preferences"
    assert operations[0][3]["haptic_enabled"] is False
    assert operations[1] == ("read", ("users", user_id, "haptic_commands"))


def test_haptic_opt_out_returns_503_if_cloud_command_cancellation_fails(
    client, monkeypatch
):
    user_id = "neurosense-haptic-cancel-write-failure-user"
    cloud_command = {
        "command_id": "cloud-pending-haptic-cue",
        "user_id": user_id,
        "device_id": "neurosense-haptic-cancel-device",
        "duration_ms": 500,
        "command_status": "pending",
        "created_at": api.iso(),
        "delivered_at": None,
        "acknowledged_at": None,
    }
    operations = []

    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(
        api,
        "firestore_read_collection_checked",
        lambda path, **kwargs: (
            [dict(cloud_command)] if path == ("users", user_id, "haptic_commands") else [],
            True,
        ),
    )

    def flaky_write(path, document_id, payload):
        operations.append((path, document_id, dict(payload)))
        if path == ("users", user_id, "haptic_commands"):
            return "failed"
        return "synced"

    monkeypatch.setattr(api, "firestore_write", flaky_write)

    api.app.dependency_overrides[api.current_user_id] = lambda: user_id
    try:
        response = client.put(
            "/api/settings/haptic",
            json={"haptic_enabled": False},
            headers={"X-Demo-User": user_id},
        )
    finally:
        api.app.dependency_overrides.pop(api.current_user_id, None)

    assert response.status_code == 503
    assert operations[0][0] == ("users", user_id, "settings")
    assert operations[0][2]["haptic_enabled"] is False
    assert operations[1][0] == ("users", user_id, "haptic_commands")
    assert operations[1][2]["command_status"] == "cancelled"


def test_haptic_opt_out_cancels_cloud_only_commands_after_sqlite_reset(client, monkeypatch):
    """A cloud-pending cue is cancelled even when its local SQLite row is gone."""
    user_id = "neurosense-haptic-cloud-opt-out-user"
    device_id = "neurosense-haptic-cloud-opt-out-device"
    paired = pair_test_device(client, user_id, device_id)
    user_headers = {"X-Demo-User": user_id}
    token_headers = {"X-Device-Token": paired["device_token"]}

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=user_headers,
    )
    assert enabled.status_code == 200
    queued = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 600},
        headers=user_headers,
    )
    assert queued.status_code == 201
    command_id = queued.json()["command_id"]

    cloud_command = {
        "command_id": command_id,
        "user_id": user_id,
        "device_id": device_id,
        "duration_ms": 600,
        "command_status": "pending",
        "created_at": api.iso(),
        "delivered_at": None,
        "acknowledged_at": None,
    }
    with api.db_connection() as db:
        db.execute("DELETE FROM haptic_commands WHERE command_id = ?", (command_id,))

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(
        api,
        "firestore_read_collection_checked",
        lambda path, **kwargs: (
            [dict(cloud_command)] if path == ("users", user_id, "haptic_commands") else [],
            True,
        ),
    )

    def successful_write(path, document_id, payload):
        if path == ("users", user_id, "haptic_commands") and document_id == command_id:
            cloud_command.update(dict(payload))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", successful_write)
    disabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": False},
        headers=user_headers,
    )
    assert disabled.status_code == 200
    assert disabled.json()["cancelled_commands"] == 1
    assert cloud_command["command_status"] == "cancelled"

    client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=user_headers,
    )
    polled = client.get(
        "/api/devices/{}/commands".format(device_id),
        headers=token_headers,
    )
    assert polled.status_code == 200
    assert polled.json()["commands"] == []


def test_model_features_preserve_missing_sensor_values_for_imputation():
    """Unavailable optional sensor channels must not become fake zero values."""
    reading = {
        "heart_rate_bpm": 78.0,
        "hrv_ms": None,
        "gsr_raw": None,
        "skin_temperature_c": None,
    }
    baseline = {
        "heart_rate_bpm": 72.0,
        "hrv_ms": None,
        "gsr_raw": None,
        "skin_temperature_c": None,
    }

    features = api.build_model_features(reading, baseline)

    assert features["heart_rate_bpm"] == 78.0
    assert features["heart_rate_delta"] == 6.0
    assert api.np.isnan(features["hrv_ms"])
    assert api.np.isnan(features["gsr_raw"])
    assert api.np.isnan(features["skin_temperature_c"])
    assert api.np.isnan(features["hrv_delta"])
    assert api.np.isnan(features["gsr_delta"])
    assert api.np.isnan(features["skin_temperature_delta"])


def test_model_features_preserve_valid_zero_measurement_and_exclude_raw_gsr():
    """HRV zero is valid, but uncalibrated ADC counts must not enter the model."""
    features = api.build_model_features(
        {
            "heart_rate_bpm": 72.0,
            "hrv_ms": 0.0,
            "gsr_raw": 0,
            "skin_temperature_c": None,
        },
        {
            "heart_rate_bpm": 72.0,
            "hrv_ms": 10.0,
            "gsr_raw": 100,
            "skin_temperature_c": None,
        },
    )

    assert features["hrv_ms"] == 0.0
    assert features["hrv_delta"] == -10.0
    assert api.np.isnan(features["gsr_raw"])
    assert api.np.isnan(features["gsr_delta"])
    assert api.np.isnan(features["skin_temperature_c"])


def test_model_features_exclude_unscaled_esp32_gsr_adc_counts():
    """0-4095 ADC counts are not WESAD EDA microsiemens."""
    features = api.build_model_features(
        {
            "heart_rate_bpm": 82.0,
            "hrv_ms": 38.0,
            "gsr_raw": 2300,
            "skin_temperature_c": 33.2,
        },
        {
            "heart_rate_bpm": 70.0,
            "hrv_ms": 45.0,
            "gsr_raw": 1500,
            "skin_temperature_c": 33.0,
        },
    )

    assert features["heart_rate_bpm"] == 82.0
    assert features["heart_rate_delta"] == 12.0
    assert api.np.isnan(features["gsr_raw"])
    assert api.np.isnan(features["gsr_delta"])


def test_haptic_command_status_reports_pending_delivered_and_acknowledged(client):
    """A user can inspect only their own haptic command lifecycle."""
    user_id = "neurosense-haptic-status-user"
    other_user = "neurosense-haptic-status-other"
    device_id = "neurosense-haptic-status-device"
    paired = pair_test_device(client, user_id, device_id)
    user_headers = {"X-Demo-User": user_id}

    client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=user_headers,
    )
    created = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 1000},
        headers=user_headers,
    )
    assert created.status_code == 201
    command_id = created.json()["command_id"]

    own_pending = client.get(
        "/api/haptic/commands/" + command_id,
        headers=user_headers,
    )
    assert own_pending.status_code == 200
    assert own_pending.json()["status"] == "pending"

    other_access = client.get(
        "/api/haptic/commands/" + command_id,
        headers={"X-Demo-User": other_user},
    )
    assert other_access.status_code == 404

    polled = client.get(
        "/api/devices/" + device_id + "/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled.status_code == 200
    assert len(polled.json()["commands"]) == 1

    delivered = client.get(
        "/api/haptic/commands/" + command_id,
        headers=user_headers,
    )
    assert delivered.status_code == 200
    assert delivered.json()["status"] == "delivered"

    ack = client.post(
        "/api/devices/" + device_id + "/commands/" + command_id + "/ack",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert ack.status_code == 200

    acknowledged = client.get(
        "/api/haptic/commands/" + command_id,
        headers=user_headers,
    )
    assert acknowledged.status_code == 200
    assert acknowledged.json()["status"] == "acknowledged"


def test_haptic_command_older_than_sixty_seconds_is_not_delivered(client):
    """Stale queued haptic commands expire rather than firing much later."""
    user_id = "neurosense-haptic-expiry-user"
    device_id = "neurosense-haptic-expiry-device"
    paired = pair_test_device(client, user_id, device_id)
    headers = {"X-Demo-User": user_id}
    client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=headers,
    )
    created = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 1000},
        headers=headers,
    )
    command_id = created.json()["command_id"]

    with api.db_connection() as db:
        db.execute(
            "UPDATE haptic_commands SET created_at = ? WHERE command_id = ?",
            ("2000-01-01T00:00:00+00:00", command_id),
        )

    polled = client.get(
        "/api/devices/" + device_id + "/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled.status_code == 200
    assert polled.json()["commands"] == []

    status = client.get(
        "/api/haptic/commands/" + command_id,
        headers=headers,
    )
    assert status.status_code == 200
    assert status.json()["status"] == "expired"

def test_pending_haptic_command_restores_from_firestore_after_sqlite_reset(client, monkeypatch):
    """A queued command is restored from cloud backup after an ephemeral DB reset."""
    user_id = "neurosense-haptic-cloud-restore-user"
    device_id = "neurosense-haptic-cloud-restore-device"
    paired = pair_test_device(client, user_id, device_id)
    headers = {"X-Demo-User": user_id}

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers=headers,
    )
    assert enabled.status_code == 200

    queued = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 700},
        headers=headers,
    )
    assert queued.status_code == 201
    command_id = queued.json()["command_id"]

    with api.db_connection() as db:
        command_row = db.execute(
            "SELECT * FROM haptic_commands WHERE command_id = ?",
            (command_id,),
        ).fetchone()
        cloud_command = dict(command_row)
        db.execute(
            "DELETE FROM haptic_commands WHERE command_id = ?",
            (command_id,),
        )

    monkeypatch.setattr(
        api,
        "firestore_read_collection",
        lambda path, **kwargs: [dict(cloud_command)]
        if path == ("users", user_id, "haptic_commands") else [],
    )
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "synced")

    polled = client.get(
        "/api/devices/{}/commands".format(device_id),
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled.status_code == 200
    assert polled.json()["commands"] == [
        {
            "command_id": command_id,
            "duration_ms": 700,
            "created_at": cloud_command["created_at"],
        }
    ]

    status = client.get(
        "/api/haptic/commands/" + command_id,
        headers=headers,
    )
    assert status.status_code == 200
    assert status.json()["status"] == "delivered"


def test_monitoring_interval_preferences_support_units_and_are_per_user(client):
    """Monitoring interval accepts seconds/minutes/hours and stays account-specific."""
    user_a = {"X-Demo-User": "neurosense-monitor-interval-a"}
    user_b = {"X-Demo-User": "neurosense-monitor-interval-b"}

    initial = client.get("/api/settings", headers=user_a)
    assert initial.status_code == 200
    assert initial.json()["monitoring_interval_seconds"] == 600
    assert initial.json()["monitoring_interval_value"] == 10
    assert initial.json()["monitoring_interval_unit"] == "minutes"

    saved_seconds = client.put(
        "/api/settings/monitoring-interval",
        json={"interval_value": 30, "interval_unit": "seconds"},
        headers=user_a,
    )
    assert saved_seconds.status_code == 200
    assert saved_seconds.json()["monitoring_interval_seconds"] == 30

    saved_hours = client.put(
        "/api/settings/monitoring-interval",
        json={"interval_value": 2, "interval_unit": "hours"},
        headers=user_a,
    )
    assert saved_hours.status_code == 200
    assert saved_hours.json()["monitoring_interval_seconds"] == 7200

    fetched_a = client.get("/api/settings", headers=user_a)
    fetched_b = client.get("/api/settings", headers=user_b)
    assert fetched_a.json()["monitoring_interval_value"] == 2
    assert fetched_a.json()["monitoring_interval_unit"] == "hours"
    assert fetched_b.json()["monitoring_interval_seconds"] == 600

    too_short = client.put(
        "/api/settings/monitoring-interval",
        json={"interval_value": 2, "interval_unit": "seconds"},
        headers=user_a,
    )
    assert too_short.status_code == 422


def test_public_config_exposes_telegram_readiness_without_fcm(client, monkeypatch):
    """Telegram is the only contact-alert channel exposed by NeuroSense."""
    monkeypatch.setattr(api, "TELEGRAM_BOT_TOKEN", "test-telegram-token")
    monkeypatch.setattr(api, "TELEGRAM_BOT_USERNAME", "NeuroSense_Wellness_Alert_Bot")
    response = client.get("/api/public-config")

    assert response.status_code == 200
    body = response.json()
    assert body["telegram_alerts_configured"] is True
    assert body["telegram_bot_username"] == "NeuroSense_Wellness_Alert_Bot"
    assert "firebase_push_configured" not in body
    assert "firebase_vapid_key" not in body
    assert "FIREBASE_SERVICE_ACCOUNT_JSON" not in response.text
    assert "private_key" not in response.text

    # The legacy Firebase Web Push interface and transport are not registered.
    assert not hasattr(api, "firebase_push_configured")
    assert not hasattr(api, "maybe_send_emergency_push_alert")
    assert not any(
        route.path.startswith("/api/emergency-contacts")
        for route in api.app.routes
    )
    assert not any(route.path == "/firebase-messaging-sw.js" for route in api.app.routes)
    with api.db_connection() as db:
        legacy_tables = db.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'emergency_push_%'"
        ).fetchall()
    assert legacy_tables == []


def configure_test_telegram(monkeypatch):
    monkeypatch.setattr(api, "TELEGRAM_BOT_TOKEN", "test-telegram-bot-token")
    monkeypatch.setattr(api, "TELEGRAM_BOT_USERNAME", "NeuroSense_Wellness_Alert_Bot")
    monkeypatch.setattr(api, "NEUROSENSE_PUBLIC_URL", "https://neurosense-test.onrender.com")


def create_test_telegram_invite(client, user_id, contact_name="Parent"):
    client.app.dependency_overrides[api.current_user_id] = lambda: user_id
    response = client.post(
        "/api/telegram-contacts/invites",
        json={"contact_name": contact_name},
        headers={"X-Demo-User": user_id},
    )
    assert response.status_code == 200
    return response.json()


def start_test_telegram_contact(client, invite_token, chat_id=123456, username="mubeen"):
    return client.post(
        "/api/telegram/webhook",
        headers={"X-Telegram-Bot-Api-Secret-Token": api.telegram_webhook_secret()},
        json={
            "update_id": 1,
            "message": {
                "message_id": 1,
                "from": {"id": chat_id, "is_bot": False, "first_name": "Mubeen", "username": username},
                "chat": {"id": chat_id, "type": "private", "first_name": "Mubeen"},
                "date": 1,
                "text": "/start " + invite_token,
            },
        },
    )


def test_telegram_invite_creates_deep_link_and_webhook_registers_chat_id(client, monkeypatch):
    configure_test_telegram(monkeypatch)
    sent = []
    monkeypatch.setattr(
        api,
        "telegram_api_call",
        lambda method, payload: (sent.append((method, payload)) or {"ok": True, "result": True}),
    )
    user_id = "neurosense-telegram-register"
    invite = create_test_telegram_invite(client, user_id, "Mubeen")

    assert invite["invite_url"].startswith("https://t.me/NeuroSense_Wellness_Alert_Bot?start=")
    assert len(invite["invite_url"].split("start=", 1)[1]) <= 64

    response = start_test_telegram_contact(client, invite["invite_url"].split("start=", 1)[1])
    assert response.status_code == 200
    assert response.json() == {"ok": True}

    listed = client.get(
        "/api/telegram-contacts",
        headers={"X-Demo-User": user_id},
    )
    assert listed.status_code == 200
    contact = listed.json()["contacts"][0]
    assert contact["contact_name"] == "Mubeen"
    assert contact["status"] == "connected"
    assert contact["username"] == "mubeen"
    assert sent[-1][0] == "sendMessage"
    assert "Connected to NeuroSense alerts" in sent[-1][1]["text"]


def test_telegram_webhook_rejects_requests_without_valid_secret(client, monkeypatch):
    configure_test_telegram(monkeypatch)
    response = client.post(
        "/api/telegram/webhook",
        json={"message": {"chat": {"id": 111, "type": "private"}, "text": "/start"}},
    )
    assert response.status_code == 401


def test_telegram_test_endpoint_sends_to_all_registered_contacts(client, monkeypatch):
    configure_test_telegram(monkeypatch)
    sent = []
    monkeypatch.setattr(
        api,
        "telegram_api_call",
        lambda method, payload: (sent.append((method, payload)) or {"ok": True, "result": True}),
    )
    user_id = "neurosense-telegram-test-send"
    invite_a = create_test_telegram_invite(client, user_id, "Parent")
    invite_b = create_test_telegram_invite(client, user_id, "Partner")
    assert start_test_telegram_contact(client, invite_a["invite_url"].split("start=", 1)[1], 222001).status_code == 200
    assert start_test_telegram_contact(client, invite_b["invite_url"].split("start=", 1)[1], 222002, "partner").status_code == 200

    response = client.post(
        "/api/telegram-contacts/test",
        headers={"X-Demo-User": user_id},
    )
    assert response.status_code == 200
    assert response.json() == {"success": True, "status": "sent", "recipient_count": 2}
    alert_messages = [payload for method, payload in sent if method == "sendMessage" and payload["text"].startswith("NeuroSense test alert")]
    assert len(alert_messages) == 2


def test_telegram_test_endpoint_requires_an_opted_in_chat(client, monkeypatch):
    configure_test_telegram(monkeypatch)
    user_id = "neurosense-telegram-no-recipient"
    client.app.dependency_overrides[api.current_user_id] = lambda: user_id
    response = client.post("/api/telegram-contacts/test", headers={"X-Demo-User": user_id})
    assert response.status_code == 409
    assert "No Telegram contact" in response.json()["detail"]


def test_telegram_alert_cooldown_reservation_is_transactional_and_idempotent(monkeypatch):
    """Concurrent alert attempts must observe one durable six-hour reservation."""
    from datetime import datetime, timezone

    user_id = "neurosense-telegram-transaction-user"

    class FakeSnapshot:
        def __init__(self, payload):
            self.exists = payload is not None
            self._payload = dict(payload or {})

        def to_dict(self):
            return dict(self._payload)

    class FakeTransaction:
        def __init__(self):
            self.reads = 0
            self.writes = 0

        def set(self, reference, payload):
            self.writes += 1
            reference.payload = dict(payload)

    class FakeDocument:
        def __init__(self):
            self.payload = None
            self.read_transactions = []

        def get(self, transaction=None):
            self.read_transactions.append(transaction)
            return FakeSnapshot(self.payload)

    class FakeCollection:
        def __init__(self, document):
            self._document = document

        def document(self, document_id):
            assert document_id == "current"
            return self._document

    class FakeFirestore:
        def __init__(self):
            self.reference = FakeDocument()
            self.transactions = []

        def transaction(self):
            transaction = FakeTransaction()
            self.transactions.append(transaction)
            return transaction

    fake_firestore = FakeFirestore()
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", fake_firestore)
    monkeypatch.setattr(
        api,
        "telegram_user_collection",
        lambda owner, name: (
            FakeCollection(fake_firestore.reference)
            if owner == user_id and name == "telegram_emergency_alert_state"
            else (_ for _ in ()).throw(AssertionError("Unexpected Firestore path"))
        ),
    )
    monkeypatch.setattr(api.firestore, "transactional", lambda function: function)

    now = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
    first_status, first_state = api.reserve_telegram_alert_cooldown(user_id, now)

    assert first_status == "reserved"
    assert first_state["user_id"] == user_id
    assert first_state["last_attempt_status"] == "pending"
    assert fake_firestore.reference.read_transactions[0] is fake_firestore.transactions[0]
    assert fake_firestore.transactions[0].writes == 1

    second_status, second_state = api.reserve_telegram_alert_cooldown(user_id, now)

    assert second_status == "cooldown"
    assert second_state["last_attempt_id"] == first_state["last_attempt_id"]
    assert len(fake_firestore.reference.read_transactions) == 2
    assert fake_firestore.transactions[1].writes == 0


def test_telegram_webhook_registration_uses_secret_and_expected_route(monkeypatch):
    configure_test_telegram(monkeypatch)
    calls = []

    def fake_api_call(method, payload):
        calls.append((method, dict(payload)))
        return {"ok": True, "result": True}

    monkeypatch.setattr(api, "telegram_api_call", fake_api_call)

    assert api.configure_telegram_webhook() is True
    assert len(calls) == 1
    method, payload = calls[0]
    assert method == "setWebhook"
    assert payload["url"] == "https://neurosense-test.onrender.com/api/telegram/webhook"
    assert payload["secret_token"] == api.telegram_webhook_secret()
    assert payload["allowed_updates"] == ["message"]
    assert payload["drop_pending_updates"] is False


def test_telegram_emergency_alert_requires_three_events_and_respects_cooldown(client, monkeypatch):
    """Only three distinct high-stress events trigger one alert per cooldown."""
    from datetime import timedelta

    configure_test_telegram(monkeypatch)
    user_id = "neurosense-telegram-alert-threshold"
    sent = []
    monkeypatch.setattr(
        api,
        "send_user_telegram_alert",
        lambda owner, title, body: (
            sent.append((owner, title, body)) or ("sent", 1)
        ),
    )

    now = api.utc_now()
    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO telegram_emergency_invites (
                invite_id, user_id, contact_name, token_hash,
                created_at, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "telegram-alert-threshold-invite",
                user_id,
                "Parent",
                "b" * 64,
                api.iso(now),
                api.iso(now + timedelta(days=1)),
            ),
        )
        db.execute(
            """
            INSERT INTO telegram_emergency_contacts (
                contact_id, invite_id, user_id, chat_id,
                created_at, last_seen_at, active
            ) VALUES (?, ?, ?, ?, ?, ?, 1)
            """,
            (
                "telegram-alert-threshold-contact",
                "telegram-alert-threshold-invite",
                user_id,
                "440099",
                api.iso(now),
                api.iso(now),
            ),
        )
        for index in range(2):
            reading_id = f"telegram-alert-reading-{index}"
            occurred_at = api.iso(now - timedelta(seconds=30 * index))
            db.execute(
                """
                INSERT INTO sensor_readings (
                    id, user_id, device_id, timestamp, received_at,
                    signal_quality, source
                ) VALUES (?, ?, ?, ?, ?, 'good', 'wearable')
                """,
                (reading_id, user_id, "telegram-alert-device", occurred_at, occurred_at),
            )
            db.execute(
                """
                INSERT INTO high_stress_events (
                    event_id, user_id, reading_id, stress_probability, occurred_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (f"telegram-alert-event-{index}", user_id, reading_id, 0.95, occurred_at),
            )

    assert api.maybe_send_emergency_telegram_alert(user_id, 0.99) == "awaiting_repeated_readings"
    assert sent == []

    reading_id = "telegram-alert-reading-2"
    occurred_at = api.iso(now - timedelta(seconds=60))
    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO sensor_readings (
                id, user_id, device_id, timestamp, received_at,
                signal_quality, source
            ) VALUES (?, ?, ?, ?, ?, 'good', 'wearable')
            """,
            (reading_id, user_id, "telegram-alert-device", occurred_at, occurred_at),
        )
        db.execute(
            """
            INSERT INTO high_stress_events (
                event_id, user_id, reading_id, stress_probability, occurred_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            ("telegram-alert-event-2", user_id, reading_id, 0.97, occurred_at),
        )

    assert api.maybe_send_emergency_telegram_alert(user_id, 0.99) == "sent"
    assert len(sent) == 1
    assert sent[0][0] == user_id
    assert api.maybe_send_emergency_telegram_alert(user_id, 0.99) == "cooldown"
    assert len(sent) == 1


def test_telegram_contact_limit_does_not_consume_invitation_or_claim_chat(monkeypatch):
    """A full contact list must not burn a one-use invite before acceptance."""
    user_id = "neurosense-telegram-contact-limit-user"
    invite_id = "neurosense-telegram-contact-limit-invite"
    token = "contact-limit-test-token"
    sent = []
    claim_calls = []

    class Snapshot:
        def __init__(self, payload):
            self.exists = payload is not None
            self.payload = dict(payload or {})

        def to_dict(self):
            return dict(self.payload)

    class Document:
        def __init__(self, payload):
            self.payload = payload

        def get(self):
            return Snapshot(self.payload)

    class Collection:
        def __init__(self, kind):
            self.kind = kind

        def document(self, document_id):
            if self.kind == "invites":
                assert document_id == invite_id
                return Document({
                    "invite_id": invite_id,
                    "user_id": user_id,
                    "contact_name": "Parent",
                    "expires_at": api.iso(api.utc_now() + api.timedelta(days=1)),
                    "revoked_at": None,
                })
            assert self.kind == "contacts"
            return Document(None)

        def stream(self):
            return [
                Snapshot({"active": True, "user_id": user_id})
                for _ in range(api.TELEGRAM_MAX_CONTACTS)
            ]

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "TELEGRAM_BOT_TOKEN", "test-bot-token")
    monkeypatch.setattr(api, "telegram_webhook_secret", lambda: "test-secret")
    monkeypatch.setattr(
        api,
        "telegram_global_document",
        lambda name, document_id: (
            Document({"user_id": user_id, "invite_id": invite_id})
            if name == "telegram_invite_tokens" and document_id == api.token_digest(token)
            else (_ for _ in ()).throw(AssertionError("No chat-link claim should happen"))
        ),
    )
    monkeypatch.setattr(
        api,
        "telegram_user_collection",
        lambda owner, name: (
            Collection("invites")
            if owner == user_id and name == "telegram_emergency_invites"
            else Collection("contacts")
            if owner == user_id and name == "telegram_emergency_contacts"
            else (_ for _ in ()).throw(AssertionError("Unexpected Telegram collection"))
        ),
    )
    monkeypatch.setattr(
        api,
        "telegram_firestore_documents",
        lambda _collection: [
            {"active": True, "user_id": user_id}
            for _ in range(api.TELEGRAM_MAX_CONTACTS)
        ],
    )
    monkeypatch.setattr(
        api,
        "claim_telegram_invite_for_chat",
        lambda *args, **kwargs: (claim_calls.append((args, kwargs)) or "claimed"),
    )
    monkeypatch.setattr(
        api,
        "send_telegram_message",
        lambda chat_id, text: sent.append((chat_id, text)),
    )

    response = api.telegram_webhook(
        {
            "message": {
                "chat": {"type": "private", "id": 440003},
                "from": {"id": 440003, "username": "newcontact", "first_name": "New"},
                "text": "/start " + token,
            }
        },
        "test-secret",
    )

    assert response == {"ok": True}
    assert claim_calls == []
    assert "contact limit" in sent[-1][1].lower()


def test_telegram_invitation_is_bound_to_one_chat_and_same_chat_retry_is_safe(client, monkeypatch):
    """One invite cannot silently fan out alerts to multiple Telegram accounts."""
    configure_test_telegram(monkeypatch)
    sent = []
    monkeypatch.setattr(
        api,
        "telegram_api_call",
        lambda method, payload: (sent.append((method, payload)) or {"ok": True, "result": True}),
    )
    user_id = "neurosense-telegram-single-use-invite"
    invite = create_test_telegram_invite(client, user_id, "Parent")
    token = invite["invite_url"].split("start=", 1)[1]

    first = start_test_telegram_contact(client, token, 440001, "parent")
    assert first.status_code == 200

    same_chat_retry = start_test_telegram_contact(client, token, 440001, "parent")
    assert same_chat_retry.status_code == 200

    second_chat = start_test_telegram_contact(client, token, 440002, "otherperson")
    assert second_chat.status_code == 200
    assert "already been connected to another Telegram account" in sent[-1][1]["text"]

    listed = client.get(
        "/api/telegram-contacts",
        headers={"X-Demo-User": user_id},
    )
    assert listed.status_code == 200
    assert len(listed.json()["contacts"]) == 1
    assert listed.json()["contacts"][0]["status"] == "connected"


def test_firestore_telegram_invite_claim_atomically_owns_both_invite_chat_and_contact(monkeypatch):
    """Invite, private chat link and active contact are one atomic claim."""
    from datetime import datetime, timedelta, timezone

    owner_a = "neurosense-telegram-firestore-invite-owner-a"
    owner_b = "neurosense-telegram-firestore-invite-owner-b"
    invite_a = "telegram-invite-claim-a"
    invite_b = "telegram-invite-claim-b"
    now = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
    chat_id = "440001"
    chat_document_id = api.telegram_chat_document_id(chat_id)

    class FakeSnapshot:
        def __init__(self, payload):
            self.exists = payload is not None
            self.payload = dict(payload or {})

        def to_dict(self):
            return dict(self.payload)

    class FakeTransaction:
        def __init__(self):
            self.writes = 0
            self.reads = 0

        def set(self, reference, payload, merge=False):
            self.writes += 1
            if merge:
                reference.payload.update(dict(payload))
            else:
                reference.payload = dict(payload)

    class FakeDocument:
        def __init__(self, payload=None):
            self.payload = dict(payload or {})

        def get(self, transaction=None):
            assert transaction is not None
            transaction.reads += 1
            return FakeSnapshot(self.payload)

    class FakeCollection:
        def __init__(self, owner, collection_name):
            self.owner = owner
            self.collection_name = collection_name

        def document(self, document_id):
            if self.collection_name == "telegram_emergency_invites":
                return fake.invites[(self.owner, document_id)]
            assert self.collection_name == "telegram_emergency_contacts"
            return fake.contacts.setdefault(
                (self.owner, document_id),
                FakeDocument(),
            )

    class FakeFirestore:
        def __init__(self):
            expires_at = api.iso(now + timedelta(days=1))
            self.invites = {
                (owner_a, invite_a): FakeDocument({
                    "invite_id": invite_a,
                    "user_id": owner_a,
                    "expires_at": expires_at,
                    "revoked_at": None,
                }),
                (owner_b, invite_b): FakeDocument({
                    "invite_id": invite_b,
                    "user_id": owner_b,
                    "expires_at": expires_at,
                    "revoked_at": None,
                }),
            }
            self.chat_links = {}
            self.contacts = {}
            self.transactions = []

        def transaction(self):
            transaction = FakeTransaction()
            self.transactions.append(transaction)
            return transaction

    fake = FakeFirestore()
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", fake)
    monkeypatch.setattr(api.firestore, "transactional", lambda function: function)
    monkeypatch.setattr(
        api,
        "telegram_user_collection",
        lambda owner, name: FakeCollection(owner, name),
    )
    monkeypatch.setattr(
        api,
        "telegram_global_document",
        lambda name, document_id: (
            fake.chat_links.setdefault(document_id, FakeDocument())
            if name == "telegram_chat_links"
            else (_ for _ in ()).throw(AssertionError("Unexpected global Firestore document"))
        ),
    )

    first = api.claim_telegram_invite_for_chat(owner_a, invite_a, chat_id, now)
    same_chat_retry = api.claim_telegram_invite_for_chat(owner_a, invite_a, chat_id, now)
    second_chat = api.claim_telegram_invite_for_chat(owner_a, invite_a, "440002", now)
    second_invite_same_chat = api.claim_telegram_invite_for_chat(owner_b, invite_b, chat_id, now)

    assert first == "claimed"
    assert same_chat_retry == "claimed"
    assert second_chat == "already_connected"
    assert second_invite_same_chat == "chat_already_linked"
    assert fake.invites[(owner_a, invite_a)].payload["connected_chat_id"] == chat_id
    assert fake.invites[(owner_b, invite_b)].payload.get("connected_chat_id") is None
    assert fake.chat_links[chat_document_id].payload["user_id"] == owner_a
    assert fake.chat_links[chat_document_id].payload["invite_id"] == invite_a
    assert fake.contacts[(owner_a, chat_document_id)].payload["active"] is True
    assert fake.contacts[(owner_a, chat_document_id)].payload["user_id"] == owner_a
    assert [tx.writes for tx in fake.transactions] == [3, 2, 0, 0]
    assert all(tx.reads == 3 for tx in fake.transactions)



def test_telegram_stop_command_disables_contact(client, monkeypatch):
    configure_test_telegram(monkeypatch)
    monkeypatch.setattr(api, "telegram_api_call", lambda method, payload: {"ok": True, "result": True})
    user_id = "neurosense-telegram-stop"
    invite = create_test_telegram_invite(client, user_id, "Parent")
    token = invite["invite_url"].split("start=", 1)[1]
    assert start_test_telegram_contact(client, token, 333001).status_code == 200

    stopped = client.post(
        "/api/telegram/webhook",
        headers={"X-Telegram-Bot-Api-Secret-Token": api.telegram_webhook_secret()},
        json={"message": {"chat": {"id": 333001, "type": "private"}, "text": "/stop"}},
    )
    assert stopped.status_code == 200
    listed = client.get("/api/telegram-contacts", headers={"X-Demo-User": user_id})
    assert listed.json()["contacts"][0]["status"] == "stopped"



def test_face_valence_webcam_inference_requires_explicit_opt_in(client, monkeypatch):
    monkeypatch.setattr(api, "FACE_VALENCE_WEBCAM_EXPERIMENT_ENABLED", False)
    client.app.dependency_overrides[api.current_user_id] = lambda: "test-google-uid"

    response = client.post(
        "/api/face/valence/predict",
        files={"video": ("test.webm", b"not-used", "video/webm")},
    )

    assert response.status_code == 503
    assert "stimulus-locked video-phase windows" in response.json()["detail"]
    assert "new-user validation" in response.json()["detail"]


def seed_personal_haptic_deviation(user_id, device_id):
    """Seed a personal baseline and three sustained, high-quality HR/HRV readings."""
    now = api.utc_now()
    with api.db_connection() as db:
        db.execute(
            """
            INSERT INTO baselines (
                user_id, calibrated_at, sample_count,
                heart_rate_bpm, hrv_ms, gsr_raw, skin_temperature_c
            ) VALUES (?, ?, 20, 70, 50, NULL, NULL)
            """,
            (user_id, api.iso(now - timedelta(minutes=5))),
        )
        for offset in (120, 60, 0):
            timestamp = api.iso(now - timedelta(seconds=offset))
            db.execute(
                """
                INSERT INTO sensor_readings (
                    id, user_id, device_id, timestamp, received_at,
                    heart_rate_bpm, hrv_ms, gsr_raw, skin_temperature_c,
                    signal_quality, source, ibi_ms_json
                ) VALUES (?, ?, ?, ?, ?, 90, 35, NULL, NULL, 'good', 'wearable', NULL)
                """,
                (f"reading-{user_id}-{offset}", user_id, device_id, timestamp, timestamp),
            )


def test_personal_haptic_nudge_requires_opt_in_and_sustained_personal_deviation(client, monkeypatch):
    user_id = "neurosense-personal-haptic-user"
    device_id = "neurosense-personal-haptic-device"
    paired = pair_test_device(client, user_id, device_id)
    headers = {"X-Demo-User": user_id}
    enabled = client.put("/api/settings/haptic", json={"haptic_enabled": True}, headers=headers)
    assert enabled.status_code == 200

    seed_personal_haptic_deviation(user_id, device_id)
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "synced")
    result = api.maybe_queue_personal_haptic_nudge(
        user_id, device_id,
        {"source": "wearable", "signal_quality": "good"},
    )
    assert result["queued"] is True
    assert result["duration_ms"] == 300

    # The just-created command starts the 15-minute cooldown.
    second = api.maybe_queue_personal_haptic_nudge(
        user_id, device_id,
        {"source": "wearable", "signal_quality": "good"},
    )
    assert second == {"queued": False, "reason": "cooldown"}

    polled = client.get(
        f"/api/devices/{device_id}/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled.status_code == 200
    assert len(polled.json()["commands"]) == 1
    assert polled.json()["commands"][0]["duration_ms"] == 300


def test_personal_haptic_nudge_rejects_poor_quality_and_haptic_opt_out(client, monkeypatch):
    user_id = "neurosense-personal-haptic-optout"
    monkeypatch.setattr(api, "get_settings", lambda _user: {"haptic_enabled": False})
    poor = api.maybe_queue_personal_haptic_nudge(
        user_id, "not-used",
        {"source": "wearable", "signal_quality": "poor"},
    )
    assert poor == {"queued": False, "reason": "signal_quality"}

    opted_out = api.maybe_queue_personal_haptic_nudge(
        user_id, "not-used",
        {"source": "wearable", "signal_quality": "good"},
    )
    assert opted_out == {"queued": False, "reason": "haptic_opt_out"}




def test_device_motion_telemetry_is_validated_and_persisted_without_ppg(client):
    """MPU6050 samples remain useful telemetry even when no pulse estimate is available."""
    user_id = "neurosense-mpu6050-telemetry-user"
    device_id = "neurosense-mpu6050-telemetry-device"
    paired = pair_test_device(client, user_id, device_id)
    path = f"/api/devices/{device_id}/readings"
    token_headers = {"X-Device-Token": paired["device_token"]}

    payload = {
        "accel_x_g": 0.125,
        "accel_y_g": -0.25,
        "accel_z_g": 0.9844,
        "gyro_x_dps": 1.5,
        "gyro_y_dps": -2.25,
        "gyro_z_dps": 0.0,
        "signal_quality": "poor",
        "source": "wearable",
    }

    response = client.post(path, json=payload, headers=token_headers)

    assert response.status_code == 201
    reading = response.json()["reading"]
    assert reading["heart_rate_bpm"] is None
    assert reading["hrv_ms"] is None
    assert reading["ibi_features"] is None
    for axis, value in payload.items():
        if axis in {
            "accel_x_g", "accel_y_g", "accel_z_g",
            "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
        }:
            assert reading[axis] == value

    latest = client.get(
        "/api/sensors/latest",
        headers={"X-Demo-User": user_id},
    )
    assert latest.status_code == 200
    latest_reading = latest.json()["data"]
    assert latest_reading["accel_x_g"] == 0.125
    assert latest_reading["gyro_y_dps"] == -2.25

    history = client.get(
        "/api/sensors/history?limit=10",
        headers={"X-Demo-User": user_id},
    )
    assert history.status_code == 200
    assert history.json()["readings"][0]["accel_z_g"] == 0.9844


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("accel_x_g", 16.01),
        ("accel_y_g", -16.01),
        ("gyro_x_dps", 2000.01),
        ("gyro_z_dps", -2000.01),
    ],
)
def test_device_motion_telemetry_rejects_values_outside_sensor_ranges(
    client,
    field,
    value,
):
    user_id = "neurosense-mpu6050-range-user-" + field
    device_id = "neurosense-mpu6050-range-" + field
    paired = pair_test_device(client, user_id, device_id)
    payload = {
        "accel_x_g": 0.0,
        "accel_y_g": 0.0,
        "accel_z_g": 1.0,
        "gyro_x_dps": 0.0,
        "gyro_y_dps": 0.0,
        "gyro_z_dps": 0.0,
        field: value,
        "source": "wearable",
    }

    response = client.post(
        f"/api/devices/{device_id}/readings",
        json=payload,
        headers={"X-Device-Token": paired["device_token"]},
    )

    assert response.status_code == 422



def test_mpu6050_motion_axes_are_excluded_from_wearable_stress_features():
    reading = {
        "heart_rate_bpm": 76.0,
        "hrv_ms": 42.0,
        "gsr_raw": 2000,
        "skin_temperature_c": 33.1,
        "accel_x_g": 0.1,
        "accel_y_g": -0.2,
        "accel_z_g": 0.98,
        "gyro_x_dps": 5.0,
        "gyro_y_dps": -3.0,
        "gyro_z_dps": 1.0,
    }
    baseline = {
        "heart_rate_bpm": 70.0,
        "hrv_ms": 45.0,
        "gsr_raw": 1900,
        "skin_temperature_c": 33.0,
    }

    features = api.build_model_features(reading, baseline)

    assert set(features) == {
        "heart_rate_bpm",
        "hrv_ms",
        "gsr_raw",
        "skin_temperature_c",
        "heart_rate_delta",
        "hrv_delta",
        "gsr_delta",
        "skin_temperature_delta",
    }
    assert not any(
        field.startswith("accel_") or field.startswith("gyro_")
        for field in features
    )
    assert features["heart_rate_bpm"] == 76.0
    assert features["heart_rate_delta"] == 6.0


def test_existing_sqlite_sensor_table_gets_additive_mpu6050_columns(
    tmp_path,
    monkeypatch,
):
    import sqlite3

    legacy_path = tmp_path / "legacy-neurosense.sqlite3"
    with sqlite3.connect(legacy_path) as connection:
        connection.execute(
            """
            CREATE TABLE sensor_readings (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                device_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                received_at TEXT NOT NULL,
                heart_rate_bpm REAL,
                hrv_ms REAL,
                gsr_raw INTEGER,
                skin_temperature_c REAL,
                signal_quality TEXT NOT NULL,
                source TEXT NOT NULL,
                ibi_ms_json TEXT,
                stress_score REAL,
                stress_probability REAL,
                stress_status TEXT
            )
            """
        )

    monkeypatch.setattr(api, "DB_PATH", legacy_path)
    api.initialize_database()

    with sqlite3.connect(legacy_path) as connection:
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(sensor_readings)")
        }

    assert {
        "accel_x_g", "accel_y_g", "accel_z_g",
        "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
    }.issubset(columns)


def test_daily_analytics_returns_complete_local_day_and_distinguishes_face_blinks(client):
    user_id = "daily-analytics-user"
    # Browser timezone offset -330 means UTC+05:30. The selected local day
    # therefore begins at 18:30Z on the previous UTC date.
    samples = [
        ("before-day", "2026-12-25T18:29:59+00:00", 60.0),
        ("day-start", "2026-12-25T18:30:00+00:00", 71.0),
        ("day-end", "2026-12-26T18:29:59+00:00", 82.0),
        ("after-day", "2026-12-26T18:30:00+00:00", 90.0),
    ]
    with api.db_connection() as db:
        for reading_id, timestamp, score in samples:
            db.execute(
                """
                INSERT INTO sensor_readings (
                    id, user_id, device_id, timestamp, received_at,
                    heart_rate_bpm, hrv_ms, gsr_raw, skin_temperature_c,
                    accel_x_g, accel_y_g, accel_z_g,
                    gyro_x_dps, gyro_y_dps, gyro_z_dps,
                    signal_quality, source, ibi_ms_json,
                    stress_score, stress_probability, stress_status
                ) VALUES (?, ?, 'test-device', ?, ?, 70, 42, 1700, 33.1,
                          0.1, 0.2, 0.3, 1, 2, 3,
                          'good', 'wearable', NULL, ?, 0.8, 'prediction_available')
                """,
                (reading_id, user_id, timestamp, timestamp, score),
            )
        db.execute(
            """
            INSERT INTO summaries (
                summary_id, user_id, period_start, period_end,
                reading_count, reliable_reading_count,
                avg_heart_rate, avg_hrv, avg_gsr, avg_skin_temperature,
                avg_stress_score, peak_stress_score, peak_stress_at,
                high_stress_event_count, created_at
            ) VALUES (
                'interval-day-1', ?, '2026-12-26T06:00:00+00:00',
                '2026-12-26T06:10:00+00:00',
                2, 2, 71, 42, 1700, 33.1, 76, 82,
                '2026-12-26T06:09:00+00:00', 1,
                '2026-12-26T06:10:00+00:00'
            )
            """,
            (user_id,),
        )
        db.execute(
            """
            INSERT INTO blink_summaries (
                summary_id, user_id, blink_count, duration_seconds,
                blinks_per_minute, recorded_at
            ) VALUES ('face-day-1', ?, 30, 120, 15.0, '2026-12-26T06:00:00+00:00')
            """,
            (user_id,),
        )
        db.execute(
            """
            INSERT INTO recovery_sessions (
                session_id, user_id, activity, started_at, completed_at,
                duration_seconds, completed, before_reading_json, after_reading_json
            ) VALUES (
                'recovery-day-1', ?, 'breathing',
                '2026-12-26T07:00:00+00:00', '2026-12-26T07:02:00+00:00',
                120, 1,
                '{"timestamp":"2026-12-26T06:59:00+00:00","heart_rate_bpm":80,"stress_score":82,"accel_x_g":0.1,"accel_y_g":0.2,"accel_z_g":0.3}',
                '{"timestamp":"2026-12-26T07:03:00+00:00","heart_rate_bpm":70,"stress_score":45,"accel_x_g":0.0,"accel_y_g":0.1,"accel_z_g":0.2}'
            )
            """,
            (user_id,),
        )

    response = client.get(
        "/api/analytics/day?day=2026-12-26&timezone_offset_minutes=-330",
        headers={"X-Demo-User": user_id},
    )
    assert response.status_code == 200
    body = response.json()
    assert [item["id"] for item in body["readings"]] == ["day-start", "day-end"]
    assert body["summary"]["reading_count"] == 2
    assert body["summary"]["average_stress_score"] == 76.5
    assert body["summary"]["highest_stress_score"] == 82.0
    assert body["summary"]["face_scan_count"] == 1
    assert body["summary"]["recovery_count"] == 1

    assert body["summary"]["monitoring_session_count"] == 1
    assert body["monitoring_sessions"][0]["avg_stress_score"] == 76.0
    assert body["face_summaries"][0]["blinks_per_minute"] == 15.0
    comparison = body["recovery_sessions"][0]["comparison"]
    assert comparison["stress_score"]["before"] == 82
    assert comparison["stress_score"]["after"] == 45
    assert comparison["acceleration_magnitude_g"]["before"] is not None


def test_recovery_comparison_includes_only_measured_stress_and_motion_values():
    before = {
        "timestamp": "2026-12-26T07:00:00+00:00",
        "heart_rate_bpm": 80,
        "stress_score": 82,
        "accel_x_g": 1.0,
        "accel_y_g": 0.0,
        "accel_z_g": 0.0,
        "gyro_x_dps": 0.0,
        "gyro_y_dps": 1.0,
        "gyro_z_dps": 0.0,
    }
    after = {
        "timestamp": "2026-12-26T07:05:00+00:00",
        "heart_rate_bpm": 70,
        "stress_score": 46,
        "accel_x_g": 0.0,
        "accel_y_g": 0.0,
        "accel_z_g": 1.0,
        "gyro_x_dps": 0.0,
        "gyro_y_dps": 0.0,
        "gyro_z_dps": 2.0,
    }
    comparison = api.build_recovery_comparison(before, after)
    assert comparison["stress_score"]["change"] == -36.0
    assert comparison["heart_rate_bpm"]["change"] == -10.0
    assert comparison["acceleration_magnitude_g"]["before"] == 1.0
    assert comparison["gyroscope_magnitude_dps"]["after"] == 2.0


def test_liveness_probe_does_not_depend_on_database(client):
    response = client.get("/livez")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_probe_reports_ready_in_development(client):
    response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "database": "healthy",
        "authentication": "development_demo",
        "web_authentication": "not_configured",
        "firestore_client": "not_configured",
        "persistence_mode": "local_sqlite_only",
        "note": (
            "Production write endpoints acknowledge user data only after Firestore "
            "confirms the write. SQLite is an ephemeral local cache/retry buffer."
        ),
    }


def test_readiness_probe_fails_closed_in_production_without_firebase(
    client, monkeypatch
):
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", None)

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["detail"]["authentication"] == "not_configured"


def test_readiness_probe_reports_database_failure(client, monkeypatch):
    from contextlib import contextmanager

    @contextmanager
    def unavailable_database():
        raise RuntimeError("database unavailable")
        yield  # pragma: no cover

    monkeypatch.setattr(api, "db_connection", unavailable_database)

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "status": "not_ready",
        "database": "unavailable",
    }



def test_readiness_probe_fails_closed_without_durable_production_storage(
    client, monkeypatch
):
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", object())
    monkeypatch.setattr(api, "firebase_web_configured", lambda: True)
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", None)

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["detail"]["persistence"] == "firestore_not_configured"


def test_readiness_probe_accepts_fully_configured_production_services(
    client, monkeypatch
):
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", object())
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "firebase_web_configured", lambda: True)
    monkeypatch.setattr(api, "firestore_connectivity_check", lambda: True)

    response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "database": "healthy",
        "authentication": "firebase_admin_configured",
        "web_authentication": "configured",
        "firestore_client": "reachable",
        "persistence_mode": "firestore_durable_with_sqlite_cache",
        "note": (
            "Production write endpoints acknowledge user data only after Firestore "
            "confirms the write. SQLite is an ephemeral local cache/retry buffer."
        ),
    }




def test_readiness_probe_fails_closed_when_firestore_is_unreachable(
    client, monkeypatch
):
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", object())
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "firebase_web_configured", lambda: True)
    monkeypatch.setattr(api, "firestore_connectivity_check", lambda: False)

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["detail"]["persistence"] == "firestore_unreachable"


def test_production_sensor_write_is_not_acknowledged_when_firestore_fails(
    client, monkeypatch
):
    user_id = "production-sensor-persistence-user"
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")
    api.app.dependency_overrides[api.current_user_id] = lambda: user_id
    try:
        response = client.post(
            "/api/sensors",
            json={
                "heart_rate_bpm": 74,
                "hrv_ms": 42,
                "gsr_raw": 1800,
                "signal_quality": "moderate",
                "source": "simulated",
            },
        )
    finally:
        api.app.dependency_overrides.pop(api.current_user_id, None)

    assert response.status_code == 503
    assert "not confirmed saved" in response.json()["detail"]

    # The local retry row remains for in-process recovery, but the caller was
    # not told the reading had been durably saved.
    with api.db_connection() as db:
        pending = db.execute(
            "SELECT COUNT(*) AS total FROM sensor_firestore_outbox WHERE user_id = ?",
            (user_id,),
        ).fetchone()["total"]
    assert pending == 1


def test_haptic_command_firestore_outbox_tracks_latest_acknowledged_state(client, monkeypatch):
    """A failed cloud backup must retry the latest command state, not stale pending data."""
    user_id = "neurosense-haptic-cloud-retry-user"
    device_id = "neurosense-haptic-cloud-retry-device"
    paired = pair_test_device(client, user_id, device_id)

    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "firestore_read_collection", lambda *args, **kwargs: [])
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers={"X-Demo-User": user_id},
    )
    assert enabled.status_code == 200

    created = client.post(
        "/api/haptic/commands",
        json={"device_id": device_id, "duration_ms": 400},
        headers={"X-Demo-User": user_id},
    )
    assert created.status_code == 201
    command_id = created.json()["command_id"]

    polled = client.get(
        f"/api/devices/{device_id}/commands",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert polled.status_code == 200
    assert any(item["command_id"] == command_id for item in polled.json()["commands"])

    acknowledged = client.post(
        f"/api/devices/{device_id}/commands/{command_id}/ack",
        headers={"X-Device-Token": paired["device_token"]},
    )
    assert acknowledged.status_code == 200

    with api.db_connection() as db:
        queued = db.execute(
            """
            SELECT payload_json, attempts
            FROM haptic_command_firestore_outbox
            WHERE command_id = ? AND user_id = ?
            """,
            (command_id, user_id),
        ).fetchone()
    assert queued is not None
    assert api.json.loads(queued["payload_json"])["command_status"] == "acknowledged"

    writes = []
    def successful_write(path, document_id, payload):
        writes.append((path, document_id, dict(payload)))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", successful_write)
    assert api.retry_haptic_command_firestore_outbox() == 1
    assert writes[-1][0] == ("users", user_id, "haptic_commands")
    assert writes[-1][1] == command_id
    assert writes[-1][2]["command_status"] == "acknowledged"

    with api.db_connection() as db:
        remaining = db.execute(
            "SELECT COUNT(*) AS total FROM haptic_command_firestore_outbox WHERE command_id = ?",
            (command_id,),
        ).fetchone()["total"]
    assert remaining == 0


def test_baseline_retry_does_not_delete_new_snapshot_enqueued_during_write(client, monkeypatch):
    """A completed older cloud write must not clear a newer local baseline snapshot."""
    user_id = "baseline-outbox-concurrent-update-user"
    original = {
        "user_id": user_id,
        "calibrated_at": api.iso(),
        "sample_count": 10,
        "heart_rate_bpm": 70,
        "hrv_ms": 40,
        "gsr_raw": 1500,
    }
    newer = {**original, "calibrated_at": api.iso(), "heart_rate_bpm": 75}
    api.enqueue_baseline_firestore_sync(user_id, original)
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())

    def write_and_enqueue_newer(_path, _document_id, _payload):
        api.enqueue_baseline_firestore_sync(user_id, newer)
        return "synced"

    monkeypatch.setattr(api, "firestore_write", write_and_enqueue_newer)
    assert api.retry_baseline_firestore_outbox() == 1

    with api.db_connection() as db:
        pending = db.execute(
            "SELECT payload_json FROM baseline_firestore_outbox WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    assert pending is not None
    assert api.json.loads(pending["payload_json"])["heart_rate_bpm"] == 75


def test_concurrent_automatic_haptic_checks_queue_only_one_command(client, monkeypatch):
    """A per-user cooldown check is serialized across simultaneous sensor callbacks."""
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timedelta, timezone

    user_id = "automatic-haptic-concurrency-user"
    device_id = "automatic-haptic-concurrency-device"
    pair_test_device(client, user_id, device_id)

    now = datetime.now(timezone.utc)
    for seconds_ago in (90, 45, 0):
        reading = post_wearable_reading(
            client,
            user_id,
            heart_rate_bpm=100,
            hrv_ms=30,
            gsr_raw=1700,
            signal_quality="good",
            timestamp=(now - timedelta(seconds=seconds_ago)).isoformat(),
        )
        assert reading.status_code == 201

    enabled = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers={"X-Demo-User": user_id},
    )
    assert enabled.status_code == 200
    monkeypatch.setattr(
        api,
        "baseline_for_user",
        lambda _user_id: {"heart_rate_bpm": 70, "hrv_ms": 50},
    )
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "synced")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(
            lambda _index: api.maybe_queue_personal_haptic_nudge(
                user_id,
                device_id,
                {"source": "wearable", "signal_quality": "good"},
            ),
            range(2),
        ))

    assert sum(1 for result in results if result["queued"]) == 1
    assert sum(1 for result in results if result.get("reason") == "cooldown") == 1
    with api.db_connection() as db:
        commands = db.execute(
            "SELECT COUNT(*) AS total FROM haptic_commands WHERE user_id = ?",
            (user_id,),
        ).fetchone()["total"]
    assert commands == 1


def test_readiness_probe_fails_closed_without_firebase_web_auth_config(
    client, monkeypatch
):
    monkeypatch.setattr(api, "APP_ENV", "production")
    monkeypatch.setattr(api, "FIREBASE_APP", object())
    monkeypatch.setattr(api, "firebase_web_configured", lambda: False)
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())

    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "status": "not_ready",
        "web_authentication": "not_configured",
    }



def test_successful_stale_haptic_write_does_not_clear_newer_outbox_state(client, monkeypatch):
    """A delivered-state write must not delete an ACK queued while that write is in flight."""
    user_id = "haptic-concurrent-cloud-state-user"
    command_id = "haptic-concurrent-cloud-state-command"
    delivered = {
        "command_id": command_id,
        "user_id": user_id,
        "device_id": "haptic-concurrent-cloud-state-device",
        "duration_ms": 300,
        "command_status": "delivered",
        "created_at": api.iso(),
        "delivered_at": api.iso(),
        "acknowledged_at": None,
    }
    acknowledged = {
        **delivered,
        "command_status": "acknowledged",
        "acknowledged_at": api.iso(),
    }
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: (
        api.enqueue_haptic_command_firestore_sync(user_id, command_id, acknowledged)
        or "synced"
    ))

    assert api.sync_haptic_command_to_firestore(
        user_id, command_id, delivered
    ) == "synced"

    with api.db_connection() as db:
        pending = db.execute(
            "SELECT payload_json FROM haptic_command_firestore_outbox WHERE command_id = ?",
            (command_id,),
        ).fetchone()
    assert pending is not None
    assert api.json.loads(pending["payload_json"])["command_status"] == "acknowledged"


def test_settings_and_device_metadata_firestore_outbox_retry_latest_documents(client, monkeypatch):
    user_id = "generic-firestore-outbox-user"
    device_id = "generic-firestore-outbox-device"
    monkeypatch.setattr(api, "FIRESTORE_CLIENT", object())
    monkeypatch.setattr(api, "firestore_read_document", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        api, "claim_firestore_device_ownership",
        lambda record: "claimed",
    )
    monkeypatch.setattr(api, "firestore_write", lambda *args, **kwargs: "failed")
    paired = pair_test_device(client, user_id, device_id)
    assert paired["success"] is True

    first = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": True},
        headers={"X-Demo-User": user_id},
    )
    assert first.status_code == 200

    second = client.put(
        "/api/settings/haptic",
        json={"haptic_enabled": False},
        headers={"X-Demo-User": user_id},
    )
    assert second.status_code == 200

    with api.db_connection() as db:
        settings_pending = db.execute(
            """
            SELECT payload_json FROM firestore_document_outbox
            WHERE user_id = ? AND collection_path_json = ?
              AND document_id = 'preferences'
            """,
            (user_id, api.json.dumps(["users", user_id, "settings"], separators=(",", ":"))),
        ).fetchone()
        device_pending = db.execute(
            """
            SELECT COUNT(*) AS total FROM firestore_document_outbox
            WHERE user_id = ? AND document_id = ?
            """,
            (user_id, device_id),
        ).fetchone()["total"]

    assert settings_pending is not None
    assert api.json.loads(settings_pending["payload_json"])["haptic_enabled"] is False
    assert device_pending == 2  # global ownership index and UID-scoped device record

    writes = []
    def successful_write(path, document_id, payload):
        writes.append((path, document_id, dict(payload)))
        return "synced"

    monkeypatch.setattr(api, "firestore_write", successful_write)
    assert api.retry_firestore_document_outbox() == 3
    assert any(path == ("devices",) and doc_id == device_id
               for path, doc_id, _payload in writes)
    assert any(path == ("users", user_id, "settings")
               and doc_id == "preferences"
               and payload["haptic_enabled"] is False
               for path, doc_id, payload in writes)
    with api.db_connection() as db:
        remaining = db.execute(
            "SELECT COUNT(*) AS total FROM firestore_document_outbox WHERE user_id = ?",
            (user_id,),
        ).fetchone()["total"]
    assert remaining == 0


def test_firestore_document_outbox_rejects_cross_user_paths_and_payloads():
    with pytest.raises(ValueError, match="UID-scoped"):
        api.enqueue_firestore_document_sync(
            "owner-a", ("users", "owner-b", "settings"),
            "preferences", {"haptic_enabled": True},
        )
    with pytest.raises(ValueError, match="owner"):
        api.enqueue_firestore_document_sync(
            "owner-a", ("devices",), "device-a",
            {"user_id": "owner-b", "device_id": "device-a"},
        )


def test_older_firestore_failure_cannot_replace_newer_document_outbox_snapshot(client, monkeypatch):
    user_id = "generic-outbox-request-order-user"
    path = ("users", user_id, "settings")
    document_id = "preferences"
    older_payload = {"haptic_enabled": True, "updated_at": "older"}
    newer_payload = {"haptic_enabled": False, "updated_at": "newer"}
    old_request_at = api.iso(api.utc_now() - api.timedelta(seconds=2))
    new_request_at = api.iso(api.utc_now())

    monkeypatch.setattr(api, "iso", lambda *_args, **_kwargs: old_request_at)

    def fail_after_newer_request(_path, _document_id, _payload):
        api.enqueue_firestore_document_sync(
            user_id, path, document_id, newer_payload,
            requested_at=new_request_at,
        )
        return "failed"

    monkeypatch.setattr(api, "firestore_write", fail_after_newer_request)
    assert api.sync_firestore_document(
        user_id, path, document_id, older_payload
    ) == "failed"

    with api.db_connection() as db:
        row = db.execute(
            """
            SELECT payload_json, created_at FROM firestore_document_outbox
            WHERE user_id = ? AND document_id = ?
            """,
            (user_id, document_id),
        ).fetchone()

    assert row is not None
    assert api.json.loads(row["payload_json"]) == newer_payload
    assert row["created_at"] == new_request_at


def test_paired_device_persists_reported_gsr_and_temperature(client):
    """The paired-device API must persist sensor channels when real values arrive."""
    user_id = "neurosense-gsr-temperature-device-user"
    device_id = "neurosense-gsr-temperature-device"
    paired = pair_test_device(client, user_id, device_id)

    response = client.post(
        f"/api/devices/{device_id}/readings",
        json={
            "heart_rate_bpm": 76,
            "hrv_ms": 35,
            "gsr_raw": 1842,
            "skin_temperature_c": 33.4,
            "ibi_ms": [800, 835, 800],
            "signal_quality": "moderate",
            "source": "wearable",
        },
        headers={"X-Device-Token": paired["device_token"]},
    )

    assert response.status_code == 201, response.text
    reading = response.json()["reading"]
    assert reading["gsr_raw"] == 1842
    assert reading["skin_temperature_c"] == 33.4

    latest = client.get(
        "/api/sensors/latest",
        headers={"X-Demo-User": user_id},
    )
    assert latest.status_code == 200
    assert latest.json()["data"]["gsr_raw"] == 1842
    assert latest.json()["data"]["skin_temperature_c"] == 33.4

    history = client.get(
        "/api/sensors/history?limit=10",
        headers={"X-Demo-User": user_id},
    )
    assert history.status_code == 200
    assert history.json()["readings"][0]["gsr_raw"] == 1842
    assert history.json()["readings"][0]["skin_temperature_c"] == 33.4


@pytest.mark.parametrize(
    ("api_key", "app_id", "expected_ready"),
    [
        ("", "", False),
        ("test-picker-key", "", False),
        ("", "123456789", False),
        ("test-picker-key", "123456789", True),
    ],
)
def test_google_drive_picker_public_config_requires_both_values(
    client, monkeypatch, api_key, app_id, expected_ready
):
    """Drive Picker is exposed only when both public configuration values exist."""
    monkeypatch.setattr(api, "GOOGLE_DRIVE_API_KEY", api_key)
    monkeypatch.setattr(api, "GOOGLE_DRIVE_APP_ID", app_id)

    response = client.get("/api/public-config")

    assert response.status_code == 200
    body = response.json()
    assert body["google_drive_picker_configured"] is expected_ready
    assert body["google_drive_api_key"] == (api_key or None)
    assert body["google_drive_app_id"] == (app_id or None)
