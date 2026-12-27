from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
import pytest

from backend.face_stress import FaceStressService, EXPECTED_WINDOWS


class DummyProbabilityModel:
    classes_ = np.asarray([0, 1, 2])

    def __init__(self, probabilities=(0.05, 0.15, 0.80)):
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, matrix):
        return np.tile(self.probabilities, (len(matrix), 1))


FEATURE_COLUMNS = ["blendshape_jawOpen_mean", "blendshape_jawOpen_std"]


def make_windows(count=EXPECTED_WINDOWS, sample_count=60):
    return [
        {
            "start_seconds": index * 5,
            "end_seconds": index * 5 + 20,
            "sample_count": sample_count,
            "features": {
                "blendshape_jawOpen_mean": 0.2,
                "blendshape_jawOpen_std": 0.05,
            },
        }
        for index in range(count)
    ]


def build_ready_service(tmp_path, probabilities=(0.05, 0.15, 0.80), minimum_confidence=0.70):
    model_path = tmp_path / "face_stress_model.joblib"
    evaluation_path = tmp_path / "face_stress_evaluation.json"
    validation_path = tmp_path / "face_stress_validation.json"
    bundle = {
        "model": DummyProbabilityModel(probabilities),
        "feature_columns": FEATURE_COLUMNS,
        "feature_contract_version": "1.0.0",
        "class_names": {0: "no_stress", 1: "low_stress", 2: "high_stress"},
        "feature_extractor": "MediaPipe Face Landmarker blendshapes",
        "window_seconds": 20.0,
        "step_seconds": 5.0,
        "dataset": "EmpathicSchool",
    }
    joblib.dump(bundle, model_path)
    evaluation_path.write_text(json.dumps({
        "dataset_name": "EmpathicSchool",
        "feature_columns": FEATURE_COLUMNS,
        "feature_contract_version": "1.0.0",
        "window_seconds": 20.0,
        "step_seconds": 5.0,
        "evaluation": {
            "validation": "Leave-One-Subject-Out (LOSO)",
            "participants": 5,
            "folds": [
                {"held_out_participant": f"S{index + 1}", "test_windows": 20}
                for index in range(5)
            ],
            "probability_diagnostics": {
                "probability_source": "participant-held-out raw predict_proba",
                "post_hoc_calibration_applied": False,
                "multiclass_brier_score": 0.4,
                "high_stress_probability_brier_score": 0.2,
                "log_loss": 0.8,
                "top_label_expected_calibration_error": 0.1,
                "reliability_bins": [
                    {"lower_confidence": 0.5, "upper_confidence": 0.6, "count": 10}
                ],
            },
            "windows": 100,
            "evaluated_windows": 100,
            "not_evaluated_windows": 0,
        },
    }), encoding="utf-8")
    validation_path.write_text(json.dumps({
        "artifact_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "feature_parity": {"status": "passed"},
        "independent_validation": {"status": "passed"},
        "probability_calibration": {"status": "passed"},
    }), encoding="utf-8")
    service = FaceStressService(
        model_path, evaluation_path, validation_path,
        enabled=True, minimum_confidence=minimum_confidence,
    )
    service.initialize()
    return service


def test_face_stress_is_unavailable_when_no_research_model_is_installed(tmp_path):
    service = FaceStressService(
        tmp_path / "missing.joblib",
        tmp_path / "missing-evaluation.json",
        tmp_path / "missing-validation.json",
    )
    service.initialize()
    status = service.status_payload()
    assert status["status"] == "model_not_available"
    assert status["inference_available"] is False
    assert status["raw_camera_frames_uploaded"] is False
    assert status["features_persisted"] is False
    assert status["wearable_features_used"] is False


def test_face_stress_rejects_loso_report_missing_a_participant_fold(tmp_path):
    service = build_ready_service(tmp_path)
    report_path = tmp_path / "face_stress_evaluation.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["evaluation"]["folds"].pop()
    report_path.write_text(json.dumps(report), encoding="utf-8")

    service.initialize()

    assert service.status == "loso_validation_incomplete"
    assert service.status_payload()["inference_available"] is False


def test_face_stress_requires_validation_file_before_inference(tmp_path):
    service = build_ready_service(tmp_path)
    (tmp_path / "face_stress_validation.json").unlink()
    service.initialize()
    result = service.predict({"duration_seconds": 120, "windows": make_windows()})
    assert service.status == "validation_pending"
    assert result["stress_level"] is None
    assert result["confidence"] is None


def test_face_stress_accepts_complete_face_windows_and_returns_level(tmp_path):
    service = build_ready_service(tmp_path)
    assert service.status == "ready"
    result = service.predict({"duration_seconds": 120, "windows": make_windows()})
    assert result["status"] == "prediction_available"
    assert result["stress_level"] == "high_stress"
    assert result["confidence"] == pytest.approx(0.8)
    assert result["input_modality"] == "face_only"
    assert result["window_count"] == EXPECTED_WINDOWS


def test_face_stress_abstains_when_window_coverage_is_insufficient(tmp_path):
    service = build_ready_service(tmp_path)
    result = service.predict({
        "duration_seconds": 120,
        "windows": make_windows(sample_count=59),
    })
    assert result["status"] == "poor_signal_quality"
    assert result["stress_level"] is None


def test_face_stress_abstains_when_confidence_is_below_threshold(tmp_path):
    service = build_ready_service(
        tmp_path, probabilities=(0.30, 0.36, 0.34), minimum_confidence=0.70
    )
    result = service.predict({"duration_seconds": 120, "windows": make_windows()})
    assert result["status"] == "low_confidence"
    assert result["stress_level"] is None
    assert result["confidence"] == pytest.approx(0.36)


def test_face_stress_rejects_wearable_and_raw_frame_payloads(tmp_path):
    service = build_ready_service(tmp_path)
    with pytest.raises(ValueError, match="Only duration_seconds and facial feature windows"):
        service.predict({
            "duration_seconds": 120,
            "windows": make_windows(),
            "heart_rate_bpm": 72,
        })
    with pytest.raises(ValueError, match="Only duration_seconds and facial feature windows"):
        service.predict({"duration_seconds": 120, "windows": make_windows(), "video": "base64"})


def test_face_stress_rejects_non_facial_window_features(tmp_path):
    service = build_ready_service(tmp_path)
    payload = {"duration_seconds": 120, "windows": make_windows()}
    payload["windows"][0]["features"]["gsr_raw"] = 1200
    with pytest.raises(ValueError, match="Face feature names do not match"):
        service.predict(payload)


def test_face_stress_prediction_does_not_persist_feature_windows(tmp_path):
    service = build_ready_service(tmp_path)
    before = sorted(path.name for path in tmp_path.iterdir())
    result = service.predict({"duration_seconds": 120, "windows": make_windows()})
    assert result["status"] == "prediction_available"
    assert sorted(path.name for path in tmp_path.iterdir()) == before
