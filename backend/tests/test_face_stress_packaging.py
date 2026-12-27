from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pytest

from backend.face_stress import FaceStressService
from ml_model.package_face_stress_artifacts import package_artifacts, sha256_file


class DummyFaceStressModel:
    classes_ = np.asarray([0, 1, 2])

    def predict_proba(self, matrix):
        return np.tile(np.asarray([[0.2, 0.3, 0.5]]), (len(matrix), 1))


FEATURE_COLUMNS = ["blendshape_jawOpen_mean", "blendshape_jawOpen_std"]


def create_valid_artifacts(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / "model.joblib"
    evaluation = directory / "evaluation.json"
    validation = directory / "validation.json"

    joblib.dump({
        "model": DummyFaceStressModel(),
        "feature_columns": FEATURE_COLUMNS,
        "feature_contract_version": "1.0.0",
        "class_names": {0: "no_stress", 1: "low_stress", 2: "high_stress"},
        "feature_extractor": "MediaPipe Face Landmarker blendshapes",
        "window_seconds": 20.0,
        "step_seconds": 5.0,
        "dataset": "EmpathicSchool",
    }, model)
    evaluation.write_text(json.dumps({
        "dataset_name": "EmpathicSchool",
        "feature_columns": FEATURE_COLUMNS,
        "participant_count": 8,
        "feature_contract_version": "1.0.0",
        "window_seconds": 20.0,
        "step_seconds": 5.0,
        "evaluation": {
            "validation": "Leave-One-Subject-Out (LOSO)",
            "participants": 8,
            "windows": 240,
            "folds": [
                {"held_out_participant": f"S{index + 1}", "test_windows": 30}
                for index in range(8)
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
            "evaluated_windows": 240,
            "not_evaluated_windows": 0,
        },
    }), encoding="utf-8")
    validation.write_text(json.dumps({
        "artifact_sha256": sha256_file(model),
        "feature_parity": {"status": "passed"},
        "independent_validation": {"status": "passed"},
        "probability_calibration": {"status": "passed"},
    }), encoding="utf-8")
    return model, evaluation, validation


def test_face_stress_packager_creates_exact_three_file_bundle_after_gates_pass(tmp_path):
    model, evaluation, validation = create_valid_artifacts(tmp_path / "source")
    output = tmp_path / "output" / "face_stress_artifacts.zip"

    checksum = package_artifacts(model, evaluation, validation, output)

    assert output.is_file()
    assert checksum == sha256_file(output)
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {
            "face_stress_model.joblib",
            "face_stress_evaluation.json",
            "face_stress_validation.json",
        }


def test_face_stress_packager_refuses_incomplete_loso_report(tmp_path):
    model, evaluation, validation = create_valid_artifacts(tmp_path / "source")
    report = json.loads(evaluation.read_text())
    report["evaluation"]["evaluated_windows"] = 239
    report["evaluation"]["not_evaluated_windows"] = 1
    evaluation.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="Complete EmpathicSchool"):
        package_artifacts(model, evaluation, validation, tmp_path / "refused.zip")


def test_face_stress_packager_refuses_missing_out_of_fold_probability_diagnostics(tmp_path):
    model, evaluation, validation = create_valid_artifacts(tmp_path / "source")
    report = json.loads(evaluation.read_text())
    report["evaluation"].pop("probability_diagnostics")
    evaluation.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="Complete EmpathicSchool"):
        package_artifacts(model, evaluation, validation, tmp_path / "refused.zip")


def test_face_stress_packager_refuses_a_missing_held_out_participant_fold(tmp_path):
    model, evaluation, validation = create_valid_artifacts(tmp_path / "source")
    report = json.loads(evaluation.read_text())
    report["evaluation"]["folds"] = report["evaluation"]["folds"][:-1]
    evaluation.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="Complete EmpathicSchool"):
        package_artifacts(model, evaluation, validation, tmp_path / "refused.zip")


def test_face_stress_packager_refuses_unpassed_validation_gate(tmp_path):
    model, evaluation, validation = create_valid_artifacts(tmp_path / "source")
    report = json.loads(validation.read_text())
    report["independent_validation"] = {"status": "pending"}
    validation.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="must all be independently marked passed"):
        package_artifacts(model, evaluation, validation, tmp_path / "refused.zip")


def test_face_stress_packager_refuses_validation_for_different_model(tmp_path):
    model, evaluation, validation = create_valid_artifacts(tmp_path / "source")
    report = json.loads(validation.read_text())
    report["artifact_sha256"] = "0" * 64
    validation.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        package_artifacts(model, evaluation, validation, tmp_path / "refused.zip")


def make_source_bundle(directory: Path, extra_file: bool = False) -> tuple[Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    archive_path = directory / "source.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("face_stress_model.joblib", b"trusted-model-artifact")
        archive.writestr("face_stress_evaluation.json", b'{"evaluation":"complete"}')
        archive.writestr("face_stress_validation.json", b'{"validation":"passed"}')
        if extra_file:
            archive.writestr("../outside.txt", b"blocked")
    return archive_path, sha256_file(archive_path)


def install_fake_gdown(monkeypatch, source: Path):
    class FakeGdown:
        @staticmethod
        def download(*, url, output, quiet, fuzzy):
            shutil.copyfile(source, output)
            return str(output)

    monkeypatch.setitem(sys.modules, "gdown", FakeGdown)


def new_service(directory: Path, url: str, checksum: str):
    return FaceStressService(
        directory / "face_stress_model.joblib",
        directory / "face_stress_evaluation.json",
        directory / "face_stress_validation.json",
        enabled=False,
        bundle_url=url,
        bundle_sha256=checksum,
        artifact_dir=directory,
    )


def test_face_stress_loader_downloads_checksum_pinned_bundle_and_extracts_allow_list(tmp_path, monkeypatch):
    source, checksum = make_source_bundle(tmp_path / "source")
    install_fake_gdown(monkeypatch, source)
    artifact_dir = tmp_path / "runtime"
    service = new_service(
        artifact_dir,
        "https://drive.google.com/file/d/approved-bundle/view",
        checksum,
    )

    assert service.prepare_artifacts() is True
    assert (artifact_dir / "face_stress_model.joblib").read_bytes() == b"trusted-model-artifact"
    assert (artifact_dir / "face_stress_evaluation.json").read_bytes() == b'{"evaluation":"complete"}'
    assert (artifact_dir / "face_stress_validation.json").read_bytes() == b'{"validation":"passed"}'


def test_face_stress_loader_rejects_wrong_bundle_checksum(tmp_path, monkeypatch):
    source, _ = make_source_bundle(tmp_path / "source")
    install_fake_gdown(monkeypatch, source)
    service = new_service(
        tmp_path / "runtime",
        "https://drive.google.com/file/d/approved-bundle/view",
        "0" * 64,
    )

    assert service.prepare_artifacts() is False
    assert service.status == "artifact_bundle_invalid"
    assert not (tmp_path / "runtime" / "face_stress_model.joblib").exists()


def test_face_stress_loader_refuses_non_google_or_non_https_urls(tmp_path):
    service = new_service(
        tmp_path / "runtime",
        "http://example.com/face-stress.zip",
        "a" * 64,
    )

    assert service.prepare_artifacts() is False
    assert service.status == "artifact_bundle_url_invalid"


def test_face_stress_loader_requires_a_pinned_sha256(tmp_path):
    service = new_service(
        tmp_path / "runtime",
        "https://drive.google.com/file/d/approved-bundle/view",
        "",
    )

    assert service.prepare_artifacts() is False
    assert service.status == "artifact_bundle_checksum_required"


def test_face_stress_loader_rejects_extra_or_traversal_zip_entries(tmp_path, monkeypatch):
    source, checksum = make_source_bundle(tmp_path / "source", extra_file=True)
    install_fake_gdown(monkeypatch, source)
    service = new_service(
        tmp_path / "runtime",
        "https://drive.google.com/file/d/approved-bundle/view",
        checksum,
    )

    assert service.prepare_artifacts() is False
    assert service.status == "artifact_bundle_invalid"
    assert not (tmp_path / "outside.txt").exists()
