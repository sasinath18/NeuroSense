"""Fail-closed face-only stress inference service.

Accepts only browser-derived MediaPipe blendshape windows. No raw camera
frames, wearable inputs or feature persistence are supported.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse
from typing import Any

import joblib
import numpy as np

CONTRACT_VERSION = "1.0.0"
WINDOW_SECONDS = 20.0
STEP_SECONDS = 5.0
MIN_SAMPLES_PER_WINDOW = 60
EXPECTED_SCAN_SECONDS = 120.0
EXPECTED_WINDOWS = 21
FEATURE_PREFIX = "blendshape_"
EXPECTED_DATASET = "EmpathicSchool"
EXPECTED_EXTRACTOR = "MediaPipe Face Landmarker blendshapes"
CLASS_NAMES = {0: "no_stress", 1: "low_stress", 2: "high_stress"}


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def _minimum_confidence() -> float:
    try:
        value = float(os.getenv("NEUROSENSE_FACE_STRESS_MIN_CONFIDENCE", "0.70"))
    except (TypeError, ValueError):
        value = 0.70
    return min(0.99, max(0.50, value))


class FaceStressService:
    """Loads a camera-only classifier only after research and deployment gates pass."""

    def __init__(
        self,
        model_path: Path,
        evaluation_path: Path,
        validation_path: Path,
        *,
        enabled: bool = False,
        minimum_confidence: float = 0.70,
        bundle_url: str | None = None,
        bundle_sha256: str | None = None,
        artifact_dir: Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.evaluation_path = Path(evaluation_path)
        self.validation_path = Path(validation_path)
        self.enabled = bool(enabled)
        self.bundle_url = (bundle_url or "").strip()
        self.bundle_sha256 = (bundle_sha256 or "").strip().lower()
        self.artifact_dir = Path(artifact_dir) if artifact_dir else self.model_path.parent
        self.minimum_confidence = min(0.99, max(0.50, float(minimum_confidence)))
        self.bundle: dict[str, Any] | None = None
        self.model: Any | None = None
        self.feature_columns: list[str] = []
        self.status = "model_not_available"
        self.message = "No trained face-only stress model is installed."

    @classmethod
    def from_environment(cls, base_dir: Path) -> "FaceStressService":
        bundle_url = os.getenv("NEUROSENSE_FACE_STRESS_BUNDLE_URL", "").strip()
        artifact_dir = Path(os.getenv(
            "NEUROSENSE_FACE_STRESS_ARTIFACT_DIR",
            "/tmp/neurosense-face-stress",
        ))
        if bundle_url:
            model_path = artifact_dir / "face_stress_model.joblib"
            evaluation_path = artifact_dir / "face_stress_evaluation.json"
            validation_path = artifact_dir / "face_stress_validation.json"
        else:
            model_path = Path(os.getenv(
                "NEUROSENSE_FACE_STRESS_MODEL_PATH",
                str(base_dir / "ml_model" / "face_stress_model.joblib"),
            ))
            evaluation_path = Path(os.getenv(
                "NEUROSENSE_FACE_STRESS_EVALUATION_PATH",
                str(base_dir / "ml_model" / "face_stress_evaluation.json"),
            ))
            validation_path = Path(os.getenv(
                "NEUROSENSE_FACE_STRESS_VALIDATION_PATH",
                str(base_dir / "ml_model" / "face_stress_validation.json"),
            ))
        return cls(
            model_path,
            evaluation_path,
            validation_path,
            enabled=_env_bool("NEUROSENSE_FACE_STRESS_ENABLED", False),
            minimum_confidence=_minimum_confidence(),
            bundle_url=bundle_url,
            bundle_sha256=os.getenv("NEUROSENSE_FACE_STRESS_BUNDLE_SHA256", ""),
            artifact_dir=artifact_dir,
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _fail(self, status: str, message: str) -> None:
        self.bundle = None
        self.model = None
        self.feature_columns = []
        self.status = status
        self.message = message

    def prepare_artifacts(self) -> bool:
        """Download a Google Drive bundle only when its pinned SHA-256 matches.

        The ZIP must contain exactly the model, LOSO evaluation and validation
        JSON at its root. Extraction is size-limited and never uses extractall.
        Joblib artifacts must come from a trusted maintainer; checksum pinning
        verifies integrity, not the publisher's identity.
        """
        if not self.bundle_url:
            return True
        if not re.fullmatch(r"[0-9a-f]{64}", self.bundle_sha256):
            self._fail(
                "artifact_bundle_checksum_required",
                "The private face-stress artifact bundle requires a valid SHA-256 checksum.",
            )
            return False

        parsed = urlparse(self.bundle_url)
        allowed_hosts = {
            "drive.google.com",
            "drive.usercontent.google.com",
            "docs.google.com",
        }
        if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
            self._fail(
                "artifact_bundle_url_invalid",
                "The face-stress artifact bundle must use an HTTPS Google Drive URL.",
            )
            return False

        expected_files = {
            "face_stress_model.joblib": 250 * 1024 * 1024,
            "face_stress_evaluation.json": 10 * 1024 * 1024,
            "face_stress_validation.json": 1 * 1024 * 1024,
        }
        maximum_archive_bytes = 300 * 1024 * 1024
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        archive_path = self.artifact_dir / "face_stress_artifacts.zip"
        temporary_archive = self.artifact_dir / "face_stress_artifacts.download"

        try:
            archive_is_valid = (
                archive_path.is_file()
                and 0 < archive_path.stat().st_size <= maximum_archive_bytes
                and self._sha256(archive_path) == self.bundle_sha256
            )
            if not archive_is_valid:
                temporary_archive.unlink(missing_ok=True)
                try:
                    import gdown
                except ImportError as error:
                    raise RuntimeError("Google Drive downloader is unavailable.") from error

                downloaded = gdown.download(
                    url=self.bundle_url,
                    output=str(temporary_archive),
                    quiet=True,
                    fuzzy=True,
                )
                if not downloaded or not temporary_archive.is_file():
                    raise RuntimeError("Google Drive did not return the configured artifact bundle.")
                if not 0 < temporary_archive.stat().st_size <= maximum_archive_bytes:
                    raise RuntimeError("Artifact bundle size is outside the allowed limit.")
                if self._sha256(temporary_archive) != self.bundle_sha256:
                    raise RuntimeError("Artifact bundle SHA-256 does not match the configured checksum.")
                temporary_archive.replace(archive_path)

            with zipfile.ZipFile(archive_path, "r") as bundle_zip:
                entries = [item for item in bundle_zip.infolist() if not item.is_dir()]
                names = [item.filename for item in entries]
                if len(names) != len(expected_files) or set(names) != set(expected_files):
                    raise RuntimeError("Artifact bundle must contain exactly the three approved root files.")
                for item in entries:
                    # Names are compared against exact allow-listed filenames;
                    # absolute paths, nested folders and traversal are rejected.
                    if item.filename not in expected_files:
                        raise RuntimeError("Artifact bundle contains an unapproved path.")
                    if item.file_size <= 0 or item.file_size > expected_files[item.filename]:
                        raise RuntimeError("An artifact file exceeds its allowed size.")
                    if item.flag_bits & 0x1:
                        raise RuntimeError("Encrypted ZIP entries are not supported.")

                with tempfile.TemporaryDirectory(
                    prefix=".face-stress-extract-",
                    dir=self.artifact_dir,
                ) as temporary_directory:
                    temporary_root = Path(temporary_directory)
                    for item in entries:
                        destination = temporary_root / item.filename
                        written = 0
                        with bundle_zip.open(item, "r") as source, destination.open("wb") as target:
                            while True:
                                chunk = source.read(1024 * 1024)
                                if not chunk:
                                    break
                                written += len(chunk)
                                if written > expected_files[item.filename]:
                                    raise RuntimeError("Extracted artifact exceeds its allowed size.")
                                target.write(chunk)
                        if written != item.file_size:
                            raise RuntimeError("Extracted artifact size does not match ZIP metadata.")

                    for name in expected_files:
                        (temporary_root / name).replace(self.artifact_dir / name)

            return True
        except Exception:
            # Do not log signed URLs, download responses or raw archive content.
            self._fail(
                "artifact_bundle_invalid",
                "The private face-stress artifact bundle could not be verified or extracted.",
            )
            return False
        finally:
            temporary_archive.unlink(missing_ok=True)

    def initialize(self) -> None:
        self._fail("model_not_available", "No trained face-only stress model is installed.")
        if not self.model_path.is_file():
            return
        try:
            bundle = joblib.load(self.model_path)
        except Exception:
            self._fail("invalid_model_artifact", "The face-only model artifact could not be loaded.")
            return
        if not isinstance(bundle, dict):
            self._fail("invalid_model_artifact", "The face-only model artifact has an unsupported format.")
            return

        model = bundle.get("model")
        columns = bundle.get("feature_columns")
        try:
            contract_ok = (
                bundle.get("feature_contract_version") == CONTRACT_VERSION
                and bundle.get("feature_extractor") == EXPECTED_EXTRACTOR
                and bundle.get("dataset") == EXPECTED_DATASET
                and float(bundle.get("window_seconds", -1)) == WINDOW_SECONDS
                and float(bundle.get("step_seconds", -1)) == STEP_SECONDS
            )
        except (TypeError, ValueError):
            contract_ok = False
        if not contract_ok:
            self._fail("feature_contract_mismatch", "The model does not match the approved facial feature contract.")
            return
        if (
            model is None or not hasattr(model, "predict_proba")
            or not isinstance(columns, list) or not columns
            or any(
                not isinstance(name, str) or not name.startswith(FEATURE_PREFIX)
                or not name.endswith(("_mean", "_std"))
                for name in columns
            )
        ):
            self._fail("feature_contract_mismatch", "The model must use only facial blendshape mean/std features.")
            return
        classes = {
            int(label) for label in getattr(model, "classes_", [])
            if str(label).lstrip("-").isdigit()
        }
        if classes != {0, 1, 2}:
            self._fail("class_contract_mismatch", "The model must contain all three documented stress classes.")
            return
        if not self.evaluation_path.is_file():
            self._fail("evaluation_report_missing", "The participant-held-out evaluation report is missing.")
            return
        try:
            report = json.loads(self.evaluation_path.read_text(encoding="utf-8"))
            evaluation = report.get("evaluation", {})
            total = int(evaluation.get("windows", 0))
            evaluated = int(evaluation.get("evaluated_windows", 0))
            omitted = int(evaluation.get("not_evaluated_windows", total - evaluated))
            participants = int(evaluation.get("participants", report.get("participant_count", 0)))
            folds = evaluation.get("folds")
            held_out = [
                str(fold.get("held_out_participant", "")).strip()
                for fold in folds
                if isinstance(fold, dict)
            ] if isinstance(folds, list) else []
            folds_complete = (
                isinstance(folds, list)
                and len(folds) == participants
                and len(set(held_out)) == participants
                and all(held_out)
            )
            timing_contract_ok = (
                float(report.get("window_seconds", -1)) == WINDOW_SECONDS
                and float(report.get("step_seconds", -1)) == STEP_SECONDS
                and report.get("feature_contract_version") == CONTRACT_VERSION
            )
            probability_diagnostics = evaluation.get("probability_diagnostics")
            diagnostic_values = (
                float(probability_diagnostics["multiclass_brier_score"]),
                float(probability_diagnostics["high_stress_probability_brier_score"]),
                float(probability_diagnostics["log_loss"]),
                float(probability_diagnostics["top_label_expected_calibration_error"]),
            )
            diagnostics_complete = (
                probability_diagnostics.get("probability_source")
                == "participant-held-out raw predict_proba"
                and probability_diagnostics.get("post_hoc_calibration_applied") is False
                and all(np.isfinite(value) for value in diagnostic_values)
                and 0 <= diagnostic_values[0] <= 2
                and 0 <= diagnostic_values[1] <= 1
                and diagnostic_values[2] >= 0
                and 0 <= diagnostic_values[3] <= 1
                and isinstance(probability_diagnostics.get("reliability_bins"), list)
            )
        except Exception:
            self._fail("evaluation_report_invalid", "The face-only evaluation report is invalid.")
            return
        if (
            evaluation.get("validation") != "Leave-One-Subject-Out (LOSO)"
            or total <= 0 or evaluated != total or omitted != 0 or participants < 4
            or report.get("dataset_name") != EXPECTED_DATASET
            or report.get("feature_columns") != columns
            or not timing_contract_ok
            or not folds_complete
            or not diagnostics_complete
        ):
            self._fail("loso_validation_incomplete", "The model has not passed complete participant-held-out evaluation.")
            return

        self.bundle = bundle
        self.model = model
        self.feature_columns = list(columns)
        if not self.enabled:
            self.status = "model_disabled"
            self.message = "A face-only model exists but inference is disabled by configuration."
            return
        if not self.validation_path.is_file():
            self.status = "validation_pending"
            self.message = "Feature parity, independent-user validation and probability calibration are still required."
            return
        try:
            validation = json.loads(self.validation_path.read_text(encoding="utf-8"))
        except Exception:
            self._fail("validation_report_invalid", "The independent validation report is invalid.")
            return
        if validation.get("artifact_sha256") != self._sha256(self.model_path):
            self._fail("validation_artifact_mismatch", "The validation report does not match the installed model.")
            return
        gates = (
            ("feature_parity", "feature_parity_pending", "Browser/offline feature parity is not verified."),
            ("independent_validation", "independent_validation_pending", "Independent-user validation has not passed."),
            ("probability_calibration", "probability_calibration_pending", "Probability calibration is not verified."),
        )
        for key, state, message in gates:
            if validation.get(key, {}).get("status") != "passed":
                self.status = state
                self.message = message
                return
        self.status = "ready"
        self.message = "Validated face-only stress inference is available."

    def status_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "model_available": self.bundle is not None,
            "inference_available": self.status == "ready",
            "message": self.message,
            "input_modality": "face_only",
            "feature_extractor": EXPECTED_EXTRACTOR,
            "window_seconds": WINDOW_SECONDS,
            "step_seconds": STEP_SECONDS,
            "expected_windows": EXPECTED_WINDOWS,
            "minimum_samples_per_window": MIN_SAMPLES_PER_WINDOW,
            "raw_camera_frames_uploaded": False,
            "features_persisted": False,
            "wearable_features_used": False,
        }

    def _validated_matrix(self, payload: dict[str, Any]) -> np.ndarray | None:
        if set(payload) != {"duration_seconds", "windows"}:
            raise ValueError("Only duration_seconds and facial feature windows are accepted.")
        duration = payload.get("duration_seconds")
        if (
            isinstance(duration, bool) or not isinstance(duration, (int, float))
            or not np.isfinite(duration) or abs(float(duration) - EXPECTED_SCAN_SECONDS) > 1.0
        ):
            return None
        windows = payload.get("windows")
        if not isinstance(windows, list) or len(windows) != EXPECTED_WINDOWS:
            return None

        rows = []
        expected = set(self.feature_columns)
        for index, window in enumerate(windows):
            if not isinstance(window, dict):
                return None
            if set(window) != {"start_seconds", "end_seconds", "sample_count", "features"}:
                raise ValueError("A face window contains unsupported fields.")
            start, end = window.get("start_seconds"), window.get("end_seconds")
            count, features = window.get("sample_count"), window.get("features")
            if (
                not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                or abs(float(start) - index * STEP_SECONDS) > 0.01
                or abs(float(end) - (index * STEP_SECONDS + WINDOW_SECONDS)) > 0.01
                or isinstance(count, bool) or not isinstance(count, int)
                or count < MIN_SAMPLES_PER_WINDOW or not isinstance(features, dict)
            ):
                return None
            if set(features) != expected:
                raise ValueError("Face feature names do not match the trained model contract.")
            values = []
            for name in self.feature_columns:
                value = features.get(name)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                    return None
                values.append(float(value))
            rows.append(values)
        return np.asarray(rows, dtype=float)

    def predict(self, payload: Any) -> dict[str, Any]:
        if self.status != "ready" or self.model is None or self.bundle is None:
            return {"status": self.status, "stress_level": None, "confidence": None, "message": self.message}
        if not isinstance(payload, dict):
            raise ValueError("A JSON object is required.")
        matrix = self._validated_matrix(payload)
        if matrix is None:
            return {
                "status": "poor_signal_quality", "stress_level": None, "confidence": None,
                "message": "The scan did not produce 21 complete 20-second facial windows with at least 60% coverage.",
            }
        try:
            probabilities = np.asarray(self.model.predict_proba(matrix), dtype=float)
        except Exception:
            return {"status": "model_output_invalid", "stress_level": None, "confidence": None, "message": "The model could not produce a valid estimate."}
        if (
            probabilities.shape != (EXPECTED_WINDOWS, 3)
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-3)
        ):
            return {"status": "model_output_invalid", "stress_level": None, "confidence": None, "message": "The model returned invalid probabilities."}
        mean_probabilities = probabilities.mean(axis=0)
        class_index = int(np.argmax(mean_probabilities))
        confidence = float(mean_probabilities[class_index])
        if confidence < self.minimum_confidence:
            return {
                "status": "low_confidence", "stress_level": None, "confidence": round(confidence, 3),
                "message": "Confidence is below the validated threshold. No stress level is shown.",
            }
        labels = self.bundle.get("class_names", CLASS_NAMES)
        label = labels.get(class_index, labels.get(str(class_index), CLASS_NAMES[class_index]))
        return {
            "status": "prediction_available", "stress_level": str(label),
            "confidence": round(confidence, 3), "window_count": EXPECTED_WINDOWS,
            "model_dataset": EXPECTED_DATASET, "input_modality": "face_only",
            "message": "Experimental face-only estimate. Not a medical measurement or diagnosis.",
        }
