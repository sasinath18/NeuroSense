#!/usr/bin/env python3
"""Train NeuroSense's camera-only facial blendshape stress classifier.

Only MediaPipe Face Landmarker blendshapes are used. Wearable signals are not
loaded. Video is decoded locally and is never uploaded by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, log_loss,
    recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT_DIR / "data" / "empathicschool"
DEFAULT_MODEL = ROOT_DIR / "ml_model" / "face_stress_model.joblib"
DEFAULT_REPORT = ROOT_DIR / "ml_model" / "face_stress_evaluation.json"
DEFAULT_LANDMARKER = ROOT_DIR / "ml_model" / "assets" / "face_landmarker.task"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

FEATURE_CONTRACT_PATH = Path(__file__).with_name("face_stress_contract.json")
FEATURE_CONTRACT = json.loads(FEATURE_CONTRACT_PATH.read_text(encoding="utf-8"))
FEATURE_CONTRACT_VERSION = str(FEATURE_CONTRACT["contract_version"])
WINDOW_SECONDS = float(FEATURE_CONTRACT["window_seconds"])
STEP_SECONDS = float(FEATURE_CONTRACT["step_seconds"])
DEFAULT_SAMPLE_FPS = float(FEATURE_CONTRACT["sample_fps"])
MIN_WINDOW_COVERAGE = float(FEATURE_CONTRACT["minimum_window_coverage"])
LABEL_NAMES = {0: "no_stress", 1: "low_stress", 2: "high_stress"}


def parse_stress_label(value: Any) -> int | None:
    """Map only the dataset's documented 0/1/2 labels; skip unknown values."""
    if value is None or pd.isna(value):
        return None
    token = re.sub(r"[_\s-]+", " ", str(value).strip().lower())
    try:
        number = float(token)
        if number.is_integer() and int(number) in LABEL_NAMES:
            return int(number)
    except (TypeError, ValueError):
        pass
    return {
        "no stress": 0, "nostress": 0, "not stressed": 0,
        "low stress": 1, "low": 1,
        "high stress": 2, "high": 2,
    }.get(token)


def read_stress_labels(path: Path) -> list[int | None]:
    """Choose the CSV column with the largest count of recognized labels."""
    try:
        sample = path.read_text(encoding="utf-8-sig")[:8192]
        try:
            delimiter = csv.Sniffer().sniff(
                sample, delimiters=",;\t"
            ).delimiter
        except csv.Error:
            # Single-column files have no delimiter for Sniffer to detect.
            delimiter = ","
        frame = pd.read_csv(
            path, header=None, dtype=str, sep=delimiter, engine="python"
        )
    except Exception as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc
    if frame.empty:
        raise ValueError(f"Stress label file is empty: {path}")

    # Some exports include a one-cell header; remove only known header names.
    first_row = [str(value).strip().lower() for value in frame.iloc[0].tolist()]
    header_names = {"stress", "stress_level", "stress level", "label", "labels"}
    if any(value in header_names for value in first_row):
        frame = frame.iloc[1:].reset_index(drop=True)

    candidates = []
    for column in frame.columns:
        raw_values = frame[column].tolist()
        parsed = [parse_stress_label(value) for value in raw_values]
        recognized_count = sum(
            value is not None
            or str(raw).strip().lower() in {"unknown", "nan", "none", ""}
            for raw, value in zip(raw_values, parsed)
        )
        if recognized_count:
            candidates.append((recognized_count, parsed))
    if not candidates:
        raise ValueError(
            f"No documented 0/1/2/unknown labels found in {path}. "
            "Inspect the provider's CSV schema rather than guessing a mapping."
        )
    return max(candidates, key=lambda item: item[0])[1]


def build_label_intervals(
    labels: list[int | None],
    duration_seconds: float,
    task_id: str | None = None,
) -> list[tuple[float, float, int | None]]:
    """Map EmpathicSchool's documented 2-minute self-report intervals.

    Standard nine-minute tasks use 90/120/120/120/90-second intervals.
    Shortened presentation tasks (T3) can have fewer 2-minute labels; their
    final interval may be clipped to the video duration. Any footage after the
    available labels remains unlabelled. Other incomplete label files fail
    closed rather than being stretched evenly across the video.
    """
    if not labels:
        return []
    duration = float(duration_seconds)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Task duration must be a finite positive number.")

    if len(labels) == 5:
        if duration < 540.0:
            raise ValueError(
                "Five EmpathicSchool interval labels require at least 540 seconds "
                "for the documented 90/120/120/120/90-second pattern."
            )
        # The standard task is exactly nine minutes. Do not stretch the fifth
        # label over any recording tail beyond the documented 540-second task.
        boundaries = [0.0, 90.0, 210.0, 330.0, 450.0, 540.0]
    elif 1 <= len(labels) < 5 and str(task_id or "").upper() == "T3":
        if duration <= 120.0 * (len(labels) - 1):
            raise ValueError(
                f"T3 duration ({duration:.1f}s) is too short for "
                f"{len(labels)} consecutive 2-minute stress labels."
            )
        boundaries = [
            min(float(index * 120), duration)
            for index in range(len(labels) + 1)
        ]
    else:
        raise ValueError(
            f"Expected five interval labels for {task_id or 'this task'}; "
            f"found {len(labels)}. Only shortened T3 tasks may contain fewer "
            "labels, and their labels are never evenly redistributed."
        )

    intervals = []
    for index, label in enumerate(labels):
        start = float(boundaries[index])
        end = float(boundaries[index + 1])
        if end <= start:
            raise ValueError("Stress-label interval has no video coverage.")
        intervals.append((start, end, label))
    return intervals


def label_for_window(
    start: float,
    end: float,
    intervals: list[tuple[float, float, int | None]],
) -> int | None:
    """Return a label only if the full feature window lies in one label interval."""
    for left, right, label in intervals:
        if start >= left - 1e-6 and end <= right + 1e-6:
            return label
    return None


def find_subject_task(video_path: Path, root: Path) -> tuple[str, str] | None:
    """Read subject/task IDs from folder names, not video filenames."""
    subject_id = None
    task_id = None
    for parent in (video_path.parent, *video_path.parents):
        if subject_id is None and re.fullmatch(r"S\d+", parent.name, re.I):
            subject_id = parent.name.upper()
        if task_id is None and re.fullmatch(r"T\d+", parent.name, re.I):
            task_id = parent.name.upper()
        if parent.resolve() == root.resolve():
            break
    return (subject_id, task_id) if subject_id and task_id else None


def find_label_file(task_dir: Path) -> Path | None:
    matches = [
        p for p in task_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".csv"
        and "stress" in p.name.lower() and "level" in p.name.lower()
    ]
    if matches:
        return sorted(matches)[0]
    parent = task_dir.parent
    matches = [
        p for p in parent.iterdir()
        if p.is_file() and p.suffix.lower() == ".csv"
        and "stress" in p.name.lower() and "level" in p.name.lower()
        and task_dir.name.lower() in p.name.lower()
    ]
    return sorted(matches)[0] if matches else None


def discover_video_tasks(root: Path) -> list[tuple[str, str, Path, Path]]:
    """Find released video tasks that also have their own stress-label file."""
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}. Request EmpathicSchool access, "
            "then extract the authorized copy under data/empathicschool/."
        )
    tasks = []
    for video in sorted(root.rglob("*.mp4")):
        identity = find_subject_task(video, root)
        if identity is None:
            continue
        label_file = find_label_file(video.parent)
        if label_file is not None:
            tasks.append((identity[0], identity[1], video, label_file))
    if not tasks:
        raise FileNotFoundError(
            f"No eligible video/label pairs found under {root}. Expected folders "
            "such as S7/T2/V.mp4 and S7/T2/Stress_level.csv. Only consented videos "
            "included in the authorized dataset release can be used."
        )
    return tasks



def video_duration_seconds(video_path: Path) -> float:
    """Read MP4 metadata locally without decoding or saving any frames."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open released video: {video_path.name}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()
    if not np.isfinite(fps) or not np.isfinite(frame_count) or fps <= 0 or frame_count <= 0:
        raise ValueError(
            f"Invalid video metadata for {video_path.name}: "
            f"fps={fps}, frame_count={frame_count}"
        )
    return frame_count / fps


def audit_dataset(root: Path) -> dict[str, Any]:
    """Check authorised video/label pairs and timing before downloading ML assets."""
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}. Request EmpathicSchool access, "
            "accept the Research Use License, then extract the authorised release locally."
        )

    video_candidates = [
        path for path in sorted(root.rglob("*.mp4"))
        if find_subject_task(path, root) is not None
    ]
    tasks: list[tuple[str, str, Path, Path]] = []
    unpaired_video_tasks = []
    for video in video_candidates:
        identity = find_subject_task(video, root)
        if identity is None:
            continue
        label_path = find_label_file(video.parent)
        if label_path is None:
            unpaired_video_tasks.append({
                "participant_id": identity[0],
                "task_id": identity[1],
                "video_file": video.name,
                "reason": "No task-level Stress_level.csv found.",
            })
            continue
        tasks.append((identity[0], identity[1], video, label_path))

    task_reports: list[dict[str, Any]] = []
    class_totals = {str(label): 0 for label in LABEL_NAMES}
    valid_participants: set[str] = set()
    valid_task_count = 0

    for participant, task, video_path, label_path in tasks:
        details: dict[str, Any] = {
            "participant_id": participant,
            "task_id": task,
            "status": "invalid",
        }
        try:
            labels = read_stress_labels(label_path)
            duration = video_duration_seconds(video_path)
            intervals = build_label_intervals(labels, duration, task_id=task)
            class_counts = {
                str(label): sum(value == label for value in labels)
                for label in LABEL_NAMES
            }
            known_count = sum(class_counts.values())
            unknown_count = sum(value is None for value in labels)
            if known_count == 0:
                raise ValueError("No recognised 0/1/2 stress labels; all intervals are unknown.")

            details.update({
                "status": "valid",
                "duration_seconds": round(duration, 3),
                "stress_label_count": len(labels),
                "known_label_count": known_count,
                "unknown_label_count": unknown_count,
                "class_counts": class_counts,
                "mapped_label_intervals": len(intervals),
            })
            for key, count in class_counts.items():
                class_totals[key] += count
            valid_participants.add(participant)
            valid_task_count += 1
        except Exception as exc:
            details["validation_error"] = str(exc)
        task_reports.append(details)

    class_count = sum(count > 0 for count in class_totals.values())
    warnings: list[str] = []
    if unpaired_video_tasks:
        warnings.append(
            f"{len(unpaired_video_tasks)} released video task(s) have no matching "
            "task-level Stress_level.csv and will not be used."
        )
    if not video_candidates:
        warnings.append(
            "No eligible consented MP4 video tasks were found under the dataset root."
        )
    elif not tasks and unpaired_video_tasks:
        warnings.append(
            "No video task has a matching Stress_level.csv; the audit could not "
            "validate any task labels."
        )

    invalid_count = len(tasks) - valid_task_count
    if invalid_count:
        warnings.append(
            f"{invalid_count} video/label pair(s) failed metadata or label validation."
        )
    if len(valid_participants) < 4:
        warnings.append(
            f"Only {len(valid_participants)} participant(s) have valid labelled videos; "
            "at least 4 are required for exploratory LOSO evaluation."
        )
    if class_count < 2:
        warnings.append(
            "At least two recognised stress classes are needed for classifier training."
        )

    ready = (
        valid_task_count > 0
        and len(valid_participants) >= 4
        and class_count >= 2
    )
    return {
        "dataset": "EmpathicSchool",
        "audit_only": True,
        "video_candidate_count": len(video_candidates),
        "paired_task_count": len(tasks),
        "valid_task_count": valid_task_count,
        "invalid_task_count": invalid_count,
        "unpaired_video_task_count": len(unpaired_video_tasks),
        "participant_count": len(valid_participants),
        "class_counts": class_totals,
        "class_count": class_count,
        "ready_for_exploratory_training": ready,
        "warnings": warnings,
        "unpaired_video_tasks": unpaired_video_tasks,
        "tasks": task_reports,
        "note": (
            "Metadata-only audit. It does not download the MediaPipe model, decode frames, "
            "extract facial features, save participant data, or upload files. A passing "
            "audit does not guarantee enough labelled windows for training."
        ),
    }

def summarize_audit(report: dict[str, Any]) -> dict[str, Any]:
    """Return aggregate-only audit metadata without participant/task identifiers."""
    fields = (
        "dataset",
        "video_candidate_count",
        "paired_task_count",
        "valid_task_count",
        "invalid_task_count",
        "unpaired_video_task_count",
        "participant_count",
        "class_counts",
        "class_count",
        "ready_for_exploratory_training",
        "warnings",
    )
    summary = {field: report.get(field) for field in fields}
    summary.update({
        "audit_only": True,
        "summary_only": True,
        "participant_identifiers_included": False,
        "task_details_included": False,
        "note": (
            "Aggregate-only metadata report. Participant IDs, task IDs, file names, "
            "video frames and per-task records are intentionally omitted."
        ),
    })
    return summary


def ensure_landmarker_model(path: Path) -> Path:
    """Download the same Face Landmarker task asset used by the browser client."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download")
    print(f"Downloading MediaPipe Face Landmarker asset to {path}")
    try:
        urllib.request.urlretrieve(LANDMARKER_URL, temporary)
        if temporary.stat().st_size <= 1_000_000:
            raise RuntimeError("Downloaded Face Landmarker asset is unexpectedly small.")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def create_landmarker(model_path: Path):
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except Exception as exc:
        raise RuntimeError(
            "MediaPipe Tasks API is unavailable. Install the project's requirements."
        ) from exc
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
    )
    return mp, vision.FaceLandmarker.create_from_options(options)


def extract_blendshape_samples(
    video_path: Path, model_path: Path, sample_fps: float
) -> tuple[list[tuple[float, dict[str, float]]], float]:
    """Extract timestamps and blendshape scores without saving decoded frames."""
    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than zero.")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if source_fps <= 0 or frame_count <= 0:
        capture.release()
        raise ValueError(f"Invalid frame rate or frame count in {video_path}")
    duration = frame_count / source_fps
    stride = max(1, int(round(source_fps / sample_fps)))
    mp, landmarker = create_landmarker(model_path)
    samples: list[tuple[float, dict[str, float]]] = []
    frame_index = 0
    last_timestamp_ms = -1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(round(frame_index * 1000.0 / source_fps))
                timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(image, timestamp_ms)
                if result.face_blendshapes:
                    categories = result.face_blendshapes[0]
                    scores = {
                        str(item.category_name): float(item.score)
                        for item in categories if item.category_name
                    }
                    if scores:
                        samples.append((timestamp_ms / 1000.0, scores))
            frame_index += 1
    finally:
        capture.release()
        landmarker.close()
    return samples, duration


def build_feature_windows(
    samples: list[tuple[float, dict[str, float]]],
    duration_seconds: float,
    labels: list[int | None],
    subject_id: str,
    task_id: str,
    window_seconds: float = WINDOW_SECONDS,
    step_seconds: float = STEP_SECONDS,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
) -> list[dict[str, Any]]:
    """Compute mean/std of each blendshape over labelled 20-second windows."""
    if not samples:
        return []
    if window_seconds <= 0 or step_seconds <= 0:
        raise ValueError("Window and step durations must be positive.")

    names = sorted({name for _, values in samples for name in values})
    times = np.asarray([timestamp for timestamp, _ in samples], dtype=float)
    intervals = build_label_intervals(labels, duration_seconds, task_id)
    minimum_samples = max(5, int(window_seconds * sample_fps * MIN_WINDOW_COVERAGE))
    rows = []

    for start in np.arange(
        0.0,
        max(0.0, duration_seconds - window_seconds) + 1e-9,
        step_seconds,
    ):
        end = float(start + window_seconds)
        label = label_for_window(float(start), end, intervals)
        if label is None:
            continue
        mask = (times >= start) & (times < end)
        if int(mask.sum()) < minimum_samples:
            continue

        row: dict[str, Any] = {
            "participant_id": subject_id,
            "task_id": task_id,
            "window_start_seconds": round(float(start), 3),
            "stress_label": int(label),
        }
        selected = [score_map for keep, (_, score_map) in zip(mask, samples) if keep]
        for name in names:
            values = [scores[name] for scores in selected if name in scores]
            row[f"blendshape_{name}_mean"] = (
                float(np.mean(values)) if values else np.nan
            )
            row[f"blendshape_{name}_std"] = (
                float(np.std(values)) if values else np.nan
            )
        rows.append(row)
    return rows


def create_classifier() -> Pipeline:
    """Use a conservative, class-weighted tree model for this small dataset."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def evaluate_loso(frame: pd.DataFrame, feature_columns: list[str]) -> dict[str, Any]:
    """Evaluate class predictions and raw probabilities using participant-held-out folds."""
    x = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
    y = frame["stress_label"].astype(int)
    groups = frame["participant_id"].astype(str)
    if groups.nunique() < 4:
        raise ValueError(
            f"Only {groups.nunique()} participants are usable. At least four are "
            "required for exploratory LOSO evaluation; more are strongly preferred."
        )
    if not set(y.unique()).issubset({0, 1, 2}) or y.nunique() < 2:
        raise ValueError("Stress labels must use at least two documented classes from 0/1/2.")

    ordered_labels = [0, 1, 2]
    predictions = np.full(len(frame), -1, dtype=int)
    probabilities = np.full((len(frame), len(ordered_labels)), np.nan, dtype=float)
    folds = []
    for train_idx, test_idx in LeaveOneGroupOut().split(x, y, groups):
        y_train = y.iloc[train_idx]
        if y_train.nunique() < 2:
            continue
        model = create_classifier()
        model.fit(x.iloc[train_idx], y_train)
        fold_predictions = model.predict(x.iloc[test_idx])
        raw_fold_probabilities = np.asarray(
            model.predict_proba(x.iloc[test_idx]), dtype=float
        )
        model_classes = [int(value) for value in model.classes_]
        aligned_fold_probabilities = np.zeros(
            (len(test_idx), len(ordered_labels)), dtype=float
        )
        for source_index, class_label in enumerate(model_classes):
            if class_label not in ordered_labels:
                raise ValueError("A LOSO fold produced an undocumented stress class.")
            aligned_fold_probabilities[:, ordered_labels.index(class_label)] = (
                raw_fold_probabilities[:, source_index]
            )
        row_sums = aligned_fold_probabilities.sum(axis=1)
        if (
            not np.isfinite(aligned_fold_probabilities).all()
            or (aligned_fold_probabilities < 0).any()
            or not np.allclose(row_sums, 1.0, atol=1e-6)
        ):
            raise ValueError("A LOSO fold produced invalid probability values.")

        predictions[test_idx] = fold_predictions
        probabilities[test_idx] = aligned_fold_probabilities
        folds.append({
            "held_out_participant": str(groups.iloc[test_idx[0]]),
            "train_windows": int(len(train_idx)),
            "test_windows": int(len(test_idx)),
            "macro_f1": float(f1_score(
                y.iloc[test_idx], fold_predictions,
                labels=ordered_labels,
                average="macro", zero_division=0,
            )),
        })

    valid = (predictions >= 0) & np.isfinite(probabilities).all(axis=1)
    if not valid.any():
        raise ValueError("LOSO validation produced no valid held-out predictions.")
    y_true = y.iloc[np.flatnonzero(valid)].to_numpy(dtype=int)
    y_pred = predictions[valid]
    oof_probabilities = probabilities[valid]

    one_hot = np.eye(len(ordered_labels), dtype=float)[y_true]
    multiclass_brier = float(
        np.mean(np.sum((oof_probabilities - one_hot) ** 2, axis=1))
    )
    raw_log_loss = float(
        log_loss(y_true, oof_probabilities, labels=ordered_labels)
    )
    high_stress_target = (y_true == 2).astype(float)
    high_stress_brier = float(
        np.mean((oof_probabilities[:, 2] - high_stress_target) ** 2)
    )

    # Top-label expected calibration error compares maximum predicted class
    # probability with held-out classification accuracy in confidence bins.
    confidence = oof_probabilities.max(axis=1)
    is_correct = (y_pred == y_true).astype(float)
    reliability_bins = []
    expected_calibration_error = 0.0
    for bin_index in range(10):
        lower = bin_index / 10
        upper = (bin_index + 1) / 10
        selected = (
            (confidence >= lower) & (confidence <= upper)
            if bin_index == 9
            else (confidence >= lower) & (confidence < upper)
        )
        count = int(selected.sum())
        if count == 0:
            continue
        mean_confidence = float(confidence[selected].mean())
        observed_accuracy = float(is_correct[selected].mean())
        expected_calibration_error += (
            count / len(confidence)
        ) * abs(mean_confidence - observed_accuracy)
        reliability_bins.append({
            "lower_confidence": lower,
            "upper_confidence": upper,
            "count": count,
            "mean_confidence": mean_confidence,
            "observed_accuracy": observed_accuracy,
        })

    probability_diagnostics = {
        "probability_source": "participant-held-out raw predict_proba",
        "post_hoc_calibration_applied": False,
        "multiclass_brier_score": multiclass_brier,
        "high_stress_probability_brier_score": high_stress_brier,
        "log_loss": raw_log_loss,
        "top_label_expected_calibration_error": float(expected_calibration_error),
        "reliability_bins": reliability_bins,
        "note": (
            "These are raw out-of-fold probability diagnostics, not post-hoc "
            "calibration and not evidence of reliable confidence on new users."
        ),
    }

    return {
        "validation": "Leave-One-Subject-Out (LOSO)",
        "participants": int(groups.nunique()),
        "windows": int(len(frame)),
        "evaluated_windows": int(valid.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # Balanced accuracy is macro recall over classes present in y_true.
        # Supply labels explicitly so single-class held-out coverage does not
        # trigger sklearn's implicit confusion-matrix warning.
        "balanced_accuracy": float(recall_score(
            y_true, y_pred,
            labels=sorted(int(label) for label in np.unique(y_true)),
            average="macro", zero_division=0,
        )),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=ordered_labels,
            average="macro", zero_division=0,
        )),
        "confusion_matrix_labels": ordered_labels,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=ordered_labels
        ).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=ordered_labels,
            target_names=[LABEL_NAMES[index] for index in ordered_labels],
            zero_division=0, output_dict=True,
        ),
        "probability_diagnostics": probability_diagnostics,
        "folds": folds,
        "not_evaluated_windows": int((~valid).sum()),
    }


def require_complete_loso_evaluation(evaluation: dict[str, Any]) -> None:
    """Fail closed when any participant's windows were omitted from LOSO."""
    expected = int(evaluation.get("windows", 0))
    evaluated = int(evaluation.get("evaluated_windows", 0))
    omitted = int(evaluation.get("not_evaluated_windows", expected - evaluated))
    if expected <= 0 or evaluated != expected or omitted != 0:
        raise ValueError(
            "LOSO evaluation did not cover every labelled window "
            f"({evaluated}/{expected}; {omitted} omitted). No face-stress model "
            "artifact was saved. Check participant-level class support and "
            "label distribution before attempting training again."
        )


def run(args: argparse.Namespace) -> None:
    dataset_root = args.dataset_root.resolve()
    if getattr(args, "audit_summary_only", False):
        audit = audit_dataset(dataset_root)
        print(json.dumps(summarize_audit(audit), indent=2))
        if not audit["ready_for_exploratory_training"]:
            print(
                "Dataset audit completed with readiness warnings. "
                "Resolve the listed issues before training.",
                file=sys.stderr,
            )
        return

    if getattr(args, "audit_only", False):
        audit = audit_dataset(dataset_root)
        print(json.dumps(audit, indent=2))
        if not audit["ready_for_exploratory_training"]:
            print(
                "Dataset audit completed with readiness warnings. "
                "Resolve the listed issues before training.",
                file=sys.stderr,
            )
        return

    # Check the complete local video/label structure before any model download
    # or frame extraction. The metadata-only audit keeps incomplete datasets from
    # triggering unnecessary downloads or expensive video processing.
    audit = audit_dataset(dataset_root)
    if not audit["ready_for_exploratory_training"]:
        warnings = "\n".join(f"- {warning}" for warning in audit["warnings"])
        raise ValueError(
            "Dataset is not ready for exploratory training. Run with "
            "--audit-only to inspect the metadata report. The MediaPipe asset "
            "was not downloaded and no video frames were extracted."
            + (f"\n{warnings}" if warnings else "")
        )

    tasks = discover_video_tasks(dataset_root)
    print(f"Dataset preflight passed: {audit['participant_count']} participants, "
          f"{audit['class_count']} recognised stress classes.")
    print(f"Found {len(tasks)} labelled video tasks.")

    model_path = args.model_path.resolve()
    report_path = args.report_path.resolve()
    landmarker_path = ensure_landmarker_model(args.landmarker_model.resolve())

    all_rows: list[dict[str, Any]] = []
    failures = []
    for index, (subject, task, video, label_path) in enumerate(tasks, start=1):
        print(f"[{index}/{len(tasks)}] {subject} {task}: {video.name}")
        try:
            labels = read_stress_labels(label_path)
            samples, duration = extract_blendshape_samples(
                video, landmarker_path, args.sample_fps
            )
            rows = build_feature_windows(
                samples, duration, labels, subject, task,
                args.window_seconds, args.step_seconds, args.sample_fps,
            )
            all_rows.extend(rows)
            print(f"  face samples: {len(samples)}; labelled windows: {len(rows)}")
        except Exception as exc:
            failures.append({
                "participant_id": subject, "task_id": task, "error": str(exc)
            })
            print(f"  skipped: {exc}", file=sys.stderr)

    if not all_rows:
        raise ValueError(
            "No labelled windows were created. Check access, consented video files, "
            "label schema and folder layout."
        )

    frame = pd.DataFrame(all_rows).replace([np.inf, -np.inf], np.nan)
    metadata = {"participant_id", "task_id", "window_start_seconds", "stress_label"}
    feature_columns = [column for column in frame.columns if column not in metadata]
    frame = frame.dropna(subset=feature_columns, how="all")
    if len(frame) < 40:
        raise ValueError(
            f"Only {len(frame)} labelled windows were produced; collect more "
            "released participant videos before training."
        )
    observed_labels = set(int(value) for value in frame["stress_label"].unique())
    if observed_labels != set(LABEL_NAMES):
        missing_labels = sorted(set(LABEL_NAMES) - observed_labels)
        raise ValueError(
            "The face-only stress run must contain all documented self-report "
            f"classes 0/1/2. Missing classes: {missing_labels}. No model was saved."
        )

    output_csv = args.output_csv.resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_csv, index=False)
    print(f"Saved local feature windows: {output_csv}")

    evaluation = evaluate_loso(frame, feature_columns)
    require_complete_loso_evaluation(evaluation)
    final_model = create_classifier()
    final_model.fit(
        frame[feature_columns].replace([np.inf, -np.inf], np.nan),
        frame["stress_label"].astype(int),
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": final_model,
        "feature_columns": feature_columns,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "class_names": LABEL_NAMES,
        "feature_extractor": "MediaPipe Face Landmarker blendshapes",
        "window_seconds": args.window_seconds,
        "step_seconds": args.step_seconds,
        "dataset": "EmpathicSchool",
        "training_note": "Research prototype; camera-only; not a medical model.",
    }, model_path)

    report = {
        "project": "NeuroSense",
        "model": "RandomForestClassifier",
        "input_modality": "camera-only MediaPipe facial blendshapes",
        "feature_columns": feature_columns,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "class_names": LABEL_NAMES,
        "window_seconds": args.window_seconds,
        "step_seconds": args.step_seconds,
        "sample_fps": args.sample_fps,
        "dataset_name": "EmpathicSchool",
        "dataset_source": "https://doi.org/10.5281/zenodo.15556502",
        "dataset_version": "v3",
        "dataset_rows": int(len(frame)),
        "participant_count": int(frame["participant_id"].nunique()),
        "task_count": int(frame[["participant_id", "task_id"]].drop_duplicates().shape[0]),
        "class_distribution": {
            str(key): int(value)
            for key, value in frame["stress_label"].value_counts().sort_index().items()
        },
        "evaluation": evaluation,
        "deployment_gates": {
            "feature_parity": {"status": "pending"},
            "independent_validation": {"status": "pending"},
            "probability_calibration": {"status": "pending"},
        },
        "failed_tasks": failures,
        "important_limitations": [
            "The dataset has limited participant diversity and laboratory task conditions.",
            "Facial movement is not a direct or universal measure of psychological stress.",
            "This model uses facial blendshapes only, not HR, BVP, EDA, temperature or wearable data.",
            "Published emotion-only results from EmpathicSchool are not the performance of this separate MediaPipe model.",
            "Independent testing on unseen participants and real-world camera conditions is required.",
            "Not intended for diagnosis, treatment, screening or clinical decisions.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n========== FACE-ONLY MODEL EVALUATION ==========")
    print(f"Participants: {evaluation['participants']}")
    print(f"Evaluated windows: {evaluation['evaluated_windows']}")
    print(f"LOSO accuracy: {evaluation['accuracy']:.3f}")
    print(f"LOSO balanced accuracy: {evaluation['balanced_accuracy']:.3f}")
    print(f"LOSO macro F1: {evaluation['macro_f1']:.3f}")
    print(f"Model saved: {model_path}")
    print(f"Report saved: {report_path}")
    print("Do not enable a user-facing stress score before independent validation.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train NeuroSense's camera-only facial stress model."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    audit_group = parser.add_mutually_exclusive_group()
    audit_group.add_argument(
        "--audit-only",
        action="store_true",
        help="Validate local consented video/label pairs and include per-task audit details.",
    )
    audit_group.add_argument(
        "--audit-summary-only",
        action="store_true",
        help="Print aggregate audit counts only; omit participant IDs, task IDs, file names and per-task details.",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--landmarker-model", type=Path, default=DEFAULT_LANDMARKER)
    parser.add_argument(
        "--output-csv", type=Path,
        default=ROOT_DIR / "data" / "face_stress_windows.csv",
    )
    parser.add_argument("--sample-fps", type=float, default=DEFAULT_SAMPLE_FPS)
    parser.add_argument("--window-seconds", type=float, default=WINDOW_SECONDS)
    parser.add_argument("--step-seconds", type=float, default=STEP_SECONDS)
    return parser.parse_args()


if __name__ == "__main__":
    try:
        run(parse_args())
    except Exception as error:
        print(f"\nFACE-ONLY TRAINING FAILED: {error}", file=sys.stderr)
        raise SystemExit(1)
