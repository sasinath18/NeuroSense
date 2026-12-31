from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_model.train_multimodal_fusion import (
    evaluate_loso,
    predict_fusion,
    train_paired_fusion,
    validate_paired_frame,
)


def paired_fixture(participants: int = 6) -> pd.DataFrame:
    rows = []
    for participant_index in range(participants):
        participant = f"P{participant_index + 1}"
        for window_index in range(8):
            label = window_index % 2
            wearable_probability = (0.78 if label else 0.22) + participant_index * 0.002
            face_probability = (0.70 if label else 0.30) - participant_index * 0.002
            start = float(window_index * 60)
            rows.append({
                "participant_id": participant,
                "wearable_session_id": f"{participant}-session-1",
                "face_session_id": f"{participant}-session-1",
                "wearable_window_start_seconds": start,
                "wearable_window_end_seconds": start + 60.0,
                "face_window_start_seconds": start,
                "face_window_end_seconds": start + 60.0,
                "stress_label": label,
                "label_source": "self_report",
                "wearable_stress_probability_oof": wearable_probability,
                "face_stress_probability_oof": face_probability,
                "wearable_held_out_participant": participant,
                "face_held_out_participant": participant,
                "face_window_count": 9,
            })
    return pd.DataFrame(rows)


def test_paired_dataset_requires_same_participant_held_out_for_both_modalities():
    frame = paired_fixture()
    frame.loc[0, "face_held_out_participant"] = "P2"
    with pytest.raises(ValueError, match="Face OOF metadata"):
        validate_paired_frame(frame)


def test_paired_dataset_rejects_session_or_window_misalignment():
    frame = paired_fixture()
    frame.loc[0, "face_session_id"] = "different-session"
    with pytest.raises(ValueError, match="same session"):
        validate_paired_frame(frame)

    frame = paired_fixture()
    frame.loc[0, "face_window_start_seconds"] += 2.0
    with pytest.raises(ValueError, match="not time-aligned"):
        validate_paired_frame(frame)


def test_paired_dataset_rejects_duplicate_windows_and_invalid_probabilities():
    frame = paired_fixture()
    frame.loc[1] = frame.loc[0]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_paired_frame(frame)

    frame = paired_fixture()
    frame.loc[0, "wearable_stress_probability_oof"] = 1.2
    with pytest.raises(ValueError, match=r"probabilities in \[0, 1\]"):
        validate_paired_frame(frame)


def test_paired_dataset_rejects_prediction_labels_as_ground_truth():
    frame = paired_fixture()
    frame["label_source"] = "model_prediction"
    with pytest.raises(ValueError, match="label_source"):
        validate_paired_frame(frame)


def test_loso_compares_wearable_face_and_late_fusion_with_all_rows_held_out():
    frame = validate_paired_frame(paired_fixture())
    result = evaluate_loso(
        frame,
        ["wearable_stress_probability_oof", "face_stress_probability_oof"],
    )
    assert result["validation"] == "Leave-One-Participant-Out (LOSO)"
    assert result["participants"] == 6
    assert result["windows"] == 48
    assert result["evaluated_windows"] == 48
    assert result["not_evaluated_windows"] == 0
    assert len(result["folds"]) == 6
    assert {fold["held_out_participant"] for fold in result["folds"]} == {
        f"P{index}" for index in range(1, 7)
    }


def test_training_saves_research_only_artifact_and_prediction_is_uncalibrated(tmp_path):
    csv_path = tmp_path / "paired.csv"
    model_path = tmp_path / "fusion.joblib"
    report_path = tmp_path / "evaluation.json"
    paired_fixture().to_csv(csv_path, index=False)

    report = train_paired_fusion(csv_path, model_path, report_path)

    assert model_path.is_file()
    assert report_path.is_file()
    assert report["deployment_status"] == "research_candidate_not_independently_validated"
    assert set(report["evaluation"]) == {"wearable_only", "face_only", "late_fusion"}
    result = predict_fusion(0.8, 0.7, model_path=model_path)
    assert result["label"] in {"stress", "no_stress"}
    assert 0 <= result["stress_probability"] <= 1
    assert result["probability_is_calibrated"] is False
    assert "research_candidate" in result["deployment_status"]


def test_prediction_rejects_probabilities_outside_unit_interval(tmp_path):
    with pytest.raises(ValueError, match=r"probabilities must be finite values in \[0, 1\]"):
        predict_fusion(1.2, 0.5, model_path=tmp_path / "not-used.joblib")
