from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_model.evaluate_wesad_loso import evaluate_dataframe, run


def make_dataset(participants: int = 4, records_per_class: int = 8) -> pd.DataFrame:
    rows = []
    for subject in range(participants):
        for label in ("baseline", "stress"):
            for index in range(records_per_class):
                signal = float(label == "stress")
                variation = subject * 0.03 + index * 0.005
                rows.append({
                    "participant_id": f"S{subject + 1}",
                    "heart_rate_bpm": 65 + signal * 18 + variation,
                    "hrv_ms": 65 - signal * 22 + variation,
                    "gsr_raw": 2.0 + signal * 1.5 + variation,
                    "skin_temperature_c": 33.0 + signal * 0.2 + variation,
                    "baseline_heart_rate_bpm": 65.0,
                    "baseline_hrv_ms": 65.0,
                    "baseline_gsr_raw": 2.0,
                    "baseline_skin_temperature_c": 33.0,
                    "stress_label": label,
                })
    return pd.DataFrame(rows)


def test_loso_evaluates_every_participant_once_without_leakage():
    frame = make_dataset()
    report = evaluate_dataframe(frame)

    assert report["validation"] == "Leave-One-Subject-Out (LOSO)"
    assert report["participant_count"] == 4
    assert report["evaluated_record_count"] == len(frame)
    assert report["not_evaluated_record_count"] == 0
    assert report["participant_leakage_check"] == "passed"
    assert len(report["per_participant"]) == 4
    assert {fold["held_out_participant"] for fold in report["per_participant"]} == {
        "S1", "S2", "S3", "S4"
    }
    assert all(0 <= report["overall"][metric] <= 1 for metric in (
        "accuracy", "balanced_accuracy", "macro_f1"
    ))

    calibration = report["probability_calibration_assessment"]
    assert calibration["probability_source"] == "out-of-fold RandomForest predict_proba"
    assert calibration["post_hoc_calibration_applied"] is False
    assert calibration["stress_class"] == "stress"
    assert 0 <= calibration["stress_probability_brier_score"] <= 1
    assert 0 <= calibration["expected_calibration_error"] <= 1
    assert calibration["log_loss"] > 0
    assert sum(item["count"] for item in calibration["reliability_bins"]) == len(frame)


def test_loso_refuses_missing_participant_id_instead_of_falling_back():
    frame = make_dataset().drop(columns=["participant_id"])
    with pytest.raises(ValueError, match="requires a participant_id"):
        evaluate_dataframe(frame)


def test_loso_refuses_unknown_participant_identity():
    frame = make_dataset()
    frame.loc[0, "participant_id"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        evaluate_dataframe(frame)


def test_loso_refuses_empty_participant_identity():
    frame = make_dataset()
    frame.loc[0, "participant_id"] = "   "
    with pytest.raises(ValueError, match="empty values"):
        evaluate_dataframe(frame)


def test_loso_requires_at_least_four_subjects_for_exploratory_evaluation():
    with pytest.raises(ValueError, match="at least 4 labelled participants"):
        evaluate_dataframe(make_dataset(participants=3))


def test_loso_requires_multiple_target_classes():
    frame = make_dataset()
    frame["stress_label"] = "baseline"
    with pytest.raises(ValueError, match="at least two stress classes"):
        evaluate_dataframe(frame)



def test_run_loads_explicit_dataset_and_saves_only_evaluation_report(tmp_path):
    frame = make_dataset(participants=4, records_per_class=4)
    dataset_path = tmp_path / "stress_dataset.csv"
    report_path = tmp_path / "local" / "loso.json"
    frame.to_csv(dataset_path, index=False)

    report = run(dataset_path, report_path)

    assert report_path.is_file()
    assert report["evaluated_record_count"] == len(frame)
    assert not (tmp_path / "neurosense_stress_model.joblib").exists()
