from __future__ import annotations

import numpy as np
import pandas as pd

from ml_model.preprocess_wesad import add_personal_baselines, extract_subject_windows
from ml_model.train_model import prepare_features


def synthetic_wesad_signals(duration_seconds: int = 60) -> dict[str, np.ndarray]:
    bvp_rate = 64
    low_rate = 4
    label_rate = 700

    bvp_time = np.arange(duration_seconds * bvp_rate, dtype=float) / bvp_rate
    eda_time = np.arange(duration_seconds * low_rate, dtype=float) / low_rate

    bvp = np.sin(2 * np.pi * 1.2 * bvp_time)
    eda = np.where(eda_time < duration_seconds / 2, 1.0, 2.0)
    temperature = np.where(eda_time < duration_seconds / 2, 33.0, 33.2)
    labels = np.concatenate([
        np.ones((duration_seconds // 2) * label_rate, dtype=np.int16),
        np.full((duration_seconds // 2) * label_rate, 2, dtype=np.int16),
    ])

    return {"bvp": bvp, "eda": eda, "temp": temperature, "labels": labels}


def test_wesad_preprocessor_keeps_pure_windows_and_skips_mixed_label_window():
    rows = extract_subject_windows("S2", synthetic_wesad_signals())

    assert len(rows) == 2
    assert [row["stress_label"] for row in rows] == ["baseline", "stress"]
    assert all(row["participant_id"] == "S2" for row in rows)
    assert rows[0]["start_time"] == 0.0
    assert rows[1]["start_time"] == 30.0
    assert all(row["heart_rate_bpm"] is not None for row in rows)
    assert all(row["gsr_raw"] is not None for row in rows)
    assert all(row["skin_temperature_c"] is not None for row in rows)


def test_wesad_personal_baselines_are_computed_separately_for_each_participant():
    frame = pd.DataFrame([
        {"participant_id": "S2", "stress_label": "baseline", "heart_rate_bpm": 60, "hrv_ms": 55, "gsr_raw": 1.1, "skin_temperature_c": 33.0},
        {"participant_id": "S2", "stress_label": "stress", "heart_rate_bpm": 82, "hrv_ms": 25, "gsr_raw": 2.0, "skin_temperature_c": 33.2},
        {"participant_id": "S3", "stress_label": "baseline", "heart_rate_bpm": 72, "hrv_ms": 65, "gsr_raw": 1.7, "skin_temperature_c": 34.0},
        {"participant_id": "S3", "stress_label": "stress", "heart_rate_bpm": 96, "hrv_ms": 30, "gsr_raw": 3.0, "skin_temperature_c": 34.3},
    ])

    result = add_personal_baselines(frame)

    assert result.loc[result["participant_id"] == "S2", "baseline_heart_rate_bpm"].unique().tolist() == [60]
    assert result.loc[result["participant_id"] == "S3", "baseline_heart_rate_bpm"].unique().tolist() == [72]
    assert result.loc[result["participant_id"] == "S2", "baseline_gsr_raw"].unique().tolist() == [1.1]
    assert result.loc[result["participant_id"] == "S3", "baseline_gsr_raw"].unique().tolist() == [1.7]


def test_wesad_features_match_training_contract_and_compute_personal_deltas():
    rows = extract_subject_windows("S2", synthetic_wesad_signals())
    frame = add_personal_baselines(pd.DataFrame(rows))
    features = prepare_features(frame)

    expected_columns = [
        "heart_rate_bpm",
        "hrv_ms",
        "gsr_raw",
        "skin_temperature_c",
        "heart_rate_delta",
        "hrv_delta",
        "gsr_delta",
        "skin_temperature_delta",
    ]
    assert features.columns.tolist() == expected_columns
    assert features.shape == (2, 8)
    assert np.isfinite(features.to_numpy()).all()
    assert np.isclose(features.iloc[0]["heart_rate_delta"], 0.0)
    assert np.isclose(features.iloc[0]["gsr_delta"], 0.0)
    assert features.iloc[1]["gsr_delta"] > 0
