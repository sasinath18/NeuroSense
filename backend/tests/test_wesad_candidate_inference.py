from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml_model.wesad_window_candidate.inference import (
    DEFAULT_SCHEMA_PATH,
    extract_window_features,
    load_artifacts,
    predict_features,
    predict_window,
)


def _signals():
    t = np.arange(60.0)
    eda = 2.0 + 0.1 * np.sin(2 * np.pi * t / 15.0).repeat(4)
    bvp_t = np.arange(60 * 64) / 64.0
    bvp = np.sin(2 * np.pi * 1.2 * bvp_t)
    temp_t = np.arange(60 * 4) / 4.0
    temp = 32.0 + 0.05 * np.sin(2 * np.pi * temp_t / 30.0)
    acc_t = np.arange(60 * 32) / 32.0
    acc = np.column_stack(
        (0.01 * np.sin(acc_t), 0.01 * np.cos(acc_t), np.ones_like(acc_t))
    )
    return eda, bvp, temp, acc


def test_schema_matches_fitted_model_exactly():
    model, columns = load_artifacts()
    assert len(columns) == 63
    assert list(model.feature_names_in_) == columns


def test_feature_extractor_emits_all_63_finite_features_in_schema_order():
    features = extract_window_features(*_signals())
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))[
        "feature_columns_in_order"
    ]
    assert len(features) == 63
    assert list(features) == schema
    assert all(np.isfinite(value) for value in features.values())


def test_prediction_smoke_test_reports_raw_probability_not_calibrated_confidence():
    result = predict_window(*_signals())
    assert result["model"] == "LogisticRegression"
    assert result["label"] in {"baseline", "stress"}
    assert 0.0 <= result["stress_probability"] <= 1.0
    assert result["probability_is_calibrated"] is False
    assert result["deployment_status"] == "research_candidate_not_hardware_validated"


def test_predict_rejects_missing_or_extra_columns():
    features = extract_window_features(*_signals())
    with pytest.raises(ValueError, match="exactly the 63"):
        predict_features({key: value for i, (key, value) in enumerate(features.items()) if i})
    with pytest.raises(ValueError, match="exactly the 63"):
        predict_features(dict(features, unexpected=1.0))


def test_predict_rejects_non_finite_values():
    features = extract_window_features(*_signals())
    features["EDA_mean"] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        predict_features(features)


def test_extractor_rejects_short_signal():
    eda, bvp, temp, acc = _signals()
    with pytest.raises(ValueError, match="EDA has"):
        extract_window_features(eda[:100], bvp, temp, acc)


def test_extractor_rejects_invalid_acceleration_shape():
    eda, bvp, temp, acc = _signals()
    with pytest.raises(ValueError, match=r"shape \(samples, 3\)"):
        extract_window_features(eda, bvp, temp, acc[:, :2])


def test_extractor_rejects_signals_outside_exact_sixty_second_window():
    eda, bvp, temp, acc = _signals()
    with pytest.raises(ValueError, match="exactly 240"):
        extract_window_features(np.append(eda, eda[-1]), bvp, temp, acc)
    with pytest.raises(ValueError, match="exactly 1920"):
        extract_window_features(eda, bvp, temp, acc[:-1])


def test_extractor_does_not_bridge_a_dropout_when_computing_adjacent_deltas():
    eda, bvp, temp, acc = _signals()
    eda = eda.copy()
    eda[50] = np.nan
    expected_pairs = np.isfinite(eda[:-1]) & np.isfinite(eda[1:])
    expected_differences = np.diff(eda)[expected_pairs]

    features = extract_window_features(eda, bvp, temp, acc)

    assert features["EDA_diff_std"] == pytest.approx(float(np.std(expected_differences)))


def test_extractor_requires_at_least_eighty_percent_finite_samples():
    eda, bvp, temp, acc = _signals()
    eda = eda.copy()
    eda[:50] = np.nan
    with pytest.raises(ValueError, match="at least 192"):
        extract_window_features(eda, bvp, temp, acc)



def test_extractor_rejects_multidimensional_scalar_signal_arrays():
    eda, bvp, temp, acc = _signals()
    with pytest.raises(ValueError, match="one-dimensional"):
        extract_window_features(eda.reshape(-1, 1), bvp, temp, acc)
