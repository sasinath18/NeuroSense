from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_model.evaluate_wesad_window_groupkfold import (
    create_candidate, evaluate_frame, load_feature_schema, validate_frame,
)


FEATURE_COLUMNS = load_feature_schema()


def _frame(subjects: int = 10, windows_per_subject: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for subject in range(subjects):
        for window in range(windows_per_subject):
            label = int(window >= windows_per_subject // 2)
            feature_values = rng.normal(size=63)
            feature_values[0] += 2.0 * label
            rows.append({
                "subject_id": f"S{subject:02d}",
                "window_start_sec": float(window * 30),
                "target_stress": label,
                "condition": "stress" if label else "baseline",
                **dict(zip(FEATURE_COLUMNS, feature_values)),
            })
    return pd.DataFrame(rows)


def test_grouped_evaluator_enforces_exact_63_feature_contract():
    frame = _frame()
    features, labels, groups = validate_frame(frame)
    assert len(features) == 63
    assert set(np.unique(labels)) == {0, 1}
    assert len(set(groups)) == 10


def test_candidate_pipeline_matches_packaged_training_recipe():
    pipeline = create_candidate()
    assert pipeline.named_steps["scale"].__class__.__name__ == "RobustScaler"
    model = pipeline.named_steps["model"]
    assert model.C == 0.5
    assert model.class_weight == "balanced"
    assert model.max_iter == 2000


def test_grouped_evaluation_generates_one_oof_prediction_per_row_without_subject_leakage():
    frame = _frame()
    summary, oof, folds, participants = evaluate_frame(frame)
    assert summary["validation"] == "5-fold StratifiedGroupKFold"
    assert summary["participant_leakage_check"] == "passed"
    assert summary["rows"] == len(frame)
    assert summary["participants"] == 10
    assert summary["features"] == 63
    assert len(oof) == len(frame)
    assert len(folds) == 5
    assert len(participants) == 10
    assert set(oof["predicted_stress"].unique()) <= {0, 1}
    assert oof["stress_probability"].between(0.0, 1.0).all()
    assert all(len(row["participants"]) >= 1 for row in summary["folds"])
    assert sum(row["windows"] for row in summary["folds"]) == len(frame)


def test_grouped_evaluator_rejects_duplicate_subject_window_keys():
    frame = _frame()
    frame.loc[1, "window_start_sec"] = frame.loc[0, "window_start_sec"]
    with pytest.raises(ValueError, match="Duplicate subject/window"):
        validate_frame(frame)


def test_grouped_evaluator_rejects_missing_participant_identity():
    frame = _frame()
    frame.loc[0, "subject_id"] = None
    with pytest.raises(ValueError, match="Missing subject_id"):
        validate_frame(frame)


def test_grouped_evaluator_rejects_wrong_feature_count():
    frame = _frame().drop(columns=[FEATURE_COLUMNS[-1]])
    with pytest.raises(ValueError, match="exactly 63 WESAD features"):
        validate_frame(frame)



def test_grouped_evaluator_rejects_non_finite_timestamps():
    frame = _frame()
    frame.loc[0, "window_start_sec"] = np.inf
    with pytest.raises(ValueError, match="finite numeric values"):
        validate_frame(frame)


def test_grouped_evaluator_rejects_duplicate_keys_after_subject_and_timestamp_normalization():
    frame = _frame()
    frame.loc[1, "subject_id"] = " S00 "
    frame.loc[1, "window_start_sec"] = "0.0"
    with pytest.raises(ValueError, match="Duplicate subject/window"):
        validate_frame(frame)


def test_grouped_evaluator_rejects_feature_order_that_differs_from_packaged_schema():
    frame = _frame()
    features = list(reversed(FEATURE_COLUMNS))
    metadata = ["subject_id", "window_start_sec", "target_stress", "condition"]
    frame = frame[metadata + features]
    with pytest.raises(ValueError, match="feature names/order"):
        validate_frame(frame)



def test_grouped_evaluator_reports_undefined_fold_auc_without_crashing():
    frame = _frame(subjects=5, windows_per_subject=10)
    for subject in range(5):
        mask = frame["subject_id"].eq(f"S{subject:02d}")
        label = int(subject >= 3)
        frame.loc[mask, "target_stress"] = label
        frame.loc[mask, "condition"] = "stress" if label else "baseline"

    summary, _, folds, _ = evaluate_frame(frame)
    assert summary["metrics"]["roc_auc"] >= 0.0
    assert folds["roc_auc"].isna().all()
