from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_model.evaluate_wesad_window_loso import load_feature_schema, validate


FEATURE_COLUMNS = load_feature_schema()


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(23)
    rows = []
    for subject in range(4):
        for window in range(12):
            label = int(window >= 6)
            values = rng.normal(size=len(FEATURE_COLUMNS))
            values[0] += 1.5 * label
            rows.append({
                "subject_id": f"S{subject:02d}",
                "window_start_sec": float(window * 30),
                "target_stress": label,
                "condition": "stress" if label else "baseline",
                **dict(zip(FEATURE_COLUMNS, values)),
            })
    return pd.DataFrame(rows)


def test_loso_validator_accepts_the_ordered_packaged_63_feature_contract():
    features, labels, groups = validate(_frame())
    assert features == FEATURE_COLUMNS
    assert set(np.unique(labels)) == {0, 1}
    assert groups.nunique() == 4


def test_loso_validator_rejects_non_finite_timestamps():
    frame = _frame()
    frame.loc[0, "window_start_sec"] = np.inf
    with pytest.raises(ValueError, match="finite numeric values"):
        validate(frame)


def test_loso_validator_rejects_duplicate_normalized_subject_window_keys():
    frame = _frame()
    frame.loc[1, "subject_id"] = " S00 "
    frame.loc[1, "window_start_sec"] = "0.0"
    with pytest.raises(ValueError, match="Duplicate subject/window"):
        validate(frame)


def test_loso_validator_rejects_incorrect_feature_names_or_order():
    frame = _frame()
    frame = frame.rename(columns={FEATURE_COLUMNS[0]: "unexpected_feature"})
    with pytest.raises(ValueError, match="feature names/order"):
        validate(frame)



def test_loso_validator_normalizes_numeric_features_on_the_frame_used_by_run():
    frame = _frame()
    feature = FEATURE_COLUMNS[0]
    frame.loc[0, feature] = "not-a-number"

    validate(frame)

    assert pd.isna(frame.loc[0, feature])
