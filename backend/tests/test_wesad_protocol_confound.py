import numpy as np
import pandas as pd
import pytest

from ml_model.analyze_wesad_protocol_confound import analyze_frame


def _ordered_protocol_frame():
    rows = []
    rng = np.random.default_rng(11)
    for subject in range(8):
        for window in range(30):
            stress = int(window >= 15)
            rows.append({
                "subject_id": f"P{subject:02d}",
                "window_start_sec": float(window * 30),
                "target_stress": stress,
                "condition": "stress" if stress else "baseline",
                **{f"feature_{index}": float(rng.normal()) for index in range(63)},
            })
    return pd.DataFrame(rows)


def test_time_only_audit_detects_ordered_baseline_then_stress_protocol():
    report = analyze_frame(_ordered_protocol_frame())
    assert report["condition_column_is_direct_label_alias"] is True
    assert report["baseline_windows_all_precede_stress_windows"] is True
    assert report["time_only_cross_validation"]["five_fold_grouped"]["balanced_accuracy"] > 0.95
    assert report["time_only_cross_validation"]["leave_one_participant_out"]["balanced_accuracy"] > 0.95
    assert "CRITICAL PROTOCOL/TIME CONFOUND" in report["interpretation"]


def test_time_only_audit_fails_closed_on_missing_timestamps():
    frame = _ordered_protocol_frame()
    frame.loc[0, "window_start_sec"] = np.nan
    with pytest.raises(ValueError, match="Missing window timestamps"):
        analyze_frame(frame)


def test_time_only_audit_fails_closed_on_missing_subject_identity():
    frame = _ordered_protocol_frame()
    frame.loc[0, "subject_id"] = None
    with pytest.raises(ValueError, match="Missing subject IDs"):
        analyze_frame(frame)



def test_time_only_audit_rejects_non_finite_timestamps():
    frame = _ordered_protocol_frame()
    frame.loc[0, "window_start_sec"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        analyze_frame(frame)


def test_time_only_audit_rejects_duplicate_normalized_subject_window_keys():
    frame = _ordered_protocol_frame()
    frame.loc[1, "subject_id"] = " P00 "
    frame.loc[1, "window_start_sec"] = "0.0"
    with pytest.raises(ValueError, match="Duplicate subject/window"):
        analyze_frame(frame)
