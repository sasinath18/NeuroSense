import numpy as np
import pandas as pd
import pytest

from ml_model.transformer_candidate.data import build_sequences

FEATURES = [f"f{i}" for i in range(3)]

def sample_frame():
    rows = []
    for subject in ["P1", "P2"]:
        for i in range(8):
            label = 0 if i < 4 else 1
            rows.append({
                "subject_id": subject, "window_start_sec": float(i * 30),
                "target_stress": label, "condition": "baseline" if label == 0 else "stress",
                **{name: float(i + j) for j, name in enumerate(FEATURES)},
            })
    return pd.DataFrame(rows)

def test_sequences_keep_subject_condition_and_label_boundaries():
    result = build_sequences(sample_frame(), FEATURES, sequence_length=3, step_seconds=30)
    assert result.X.shape == (8, 3, 3)
    assert set(result.y) == {0, 1}
    assert set(result.groups) == {"P1", "P2"}

def test_sequences_skip_time_gaps():
    frame = sample_frame()
    frame.loc[(frame.subject_id == "P1") & (frame.window_start_sec == 60), "window_start_sec"] = 75
    result = build_sequences(frame, FEATURES, sequence_length=3, step_seconds=30)
    assert not any((result.groups == "P1") & (result.start_seconds == 30))

def test_sequences_reject_missing_or_nonfinite_features():
    with pytest.raises(ValueError, match="Missing required columns"):
        build_sequences(sample_frame().drop(columns=[FEATURES[0]]), FEATURES)
    frame = sample_frame()
    frame.loc[0, FEATURES[0]] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        build_sequences(frame, FEATURES)

def test_sequences_reject_duplicate_subject_timestamps():
    frame = sample_frame()
    frame.loc[1, "window_start_sec"] = 0
    with pytest.raises(ValueError, match="Duplicate window timestamps"):
        build_sequences(frame, FEATURES)

def test_transformer_forward_shape_when_pytorch_is_installed():
    torch = pytest.importorskip("torch")
    from ml_model.transformer_candidate.model import SmallTransformerEncoder
    model = SmallTransformerEncoder(n_features=63, sequence_length=4)
    assert tuple(model(torch.zeros(2, 4, 63)).shape) == (2,)
