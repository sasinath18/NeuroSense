from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_model.train_model import split_dataset


def make_grouped_wearable_dataset(participants: int = 6) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    rows = []
    for participant_index in range(participants):
        for label in ("baseline", "stress"):
            for sample_index in range(5):
                rows.append({
                    "participant_id": f"S{participant_index + 2}",
                    "stress_label": label,
                    "signal": float(label == "stress") + participant_index * 0.01 + sample_index * 0.001,
                })
    frame = pd.DataFrame(rows)
    features = pd.DataFrame({"signal": frame["signal"].to_numpy()})
    labels = frame["stress_label"].copy()
    return features, labels, frame


def test_wearable_training_split_keeps_each_participant_in_one_side_only():
    features, labels, frame = make_grouped_wearable_dataset()
    train_x, test_x, train_y, test_y = split_dataset(features, labels, frame)

    train_participants = set(frame.loc[train_x.index, "participant_id"])
    test_participants = set(frame.loc[test_x.index, "participant_id"])

    assert train_participants
    assert test_participants
    assert train_participants.isdisjoint(test_participants)
    assert train_y.nunique() == 2
    assert test_y.nunique() == 2
    assert len(train_x) + len(test_x) == len(frame)


def test_wearable_training_refuses_record_level_fallback_without_participant_id():
    features, labels, frame = make_grouped_wearable_dataset()
    with pytest.raises(ValueError, match="requires participant_id"):
        split_dataset(features, labels, frame.drop(columns=["participant_id"]))


def test_wearable_training_refuses_missing_participant_identity():
    features, labels, frame = make_grouped_wearable_dataset()
    frame.loc[0, "participant_id"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        split_dataset(features, labels, frame)


def test_wearable_training_refuses_blank_participant_identity():
    features, labels, frame = make_grouped_wearable_dataset()
    frame.loc[0, "participant_id"] = "  "
    with pytest.raises(ValueError, match="empty values"):
        split_dataset(features, labels, frame)


def test_wearable_training_requires_at_least_four_participants():
    features, labels, frame = make_grouped_wearable_dataset(participants=3)
    with pytest.raises(ValueError, match="at least 4 labelled participants"):
        split_dataset(features, labels, frame)


def test_wearable_training_refuses_splits_that_drop_a_class_from_either_side():
    rows = []
    for participant in ("S1", "S2", "S3", "S4"):
        label = "stress" if participant == "S1" else "baseline"
        for sample_index in range(10):
            rows.append({
                "participant_id": participant,
                "stress_label": label,
                "signal": float(sample_index),
            })
    frame = pd.DataFrame(rows)
    features = frame[["signal"]].copy()
    labels = frame["stress_label"].copy()

    with pytest.raises(ValueError, match="containing all required classes"):
        split_dataset(features, labels, frame)
