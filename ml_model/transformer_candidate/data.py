"""Leakage-aware sequence construction for WESAD feature windows."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

METADATA = {"subject_id", "window_start_sec", "target_stress", "condition"}

@dataclass(frozen=True)
class SequenceBatch:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    start_seconds: np.ndarray
    feature_columns: tuple[str, ...]

def build_sequences(frame: pd.DataFrame, feature_columns: Iterable[str], sequence_length: int = 4, step_seconds: float = 30.0) -> SequenceBatch:
    """Build contiguous, same-subject, same-condition, same-label sequences."""
    columns = tuple(feature_columns)
    missing = sorted((METADATA | set(columns)) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if sequence_length < 2 or step_seconds <= 0 or not columns or len(set(columns)) != len(columns):
        raise ValueError("Invalid sequence length, step, or feature schema")
    df = frame.copy()
    if df.subject_id.isna().any() or df.subject_id.astype(str).str.strip().eq("").any():
        raise ValueError("subject_id contains missing or empty values")
    if df.window_start_sec.isna().any() or df.target_stress.isna().any():
        raise ValueError("Window timestamps and labels must be present")
    y = pd.to_numeric(df.target_stress, errors="coerce")
    if y.isna().any() or not set(y.astype(int).unique()).issubset({0, 1}) or not np.all(y == y.astype(int)):
        raise ValueError("target_stress must contain integer labels 0 and 1 only")
    values = df.loc[:, columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Feature columns contain missing or non-finite values")
    df.loc[:, columns] = values
    df["subject_id"] = df.subject_id.astype(str)
    df["condition"] = df.condition.astype(str)
    df["target_stress"] = y.astype(int)
    df = df.sort_values(["subject_id", "window_start_sec"], kind="stable")

    sequences, labels, groups, starts = [], [], [], []
    for subject, group in df.groupby("subject_id", sort=True):
        group = group.reset_index(drop=True)
        times = group.window_start_sec.to_numpy(dtype=float)
        if len(np.unique(times)) != len(times):
            raise ValueError(f"Duplicate window timestamps for participant {subject}")
        labels_array = group.target_stress.to_numpy(dtype=int)
        condition_array = group.condition.to_numpy(dtype=str)
        feature_array = group.loc[:, columns].to_numpy(dtype=np.float32)
        for i in range(len(group) - sequence_length + 1):
            j = i + sequence_length
            if not np.allclose(np.diff(times[i:j]), step_seconds, rtol=0, atol=1e-6):
                continue
            if np.unique(labels_array[i:j]).size != 1 or np.unique(condition_array[i:j]).size != 1:
                continue
            sequences.append(feature_array[i:j])
            labels.append(int(labels_array[i]))
            groups.append(subject)
            starts.append(float(times[i]))
    if not sequences:
        raise ValueError("No valid contiguous same-label sequences found")
    X = np.stack(sequences).astype(np.float32)
    y_out = np.asarray(labels, dtype=np.int64)
    if set(np.unique(y_out)) != {0, 1}:
        raise ValueError("Built sequences must contain both baseline and stress labels")
    return SequenceBatch(X, y_out, np.asarray(groups, dtype=str), np.asarray(starts, dtype=float), columns)
