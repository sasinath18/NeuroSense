"""Synthetic regression tests; no participant-level data are stored in the repo."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from ml_model.qol_stress_research.qol_stress_train import (
    ALL_FEATURES,
    build_grouped_splits,
    build_phase_feature_table,
    extract_eda_features,
    parse_waveform_samples,
)


def waveform_string(seed: int) -> str:
    rng = np.random.default_rng(seed)
    t = np.arange(7500, dtype=np.float64) / 250.0
    signal = 100.0 + 8.0 * np.sin(2 * np.pi * 1.2 * t) + rng.normal(0, 0.3, size=t.size)
    return ",".join(f"{value:.5f}" for value in signal)


class WaveformTests(unittest.TestCase):
    def test_waveform_parser_accepts_approximately_thirty_seconds(self):
        values = parse_waveform_samples(waveform_string(42))
        self.assertEqual(values.size, 7500)
        self.assertTrue(np.isfinite(values).all())

    def test_waveform_parser_rejects_short_corrupt_recording(self):
        with self.assertRaises(ValueError):
            parse_waveform_samples("1,2,3,4,5")


class EdaFeatureTests(unittest.TestCase):
    def test_repeated_time_markers_are_preserved_and_trend_uses_unique_times(self):
        frame = pd.DataFrame({
            "time_sec": [0, 0, 5, 5, 10, 10, 15, 15, 20, 20],
            "valid_data": [True] * 10,
            "scl_avg": [10, 10.2, 11, 11.2, 12, 12.2, 13, 13.2, 14, 14.2],
        })
        features = extract_eda_features(frame)
        self.assertAlmostEqual(features["eda_scl_time_slope_units_per_s"], 0.2, places=5)
        self.assertAlmostEqual(features["eda_scl_mean_device_units"], 12.1, places=5)

    def test_invalid_eda_rows_are_excluded(self):
        frame = pd.DataFrame({
            "time_sec": [0, 5, 10, 15, 20, 25],
            "valid_data": [True, True, False, True, True, True],
            "scl_avg": [10, 11, 9999, 13, 14, 15],
        })
        features = extract_eda_features(frame)
        self.assertLess(features["eda_scl_p90_device_units"], 100.0)


class JoinAndSplitTests(unittest.TestCase):
    def test_phase_join_excludes_incomplete_stai_and_keeps_missing_eda_as_missing(self):
        ecg_rows = []
        stai_rows = []
        eda_rows = []
        for index in range(12):
            username = f"participant-{index:02d}"
            for phase_index, phase in enumerate(("relax", "stress")):
                ecg_rows.append({
                    "username": username,
                    "phase": phase,
                    "heart_rate": 65 + index + phase_index,
                    "waveform_samples": waveform_string(index * 2 + phase_index),
                })
                stai_rows.append({
                    "username": username,
                    "phase": phase,
                    "score": 28 + (index % 5) * 3 + phase_index * 8,
                    "incomplete_form": 1 if (index == 0 and phase == "stress") else 0,
                })
                if not (index == 1 and phase == "stress") and not (index == 2 and phase == "relax"):
                    for time_sec in (0, 5, 10, 15, 20):
                        eda_rows.append({
                            "username": username,
                            "phase": phase,
                            "time_sec": time_sec,
                            "valid_data": True,
                            "scl_avg": 30 + index + phase_index + time_sec * 0.1,
                        })
        table, audit = build_phase_feature_table(
            pd.DataFrame(ecg_rows),
            pd.DataFrame(eda_rows),
            pd.DataFrame(stai_rows),
        )
        self.assertEqual(audit["stai_incomplete_forms_excluded"], 1)
        self.assertTrue(table["eda_scl_mean_device_units"].isna().any())
        self.assertEqual(table["username"].nunique(), 12)
        self.assertTrue(all(name in table.columns for name in ALL_FEATURES))

    def test_grouped_splits_never_share_participants(self):
        rng = np.random.default_rng(42)
        groups = np.repeat([f"user-{i}" for i in range(20)], 2)
        y = np.tile([0, 1], 20)
        frame = pd.DataFrame({"signal": rng.normal(size=len(y))})
        splits = build_grouped_splits(frame, y, groups, seed=13, n_splits=5)
        self.assertEqual(len(splits), 5)
        for train_idx, test_idx in splits:
            self.assertFalse(set(groups[train_idx]) & set(groups[test_idx]))
            self.assertEqual(set(np.unique(y[train_idx])), {0, 1})


if __name__ == "__main__":
    unittest.main()
