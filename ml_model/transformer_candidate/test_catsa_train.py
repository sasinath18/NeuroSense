"""Fast regression tests for the optional CATSA research pipeline."""
from __future__ import annotations

import unittest
import warnings

import numpy as np

from ml_model.transformer_candidate.catsa_train import (
    _safe_moments,
    _signal_stats,
    extract_window_features,
)


class SafeMomentTests(unittest.TestCase):
    def test_constant_signal_returns_zero_moments_without_runtime_warning(self):
        values = np.full(240, 35.0, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            stats = _signal_stats("temp", values, sample_rate=4.0)
        self.assertEqual(stats["temp_skew"], 0.0)
        self.assertEqual(stats["temp_kurtosis"], 0.0)

    def test_varying_signal_moments_are_finite(self):
        values = np.linspace(-2.0, 3.0, 240) ** 3
        skew_value, kurtosis_value = _safe_moments(values)
        self.assertTrue(np.isfinite(skew_value))
        self.assertTrue(np.isfinite(kurtosis_value))
        self.assertGreater(skew_value, 0.0)


class FeatureContractTests(unittest.TestCase):
    def test_one_minute_multimodal_window_has_99_finite_features(self):
        duration = 60.0
        bvp_rate, acc_rate, eda_rate, temp_rate, hr_rate = 64.0, 32.0, 4.0, 4.0, 1.0
        bvp_t = np.arange(int(duration * bvp_rate)) / bvp_rate
        acc_t = np.arange(int(duration * acc_rate)) / acc_rate
        eda_t = np.arange(int(duration * eda_rate)) / eda_rate
        temp_t = np.arange(int(duration * temp_rate)) / temp_rate
        hr_t = np.arange(int(duration * hr_rate)) / hr_rate
        signals = {
            "bvp": {"data": (0.5 * np.sin(2 * np.pi * 1.2 * bvp_t))[:, None], "start": 0.0, "rate": bvp_rate},
            "acc": {"data": np.column_stack((np.sin(acc_t), np.cos(acc_t), 0.2 * np.sin(2 * acc_t))), "start": 0.0, "rate": acc_rate},
            "eda": {"data": (1.0 + 0.2 * np.sin(0.1 * eda_t))[:, None], "start": 0.0, "rate": eda_rate},
            "temp": {"data": (32.0 + 0.02 * np.sin(0.05 * temp_t))[:, None], "start": 0.0, "rate": temp_rate},
            "hr": {"data": (72.0 + 2.0 * np.sin(0.03 * hr_t))[:, None], "start": 0.0, "rate": hr_rate},
        }
        features = extract_window_features(signals, absolute_start=0.0)
        self.assertEqual(len(features), 99)
        self.assertTrue(np.isfinite(np.asarray(list(features.values()))).all())
        self.assertFalse(any("timestamp" in key or "participant" in key for key in features))

    def test_incomplete_channel_window_fails_closed(self):
        signals = {
            "bvp": {"data": np.ones((100, 1)), "start": 0.0, "rate": 64.0},
            "acc": {"data": np.ones((1920, 3)), "start": 0.0, "rate": 32.0},
            "eda": {"data": np.ones((240, 1)), "start": 0.0, "rate": 4.0},
            "temp": {"data": np.ones((240, 1)), "start": 0.0, "rate": 4.0},
            "hr": {"data": np.ones((60, 1)), "start": 0.0, "rate": 1.0},
        }
        with self.assertRaises(ValueError):
            extract_window_features(signals, absolute_start=0.0)


if __name__ == "__main__":
    unittest.main()
