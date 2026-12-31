from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml_model.train_model import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "ml_model" / "neurosense_stress_model.joblib"
REPORT_PATH = ROOT / "ml_model" / "model_evaluation.json"


def test_production_random_forest_artifact_loads_with_eight_feature_contract():
    assert MODEL_PATH.is_file(), "Production wearable model artifact is missing."
    model = joblib.load(MODEL_PATH)

    assert callable(getattr(model, "predict", None))
    assert int(getattr(model, "n_features_in_", -1)) == len(FEATURE_COLUMNS) == 8
    if getattr(model, "feature_names_in_", None) is not None:
        assert list(model.feature_names_in_) == FEATURE_COLUMNS

    sample = pd.DataFrame(
        [np.zeros(len(FEATURE_COLUMNS), dtype=float)],
        columns=FEATURE_COLUMNS,
    )
    prediction = model.predict(sample)
    assert prediction.shape == (1,)
    assert str(prediction[0]) in {str(value) for value in model.classes_}


def test_production_evaluation_report_counts_and_metrics_are_internally_consistent():
    assert REPORT_PATH.is_file(), "Production model evaluation report is missing."
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert report["model"] == "RandomForestClassifier"
    assert report["participant_level_split"] is True
    assert report["total_records"] == (
        report["training_records"] + report["testing_records"]
    )

    matrix = np.asarray(report["confusion_matrix"], dtype=int)
    assert matrix.shape == (2, 2)
    assert int(matrix.sum()) == report["testing_records"]
    accuracy = float(np.trace(matrix) / matrix.sum())
    assert math.isclose(accuracy, float(report["accuracy"]), rel_tol=0, abs_tol=1e-12)

    class_f1 = []
    for index in range(2):
        true_support = int(matrix[index, :].sum())
        predicted_support = int(matrix[:, index].sum())
        true_positive = int(matrix[index, index])
        denominator = true_support + predicted_support
        class_f1.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    macro_f1 = float(np.mean(class_f1))
    assert math.isclose(macro_f1, float(report["macro_f1"]), rel_tol=0, abs_tol=1e-12)
    assert "test split only" in report["evaluation_note"].lower()



def test_final_random_forest_refit_uses_all_labeled_rows_after_validation():
    from ml_model.train_model import FEATURE_COLUMNS, fit_final_model

    values = np.arange(20 * len(FEATURE_COLUMNS), dtype=float).reshape(20, -1)
    frame = pd.DataFrame(values, columns=FEATURE_COLUMNS)
    frame.loc[19, FEATURE_COLUMNS[0]] = np.nan
    labels = pd.Series([0, 1] * 10)

    model = fit_final_model(frame, labels)

    expected_median = float(frame[FEATURE_COLUMNS[0]].median())
    actual_median = float(model.named_steps["imputer"].statistics_[0])
    assert actual_median == expected_median
    assert int(model.named_steps["classifier"].n_features_in_) == len(FEATURE_COLUMNS)
    assert set(model.classes_) == {0, 1}
