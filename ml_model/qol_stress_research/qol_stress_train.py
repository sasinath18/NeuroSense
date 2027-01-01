"""Exploratory participant-held-out analysis of PhysioNet QoL_Stress v1.1.0.

Primary target: phase-specific STAI-S high state-anxiety category (score >= 36),
using only complete questionnaires. This is not a clinical diagnosis or a
validated stress detector. The separate RELAX/STRESS protocol label is metadata
and is not the target for the primary analysis.

ECG and EDA are phase-end scans; HR export is not joined because the dataset
authors document clock-alignment failures and partial coverage. EDA timestamps
are preserved as supplied (repeated values, typically 5-6 seconds apart).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATASET_NAME = "QoL_Stress: A Multimodal Dataset of Physiological and Self-Reported Stress Responses"
DATASET_VERSION = "1.1.0"
DATASET_URL = "https://www.physionet.org/content/qol-stress/1.1.0/"
DATASET_DOI = "10.13026/77d1-qx05"
DATASET_LICENSE = "CC BY 4.0"
ECG_SAMPLE_RATE_HZ = 250.0
MIN_ECG_SAMPLES = 7000
MAX_ECG_SAMPLES = 8000
STAI_HIGH_ANXIETY_THRESHOLD = 36
N_SPLITS = 5
SEED = 42

ECG_FEATURES = [
    "ecg_vendor_hr_bpm",
    "ecg_mean_device_units",
    "ecg_std_device_units",
    "ecg_median_device_units",
    "ecg_iqr_device_units",
    "ecg_p10_device_units",
    "ecg_p90_device_units",
    "ecg_rms_device_units",
    "ecg_range_device_units",
    "ecg_diff_std_device_units",
    "ecg_power_0p5_5_hz",
    "ecg_power_5_15_hz",
    "ecg_power_15_40_hz",
]
EDA_FEATURES = [
    "eda_scl_mean_device_units",
    "eda_scl_std_device_units",
    "eda_scl_median_device_units",
    "eda_scl_p10_device_units",
    "eda_scl_p90_device_units",
    "eda_scl_iqr_device_units",
    "eda_scl_range_device_units",
    "eda_scl_cv",
    "eda_scl_time_slope_units_per_s",
    "eda_scl_first_last_delta_device_units",
]
ALL_FEATURES = ECG_FEATURES + EDA_FEATURES
KEY_COLUMNS = ["username", "phase"]
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


class DatasetSchemaError(ValueError):
    """Raised when the public dataset schema differs from the documented contract."""


def _require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise DatasetSchemaError(f"{label} is missing required columns: {missing}")


def _normalise_phase(value: Any) -> str:
    phase = str(value).strip().lower()
    if phase not in {"relax", "stress"}:
        raise DatasetSchemaError(f"Unexpected phase value: {value!r}")
    return phase


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def _finite_number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def parse_waveform_samples(value: Any) -> np.ndarray:
    """Parse ECG waveform_samples without assuming a particular list format."""
    if isinstance(value, (list, tuple, np.ndarray)):
        values = np.asarray(value, dtype=np.float64).reshape(-1)
    else:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            raise DatasetSchemaError("ECG waveform_samples is empty")
        tokens = NUMBER_PATTERN.findall(str(value))
        if not tokens:
            raise DatasetSchemaError("ECG waveform_samples contains no numeric values")
        values = np.asarray(tokens, dtype=np.float64)

    values = values[np.isfinite(values)]
    if values.size < MIN_ECG_SAMPLES or values.size > MAX_ECG_SAMPLES:
        raise DatasetSchemaError(
            f"Unexpected ECG sample count {values.size}; expected {MIN_ECG_SAMPLES}-{MAX_ECG_SAMPLES}"
        )
    if float(np.std(values)) <= 1e-12:
        raise DatasetSchemaError("ECG waveform is constant or numerically degenerate")
    return values


def extract_ecg_features(waveform: Any, vendor_hr: Any) -> dict[str, float]:
    """Extract descriptive features; waveform units are device units, not mV."""
    signal = parse_waveform_samples(waveform)
    centered = signal - float(np.mean(signal))
    q25, q75 = np.quantile(signal, [0.25, 0.75])
    q10, q90 = np.quantile(signal, [0.10, 0.90])
    heart_rate = _finite_number(vendor_hr)
    if not np.isfinite(heart_rate) or not (30.0 <= heart_rate <= 220.0):
        heart_rate = float("nan")

    frequencies, power = welch(
        centered,
        fs=ECG_SAMPLE_RATE_HZ,
        nperseg=min(1024, centered.size),
        detrend="constant",
    )

    def band_power(low: float, high: float) -> float:
        mask = (frequencies >= low) & (frequencies < high)
        if int(mask.sum()) < 2:
            return 0.0
        result = float(np.trapezoid(power[mask], frequencies[mask]))
        return result if np.isfinite(result) else 0.0

    delta = np.diff(signal)
    return {
        "ecg_vendor_hr_bpm": heart_rate,
        "ecg_mean_device_units": float(np.mean(signal)),
        "ecg_std_device_units": float(np.std(signal)),
        "ecg_median_device_units": float(np.median(signal)),
        "ecg_iqr_device_units": float(q75 - q25),
        "ecg_p10_device_units": float(q10),
        "ecg_p90_device_units": float(q90),
        "ecg_rms_device_units": float(np.sqrt(np.mean(np.square(centered)))),
        "ecg_range_device_units": float(np.ptp(signal)),
        "ecg_diff_std_device_units": float(np.std(delta)),
        "ecg_power_0p5_5_hz": band_power(0.5, 5.0),
        "ecg_power_5_15_hz": band_power(5.0, 15.0),
        "ecg_power_15_40_hz": band_power(15.0, 40.0),
    }


def extract_eda_features(recording: pd.DataFrame) -> dict[str, float]:
    """Summarise valid SCL observations; do not resample repeated time markers."""
    _require_columns(recording, {"time_sec", "valid_data", "scl_avg"}, "EDA recording")
    valid = recording[recording["valid_data"].map(_as_bool)].copy()
    valid["time_sec"] = pd.to_numeric(valid["time_sec"], errors="coerce")
    valid["scl_avg"] = pd.to_numeric(valid["scl_avg"], errors="coerce")
    valid = valid.replace([np.inf, -np.inf], np.nan).dropna(subset=["time_sec", "scl_avg"])
    if len(valid) < 5:
        raise DatasetSchemaError("EDA recording has fewer than five valid timed observations")

    values = valid["scl_avg"].to_numpy(dtype=np.float64)
    unique_time = valid.groupby("time_sec", sort=True)["scl_avg"].mean().reset_index()
    t = unique_time["time_sec"].to_numpy(dtype=np.float64)
    y = unique_time["scl_avg"].to_numpy(dtype=np.float64)
    if len(t) >= 2 and float(np.ptp(t)) > 0:
        slope = float(np.polyfit(t, y, 1)[0])
        first_last = float(y[-1] - y[0])
    else:
        slope = float("nan")
        first_last = float("nan")

    mean_value = float(np.mean(values))
    std_value = float(np.std(values))
    q10, q25, median, q75, q90 = np.quantile(values, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "eda_scl_mean_device_units": mean_value,
        "eda_scl_std_device_units": std_value,
        "eda_scl_median_device_units": float(median),
        "eda_scl_p10_device_units": float(q10),
        "eda_scl_p90_device_units": float(q90),
        "eda_scl_iqr_device_units": float(q75 - q25),
        "eda_scl_range_device_units": float(np.ptp(values)),
        "eda_scl_cv": float(std_value / max(abs(mean_value), 1e-9)),
        "eda_scl_time_slope_units_per_s": slope,
        "eda_scl_first_last_delta_device_units": first_last,
    }


def _build_eda_map(eda: pd.DataFrame) -> tuple[dict[tuple[str, str], dict[str, float]], dict[str, int]]:
    _require_columns(eda, {"username", "phase", "time_sec", "valid_data", "scl_avg"}, "eda.csv")
    frame = eda.copy()
    frame["username"] = frame["username"].astype(str).str.strip()
    frame["phase"] = frame["phase"].map(_normalise_phase)

    features: dict[tuple[str, str], dict[str, float]] = {}
    skipped_recordings = 0
    for (username, phase), group in frame.groupby(KEY_COLUMNS, sort=True):
        try:
            features[(str(username), str(phase))] = extract_eda_features(group)
        except DatasetSchemaError:
            skipped_recordings += 1
    audit = {
        "eda_rows": int(len(frame)),
        "eda_phase_recordings": int(frame.groupby(KEY_COLUMNS).ngroups),
        "eda_recordings_with_features": int(len(features)),
        "eda_recordings_without_usable_features": int(skipped_recordings),
        "eda_valid_rows": int(frame["valid_data"].map(_as_bool).sum()),
    }
    return features, audit


def build_phase_feature_table(
    ecg: pd.DataFrame,
    eda: pd.DataFrame,
    stai: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join ECG/EDA scans and complete phase-specific STAI-S forms by subject+phase."""
    _require_columns(ecg, {"username", "phase", "waveform_samples", "heart_rate"}, "ecg.csv")
    _require_columns(stai, {"username", "phase", "score", "incomplete_form"}, "stai.csv")

    ecg_frame = ecg.copy()
    ecg_frame["username"] = ecg_frame["username"].astype(str).str.strip()
    ecg_frame["phase"] = ecg_frame["phase"].map(_normalise_phase)
    stai_frame = stai.copy()
    stai_frame["username"] = stai_frame["username"].astype(str).str.strip()
    stai_frame["phase"] = stai_frame["phase"].map(_normalise_phase)
    stai_frame["score"] = pd.to_numeric(stai_frame["score"], errors="coerce")
    incomplete_mask = stai_frame["incomplete_form"].map(_as_bool)
    missing_score_mask = ~np.isfinite(stai_frame["score"])
    complete_stai = stai_frame[~incomplete_mask & ~missing_score_mask].copy()

    if complete_stai.duplicated(KEY_COLUMNS).any():
        duplicates = int(complete_stai.duplicated(KEY_COLUMNS).sum())
        raise DatasetSchemaError(f"stai.csv has {duplicates} duplicate complete username/phase rows")
    if ecg_frame.duplicated(KEY_COLUMNS).any():
        duplicates = int(ecg_frame.duplicated(KEY_COLUMNS).sum())
        raise DatasetSchemaError(f"ecg.csv has {duplicates} duplicate username/phase rows")

    eda_map, eda_audit = _build_eda_map(eda)
    stai_map = {
        (str(row.username), str(row.phase)): float(row.score)
        for row in complete_stai.itertuples(index=False)
    }

    rows: list[dict[str, Any]] = []
    bad_ecg = 0
    no_complete_stai = 0
    no_eda = 0
    for row in ecg_frame.itertuples(index=False):
        key = (str(row.username), str(row.phase))
        if key not in stai_map:
            no_complete_stai += 1
            continue
        try:
            features = extract_ecg_features(row.waveform_samples, row.heart_rate)
        except DatasetSchemaError:
            bad_ecg += 1
            continue

        eda_features = eda_map.get(key)
        if eda_features is None:
            no_eda += 1
            eda_features = {name: float("nan") for name in EDA_FEATURES}
        rows.append({
            "username": key[0],
            "phase": key[1],
            "stai_score": stai_map[key],
            "stai_high_state_anxiety": int(stai_map[key] >= STAI_HIGH_ANXIETY_THRESHOLD),
            "protocol_phase_stress": int(key[1] == "stress"),
            **features,
            **eda_features,
        })

    table = pd.DataFrame(rows)
    if table.empty:
        raise DatasetSchemaError("No ECG phase rows remained after joining complete STAI-S forms")
    if set(table["stai_high_state_anxiety"].unique()) != {0, 1}:
        raise DatasetSchemaError("STAI threshold produced only one class; grouped binary evaluation is not possible")
    if table["username"].nunique() < N_SPLITS:
        raise DatasetSchemaError("Fewer than five participants remained after filtering")

    audit: dict[str, Any] = {
        "ecg_rows": int(len(ecg_frame)),
        "stai_rows": int(len(stai_frame)),
        "stai_incomplete_forms_excluded": int(incomplete_mask.sum()),
        "stai_missing_score_rows_excluded": int(missing_score_mask.sum()),
        "complete_stai_rows": int(len(complete_stai)),
        "ecg_rows_excluded_for_bad_waveform": int(bad_ecg),
        "ecg_rows_without_complete_stai": int(no_complete_stai),
        "phase_rows_in_analysis": int(len(table)),
        "participants_in_analysis": int(table["username"].nunique()),
        "rows_without_eda_features": int(no_eda),
        "paired_ecg_eda_rows": int(table["eda_scl_mean_device_units"].notna().sum()),
        "stai_high_anxiety_threshold": STAI_HIGH_ANXIETY_THRESHOLD,
        "stai_high_anxiety_rows": int(table["stai_high_state_anxiety"].sum()),
        "stai_low_anxiety_rows": int((table["stai_high_state_anxiety"] == 0).sum()),
        "protocol_phase_counts": {
            str(k): int(v) for k, v in table["phase"].value_counts().to_dict().items()
        },
        "eda": eda_audit,
        "phase_and_participant_are_metadata_only": True,
        "absolute_time_of_day_not_used_as_feature": True,
        "fitbit_continuous_hr_export_not_joined": True,
    }
    return table, audit


def build_grouped_splits(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray,
    seed: int = SEED,
    n_splits: int = N_SPLITS,
):
    """Return participant-disjoint, label-stratified folds."""
    y_values = np.asarray(y, dtype=np.int64)
    group_values = np.asarray(groups, dtype=str)
    unique_groups = np.unique(group_values)
    if len(unique_groups) < 2:
        raise ValueError("At least two participants are required for grouped evaluation")

    fold_count = min(n_splits, len(unique_groups))
    last_error: Exception | None = None
    for offset in range(12):
        splitter = StratifiedGroupKFold(
            n_splits=fold_count,
            shuffle=True,
            random_state=seed + offset,
        )
        try:
            splits = list(splitter.split(X, y_values, group_values))
        except ValueError as exc:
            last_error = exc
            continue
        valid = True
        for train_idx, test_idx in splits:
            if set(group_values[train_idx]) & set(group_values[test_idx]):
                raise RuntimeError("Participant leakage detected between train and test folds")
            if len(np.unique(y_values[train_idx])) < 2:
                valid = False
                break
        if valid:
            return splits
    raise ValueError(f"Unable to create participant-held-out folds with both training classes: {last_error}")


def _models(seed: int) -> dict[str, Pipeline]:
    imputer = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    return {
        "dummy_prior": Pipeline([
            ("imputer", imputer()),
            ("classifier", DummyClassifier(strategy="prior")),
        ]),
        "logistic_regression": Pipeline([
            ("imputer", imputer()),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=0.1, class_weight="balanced", max_iter=3000, random_state=seed
            )),
        ]),
        "extra_trees": Pipeline([
            ("imputer", imputer()),
            ("classifier", ExtraTreesClassifier(
                n_estimators=300,
                max_depth=4,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
    }


def _metric_dict(y_true: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    prediction = (probability >= 0.5).astype(np.int64)
    auc: float | None = (
        float(roc_auc_score(y_true, probability)) if len(np.unique(y_true)) == 2 else None
    )
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "high_anxiety_precision": float(precision_score(y_true, prediction, zero_division=0)),
        "high_anxiety_recall": float(recall_score(y_true, prediction, zero_division=0)),
        "high_anxiety_f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": auc,
        "mcc": float(matthews_corrcoef(y_true, prediction)),
        "confusion_matrix_labels_0_1": confusion_matrix(y_true, prediction, labels=[0, 1]).tolist(),
    }


def evaluate_modality(
    frame: pd.DataFrame,
    feature_columns: list[str],
    modality_name: str,
    seed: int = SEED,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate fixed baselines with participant-held-out OOF predictions."""
    if frame.empty or frame["username"].nunique() < 5:
        raise ValueError(f"Insufficient participant/sample coverage for modality {modality_name}")

    X = frame[feature_columns].replace([np.inf, -np.inf], np.nan).astype(float)
    y = frame["stai_high_state_anxiety"].to_numpy(dtype=np.int64)
    groups = frame["username"].astype(str).to_numpy()
    splits = build_grouped_splits(X, y, groups, seed=seed)
    models = _models(seed)
    predictions = {name: np.full(len(frame), np.nan, dtype=np.float64) for name in models}
    fold_reports: list[dict[str, Any]] = []

    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        if set(np.unique(y[train_idx])) != {0, 1}:
            raise ValueError(f"{modality_name} fold {fold_number} training data is missing an anxiety class")
        for model_name, model in _models(seed + fold_number).items():
            model.fit(X.iloc[train_idx], y[train_idx])
            class_order = list(model.named_steps["classifier"].classes_)
            positive_index = class_order.index(1)
            predictions[model_name][test_idx] = model.predict_proba(X.iloc[test_idx])[:, positive_index]

        fold_reports.append({
            "fold": fold_number,
            "held_out_participant_count": int(len(np.unique(groups[test_idx]))),
            "test_sample_count": int(len(test_idx)),
            "metrics": {
                model_name: _metric_dict(y[test_idx], probability[test_idx])
                for model_name, probability in predictions.items()
                if np.isfinite(probability[test_idx]).all()
            },
        })

    if any(not np.isfinite(values).all() for values in predictions.values()):
        raise RuntimeError(f"{modality_name} did not produce complete OOF predictions")

    overall = {
        name: _metric_dict(y, probability)
        for name, probability in predictions.items()
    }
    oof_rows = pd.DataFrame({
        "modality": modality_name,
        "participant_id_pseudonym": groups,
        "phase_metadata_only": frame["phase"].to_numpy(),
        "stai_score": frame["stai_score"].to_numpy(dtype=float),
        "high_state_anxiety_target": y,
    })
    for model_name, probability in predictions.items():
        oof_rows[f"{model_name}_probability_high_anxiety"] = probability

    report = {
        "target": "STAI-S high state-anxiety category (score >= 36); not a stress diagnosis",
        "validation": "5-fold StratifiedGroupKFold with participant IDs held out",
        "modality": modality_name,
        "sample_count": int(len(frame)),
        "participant_count": int(frame["username"].nunique()),
        "feature_count": int(len(feature_columns)),
        "feature_names": feature_columns,
        "class_counts": {
            "low_state_anxiety": int((y == 0).sum()),
            "high_state_anxiety": int((y == 1).sum()),
        },
        "overall_oof_metrics": overall,
        "folds": fold_reports,
        "probabilities_calibrated": False,
        "phase_and_participant_are_model_inputs": False,
    }
    return report, oof_rows


def run_experiment(data_root: Path, output_dir: Path, seed: int = SEED) -> dict[str, Any]:
    """Load official CSVs, evaluate three sensor configurations and save research outputs."""
    paths = [data_root / name for name in ("ecg.csv", "eda.csv", "stai.csv")]
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required dataset file is missing or empty: {path.name}")

    ecg, eda, stai = [pd.read_csv(path) for path in paths]
    table, dataset_audit = build_phase_feature_table(ecg, eda, stai)
    paired = table.dropna(subset=["eda_scl_mean_device_units"]).copy()
    if paired.empty:
        raise DatasetSchemaError("No paired ECG + EDA phase records available")

    modality_specs = [
        ("ecg_only", table, ECG_FEATURES),
        ("eda_only", paired, EDA_FEATURES),
        ("ecg_plus_eda", paired, ALL_FEATURES),
    ]
    modality_reports: dict[str, Any] = {}
    oof_frames: list[pd.DataFrame] = []
    for name, frame, features in modality_specs:
        report, oof = evaluate_modality(frame, features, name, seed=seed)
        modality_reports[name] = report
        oof_frames.append(oof)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(oof_frames, ignore_index=True).to_csv(
        output_dir / "qol_stress_oof_predictions.csv", index=False
    )

    # Research-only refit on paired records; this is not an independent test artifact.
    final_pipeline = _models(seed)["logistic_regression"]
    final_X = paired[ALL_FEATURES].replace([np.inf, -np.inf], np.nan).astype(float)
    final_y = paired["stai_high_state_anxiety"].to_numpy(dtype=np.int64)
    if set(np.unique(final_y)) != {0, 1}:
        raise DatasetSchemaError("Paired ECG+EDA rows do not contain both STAI anxiety categories")
    final_pipeline.fit(final_X, final_y)
    joblib.dump({
        "pipeline": final_pipeline,
        "feature_names": ALL_FEATURES,
        "target": "STAI-S score >= 36",
        "label_semantics": "high state anxiety category based on phase-specific STAI-S; not a stress diagnosis",
        "dataset": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "dataset_doi": DATASET_DOI,
        "research_only": True,
        "probabilities_calibrated": False,
        "production_eligible": False,
    }, output_dir / "qol_stress_ecg_eda_state_anxiety_research.joblib")

    report = {
        "experiment": "NeuroSense independent wearable dataset research",
        "dataset": {
            "name": DATASET_NAME,
            "version": DATASET_VERSION,
            "source": DATASET_URL,
            "doi": DATASET_DOI,
            "license": DATASET_LICENSE,
            "raw_dataset_files_committed": False,
            "raw_dataset_artifacts_uploaded": False,
        },
        "dataset_audit": dataset_audit,
        "evaluation": modality_reports,
        "interpretation": {
            "primary_target": "STAI-S score >= 36 (high state anxiety category described in dataset notes)",
            "not_a_clinical_diagnosis": True,
            "not_a_validated_stress_detection_benchmark": True,
            "phase_label_is_not_ground_truth_for_subjective_stress": True,
            "fixed_relax_then_stress_order_is_a_confound": True,
            "stai_english_translation_is_not_validated": True,
            "stai_incomplete_forms_excluded": True,
            "eda_time_markers_preserved_without_resampling": True,
            "continuous_fitbit_hr_export_excluded_due_to_alignment_and_coverage_limits": True,
            "ecg_waveform_device_units_are_not_millivolts": True,
            "eda_scl_units_are_device_units_not_claimed_as_microsiemens": True,
            "candidate_is_research_only": True,
            "production_eligible": False,
            "reason": (
                "Small, fixed-order laboratory protocol; STAI-S is a state-anxiety measure rather than "
                "a direct stress label; the dataset authors state that this release is not a validated "
                "stress-detection benchmark. This is independent-domain exploratory evidence only."
            ),
        },
    }
    (output_dir / "qol_stress_research_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({
        "phase_rows": int(len(table)),
        "participants": int(table["username"].nunique()),
        "paired_ecg_eda_rows": int(len(paired)),
        "modalities": {name: value["overall_oof_metrics"] for name, value in modality_reports.items()},
        "production_eligible": False,
        "output_dir": str(output_dir),
    }, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("qol_stress_results"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_experiment(args.data_root, args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
