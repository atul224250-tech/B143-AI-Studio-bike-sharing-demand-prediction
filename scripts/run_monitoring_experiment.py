"""Simulated monitoring drift and champion-challenger shadow evaluation experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN, load_config, split_features_target
from src.evaluate import compute_regression_metrics
from src.monitoring import evaluate_drift
from src.predict import ModelPredictor
from src.train import build_candidate_pipeline


def run_simulated_drift_experiment(
    reference_stats: dict[str, Any],
    test_df: pd.DataFrame,
    monitoring_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compare clean test slice vs. synthetically shifted weather observations to test drift alerts."""
    drift_cfg = monitoring_cfg.get("monitoring", {}).get("drift", {})
    psi_warning = float(drift_cfg.get("psi_warning_threshold", 0.10))
    psi_alert = float(drift_cfg.get("psi_alert_threshold", 0.25))
    cat_alert = float(drift_cfg.get("cat_proportion_diff_alert", 0.15))
    min_samples = int(drift_cfg.get("min_samples_for_drift", 30))

    baseline_slice = test_df[FEATURE_COLUMNS].head(200).copy()
    baseline_result = evaluate_drift(
        reference_stats=reference_stats,
        recent_df=baseline_slice,
        psi_warning=psi_warning,
        psi_alert=psi_alert,
        cat_diff_alert=cat_alert,
        min_samples=min_samples,
    )

    shifted_slice = baseline_slice.copy()
    # Simulate an unseasonable heatwave + high-humidity + severe-weather shift
    shifted_slice["temp"] = np.clip(shifted_slice["temp"] + 0.35, 0.0, 1.0)
    shifted_slice["atemp"] = np.clip(shifted_slice["atemp"] + 0.35, 0.0, 1.0)
    shifted_slice["hum"] = np.clip(shifted_slice["hum"] + 0.25, 0.0, 1.0)
    shifted_slice["weathersit"] = 3

    shifted_result = evaluate_drift(
        reference_stats=reference_stats,
        recent_df=shifted_slice,
        psi_warning=psi_warning,
        psi_alert=psi_alert,
        cat_diff_alert=cat_alert,
        min_samples=min_samples,
    )

    return {
        "experiment_type": "simulated_offline_drift_monitoring",
        "disclaimer": (
            "Simulated monitoring experiment using chronological test.csv observations and "
            "an intentionally shifted weather batch; not live production traffic."
        ),
        "sample_size": len(baseline_slice),
        "thresholds": {
            "psi_warning": psi_warning,
            "psi_alert": psi_alert,
            "cat_proportion_diff_alert": cat_alert,
            "min_samples_for_drift": min_samples,
        },
        "natural_test_slice": baseline_result,
        "intentionally_shifted_slice": shifted_result,
    }


def run_simulated_shadow_experiment(
    champion_predictor: ModelPredictor,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Run an offline shadow comparison between approved champion and a RandomForest challenger."""
    X_train, y_train = split_features_target(
        train_df, feature_columns=FEATURE_COLUMNS, target_column=TARGET_COLUMN
    )
    X_test, y_test = split_features_target(
        test_df, feature_columns=FEATURE_COLUMNS, target_column=TARGET_COLUMN
    )

    shadow_pipeline = build_candidate_pipeline(
        RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_leaf=3, random_state=42, n_jobs=1),
        include_year=False,
    )
    shadow_pipeline.fit(X_train, y_train)

    champion_preds = np.maximum(0.0, champion_predictor.pipeline.predict(X_test))
    shadow_preds = np.maximum(0.0, shadow_pipeline.predict(X_test))

    champion_metrics = compute_regression_metrics(y_test, champion_preds)
    shadow_metrics = compute_regression_metrics(y_test, shadow_preds)
    abs_diff = np.abs(champion_preds - shadow_preds)

    return {
        "experiment_type": "simulated_offline_shadow_champion_challenger",
        "disclaimer": (
            "Offline replay shadow evaluation on chronological test.csv; not live production A/B traffic."
        ),
        "observation_count": len(X_test),
        "champion": {
            "model_version": champion_predictor.model_version,
            "model_type": champion_predictor.model_type,
            "metrics": champion_metrics,
        },
        "shadow_challenger": {
            "model_type": "random_forest_shadow",
            "hyperparameters": {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 3},
            "metrics": shadow_metrics,
        },
        "prediction_disagreement": {
            "mean_abs_diff_rentals": round(float(np.mean(abs_diff)), 4),
            "median_abs_diff_rentals": round(float(np.median(abs_diff)), 4),
            "p95_abs_diff_rentals": round(float(np.percentile(abs_diff, 95)), 4),
            "correlation": round(float(np.corrcoef(champion_preds, shadow_preds)[0, 1]), 6),
        },
    }


def main() -> None:
    """Execute simulated drift and shadow experiments and persist JSON reports."""
    ref_path = _PROJECT_ROOT / "models" / "reference_stats.json"
    model_path = _PROJECT_ROOT / "models" / "champion_model.joblib"
    meta_path = _PROJECT_ROOT / "models" / "metadata.json"
    mon_cfg_path = _PROJECT_ROOT / "configs" / "monitoring.yaml"
    train_csv = _PROJECT_ROOT / "data" / "processed" / "train.csv"
    test_csv = _PROJECT_ROOT / "data" / "processed" / "test.csv"

    reference_stats = json.loads(ref_path.read_text(encoding="utf-8"))
    monitoring_cfg = load_config(mon_cfg_path)
    predictor = ModelPredictor.load(model_path, meta_path)
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    drift_report = run_simulated_drift_experiment(reference_stats, test_df, monitoring_cfg)
    shadow_report = run_simulated_shadow_experiment(predictor, train_df, test_df)

    metrics_dir = _PROJECT_ROOT / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    drift_out = metrics_dir / "monitoring_drift_experiment.json"
    shadow_out = metrics_dir / "shadow_experiment.json"
    drift_out.write_text(json.dumps(drift_report, indent=2), encoding="utf-8")
    shadow_out.write_text(json.dumps(shadow_report, indent=2), encoding="utf-8")

    print("Simulated Drift Experiment:")
    print(f"  Natural test slice status : {drift_report['natural_test_slice']['status']}")
    print(f"  Shifted slice status      : {drift_report['intentionally_shifted_slice']['status']}")
    print("Simulated Shadow Experiment:")
    print(f"  Champion Test RMSE        : {shadow_report['champion']['metrics']['rmse']:.4f}")
    print(f"  Shadow Test RMSE          : {shadow_report['shadow_challenger']['metrics']['rmse']:.4f}")
    mean_diff = shadow_report["prediction_disagreement"]["mean_abs_diff_rentals"]
    print(f"  Mean Abs Disagreement     : {mean_diff:.4f}")


if __name__ == "__main__":
    main()
