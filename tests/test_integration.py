"""End-to-end integration test from chronological data split through API inference and monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from app.main import create_app
from src.data_loader import (
    FEATURE_COLUMNS,
    chronological_split,
    load_raw_data,
    split_features_target,
)
from src.evaluate import compute_regression_metrics
from src.model_registry import get_next_version, register_model_version
from src.monitoring import PredictionMonitor
from src.preprocessing import build_full_preprocessing_pipeline, compute_reference_statistics

RAW_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "hour.csv"


def test_end_to_end_training_serving_and_monitoring(tmp_path: Path) -> None:
    """Train mini pipeline in tmp_path, serve via FastAPI, and verify /metrics and drift."""
    raw_df, _, checksum = load_raw_data(RAW_DATA_PATH)
    slice_df = raw_df.iloc[:360].copy()

    train_df, val_df, test_df = chronological_split(slice_df, 0.70, 0.15, 0.15)
    X_train, y_train = split_features_target(train_df)
    X_val, y_val = split_features_target(val_df)
    X_test, y_test = split_features_target(test_df)

    pipeline = Pipeline(
        steps=[
            ("preprocessing", build_full_preprocessing_pipeline(include_year=False)),
            (
                "regressor",
                HistGradientBoostingRegressor(max_iter=30, max_depth=4, random_state=42),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    val_metrics = compute_regression_metrics(y_val, pipeline.predict(X_val))
    test_metrics = compute_regression_metrics(y_test, pipeline.predict(X_test))

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "champion_model.joblib"
    metadata_path = models_dir / "metadata.json"
    ref_stats_path = models_dir / "reference_stats.json"
    registry_path = models_dir / "registry.json"
    log_path = tmp_path / "logs" / "predictions.jsonl"

    joblib.dump(pipeline, model_path)

    ref_stats = compute_reference_statistics(
        train_df=X_train,
        numerical_cols=["temp", "atemp", "hum", "windspeed", "hr"],
        categorical_cols=["season", "weathersit", "workingday", "holiday"],
        psi_bins=10,
    )
    ref_stats_path.write_text(json.dumps(ref_stats, indent=2), encoding="utf-8")

    version = get_next_version(registry_path)
    metadata = {
        "model_version": version,
        "model_type": "HistGradientBoostingRegressor",
        "estimator_class": "HistGradientBoostingRegressor",
        "training_timestamp_utc": "2026-01-01T00:00:00+00:00",
        "dataset_sha256": checksum,
        "feature_columns": list(FEATURE_COLUMNS),
        "metrics": {"validation": val_metrics, "test": test_metrics},
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    register_model_version(registry_path, version, metadata, status="champion")

    monitor = PredictionMonitor(
        reference_stats_path=ref_stats_path,
        prediction_log_path=log_path,
        monitoring_config={"drift": {"min_samples_for_drift": 10}},
    )
    app = create_app(model_path=model_path, metadata_path=metadata_path, monitor=monitor)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        info = client.get("/model-info").json()
        assert info["model_version"] == "v1.0.0"

        # Single normalized prediction from real test row
        sample_row = X_test.iloc[0].to_dict()
        single_payload = {
            "season": int(sample_row["season"]),
            "mnth": int(sample_row["mnth"]),
            "hr": int(sample_row["hr"]),
            "holiday": int(sample_row["holiday"]),
            "weekday": int(sample_row["weekday"]),
            "workingday": int(sample_row["workingday"]),
            "weathersit": int(sample_row["weathersit"]),
            "input_unit_mode": "normalized",
            "temp": float(sample_row["temp"]),
            "atemp": float(sample_row["atemp"]),
            "hum": float(sample_row["hum"]),
            "windspeed": float(sample_row["windspeed"]),
        }
        single_resp = client.post("/predict", json=single_payload)
        assert single_resp.status_code == 200
        assert single_resp.json()["predicted_rentals"] >= 0

        # Batch prediction using 12 test rows to exceed min_samples_for_drift=10
        batch_observations = []
        for idx in range(12):
            row = X_test.iloc[idx].to_dict()
            batch_observations.append(
                {
                    "season": int(row["season"]),
                    "mnth": int(row["mnth"]),
                    "hr": int(row["hr"]),
                    "holiday": int(row["holiday"]),
                    "weekday": int(row["weekday"]),
                    "workingday": int(row["workingday"]),
                    "weathersit": int(row["weathersit"]),
                    "input_unit_mode": "normalized",
                    "temp": float(row["temp"]),
                    "atemp": float(row["atemp"]),
                    "hum": float(row["hum"]),
                    "windspeed": float(row["windspeed"]),
                }
            )
        batch_resp = client.post("/predict/batch", json={"observations": batch_observations})
        assert batch_resp.status_code == 200
        assert batch_resp.json()["count"] == 12

        # Send one invalid leakage request (422)
        bad_resp = client.post("/predict", json={**single_payload, "cnt": 100})
        assert bad_resp.status_code == 422

        metrics = client.get("/metrics").json()
        assert metrics["model_loaded"] is True
        assert metrics["successful_predictions"] == 13
        assert metrics["validation_errors"] == 1
        assert metrics["total_requests"] == 14
        assert metrics["prediction_distribution"]["count"] == 13
        assert metrics["drift_assessment"]["sample_count"] == 13
        assert metrics["drift_assessment"]["status"] in {"OK", "WARNING", "ALERT"}
        assert "temp" in metrics["drift_assessment"]["features"]

    logged_lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(logged_lines) == 13
    assert pd.DataFrame([json.loads(line)["features"] for line in logged_lines]).shape == (13, 11)
