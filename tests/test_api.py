"""FastAPI endpoint tests covering health, model-info, prediction modes, validation, and metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from app.main import create_app
from src.data_loader import FEATURE_COLUMNS
from src.features import ATEMP_MAX_C, HUM_MAX_PCT, TEMP_MAX_C, WINDSPEED_MAX_KMH
from src.monitoring import PredictionMonitor
from src.preprocessing import build_full_preprocessing_pipeline


def _valid_normalized_payload() -> dict[str, Any]:
    return {
        "season": 2,
        "mnth": 6,
        "hr": 17,
        "holiday": 0,
        "weekday": 3,
        "workingday": 1,
        "weathersit": 1,
        "input_unit_mode": "normalized",
        "temp": 0.65,
        "atemp": 0.62,
        "hum": 0.48,
        "windspeed": 0.22,
    }


def _create_test_artefacts(tmp_path: Path) -> tuple[Path, Path]:
    """Create minimal serialized model, metadata, and reference stats in tmp_path."""
    rows = []
    targets = []
    for i in range(24):
        rows.append(
            {
                "season": 1 + (i % 4),
                "mnth": 1 + (i % 12),
                "hr": i % 24,
                "holiday": 0,
                "weekday": i % 7,
                "workingday": 0 if (i % 7) in (0, 6) else 1,
                "weathersit": 1 + (i % 3),
                "temp": 0.2 + 0.02 * i,
                "atemp": 0.22 + 0.02 * i,
                "hum": 0.35 + 0.015 * i,
                "windspeed": 0.1 + 0.01 * (i % 10),
            }
        )
        targets.append(float(25 + 6 * i))

    X_df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    pipeline = Pipeline(
        steps=[
            ("preprocessing", build_full_preprocessing_pipeline(include_year=False)),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )
    pipeline.fit(X_df, np.asarray(targets, dtype=float))

    model_path = tmp_path / "champion_model.joblib"
    metadata_path = tmp_path / "metadata.json"
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": "v1.0.0",
                "model_type": "Ridge",
                "training_timestamp_utc": "2026-01-01T00:00:00+00:00",
                "dataset_sha256": "abc123",
                "feature_columns": list(FEATURE_COLUMNS),
                "metrics": {"test": {"rmse": 12.3, "r2": 0.91}},
            }
        ),
        encoding="utf-8",
    )
    return model_path, metadata_path


def _make_isolated_monitor(tmp_path: Path) -> PredictionMonitor:
    return PredictionMonitor(
        reference_stats_path=tmp_path / "missing_ref_stats.json",
        prediction_log_path=tmp_path / "predictions.jsonl",
        monitoring_config={"drift": {"min_samples_for_drift": 5}},
    )


def test_root_and_healthy_endpoints(tmp_path: Path) -> None:
    """GET /, /health, and /model-info return 200 with expected payloads when loaded."""
    model_path, metadata_path = _create_test_artefacts(tmp_path)
    app = create_app(
        model_path=model_path,
        metadata_path=metadata_path,
        monitor=_make_isolated_monitor(tmp_path),
    )

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers["content-type"]

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "healthy"
        assert health["model_loaded"] is True
        assert health["model_version"] == "v1.0.0"
        assert health["model_type"] == "Ridge"

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert info["model_type"] == "Ridge"
        assert info["model_version"] == "v1.0.0"
        assert info["dataset_sha256"] == "abc123"
        assert info["feature_columns"] == FEATURE_COLUMNS
        assert "test" in info["evaluation_metrics"]


def test_unloaded_model_returns_503(tmp_path: Path) -> None:
    """When model fails to load, /health, /model-info, /predict, /predict/batch return 503."""
    app = create_app(
        model_path=tmp_path / "nonexistent_model.joblib",
        metadata_path=tmp_path / "nonexistent_metadata.json",
        monitor=_make_isolated_monitor(tmp_path),
    )

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        assert health_resp.json()["model_loaded"] is False

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 503

        pred_resp = client.post("/predict", json=_valid_normalized_payload())
        assert pred_resp.status_code == 503

        batch_resp = client.post(
            "/predict/batch", json={"observations": [_valid_normalized_payload()]}
        )
        assert batch_resp.status_code == 503

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics = metrics_resp.json()
        assert metrics["model_loaded"] is False
        assert metrics["failed_requests"] == 2


def test_predict_normalized_and_metric_unit_modes(tmp_path: Path) -> None:
    """POST /predict supports both normalized [0,1] and metric physical unit payloads."""
    model_path, metadata_path = _create_test_artefacts(tmp_path)
    app = create_app(
        model_path=model_path,
        metadata_path=metadata_path,
        monitor=_make_isolated_monitor(tmp_path),
    )

    with TestClient(app) as client:
        norm_resp = client.post("/predict", json=_valid_normalized_payload())
        assert norm_resp.status_code == 200
        norm_body = norm_resp.json()
        assert norm_body["predicted_rentals"] >= 0
        assert norm_body["raw_prediction"] >= 0.0
        assert norm_body["unit"] == "rentals_per_hour"
        assert norm_body["model_version"] == "v1.0.0"
        assert norm_body["normalized_inputs"]["temp"] == pytest.approx(0.65)

        metric_payload = {
            "season": 2,
            "mnth": 6,
            "hr": 17,
            "holiday": 0,
            "weekday": 3,
            "workingday": 1,
            "weathersit": 1,
            "input_unit_mode": "metric",
            "temp": 20.5,
            "atemp": 25.0,
            "hum": 50.0,
            "windspeed": 33.5,
        }
        metric_resp = client.post("/predict", json=metric_payload)
        assert metric_resp.status_code == 200
        metric_body = metric_resp.json()
        assert metric_body["normalized_inputs"]["temp"] == pytest.approx(20.5 / TEMP_MAX_C)
        assert metric_body["normalized_inputs"]["atemp"] == pytest.approx(25.0 / ATEMP_MAX_C)
        assert metric_body["normalized_inputs"]["hum"] == pytest.approx(50.0 / HUM_MAX_PCT)
        assert metric_body["normalized_inputs"]["windspeed"] == pytest.approx(33.5 / WINDSPEED_MAX_KMH)


@pytest.mark.parametrize("leakage_field", ["casual", "registered", "cnt"])
def test_predict_rejects_extra_leakage_fields_with_422(tmp_path: Path, leakage_field: str) -> None:
    """Extra target/leakage fields are rejected with HTTP 422 via ConfigDict(extra='forbid')."""
    model_path, metadata_path = _create_test_artefacts(tmp_path)
    app = create_app(
        model_path=model_path,
        metadata_path=metadata_path,
        monitor=_make_isolated_monitor(tmp_path),
    )

    payload = {**_valid_normalized_payload(), leakage_field: 50}
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422


@pytest.mark.parametrize(
    "overrides",
    [
        {"temp": 1.2},  # normalized > 1.0
        {"hum": -0.1},  # normalized < 0.0
        {"input_unit_mode": "metric", "temp": 45.0},  # metric > 41 C
        {"input_unit_mode": "metric", "windspeed": 70.0},  # metric > 67 km/h
        {"hr": 24},
        {"season": 0},
        {"mnth": 13},
        {"weathersit": 5},
    ],
)
def test_predict_rejects_out_of_range_values_with_422(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    """Out-of-range domain and weather values return HTTP 422."""
    model_path, metadata_path = _create_test_artefacts(tmp_path)
    app = create_app(
        model_path=model_path,
        metadata_path=metadata_path,
        monitor=_make_isolated_monitor(tmp_path),
    )

    payload = {**_valid_normalized_payload(), **overrides}
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422


def test_predict_rejects_missing_fields_with_422(tmp_path: Path) -> None:
    """Missing required fields return HTTP 422 and increment validation_errors."""
    model_path, metadata_path = _create_test_artefacts(tmp_path)
    app = create_app(
        model_path=model_path,
        metadata_path=metadata_path,
        monitor=_make_isolated_monitor(tmp_path),
    )

    payload = _valid_normalized_payload()
    payload.pop("hr")
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

        metrics = client.get("/metrics").json()
        assert metrics["validation_errors"] == 1
        assert metrics["total_requests"] == 1


def test_predict_batch_and_metrics_endpoint(tmp_path: Path) -> None:
    """POST /predict/batch handles valid batches, rejects empty/over-limit 422, updates /metrics."""
    model_path, metadata_path = _create_test_artefacts(tmp_path)
    app = create_app(
        model_path=model_path,
        metadata_path=metadata_path,
        monitor=_make_isolated_monitor(tmp_path),
    )

    obs1 = _valid_normalized_payload()
    obs2 = {
        **_valid_normalized_payload(),
        "input_unit_mode": "metric",
        "temp": 10.25,
        "atemp": 12.5,
        "hum": 80.0,
        "windspeed": 13.4,
    }

    with TestClient(app) as client:
        ok_resp = client.post("/predict/batch", json={"observations": [obs1, obs2]})
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["count"] == 2
        assert len(body["predictions"]) == 2
        assert body["model_version"] == "v1.0.0"

        empty_resp = client.post("/predict/batch", json={"observations": []})
        assert empty_resp.status_code == 422

        over_limit_resp = client.post("/predict/batch", json={"observations": [obs1] * 501})
        assert over_limit_resp.status_code == 422

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics = metrics_resp.json()
        assert metrics["model_loaded"] is True
        assert metrics["model_version"] == "v1.0.0"
        assert metrics["successful_predictions"] == 2
        assert metrics["validation_errors"] == 2
        assert metrics["total_requests"] == 4
        assert metrics["prediction_distribution"]["count"] == 2
