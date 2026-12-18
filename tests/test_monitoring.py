"""Tests for PSI drift detection, PredictionMonitor telemetry, thread safety, and JSONL logging."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import FEATURE_COLUMNS
from src.monitoring import (
    PredictionMonitor,
    compute_psi,
    evaluate_drift,
    evaluate_ground_truth_performance,
)
from src.preprocessing import compute_reference_statistics


def _make_sample_df(n_rows: int = 50, temp_shift: float = 0.0, season_val: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    seasons = (
        np.full(n_rows, season_val, dtype=int)
        if season_val is not None
        else rng.integers(1, 5, size=n_rows)
    )
    return pd.DataFrame(
        {
            "season": seasons,
            "mnth": rng.integers(1, 13, size=n_rows),
            "hr": rng.integers(0, 24, size=n_rows),
            "holiday": rng.integers(0, 2, size=n_rows),
            "weekday": rng.integers(0, 7, size=n_rows),
            "workingday": rng.integers(0, 2, size=n_rows),
            "weathersit": rng.integers(1, 4, size=n_rows),
            "temp": np.clip(rng.uniform(0.2, 0.5, size=n_rows) + temp_shift, 0.0, 1.0),
            "atemp": np.clip(rng.uniform(0.2, 0.5, size=n_rows) + temp_shift, 0.0, 1.0),
            "hum": rng.uniform(0.3, 0.8, size=n_rows),
            "windspeed": rng.uniform(0.05, 0.4, size=n_rows),
        },
        columns=FEATURE_COLUMNS,
    )


def test_compute_psi_identical_and_drifted_distributions() -> None:
    """PSI is near 0 for identical distributions and > 0.25 for severely shifted distributions."""
    rng = np.random.default_rng(123)
    ref_vals = rng.uniform(0.0, 1.0, size=500)
    edges = np.linspace(0.0, 1.0, 11)
    counts, _ = np.histogram(ref_vals, bins=edges)
    expected_props = (counts / counts.sum()).tolist()

    psi_same = compute_psi(expected_props, edges.tolist(), ref_vals)
    assert psi_same == pytest.approx(0.0, abs=1e-6)

    drifted_vals = np.full(200, 0.98)
    psi_drifted = compute_psi(expected_props, edges.tolist(), drifted_vals)
    assert psi_drifted > 0.25

    assert compute_psi(expected_props, edges.tolist(), np.array([])) == 0.0


def test_compute_psi_negative_cases() -> None:
    """Invalid epsilon or mismatched bin_edges length raises ValueError."""
    with pytest.raises(ValueError, match="epsilon must be positive"):
        compute_psi([0.5, 0.5], [0.0, 0.5, 1.0], np.array([0.2, 0.8]), epsilon=0.0)

    with pytest.raises(ValueError, match="bin_edges length"):
        compute_psi([0.5, 0.5], [0.0, 1.0], np.array([0.2, 0.8]))


def test_evaluate_drift_statuses() -> None:
    """evaluate_drift returns INSUFFICIENT_DATA, OK, and ALERT across regimes."""
    train_df = _make_sample_df(200)
    ref_stats = compute_reference_statistics(
        train_df,
        numerical_cols=["temp", "hum"],
        categorical_cols=["season", "weathersit"],
        psi_bins=10,
    )

    insufficient = evaluate_drift(ref_stats, train_df.iloc[:10], min_samples=30)
    assert insufficient["status"] == "INSUFFICIENT_DATA"
    assert insufficient["drift_detected"] is False

    ok_report = evaluate_drift(ref_stats, train_df, min_samples=30)
    assert ok_report["status"] == "OK"
    assert ok_report["drift_detected"] is False

    drifted_df = _make_sample_df(60, temp_shift=0.55, season_val=4)
    alert_report = evaluate_drift(ref_stats, drifted_df, min_samples=30)
    assert alert_report["status"] == "ALERT"
    assert alert_report["drift_detected"] is True
    assert alert_report["features"]["temp"]["status"] == "ALERT"
    assert alert_report["features"]["season"]["status"] == "ALERT"


def test_prediction_monitor_thread_safety_latency_and_pii_sanitization(tmp_path: Path) -> None:
    """PredictionMonitor aggregates counters safely across threads and strips PII from JSONL logs."""
    ref_df = _make_sample_df(100)
    ref_stats = compute_reference_statistics(ref_df, ["temp"], ["season"], psi_bins=5)
    ref_path = tmp_path / "reference_stats.json"
    ref_path.write_text(json.dumps(ref_stats), encoding="utf-8")

    log_path = tmp_path / "logs" / "predictions.jsonl"
    monitor = PredictionMonitor(
        reference_stats_path=ref_path,
        prediction_log_path=log_path,
        monitoring_config={"drift": {"min_samples_for_drift": 10}},
    )

    base_features = {col: float(ref_df.iloc[0][col]) for col in FEATURE_COLUMNS}
    noisy_features = {
        **base_features,
        "user_email": "alice@example.com",
        "ip_address": "192.0.2.1",
        "casual": 12,
        "cnt": 99,
    }

    def _worker(idx: int) -> None:
        monitor.record_prediction(
            features_dict=noisy_features,
            predicted_rentals=50.0 + idx,
            latency_ms=10.0 + (idx % 5),
            prediction_id=f"id-{idx}",
            model_version="v1.0.0",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(20)))

    monitor.record_failure("RuntimeError", latency_ms=25.0)
    monitor.record_validation_error()

    summary = monitor.get_metrics_summary()
    assert summary["total_requests"] == 22
    assert summary["successful_predictions"] == 20
    assert summary["failed_requests"] == 1
    assert summary["validation_errors"] == 1
    assert summary["error_rate"] == pytest.approx(2 / 22, abs=1e-5)
    assert summary["latency_ms"]["mean"] > 0.0
    assert summary["latency_ms"]["p95"] >= summary["latency_ms"]["median"]
    assert summary["prediction_distribution"]["count"] == 20
    assert summary["drift_assessment"]["status"] in {"OK", "WARNING", "ALERT"}

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 20
    first_event = json.loads(lines[0])
    assert set(first_event["features"].keys()) == set(FEATURE_COLUMNS)
    for forbidden in ("user_email", "ip_address", "casual", "cnt"):
        assert forbidden not in first_event["features"]


def test_evaluate_ground_truth_performance() -> None:
    """Ground-truth evaluation computes exact metrics and rejects invalid shapes or non-finite values."""
    metrics = evaluate_ground_truth_performance([10.0, 20.0, 30.0], [12.0, 18.0, 30.0])
    assert metrics["mae"] == pytest.approx(4.0 / 3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(8.0 / 3.0))
    assert metrics["r2"] > 0.9

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_ground_truth_performance([], [])

    with pytest.raises(ValueError, match="shapes must match"):
        evaluate_ground_truth_performance([1.0, 2.0], [1.0])

    with pytest.raises(ValueError, match="finite numeric"):
        evaluate_ground_truth_performance([1.0, np.nan], [1.0, 2.0])
