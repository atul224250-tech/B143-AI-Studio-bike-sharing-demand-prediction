"""Tests for evaluation metrics, slice error analysis, and model registry versioning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import compute_error_analysis, compute_regression_metrics
from src.model_registry import (
    get_next_version,
    load_registry,
    promote_candidate_if_better,
    register_model_version,
    rollback_to_version,
)


def test_compute_regression_metrics_with_clipping_and_zero_target() -> None:
    """Metrics clip negative predictions to zero and handle zero-sum targets cleanly."""
    y_true = [10.0, 20.0, 30.0]
    y_pred = [-5.0, 20.0, 35.0]  # -5.0 clipped to 0.0 -> errors: [10, 0, 5]

    metrics = compute_regression_metrics(y_true, y_pred)
    assert metrics["mae"] == pytest.approx((10.0 + 0.0 + 5.0) / 3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt((100.0 + 0.0 + 25.0) / 3.0))
    assert metrics["wape"] == pytest.approx(15.0 / 60.0)
    assert isinstance(metrics["r2"], float)

    zero_metrics = compute_regression_metrics([0.0, 0.0], [0.0, 1.0])
    assert zero_metrics["wape"] is None


def test_compute_regression_metrics_negative_cases() -> None:
    """Empty arrays and shape mismatches raise ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        compute_regression_metrics([], [])

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_regression_metrics([1.0, 2.0], [1.0])


def test_compute_error_analysis_positive_and_negative() -> None:
    """Slice error analysis computes group MAE, RMSE, bias, and counts across hr/season/weathersit."""
    df = pd.DataFrame(
        {
            "hr": [8, 8, 18],
            "season": [1, 2, 1],
            "weathersit": [1, 1, 2],
        }
    )
    y_true = [100.0, 50.0, 80.0]
    y_pred = [110.0, 40.0, -10.0]  # -10 clipped to 0 -> bias -80

    analysis = compute_error_analysis(df, y_true, y_pred)
    assert set(analysis.keys()) == {"hr", "season", "weathersit"}
    assert analysis["hr"]["8"]["count"] == 2
    assert analysis["hr"]["8"]["mae"] == pytest.approx(10.0)
    assert analysis["hr"]["8"]["mean_bias"] == pytest.approx(0.0)
    assert analysis["hr"]["18"]["mae"] == pytest.approx(80.0)
    assert analysis["hr"]["18"]["mean_bias"] == pytest.approx(-80.0)

    with pytest.raises(ValueError, match="Length mismatch"):
        compute_error_analysis(df, [1.0, 2.0], [1.0, 2.0])

    with pytest.raises(ValueError, match="missing required grouping column"):
        compute_error_analysis(df.drop(columns=["season"]), y_true, y_pred)


def test_model_registry_semver_and_registration(tmp_path: Path) -> None:
    """Semantic version generation starts at v1.0.0 and increments patch versions."""
    reg_path = tmp_path / "registry.json"

    empty = load_registry(reg_path)
    assert empty == {"active_version": None, "versions": []}
    assert get_next_version(reg_path) == "v1.0.0"

    v1_meta = {
        "model_version": "v1.0.0",
        "model_type": "HistGradientBoostingRegressor",
        "metrics": {"test": {"rmse": 42.0, "r2": 0.91}},
    }
    reg = register_model_version(reg_path, "v1.0.0", v1_meta, status="champion")
    assert reg["active_version"] == "v1.0.0"
    assert get_next_version(reg_path) == "v1.0.1"

    # Registering a rejected candidate must not replace active_version
    v2_meta = {
        "model_version": "v1.0.1",
        "model_type": "Ridge",
        "metrics": {"test": {"rmse": 95.0, "r2": 0.50}},
    }
    reg2 = register_model_version(reg_path, "v1.0.1", v2_meta, status="rejected")
    assert reg2["active_version"] == "v1.0.0"
    assert len(reg2["versions"]) == 2
    assert get_next_version(reg_path) == "v1.0.2"


def test_promote_candidate_if_better_gates(tmp_path: Path) -> None:
    """Promotion gates enforce minimum R2 and RMSE improvement over incumbent."""
    reg_path = tmp_path / "registry.json"

    promoted_first, msg_first = promote_candidate_if_better(
        reg_path, candidate_rmse=45.0, candidate_r2=0.88, incumbent_rmse=None
    )
    assert promoted_first is True
    assert "Promoted" in msg_first

    rejected_r2, msg_r2 = promote_candidate_if_better(
        reg_path, candidate_rmse=30.0, candidate_r2=0.65, incumbent_rmse=45.0, min_r2_threshold=0.70
    )
    assert rejected_r2 is False
    assert "below minimum threshold" in msg_r2

    rejected_rmse, msg_rmse = promote_candidate_if_better(
        reg_path,
        candidate_rmse=44.5,
        candidate_r2=0.90,
        incumbent_rmse=45.0,
        min_improvement_rmse=1.0,
    )
    assert rejected_rmse is False
    assert "Rejected" in msg_rmse

    promoted_better, msg_better = promote_candidate_if_better(
        reg_path,
        candidate_rmse=40.0,
        candidate_r2=0.92,
        incumbent_rmse=45.0,
        min_improvement_rmse=1.0,
    )
    assert promoted_better is True
    assert "Promoted" in msg_better


def test_rollback_to_version_restores_artefact_and_metadata(tmp_path: Path) -> None:
    """Rollback copies archived model bytes back to champion path and updates registry/metadata."""
    reg_path = tmp_path / "registry.json"
    meta_path = tmp_path / "metadata.json"
    champ_path = tmp_path / "champion_model.joblib"

    archive_v1 = tmp_path / "versions" / "v1.0.0" / "model.joblib"
    archive_v1.parent.mkdir(parents=True, exist_ok=True)
    archive_v1.write_bytes(b"v1-model-payload")

    archive_v2 = tmp_path / "versions" / "v1.0.1" / "model.joblib"
    archive_v2.parent.mkdir(parents=True, exist_ok=True)
    archive_v2.write_bytes(b"v2-model-payload")
    champ_path.write_bytes(b"v2-model-payload")

    register_model_version(
        reg_path,
        "v1.0.0",
        {
            "model_version": "v1.0.0",
            "model_type": "RandomForestRegressor",
            "archived_model_path": str(archive_v1),
            "metrics": {"test": {"rmse": 44.0}},
        },
        status="archived",
    )
    register_model_version(
        reg_path,
        "v1.0.1",
        {
            "model_version": "v1.0.1",
            "model_type": "HistGradientBoostingRegressor",
            "archived_model_path": str(archive_v2),
            "metrics": {"test": {"rmse": 41.0}},
        },
        status="champion",
    )

    updated = rollback_to_version(reg_path, meta_path, champ_path, "v1.0.0")
    assert updated["active_version"] == "v1.0.0"
    assert champ_path.read_bytes() == b"v1-model-payload"

    restored_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert restored_meta["model_version"] == "v1.0.0"
    assert restored_meta["model_type"] == "RandomForestRegressor"
    assert "rolled_back_at_utc" in restored_meta

    statuses = {entry["model_version"]: entry["status"] for entry in updated["versions"]}
    assert statuses["v1.0.0"] == "champion"
    assert statuses["v1.0.1"] == "archived"

    with pytest.raises(ValueError, match="not found in registry"):
        rollback_to_version(reg_path, meta_path, champ_path, "v9.9.9")
