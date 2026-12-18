"""Tests for ModelPredictor loading, schema verification, inference, and clipping."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data_loader import FEATURE_COLUMNS
from src.predict import ModelPredictor
from src.preprocessing import build_full_preprocessing_pipeline


class _NegativeEstimator:
    """Stub estimator returning negative predictions to verify non-negative clipping."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), -17.6, dtype=float)


def _sample_feature_dict() -> dict[str, int | float]:
    return {
        "season": 2,
        "mnth": 6,
        "hr": 17,
        "holiday": 0,
        "weekday": 3,
        "workingday": 1,
        "weathersit": 1,
        "temp": 0.65,
        "atemp": 0.62,
        "hum": 0.48,
        "windspeed": 0.22,
    }


def _train_and_save_bundle(tmp_path: Path) -> tuple[Path, Path]:
    """Train a tiny deterministic pipeline on synthetic records and persist artefacts."""
    rows: list[dict[str, int | float]] = []
    targets: list[float] = []
    for i in range(24):
        rec = {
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
        rows.append(rec)
        targets.append(float(30 + 5 * i))

    X_df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    y_arr = np.asarray(targets, dtype=float)

    pipeline = Pipeline(
        steps=[
            ("preprocessing", build_full_preprocessing_pipeline(include_year=False)),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )
    pipeline.fit(X_df, y_arr)

    model_path = tmp_path / "champion_model.joblib"
    metadata_path = tmp_path / "metadata.json"
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": "v1.0.0",
                "model_type": "Ridge",
                "feature_columns": list(FEATURE_COLUMNS),
            }
        ),
        encoding="utf-8",
    )
    return model_path, metadata_path


def test_model_predictor_load_and_single_batch_inference(tmp_path: Path) -> None:
    """ModelPredictor loads saved artefacts and produces valid single and batch predictions."""
    model_path, metadata_path = _train_and_save_bundle(tmp_path)
    predictor = ModelPredictor.load(model_path, metadata_path)

    assert predictor.model_version == "v1.0.0"
    assert predictor.model_type == "Ridge"
    assert predictor.feature_columns == FEATURE_COLUMNS

    record = _sample_feature_dict()
    single = predictor.predict_single(record)
    assert isinstance(single["predicted_rentals"], int)
    assert single["predicted_rentals"] >= 0
    assert single["raw_prediction"] >= 0.0
    assert single["unit"] == "rentals_per_hour"
    assert single["model_version"] == "v1.0.0"
    uuid.UUID(single["prediction_id"])

    batch = predictor.predict_batch([record, {**record, "hr": 8, "temp": 0.4}])
    assert len(batch) == 2
    assert all(item["predicted_rentals"] >= 0 for item in batch)
    assert batch[0]["prediction_id"] != batch[1]["prediction_id"]

    assert predictor.predict_batch([]) == []


def test_model_predictor_nested_feature_schema_support(tmp_path: Path) -> None:
    """ModelPredictor accepts nested metadata['feature_schema']['feature_columns']."""
    model_path, metadata_path = _train_and_save_bundle(tmp_path)
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": "v1.2.3",
                "model_type": "Ridge",
                "feature_schema": {"feature_columns": list(FEATURE_COLUMNS)},
            }
        ),
        encoding="utf-8",
    )
    predictor = ModelPredictor.load(model_path, metadata_path)
    assert predictor.model_version == "v1.2.3"


def test_model_predictor_missing_artefact_raises_file_not_found(tmp_path: Path) -> None:
    """Missing model joblib or metadata JSON raises FileNotFoundError."""
    model_path, metadata_path = _train_and_save_bundle(tmp_path)

    with pytest.raises(FileNotFoundError, match="Model artefact not found"):
        ModelPredictor.load(tmp_path / "missing.joblib", metadata_path)

    with pytest.raises(FileNotFoundError, match="Metadata file not found"):
        ModelPredictor.load(model_path, tmp_path / "missing.json")


def test_model_predictor_schema_mismatch_and_missing_input_features(tmp_path: Path) -> None:
    """Mismatched metadata feature_columns or incomplete input dict raises ValueError."""
    model_path, metadata_path = _train_and_save_bundle(tmp_path)

    bad_meta_path = tmp_path / "bad_meta.json"
    bad_meta_path.write_text(
        json.dumps(
            {
                "model_version": "v1.0.0",
                "feature_columns": [*FEATURE_COLUMNS[:-1], "yr"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="do not match expected FEATURE_COLUMNS"):
        ModelPredictor.load(model_path, bad_meta_path)

    empty_ver_path = tmp_path / "empty_ver.json"
    empty_ver_path.write_text(
        json.dumps({"model_version": "", "feature_columns": list(FEATURE_COLUMNS)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="model_version"):
        ModelPredictor.load(model_path, empty_ver_path)

    predictor = ModelPredictor.load(model_path, metadata_path)
    incomplete = _sample_feature_dict()
    incomplete.pop("windspeed")
    with pytest.raises(ValueError, match="missing required feature"):
        predictor.predict_single(incomplete)


def test_model_predictor_clips_negative_estimator_outputs() -> None:
    """Negative raw estimator predictions are clipped to 0 for single and batch inference."""
    metadata: dict[str, Any] = {
        "model_version": "v1.0.0",
        "model_type": "StubNegative",
        "feature_columns": list(FEATURE_COLUMNS),
    }
    predictor = ModelPredictor(pipeline=_NegativeEstimator(), metadata=metadata)
    rec = _sample_feature_dict()

    single = predictor.predict_single(rec)
    assert single["raw_prediction"] == 0.0
    assert single["predicted_rentals"] == 0

    batch = predictor.predict_batch([rec, rec])
    assert len(batch) == 2
    assert all(item["raw_prediction"] == 0.0 and item["predicted_rentals"] == 0 for item in batch)
