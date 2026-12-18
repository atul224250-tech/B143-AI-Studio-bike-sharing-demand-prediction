"""Model loading and single/batch inference wrapper with non-negative clipping."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data_loader import FEATURE_COLUMNS


class ModelPredictor:
    """Thread-safe wrapper around a fitted scikit-learn pipeline and its model metadata."""

    def __init__(self, pipeline: Any, metadata: dict[str, Any]) -> None:
        model_version = metadata.get("model_version")
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("Metadata must include a non-empty 'model_version' string.")

        feature_columns = metadata.get("feature_columns")
        if feature_columns is None:
            feature_columns = metadata.get("feature_schema", {}).get("feature_columns")

        if not isinstance(feature_columns, list) or list(feature_columns) != list(FEATURE_COLUMNS):
            raise ValueError(
                f"Metadata feature_columns {feature_columns} do not match expected "
                f"FEATURE_COLUMNS {FEATURE_COLUMNS}."
            )

        self.pipeline = pipeline
        self.metadata = metadata
        self.model_version = model_version
        self.model_type = str(metadata.get("model_type", "unknown"))
        self.feature_columns = list(FEATURE_COLUMNS)

    @classmethod
    def load(cls, model_path: str | Path, metadata_path: str | Path) -> ModelPredictor:
        """Load serialized joblib pipeline and metadata JSON from disk and verify schema."""
        m_path = Path(model_path)
        meta_path = Path(metadata_path)

        if not m_path.is_file():
            raise FileNotFoundError(f"Model artefact not found: {m_path}")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")

        pipeline = joblib.load(m_path)
        with meta_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        if not isinstance(metadata, dict):
            raise TypeError(f"Metadata file must contain a JSON object: {meta_path}")

        return cls(pipeline=pipeline, metadata=metadata)

    def _build_record_row(self, features: dict[str, Any]) -> dict[str, Any]:
        """Extract required feature columns in deterministic order from a single input dict."""
        missing = [col for col in self.feature_columns if col not in features]
        if missing:
            raise ValueError(f"Input record is missing required feature(s): {missing}")
        return {col: features[col] for col in self.feature_columns}

    @staticmethod
    def _format_prediction(raw_value: float, model_version: str) -> dict[str, Any]:
        """Clip raw prediction to non-negative domain and construct response payload."""
        raw_pred = max(0.0, float(raw_value))
        predicted_rentals = round(raw_pred)
        return {
            "predicted_rentals": predicted_rentals,
            "raw_prediction": round(raw_pred, 2),
            "unit": "rentals_per_hour",
            "model_version": model_version,
            "prediction_id": str(uuid.uuid4()),
        }

    def predict_single(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run inference for a single feature dictionary and return a non-negative prediction."""
        row = self._build_record_row(features)
        input_df = pd.DataFrame([row], columns=self.feature_columns)
        preds = self.pipeline.predict(input_df)
        return self._format_prediction(float(preds[0]), self.model_version)

    def predict_batch(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run vectorized inference over a list of feature dictionaries."""
        if not records:
            return []

        rows = [self._build_record_row(record) for record in records]
        input_df = pd.DataFrame(rows, columns=self.feature_columns)
        preds = self.pipeline.predict(input_df)
        return [self._format_prediction(float(val), self.model_version) for val in preds]
