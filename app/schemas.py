"""Pydantic v2 request and response schemas for BikeDemand AI inference."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.data_loader import FEATURE_COLUMNS
from src.features import (
    ATEMP_MAX_C,
    HUM_MAX_PCT,
    TEMP_MAX_C,
    WINDSPEED_MAX_KMH,
    convert_human_inputs_to_model_features,
)

_NORMALIZED_BOUNDS: dict[str, tuple[float, float]] = {
    "temp": (0.0, 1.0),
    "atemp": (0.0, 1.0),
    "hum": (0.0, 1.0),
    "windspeed": (0.0, 1.0),
}

_METRIC_BOUNDS: dict[str, tuple[float, float, str]] = {
    "temp": (0.0, TEMP_MAX_C, "°C"),
    "atemp": (0.0, ATEMP_MAX_C, "°C"),
    "hum": (0.0, HUM_MAX_PCT, "%"),
    "windspeed": (0.0, WINDSPEED_MAX_KMH, "km/h"),
}


class PredictionInput(BaseModel):
    """Single hourly demand prediction input with strict domain and unit validation."""

    model_config = ConfigDict(extra="forbid")

    season: int = Field(..., ge=1, le=4, description="Season (1=spring, 2=summer, 3=fall, 4=winter)")
    mnth: int = Field(..., ge=1, le=12, description="Month of year (1-12)")
    hr: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    holiday: int = Field(..., ge=0, le=1, description="Public holiday indicator (0 or 1)")
    weekday: int = Field(..., ge=0, le=6, description="Day of week (0=Sunday .. 6=Saturday)")
    workingday: int = Field(..., ge=0, le=1, description="Working day indicator (0 or 1)")
    weathersit: int = Field(..., ge=1, le=4, description="Weather situation category (1-4)")
    input_unit_mode: Literal["normalized", "metric"] = Field(
        default="normalized",
        description="Unit mode for weather measurements ('normalized' [0,1] or 'metric')",
    )
    temp: float = Field(..., allow_inf_nan=False, description="Temperature (normalized or °C)")
    atemp: float = Field(..., allow_inf_nan=False, description="Feeling temperature (normalized or °C)")
    hum: float = Field(..., allow_inf_nan=False, description="Relative humidity (normalized or %)")
    windspeed: float = Field(..., allow_inf_nan=False, description="Wind speed (normalized or km/h)")

    @model_validator(mode="after")
    def _validate_weather_unit_bounds(self) -> PredictionInput:
        """Enforce finite values and exact scale bounds based on input_unit_mode."""
        weather_fields = ("temp", "atemp", "hum", "windspeed")
        for field_name in weather_fields:
            val = float(getattr(self, field_name))
            if not math.isfinite(val):
                raise ValueError(f"{field_name} must be a finite number, got {val}.")

            if self.input_unit_mode == "normalized":
                low, high = _NORMALIZED_BOUNDS[field_name]
                if val < low or val > high:
                    raise ValueError(
                        f"{field_name} must be within [{low}, {high}] when "
                        f"input_unit_mode='normalized', got {val}."
                    )
            else:
                low, high, unit = _METRIC_BOUNDS[field_name]
                if val < low or val > high:
                    raise ValueError(
                        f"{field_name} must be within [{low}, {high}] {unit} when "
                        f"input_unit_mode='metric', got {val}."
                    )
        return self

    def to_model_features(self) -> dict[str, int | float]:
        """Return canonical 11 normalized UCI features ready for model inference."""
        if self.input_unit_mode == "metric":
            return convert_human_inputs_to_model_features(
                season=self.season,
                mnth=self.mnth,
                hr=self.hr,
                holiday=self.holiday,
                weekday=self.weekday,
                workingday=self.workingday,
                weathersit=self.weathersit,
                temp_c=self.temp,
                atemp_c=self.atemp,
                humidity_pct=self.hum,
                windspeed_kmh=self.windspeed,
            )

        return {col: getattr(self, col) for col in FEATURE_COLUMNS}


class BatchPredictionRequest(BaseModel):
    """Bounded batch prediction payload."""

    model_config = ConfigDict(extra="forbid")

    observations: list[PredictionInput] = Field(..., min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    """Single hourly demand prediction response."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    predicted_rentals: int = Field(..., ge=0)
    raw_prediction: float = Field(..., ge=0.0)
    unit: str = "rentals_per_hour"
    model_version: str
    prediction_id: str
    normalized_inputs: dict[str, float | int]


class BatchPredictionResponse(BaseModel):
    """Batch prediction response containing individual predictions and batch metadata."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    predictions: list[PredictionResponse]
    count: int = Field(..., ge=0)
    model_version: str
    batch_id: str


class HealthResponse(BaseModel):
    """Service readiness and model availability status."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    status: str
    model_loaded: bool
    model_version: str | None = None
    model_type: str | None = None
    detail: str | None = None


class ModelInfoResponse(BaseModel):
    """Active champion model provenance, features, and evaluation summary."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_type: str
    model_version: str
    training_timestamp_utc: str
    dataset_sha256: str
    feature_columns: list[str]
    evaluation_metrics: dict[str, Any]
    limitations_summary: str


class MetricsResponse(BaseModel):
    """Live telemetry, prediction distribution, and drift assessment summary."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    total_requests: int
    successful_predictions: int
    failed_requests: int
    validation_errors: int
    error_rate: float
    latency_ms: dict[str, float]
    prediction_distribution: dict[str, float | int]
    drift_assessment: dict[str, Any]
    live_error_metrics: dict[str, Any]
    storage_note: str
    model_version: str | None = None
    model_loaded: bool
