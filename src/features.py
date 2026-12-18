"""Domain feature engineering and UCI physical unit conversion utilities."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.data_loader import FEATURE_COLUMNS

TEMP_MAX_C: float = 41.0
ATEMP_MAX_C: float = 50.0
HUM_MAX_PCT: float = 100.0
WINDSPEED_MAX_KMH: float = 67.0

_BASE_OUTPUT_COLUMNS: list[str] = [
    "season",
    "weathersit",
    "holiday",
    "workingday",
    "is_weekend",
    "hr",
    "mnth",
    "weekday",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "hr_sin",
    "hr_cos",
    "mnth_sin",
    "mnth_cos",
    "weekday_sin",
    "weekday_cos",
    "temp_atemp_diff",
    "temp_hum_interaction",
]


def _normalize_bounded(value: float, max_value: float, name: str, unit: str) -> float:
    """Validate finite non-negative physical measurement and divide by UCI scale max."""
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric):
        raise ValueError(f"{name} must be a finite number, got {value}.")
    if numeric < 0.0 or numeric > max_value:
        raise ValueError(f"{name} must be within [0.0, {max_value}] {unit}, got {numeric}.")
    return numeric / max_value


def celsius_to_norm_temp(celsius: float) -> float:
    """Convert temperature in Celsius [0, 41] to normalized UCI feature [0, 1]."""
    return _normalize_bounded(celsius, TEMP_MAX_C, "temp", "°C")


def celsius_to_norm_atemp(celsius: float) -> float:
    """Convert feeling temperature in Celsius [0, 50] to normalized UCI feature [0, 1]."""
    return _normalize_bounded(celsius, ATEMP_MAX_C, "atemp", "°C")


def pct_to_norm_hum(humidity_pct: float) -> float:
    """Convert relative humidity percentage [0, 100] to normalized UCI feature [0, 1]."""
    return _normalize_bounded(humidity_pct, HUM_MAX_PCT, "humidity", "%")


def kmh_to_norm_windspeed(windspeed_kmh: float) -> float:
    """Convert wind speed in km/h [0, 67] to normalized UCI feature [0, 1]."""
    return _normalize_bounded(windspeed_kmh, WINDSPEED_MAX_KMH, "windspeed", "km/h")


def convert_human_inputs_to_model_features(
    season: int,
    mnth: int,
    hr: int,
    holiday: int,
    weekday: int,
    workingday: int,
    weathersit: int,
    temp_c: float,
    atemp_c: float,
    humidity_pct: float,
    windspeed_kmh: float,
    yr: int | None = None,
) -> dict[str, int | float]:
    """Convert human-readable weather and calendar inputs into normalized model features."""
    discrete_bounds: dict[str, tuple[int, int, int]] = {
        "season": (season, 1, 4),
        "mnth": (mnth, 1, 12),
        "hr": (hr, 0, 23),
        "holiday": (holiday, 0, 1),
        "weekday": (weekday, 0, 6),
        "workingday": (workingday, 0, 1),
        "weathersit": (weathersit, 1, 4),
    }
    features: dict[str, int | float] = {}
    for name, (val, low, high) in discrete_bounds.items():
        int_val = int(val)
        if int_val != val or int_val < low or int_val > high:
            raise ValueError(f"{name} must be an integer in [{low}, {high}], got {val}.")
        features[name] = int_val

    features["temp"] = celsius_to_norm_temp(temp_c)
    features["atemp"] = celsius_to_norm_atemp(atemp_c)
    features["hum"] = pct_to_norm_hum(humidity_pct)
    features["windspeed"] = kmh_to_norm_windspeed(windspeed_kmh)

    if yr is not None:
        yr_val = int(yr)
        if yr_val != yr or yr_val not in (0, 1):
            raise ValueError(f"yr must be 0 or 1, got {yr}.")
        features["yr"] = yr_val

    return features


class BikeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer creating cyclical, interaction, and weekend features."""

    def __init__(self, include_year: bool = False) -> None:
        self.include_year = include_year

    def _required_input_columns(self) -> list[str]:
        cols = list(FEATURE_COLUMNS)
        if self.include_year:
            cols.append("yr")
        return cols

    def _output_columns(self) -> list[str]:
        cols = list(_BASE_OUTPUT_COLUMNS)
        if self.include_year:
            cols.append("yr")
        return cols

    def _coerce_dataframe(self, X: Any) -> pd.DataFrame:
        required_cols = self._required_input_columns()
        if isinstance(X, pd.DataFrame):
            missing = [col for col in required_cols if col not in X.columns]
            if missing:
                raise ValueError(f"Input DataFrame is missing required feature(s): {missing}")
            return X[required_cols].copy()

        if isinstance(X, list):
            df = pd.DataFrame(X)
            missing = [col for col in required_cols if col not in df.columns]
            if missing:
                raise ValueError(f"Input records are missing required feature(s): {missing}")
            return df[required_cols].copy()

        arr = np.asarray(X)
        if arr.ndim != 2 or arr.shape[1] != len(required_cols):
            raise ValueError(
                f"Expected 2D input with {len(required_cols)} columns ({required_cols}), "
                f"got shape {arr.shape}."
            )
        return pd.DataFrame(arr, columns=required_cols)

    def fit(self, X: Any, y: Any = None) -> BikeFeatureEngineer:
        """Validate required raw features and record input schema."""
        df = self._coerce_dataframe(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        self.n_features_in_ = len(df.columns)
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        """Generate cyclical, interaction, and weekend features in deterministic order."""
        check_is_fitted(self, attributes=["feature_names_in_"])
        out = self._coerce_dataframe(X)

        out["hr_sin"] = np.sin(2.0 * np.pi * out["hr"] / 24.0)
        out["hr_cos"] = np.cos(2.0 * np.pi * out["hr"] / 24.0)
        out["mnth_sin"] = np.sin(2.0 * np.pi * (out["mnth"] - 1.0) / 12.0)
        out["mnth_cos"] = np.cos(2.0 * np.pi * (out["mnth"] - 1.0) / 12.0)
        out["weekday_sin"] = np.sin(2.0 * np.pi * out["weekday"] / 7.0)
        out["weekday_cos"] = np.cos(2.0 * np.pi * out["weekday"] / 7.0)
        out["temp_atemp_diff"] = out["temp"] - out["atemp"]
        out["temp_hum_interaction"] = out["temp"] * out["hum"]
        out["is_weekend"] = out["weekday"].isin([0, 6]).astype(int)

        return out[self._output_columns()]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output feature names for Scikit-learn compatibility."""
        check_is_fitted(self, attributes=["feature_names_in_"])
        return np.asarray(self._output_columns(), dtype=object)
