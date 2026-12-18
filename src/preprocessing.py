"""Preprocessing pipelines and training-only reference statistics for drift monitoring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import BikeFeatureEngineer

CATEGORICAL_FEATURES: list[str] = ["season", "weathersit"]
BINARY_FEATURES: list[str] = ["holiday", "workingday", "is_weekend"]
NUMERIC_FEATURES: list[str] = [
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

_FIXED_CATEGORIES: list[list[int]] = [
    [1, 2, 3, 4],  # season
    [1, 2, 3, 4],  # weathersit
]


def build_preprocessor(include_year: bool = False) -> ColumnTransformer:
    """Build deterministic ColumnTransformer for engineered bike-sharing features."""
    passthrough_cols = list(BINARY_FEATURES)
    if include_year:
        passthrough_cols.append("yr")

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    categories=_FIXED_CATEGORIES,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("binary", "passthrough", passthrough_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_full_preprocessing_pipeline(include_year: bool = False) -> Pipeline:
    """Build end-to-end preprocessing pipeline from raw features to model matrix."""
    return Pipeline(
        steps=[
            ("feature_engineering", BikeFeatureEngineer(include_year=include_year)),
            ("preprocessor", build_preprocessor(include_year=include_year)),
        ]
    )


def compute_reference_statistics(
    train_df: pd.DataFrame,
    numerical_cols: list[str],
    categorical_cols: list[str],
    psi_bins: int = 10,
) -> dict[str, Any]:
    """Compute reference distributions and summary stats strictly from training data."""
    if train_df.empty:
        raise ValueError("train_df cannot be empty when computing reference statistics.")
    if psi_bins < 2:
        raise ValueError(f"psi_bins must be at least 2, got {psi_bins}.")

    missing = [col for col in numerical_cols + categorical_cols if col not in train_df.columns]
    if missing:
        raise ValueError(f"Columns missing from train_df: {missing}")

    numerical_stats: dict[str, dict[str, Any]] = {}
    for col in numerical_cols:
        values = pd.to_numeric(train_df[col], errors="raise").dropna().to_numpy(dtype=float)
        if values.size == 0:
            raise ValueError(f"Numerical column '{col}' has no non-null values.")

        quantiles = np.linspace(0.0, 1.0, psi_bins + 1)
        bin_edges = np.unique(np.quantile(values, quantiles))
        if bin_edges.size < 2:
            val = float(values[0])
            bin_edges = np.array([val - 0.5, val + 0.5], dtype=float)

        counts, _ = np.histogram(values, bins=bin_edges)
        total = float(counts.sum())
        proportions = (counts / total).tolist() if total > 0 else [0.0] * (bin_edges.size - 1)

        numerical_stats[col] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "median": float(np.median(values)),
            "bin_edges": [float(edge) for edge in bin_edges],
            "expected_proportions": [float(prop) for prop in proportions],
        }

    categorical_stats: dict[str, dict[str, Any]] = {}
    for col in categorical_cols:
        series = train_df[col].dropna()
        if series.empty:
            raise ValueError(f"Categorical column '{col}' has no non-null values.")

        counts = series.value_counts().sort_index()
        proportions = series.value_counts(normalize=True).sort_index()
        categorical_stats[col] = {
            "counts": {str(k): int(v) for k, v in counts.items()},
            "proportions": {str(k): float(v) for k, v in proportions.items()},
        }

    return {
        "row_count": len(train_df),
        "psi_bins": int(psi_bins),
        "numerical": numerical_stats,
        "categorical": categorical_stats,
    }
