"""Tests for preprocessing pipelines and training-only reference statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import FEATURE_COLUMNS
from src.features import BikeFeatureEngineer
from src.preprocessing import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_full_preprocessing_pipeline,
    build_preprocessor,
    compute_reference_statistics,
)


def _make_feature_df(n_rows: int = 30, offset: float = 0.0) -> pd.DataFrame:
    """Create a deterministic feature DataFrame matching FEATURE_COLUMNS."""
    rows: list[dict[str, float | int]] = []
    for idx in range(n_rows):
        rows.append(
            {
                "season": 1 + (idx % 4),
                "mnth": 1 + (idx % 12),
                "hr": idx % 24,
                "holiday": 1 if idx % 15 == 0 else 0,
                "weekday": idx % 7,
                "workingday": 0 if (idx % 7) in (0, 6) else 1,
                "weathersit": 1 + (idx % 4),
                "temp": min(1.0, 0.15 + offset + 0.02 * (idx % 20)),
                "atemp": min(1.0, 0.17 + offset + 0.02 * (idx % 20)),
                "hum": min(1.0, 0.35 + 0.015 * (idx % 25)),
                "windspeed": min(1.0, 0.05 + 0.02 * (idx % 15)),
            }
        )
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def test_build_preprocessor_fixed_schema_and_dimensions() -> None:
    """build_preprocessor encodes fixed 4+4 categories, 15 scaled numeric, and binary columns."""
    raw_df = _make_feature_df(20)
    # Restrict subset so only seasons 1 and 2 appear; encoder must still output 4 season cols
    raw_df["season"] = [1 if i % 2 == 0 else 2 for i in range(len(raw_df))]
    raw_df["weathersit"] = [1 if i % 2 == 0 else 3 for i in range(len(raw_df))]

    eng = BikeFeatureEngineer(include_year=False)
    engineered_df = eng.fit_transform(raw_df)

    preprocessor = build_preprocessor(include_year=False)
    transformed = preprocessor.fit_transform(engineered_df)

    expected_cols = (4 + 4) + len(NUMERIC_FEATURES) + len(BINARY_FEATURES)
    assert transformed.shape == (20, expected_cols)
    assert np.isfinite(transformed).all()

    names = list(preprocessor.get_feature_names_out())
    assert len(names) == expected_cols
    assert "season_3" in names
    assert "weathersit_4" in names
    assert set(CATEGORICAL_FEATURES) == {"season", "weathersit"}


def test_build_preprocessor_with_include_year() -> None:
    """Setting include_year=True passes yr through as an additional column."""
    raw_df = _make_feature_df(12)
    raw_df["yr"] = [i % 2 for i in range(len(raw_df))]

    pipeline = build_full_preprocessing_pipeline(include_year=True)
    transformed = pipeline.fit_transform(raw_df)

    expected_cols = (4 + 4) + len(NUMERIC_FEATURES) + len(BINARY_FEATURES) + 1
    assert transformed.shape == (12, expected_cols)
    assert "yr" in list(pipeline.named_steps["preprocessor"].get_feature_names_out())


def test_full_preprocessing_pipeline_fits_on_train_only() -> None:
    """Scaler statistics reflect training partition only without test-set leakage."""
    train_df = _make_feature_df(40, offset=0.0)
    test_df = _make_feature_df(20, offset=0.45)

    pipeline = build_full_preprocessing_pipeline(include_year=False)
    pipeline.fit(train_df)

    scaler = pipeline.named_steps["preprocessor"].named_transformers_["numeric"]
    temp_idx = NUMERIC_FEATURES.index("temp")
    assert scaler.mean_[temp_idx] == pytest.approx(float(train_df["temp"].mean()), abs=1e-9)

    # Transforming shifted test data should have positive mean on scaled temp feature
    test_matrix = pipeline.transform(test_df)
    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    scaled_temp_col_idx = feature_names.index("temp")
    assert float(np.mean(test_matrix[:, scaled_temp_col_idx])) > 0.5


def test_compute_reference_statistics_positive_and_constant_column() -> None:
    """compute_reference_statistics produces valid bin edges, proportions, and categorical counts."""
    train_df = _make_feature_df(50)
    train_df["constant_col"] = 3.5

    stats = compute_reference_statistics(
        train_df=train_df,
        numerical_cols=["temp", "hum", "constant_col"],
        categorical_cols=["season", "weathersit"],
        psi_bins=10,
    )

    assert stats["row_count"] == 50
    assert stats["psi_bins"] == 10

    temp_stats = stats["numerical"]["temp"]
    assert temp_stats["mean"] == pytest.approx(float(train_df["temp"].mean()))
    assert temp_stats["min"] == pytest.approx(float(train_df["temp"].min()))
    assert temp_stats["max"] == pytest.approx(float(train_df["temp"].max()))
    assert len(temp_stats["bin_edges"]) == len(temp_stats["expected_proportions"]) + 1
    assert sum(temp_stats["expected_proportions"]) == pytest.approx(1.0)

    const_stats = stats["numerical"]["constant_col"]
    assert const_stats["bin_edges"] == [3.0, 4.0]
    assert const_stats["expected_proportions"] == [1.0]

    season_stats = stats["categorical"]["season"]
    assert sum(season_stats["counts"].values()) == 50
    assert sum(season_stats["proportions"].values()) == pytest.approx(1.0)


def test_compute_reference_statistics_negative_cases() -> None:
    """Reject empty DataFrame, psi_bins < 2, and missing columns."""
    df = _make_feature_df(10)

    with pytest.raises(ValueError, match="cannot be empty"):
        compute_reference_statistics(df.iloc[0:0], ["temp"], ["season"])

    with pytest.raises(ValueError, match="psi_bins must be at least 2"):
        compute_reference_statistics(df, ["temp"], ["season"], psi_bins=1)

    with pytest.raises(ValueError, match="Columns missing"):
        compute_reference_statistics(df, ["nonexistent"], ["season"])
