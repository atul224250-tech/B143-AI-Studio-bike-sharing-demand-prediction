"""Tests for domain feature engineering and UCI physical unit conversions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.data_loader import FEATURE_COLUMNS
from src.features import (
    ATEMP_MAX_C,
    HUM_MAX_PCT,
    TEMP_MAX_C,
    WINDSPEED_MAX_KMH,
    BikeFeatureEngineer,
    celsius_to_norm_atemp,
    celsius_to_norm_temp,
    convert_human_inputs_to_model_features,
    kmh_to_norm_windspeed,
    pct_to_norm_hum,
)


def _sample_records() -> list[dict[str, float | int]]:
    return [
        {
            "season": 1,
            "mnth": 1,
            "hr": 0,
            "holiday": 0,
            "weekday": 0,  # Sunday -> is_weekend == 1
            "workingday": 0,
            "weathersit": 1,
            "temp": 0.25,
            "atemp": 0.20,
            "hum": 0.60,
            "windspeed": 0.15,
        },
        {
            "season": 3,
            "mnth": 7,
            "hr": 18,
            "holiday": 0,
            "weekday": 3,  # Wednesday -> is_weekend == 0
            "workingday": 1,
            "weathersit": 2,
            "temp": 0.80,
            "atemp": 0.75,
            "hum": 0.50,
            "windspeed": 0.30,
        },
        {
            "season": 4,
            "mnth": 12,
            "hr": 23,
            "holiday": 1,
            "weekday": 6,  # Saturday -> is_weekend == 1
            "workingday": 0,
            "weathersit": 3,
            "temp": 0.40,
            "atemp": 0.45,
            "hum": 0.85,
            "windspeed": 0.40,
        },
    ]


@pytest.mark.parametrize(
    ("fn", "raw_val", "expected"),
    [
        (celsius_to_norm_temp, 0.0, 0.0),
        (celsius_to_norm_temp, TEMP_MAX_C, 1.0),
        (celsius_to_norm_temp, 20.5, 0.5),
        (celsius_to_norm_atemp, 0.0, 0.0),
        (celsius_to_norm_atemp, ATEMP_MAX_C, 1.0),
        (celsius_to_norm_atemp, 25.0, 0.5),
        (pct_to_norm_hum, 0.0, 0.0),
        (pct_to_norm_hum, HUM_MAX_PCT, 1.0),
        (pct_to_norm_hum, 65.0, 0.65),
        (kmh_to_norm_windspeed, 0.0, 0.0),
        (kmh_to_norm_windspeed, WINDSPEED_MAX_KMH, 1.0),
        (kmh_to_norm_windspeed, 33.5, 0.5),
    ],
)
def test_unit_conversions_valid(fn, raw_val: float, expected: float) -> None:
    """Physical unit conversion helpers normalize exact bounds into [0, 1]."""
    assert fn(raw_val) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    ("fn", "bad_val"),
    [
        (celsius_to_norm_temp, -0.1),
        (celsius_to_norm_temp, 41.01),
        (celsius_to_norm_temp, float("nan")),
        (celsius_to_norm_temp, float("inf")),
        (celsius_to_norm_atemp, -1.0),
        (celsius_to_norm_atemp, 50.5),
        (pct_to_norm_hum, -5.0),
        (pct_to_norm_hum, 100.1),
        (kmh_to_norm_windspeed, -0.5),
        (kmh_to_norm_windspeed, 67.5),
        (kmh_to_norm_windspeed, float("-inf")),
    ],
)
def test_unit_conversions_reject_out_of_range_or_non_finite(fn, bad_val: float) -> None:
    """Out-of-range, NaN, or infinite measurements raise ValueError."""
    with pytest.raises(ValueError):
        fn(bad_val)


def test_convert_human_inputs_to_model_features() -> None:
    """Human-readable inputs convert accurately and reject invalid discrete fields."""
    converted = convert_human_inputs_to_model_features(
        season=2,
        mnth=6,
        hr=14,
        holiday=0,
        weekday=4,
        workingday=1,
        weathersit=1,
        temp_c=20.5,
        atemp_c=25.0,
        humidity_pct=50.0,
        windspeed_kmh=33.5,
    )
    assert set(converted.keys()) == set(FEATURE_COLUMNS)
    assert converted["temp"] == pytest.approx(0.5)
    assert converted["atemp"] == pytest.approx(0.5)
    assert converted["hum"] == pytest.approx(0.5)
    assert converted["windspeed"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="season"):
        convert_human_inputs_to_model_features(
            season=5,
            mnth=6,
            hr=14,
            holiday=0,
            weekday=4,
            workingday=1,
            weathersit=1,
            temp_c=20.0,
            atemp_c=20.0,
            humidity_pct=50.0,
            windspeed_kmh=10.0,
        )

    with pytest.raises(ValueError, match="yr"):
        convert_human_inputs_to_model_features(
            season=2,
            mnth=6,
            hr=14,
            holiday=0,
            weekday=4,
            workingday=1,
            weathersit=1,
            temp_c=20.0,
            atemp_c=20.0,
            humidity_pct=50.0,
            windspeed_kmh=10.0,
            yr=2,
        )


def test_bike_feature_engineer_cyclical_interactions_and_names() -> None:
    """BikeFeatureEngineer computes bounded cyclical features, interactions, and output schema."""
    df = pd.DataFrame(_sample_records(), columns=FEATURE_COLUMNS)
    eng = BikeFeatureEngineer(include_year=False)

    out = eng.fit_transform(df)
    feature_names = list(eng.get_feature_names_out())

    assert list(out.columns) == feature_names
    assert len(feature_names) == 20
    assert "yr" not in feature_names

    for col in ("hr_sin", "hr_cos", "mnth_sin", "mnth_cos", "weekday_sin", "weekday_cos"):
        assert (out[col] >= -1.0 - 1e-12).all()
        assert (out[col] <= 1.0 + 1e-12).all()

    # Unit circle identity holds for all cyclical pairs
    np.testing.assert_allclose(out["hr_sin"] ** 2 + out["hr_cos"] ** 2, 1.0, atol=1e-12)
    np.testing.assert_allclose(out["mnth_sin"] ** 2 + out["mnth_cos"] ** 2, 1.0, atol=1e-12)
    np.testing.assert_allclose(out["weekday_sin"] ** 2 + out["weekday_cos"] ** 2, 1.0, atol=1e-12)

    assert math.isclose(float(out.loc[0, "hr_sin"]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(out.loc[0, "hr_cos"]), 1.0, abs_tol=1e-12)
    assert list(out["is_weekend"]) == [1, 0, 1]
    np.testing.assert_allclose(out["temp_atemp_diff"], df["temp"] - df["atemp"])
    np.testing.assert_allclose(out["temp_hum_interaction"], df["temp"] * df["hum"])


def test_bike_feature_engineer_training_vs_inference_consistency() -> None:
    """Batch DataFrame transform at training time matches single-record dict inference transform."""
    records = _sample_records()
    batch_df = pd.DataFrame(records, columns=FEATURE_COLUMNS)

    eng = BikeFeatureEngineer(include_year=False).fit(batch_df)
    batch_out = eng.transform(batch_df)

    for idx, rec in enumerate(records):
        single_out = eng.transform([rec])
        pd.testing.assert_series_equal(
            batch_out.iloc[idx].reset_index(drop=True),
            single_out.iloc[0].reset_index(drop=True),
            check_names=False,
        )

    # Also verify 2D numpy array input produces identical results
    arr_out = eng.transform(batch_df.to_numpy())
    pd.testing.assert_frame_equal(batch_out, arr_out, check_dtype=False)


def test_bike_feature_engineer_negative_cases() -> None:
    """Reject unfitted transform, missing columns, and wrong array shapes."""
    df = pd.DataFrame(_sample_records(), columns=FEATURE_COLUMNS)
    eng = BikeFeatureEngineer()

    with pytest.raises(NotFittedError):
        eng.transform(df)
    with pytest.raises(NotFittedError):
        eng.get_feature_names_out()

    with pytest.raises(ValueError, match="missing required feature"):
        eng.fit(df.drop(columns=["hum"]))

    eng.fit(df)
    with pytest.raises(ValueError, match="missing required feature"):
        eng.transform([{"season": 1, "hr": 5}])

    with pytest.raises(ValueError, match="Expected 2D input"):
        eng.transform(np.zeros((2, 5)))
