"""Tests for raw data loading, schema/quality validation, and chronological splitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    FEATURE_COLUMNS,
    RAW_COLUMNS,
    chronological_split,
    load_raw_data,
    save_processed_splits,
    split_features_target,
    validate_dataset,
)

RAW_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "hour.csv"


def _make_valid_raw_df(n_rows: int = 40) -> pd.DataFrame:
    """Create a deterministic valid raw hourly bike-sharing DataFrame."""
    timestamps = pd.date_range("2011-01-01 00:00:00", periods=n_rows, freq="h")
    rows: list[dict[str, object]] = []
    for idx, ts in enumerate(timestamps):
        casual = 5 + (idx % 10)
        registered = 20 + (idx % 30)
        rows.append(
            {
                "instant": idx + 1,
                "dteday": ts.strftime("%Y-%m-%d"),
                "season": 1,
                "yr": 0,
                "mnth": ts.month,
                "hr": ts.hour,
                "holiday": 0,
                "weekday": (ts.weekday() + 1) % 7,
                "workingday": 1 if ts.weekday() < 5 else 0,
                "weathersit": 1 + (idx % 3),
                "temp": round(0.2 + 0.01 * (idx % 20), 4),
                "atemp": round(0.22 + 0.01 * (idx % 20), 4),
                "hum": round(0.4 + 0.01 * (idx % 25), 4),
                "windspeed": round(0.1 + 0.01 * (idx % 15), 4),
                "casual": casual,
                "registered": registered,
                "cnt": casual + registered,
            }
        )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def test_load_raw_data_uci_hour_csv() -> None:
    """Verify full UCI hour.csv loads cleanly with 17,379 rows, 0 missing, 0 duplicates."""
    df, report, checksum = load_raw_data(RAW_DATA_PATH)

    assert len(df) == 17379
    assert list(df.columns) == RAW_COLUMNS
    assert report["row_count"] == 17379
    assert report["missing_values_total"] == 0
    assert report["duplicate_rows"] == 0
    assert report["duplicate_dteday_hr"] == 0
    assert report["validation_passed"] is True
    assert len(checksum) == 64

    timestamps = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    assert timestamps.is_monotonic_increasing


def test_load_raw_data_missing_file(tmp_path: Path) -> None:
    """Raise FileNotFoundError when raw CSV path does not exist."""
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "does_not_exist.csv")


def test_validate_dataset_happy_path() -> None:
    """Valid synthetic DataFrame passes schema, range, and count integrity checks."""
    df = _make_valid_raw_df(20)
    report = validate_dataset(df)

    assert report["validation_passed"] is True
    assert report["row_count"] == 20
    assert report["missing_values_total"] == 0
    assert report["duplicate_rows"] == 0
    assert report["duplicate_dteday_hr"] == 0


def test_validate_dataset_rejects_empty_df() -> None:
    """Empty DataFrame raises ValueError."""
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(pd.DataFrame(columns=RAW_COLUMNS))


def test_validate_dataset_rejects_missing_column() -> None:
    """Dropping a required raw column triggers ValueError."""
    df = _make_valid_raw_df(10).drop(columns=["windspeed"])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset(df)


def test_validate_dataset_rejects_missing_values() -> None:
    """Any NaN in required columns triggers ValueError."""
    df = _make_valid_raw_df(10)
    df.loc[3, "temp"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        validate_dataset(df)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("hr", 24),
        ("hr", -1),
        ("season", 5),
        ("mnth", 13),
        ("weathersit", 0),
        ("temp", 1.2),
        ("hum", -0.05),
        ("windspeed", 1.01),
    ],
)
def test_validate_dataset_rejects_out_of_range_values(column: str, bad_value: float) -> None:
    """Out-of-range numeric or categorical values trigger ValueError."""
    df = _make_valid_raw_df(10)
    df.loc[2, column] = bad_value
    with pytest.raises(ValueError, match=column):
        validate_dataset(df)


def test_validate_dataset_rejects_count_integrity_mismatch() -> None:
    """Rows where casual + registered != cnt must fail validation."""
    df = _make_valid_raw_df(10)
    df.loc[0, "cnt"] = int(df.loc[0, "cnt"]) + 5
    with pytest.raises(ValueError, match="casual \\+ registered != cnt"):
        validate_dataset(df)


def test_validate_dataset_rejects_duplicate_dteday_hr() -> None:
    """Duplicate (dteday, hr) keys must fail validation even if instant differs."""
    df = _make_valid_raw_df(10)
    df.loc[1, "dteday"] = df.loc[0, "dteday"]
    df.loc[1, "hr"] = df.loc[0, "hr"]
    with pytest.raises(ValueError, match="duplicate \\(dteday, hr\\)"):
        validate_dataset(df)


def test_chronological_split_uci_proportions_and_strict_ordering() -> None:
    """Chronological split on hour.csv enforces 70/15/15 proportions with zero temporal overlap."""
    df, _, _ = load_raw_data(RAW_DATA_PATH)
    train_df, val_df, test_df = chronological_split(df, 0.70, 0.15, 0.15)

    expected_train = int(len(df) * 0.70)
    expected_val = int(len(df) * 0.15)
    expected_test = len(df) - expected_train - expected_val

    assert len(train_df) == expected_train
    assert len(val_df) == expected_val
    assert len(test_df) == expected_test
    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    train_ts = pd.to_datetime(train_df["dteday"]) + pd.to_timedelta(train_df["hr"], unit="h")
    val_ts = pd.to_datetime(val_df["dteday"]) + pd.to_timedelta(val_df["hr"], unit="h")
    test_ts = pd.to_datetime(test_df["dteday"]) + pd.to_timedelta(test_df["hr"], unit="h")

    assert train_ts.max() < val_ts.min()
    assert val_ts.max() < test_ts.min()

    train_keys = set(zip(train_df["dteday"], train_df["hr"], strict=True))
    val_keys = set(zip(val_df["dteday"], val_df["hr"], strict=True))
    test_keys = set(zip(test_df["dteday"], test_df["hr"], strict=True))
    assert train_keys.isdisjoint(val_keys)
    assert val_keys.isdisjoint(test_keys)
    assert train_keys.isdisjoint(test_keys)


def test_chronological_split_rejects_unsorted_and_invalid_ratios() -> None:
    """Unsorted DataFrames and invalid split ratios raise ValueError."""
    df = _make_valid_raw_df(30)
    unsorted = df.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="sorted chronologically"):
        chronological_split(unsorted)

    with pytest.raises(ValueError, match="sum to 1.0"):
        chronological_split(df, 0.60, 0.20, 0.10)

    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        chronological_split(df, 0.0, 0.5, 0.5)


def test_split_features_target_prevents_leakage() -> None:
    """split_features_target returns 11 canonical features and blocks leakage/ID columns."""
    df = _make_valid_raw_df(20)
    X, y = split_features_target(df)

    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == 20
    assert len(y) == 20
    assert (y == df["cnt"]).all()
    for forbidden in ("casual", "registered", "instant", "dteday", "cnt"):
        assert forbidden not in X.columns

    for forbidden in ("casual", "registered", "instant", "dteday", "cnt"):
        with pytest.raises(ValueError, match="Forbidden leakage/identifier"):
            split_features_target(df, feature_columns=[*FEATURE_COLUMNS, forbidden])

    with pytest.raises(ValueError, match="cannot be empty"):
        split_features_target(df, feature_columns=[])


def test_save_processed_splits_writes_expected_files(tmp_path: Path) -> None:
    """Processed splits and quality report JSON are persisted cleanly to tmp_path."""
    df = _make_valid_raw_df(30)
    train_df, val_df, test_df = chronological_split(df)
    report = validate_dataset(df)

    outputs = save_processed_splits(train_df, val_df, test_df, report, tmp_path / "processed")

    for key in ("train", "validation", "test", "quality_report"):
        assert outputs[key].is_file()

    saved_report = json.loads(outputs["quality_report"].read_text(encoding="utf-8"))
    assert saved_report["row_count"] == 30
    assert len(pd.read_csv(outputs["train"])) == len(train_df)
