"""Data loading, schema/quality validation, and leakage-free chronological splitting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

RAW_COLUMNS: list[str] = [
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
]

FEATURE_COLUMNS: list[str] = [
    "season",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]

LEAKAGE_COLUMNS: list[str] = ["casual", "registered"]
EXCLUDED_COLUMNS: list[str] = ["instant", "dteday", "yr"]
TARGET_COLUMN: str = "cnt"

# Valid inclusive bounds for raw dataset columns
_RANGE_RULES: dict[str, tuple[float, float]] = {
    "season": (1, 4),
    "yr": (0, 1),
    "mnth": (1, 12),
    "hr": (0, 23),
    "holiday": (0, 1),
    "weekday": (0, 6),
    "workingday": (0, 1),
    "weathersit": (1, 4),
    "temp": (0.0, 1.0),
    "atemp": (0.0, 1.0),
    "hum": (0.0, 1.0),
    "windspeed": (0.0, 1.0),
    "casual": (0, float("inf")),
    "registered": (0, float("inf")),
    "cnt": (0, float("inf")),
}

_INTEGER_COLUMNS: tuple[str, ...] = (
    "instant",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "casual",
    "registered",
    "cnt",
)

_FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    LEAKAGE_COLUMNS + ["instant", "dteday", TARGET_COLUMN]
)


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and parse a YAML configuration file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise TypeError(f"Configuration file must deserialize to a mapping: {path}")
    return config


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for hashing: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_timestamps(df: pd.DataFrame) -> pd.Series:
    """Parse dteday and hr into a composite hourly timestamp Series."""
    dates = pd.to_datetime(df["dteday"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        dates = pd.to_datetime(df["dteday"], errors="coerce")
    if dates.isna().any():
        bad_count = int(dates.isna().sum())
        raise ValueError(f"Found {bad_count} invalid date values in 'dteday'.")
    return dates + pd.to_timedelta(df["hr"], unit="h")


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Validate raw dataset schema, ranges, integrity, and return a quality report."""
    if df.empty:
        raise ValueError("Dataset is empty; expected at least one row.")

    missing_columns = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    missing_by_column = {col: int(df[col].isna().sum()) for col in RAW_COLUMNS}
    missing_values_total = sum(missing_by_column.values())
    if missing_values_total > 0:
        bad_cols = {k: v for k, v in missing_by_column.items() if v > 0}
        raise ValueError(f"Dataset contains missing values: {bad_cols}")

    parsed_dates = pd.to_datetime(df["dteday"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError(
            f"Column 'dteday' contains {int(parsed_dates.isna().sum())} unparseable date(s)."
        )

    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        raise ValueError(f"Dataset contains {duplicate_rows} exact duplicate row(s).")

    duplicate_dteday_hr = int(df.duplicated(subset=["dteday", "hr"]).sum())
    if duplicate_dteday_hr > 0:
        raise ValueError(
            f"Dataset contains {duplicate_dteday_hr} duplicate (dteday, hr) key(s)."
        )

    for col in _INTEGER_COLUMNS:
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        if numeric_series.isna().any() or not (numeric_series % 1 == 0).all():
            raise ValueError(f"Column '{col}' must contain only integer values.")

    for col, (low, high) in _RANGE_RULES.items():
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().any():
            raise ValueError(f"Column '{col}' contains non-numeric values.")
        out_of_range = (series < low) | (series > high)
        if out_of_range.any():
            raise ValueError(
                f"Column '{col}' has {int(out_of_range.sum())} value(s) outside [{low}, {high}]."
            )

    count_mismatch = (df["casual"] + df["registered"]) != df[TARGET_COLUMN]
    if count_mismatch.any():
        raise ValueError(
            f"Integrity check failed: casual + registered != cnt for {int(count_mismatch.sum())} row(s)."
        )

    target_series = df[TARGET_COLUMN].astype(float)
    return {
        "row_count": len(df),
        "column_count": int(df.shape[1]),
        "date_min": parsed_dates.min().strftime("%Y-%m-%d"),
        "date_max": parsed_dates.max().strftime("%Y-%m-%d"),
        "missing_values_total": int(missing_values_total),
        "missing_by_column": missing_by_column,
        "duplicate_rows": duplicate_rows,
        "duplicate_dteday_hr": duplicate_dteday_hr,
        "target_min": float(target_series.min()),
        "target_max": float(target_series.max()),
        "target_mean": float(target_series.mean()),
        "target_std": float(target_series.std(ddof=1)) if len(target_series) > 1 else 0.0,
        "leakage_columns_present": [col for col in LEAKAGE_COLUMNS if col in df.columns],
        "validation_passed": True,
    }


def load_raw_data(raw_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Load raw CSV, sort chronologically by (dteday, hr), validate, and compute SHA-256."""
    path = Path(raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw dataset file not found: {path}")

    df = pd.read_csv(path)
    # Validate schema and dates before normalizing dteday and sorting
    validate_dataset(df)

    df = df.copy()
    parsed_dates = pd.to_datetime(df["dteday"], errors="raise")
    df["dteday"] = parsed_dates.dt.strftime("%Y-%m-%d")
    df = df.sort_values(by=["dteday", "hr"], kind="mergesort").reset_index(drop=True)

    quality_report = validate_dataset(df)
    checksum = compute_file_sha256(path)
    return df, quality_report, checksum


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a chronologically sorted DataFrame into train, validation, and test partitions."""
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")

    for name, ratio in (("train_ratio", train_ratio), ("val_ratio", val_ratio), ("test_ratio", test_ratio)):
        if ratio <= 0.0 or ratio >= 1.0:
            raise ValueError(f"{name} must be strictly between 0 and 1, got {ratio}.")

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}.")

    for required_col in ("dteday", "hr"):
        if required_col not in df.columns:
            raise ValueError(f"DataFrame must contain '{required_col}' for chronological splitting.")

    timestamps = _parse_timestamps(df)
    if not timestamps.is_monotonic_increasing:
        raise ValueError("DataFrame must be sorted chronologically by (dteday, hr) before splitting.")

    n_rows = len(df)
    n_train = int(n_rows * train_ratio)
    n_val = int(n_rows * val_ratio)
    n_test = n_rows - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(
            f"Dataset too small ({n_rows} rows) to produce non-empty train/val/test splits."
        )

    train_end = n_train
    val_end = n_train + n_val

    # Verify strict temporal ordering across split boundaries before slicing
    if timestamps.iloc[train_end - 1] > timestamps.iloc[train_end]:
        raise ValueError("Temporal overlap detected between train and validation splits.")
    if timestamps.iloc[val_end - 1] > timestamps.iloc[val_end]:
        raise ValueError("Temporal overlap detected between validation and test splits.")

    train_df = df.iloc[:train_end].reset_index(drop=True).copy()
    val_df = df.iloc[train_end:val_end].reset_index(drop=True).copy()
    test_df = df.iloc[val_end:].reset_index(drop=True).copy()
    return train_df, val_df, test_df


def split_features_target(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-free feature matrix X and target vector y from a DataFrame."""
    cols = list(FEATURE_COLUMNS) if feature_columns is None else list(feature_columns)
    if not cols:
        raise ValueError("feature_columns cannot be empty.")

    forbidden_found = [col for col in cols if col in _FORBIDDEN_FEATURE_COLUMNS]
    if forbidden_found:
        raise ValueError(
            f"Forbidden leakage/identifier columns requested in features: {forbidden_found}"
        )

    missing_cols = [col for col in cols + [target_column] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s) in DataFrame: {missing_cols}")

    return df[cols].copy(), df[target_column].copy()


def save_processed_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    quality_report: dict[str, Any],
    processed_dir: str | Path,
) -> dict[str, Path]:
    """Persist processed train/validation/test CSV splits and quality report JSON."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "train": out_dir / "train.csv",
        "validation": out_dir / "validation.csv",
        "test": out_dir / "test.csv",
        "quality_report": out_dir / "data_quality_report.json",
    }

    train_df.to_csv(outputs["train"], index=False)
    val_df.to_csv(outputs["validation"], index=False)
    test_df.to_csv(outputs["test"], index=False)

    with outputs["quality_report"].open("w", encoding="utf-8") as handle:
        json.dump(quality_report, handle, indent=2)

    return outputs
