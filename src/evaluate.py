"""Evaluation metrics, slice error analysis, and EDA/evaluation figure generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

NAVY = "#0f2c59"
TEAL = "#0d9488"
GREEN = "#16a34a"
SLATE = "#64748b"
PALETTE = [NAVY, TEAL, GREEN, SLATE]

_SEASON_LABELS: dict[int, str] = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter",
}

_WEATHER_LABELS: dict[int, str] = {
    1: "1: Clear",
    2: "2: Mist/Cloudy",
    3: "3: Light Rain/Snow",
    4: "4: Heavy Rain/Ice",
}

_MONTH_LABELS: dict[int, str] = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}


def _configure_plot_style() -> None:
    """Apply consistent clean styling across all saved figures."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cbd5e1",
            "grid.color": "#e2e8f0",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )


def _format_group_key(key: Any) -> str:
    """Convert numeric/scalar group keys cleanly to string for JSON serialization."""
    if isinstance(key, (int, np.integer)):
        return str(int(key))
    if isinstance(key, (float, np.floating)) and float(key).is_integer():
        return str(int(key))
    return str(key)


def compute_regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float | None]:
    """Compute MAE, RMSE, R2, and WAPE after clipping predictions to non-negative values."""
    y_true_arr = np.asarray(y_true, dtype=float).ravel()
    y_pred_clipped = np.maximum(0.0, np.asarray(y_pred, dtype=float).ravel())

    if y_true_arr.size == 0:
        raise ValueError("y_true and y_pred cannot be empty.")
    if y_true_arr.shape != y_pred_clipped.shape:
        raise ValueError(
            f"Shape mismatch between y_true {y_true_arr.shape} and y_pred {y_pred_clipped.shape}."
        )

    mae = float(mean_absolute_error(y_true_arr, y_pred_clipped))
    rmse = float(root_mean_squared_error(y_true_arr, y_pred_clipped))
    r2 = float(r2_score(y_true_arr, y_pred_clipped))
    denom = float(np.sum(np.abs(y_true_arr)))
    wape = float(np.sum(np.abs(y_true_arr - y_pred_clipped)) / denom) if denom > 0.0 else None

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "wape": wape,
    }


def compute_error_analysis(
    df: pd.DataFrame,
    y_true: Any,
    y_pred: Any,
) -> dict[str, Any]:
    """Compute MAE, RMSE, mean bias (pred - actual), and count grouped by hr, season, weathersit."""
    y_true_arr = np.asarray(y_true, dtype=float).ravel()
    y_pred_clipped = np.maximum(0.0, np.asarray(y_pred, dtype=float).ravel())

    if len(df) != y_true_arr.size or y_true_arr.shape != y_pred_clipped.shape:
        raise ValueError(
            f"Length mismatch: len(df)={len(df)}, len(y_true)={y_true_arr.size}, "
            f"len(y_pred)={y_pred_clipped.size}."
        )

    group_columns = ("hr", "season", "weathersit")
    missing = [col for col in group_columns if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required grouping column(s): {missing}")

    work = pd.DataFrame(
        {
            "hr": df["hr"].to_numpy(),
            "season": df["season"].to_numpy(),
            "weathersit": df["weathersit"].to_numpy(),
            "abs_error": np.abs(y_true_arr - y_pred_clipped),
            "sq_error": (y_true_arr - y_pred_clipped) ** 2,
            "bias": y_pred_clipped - y_true_arr,
        }
    )

    analysis: dict[str, Any] = {}
    for col in group_columns:
        grouped = work.groupby(col, sort=True)
        col_stats: dict[str, dict[str, float | int]] = {}
        for key, group in grouped:
            col_stats[_format_group_key(key)] = {
                "mae": float(group["abs_error"].mean()),
                "rmse": float(np.sqrt(group["sq_error"].mean())),
                "mean_bias": float(group["bias"].mean()),
                "count": len(group),
            }
        analysis[col] = col_stats

    return analysis


def generate_eda_figures(df: pd.DataFrame, figures_dir: str | Path) -> list[str]:
    """Generate and save all 9 exploratory data analysis figures at 180 DPI."""
    _configure_plot_style()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["cnt"], bins=40, kde=True, color=NAVY, alpha=0.75, ax=ax)
    if ax.lines:
        ax.lines[0].set_color(TEAL)
        ax.lines[0].set_linewidth(2.2)
    mean_cnt = float(df["cnt"].mean())
    median_cnt = float(df["cnt"].median())
    ax.axvline(mean_cnt, color=GREEN, linestyle="--", linewidth=1.8, label=f"Mean: {mean_cnt:.1f}")
    ax.axvline(
        median_cnt,
        color=SLATE,
        linestyle=":",
        linewidth=1.8,
        label=f"Median: {median_cnt:.1f}",
    )
    ax.set_title("Distribution of Hourly Bike Rental Demand (cnt)")
    ax.set_xlabel("Hourly Bike Rentals (bikes/hour)")
    ax.set_ylabel("Number of Hours (count)")
    ax.legend()
    path = out_dir / "01_target_distribution.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 2. Mean hourly demand with +/- 1 std band
    hourly = df.groupby("hr")["cnt"].agg(["mean", "std"]).reindex(range(24)).fillna(0.0)
    lower = np.maximum(0.0, hourly["mean"] - hourly["std"])
    upper = hourly["mean"] + hourly["std"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hourly.index, hourly["mean"], color=NAVY, marker="o", linewidth=2.2, label="Mean Demand")
    ax.fill_between(hourly.index, lower, upper, color=TEAL, alpha=0.22, label="±1 Std Dev")
    ax.set_title("Hourly Bike Rental Demand Profile (Mean ± 1 Std Dev)")
    ax.set_xlabel("Hour of Day (hr, 0–23)")
    ax.set_ylabel("Bike Rentals (bikes/hour)")
    ax.set_xticks(range(24))
    ax.legend()
    path = out_dir / "02_hourly_demand.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 3. Mean monthly demand
    monthly = df.groupby("mnth")["cnt"].mean().reindex(range(1, 13))
    month_names = [_MONTH_LABELS[m] for m in monthly.index]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(month_names, monthly.fillna(0.0), color=TEAL, edgecolor=NAVY, linewidth=0.8)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 3.0,
            f"{height:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=NAVY,
        )
    ax.set_title("Mean Hourly Bike Rental Demand by Month")
    ax.set_xlabel("Calendar Month")
    ax.set_ylabel("Mean Bike Rentals (bikes/hour)")
    path = out_dir / "03_monthly_demand.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 4. Seasonal demand boxplot
    season_df = df.copy()
    season_df["season_label"] = season_df["season"].map(_SEASON_LABELS).fillna(
        season_df["season"].astype(str)
    )
    season_order = [label for label in _SEASON_LABELS.values() if label in set(season_df["season_label"])]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=season_df,
        x="season_label",
        y="cnt",
        order=season_order,
        hue="season_label",
        palette=PALETTE[: len(season_order)],
        legend=False,
        ax=ax,
    )
    ax.set_title("Hourly Bike Rental Demand by Season")
    ax.set_xlabel("Season")
    ax.set_ylabel("Hourly Bike Rentals (bikes/hour)")
    path = out_dir / "04_seasonal_demand.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 5. Weather condition demand
    weather_df = df.copy()
    weather_df["weather_label"] = weather_df["weathersit"].map(_WEATHER_LABELS).fillna(
        weather_df["weathersit"].astype(str)
    )
    weather_order = [
        label for label in _WEATHER_LABELS.values() if label in set(weather_df["weather_label"])
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(
        data=weather_df,
        x="weather_label",
        y="cnt",
        order=weather_order,
        hue="weather_label",
        palette=PALETTE[: len(weather_order)],
        legend=False,
        ax=ax,
    )
    ax.set_title("Hourly Bike Rental Demand by Weather Condition (weathersit)")
    ax.set_xlabel("Weather Situation Category")
    ax.set_ylabel("Hourly Bike Rentals (bikes/hour)")
    path = out_dir / "05_weather_demand.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 6. Working day vs non-working day hourly curves
    work_hourly = df.groupby(["workingday", "hr"])["cnt"].mean().unstack(level=0)
    fig, ax = plt.subplots(figsize=(10, 5))
    if 1 in work_hourly.columns:
        ax.plot(
            work_hourly.index,
            work_hourly[1],
            color=NAVY,
            marker="o",
            linewidth=2.2,
            label="Working Day (workingday=1)",
        )
    if 0 in work_hourly.columns:
        ax.plot(
            work_hourly.index,
            work_hourly[0],
            color=TEAL,
            marker="s",
            linestyle="--",
            linewidth=2.2,
            label="Non-Working Day (workingday=0)",
        )
    ax.set_title("Hourly Demand Comparison: Working Day vs. Non-Working Day")
    ax.set_xlabel("Hour of Day (hr, 0–23)")
    ax.set_ylabel("Mean Bike Rentals (bikes/hour)")
    ax.set_xticks(range(24))
    ax.legend()
    path = out_dir / "06_workingday_comparison.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 7. Temperature vs demand scatter + binned mean trend
    temp_c = df["temp"].to_numpy(dtype=float) * 41.0
    cnt_vals = df["cnt"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hexbin(temp_c, cnt_vals, gridsize=32, cmap="YlGnBu", mincnt=1, alpha=0.85)
    temp_bins = pd.cut(pd.Series(temp_c), bins=12)
    trend = pd.DataFrame({"temp_c": temp_c, "cnt": cnt_vals}).groupby(temp_bins, observed=True).mean()
    ax.plot(trend["temp_c"], trend["cnt"], color=NAVY, marker="o", linewidth=2.2, label="Binned Mean")
    ax.set_title("Temperature vs. Hourly Bike Rental Demand")
    ax.set_xlabel("Ambient Temperature (°C, temp × 41)")
    ax.set_ylabel("Hourly Bike Rentals (bikes/hour)")
    ax.legend()
    path = out_dir / "07_temp_vs_demand.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 8. Correlation heatmap of numerical attributes
    corr_cols = [
        col
        for col in [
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
            "cnt",
        ]
        if col in df.columns
    ]
    corr_matrix = df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Numerical Attributes and Target (cnt)")
    path = out_dir / "08_correlation_heatmap.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 9. Daily/rolling demand over time (2011-2012)
    time_df = df[["dteday", "cnt"]].copy()
    time_df["dteday"] = pd.to_datetime(time_df["dteday"])
    daily = time_df.groupby("dteday", as_index=True)["cnt"].sum().sort_index()
    rolling = daily.rolling(window=14, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily.index, daily.values, color=SLATE, alpha=0.45, linewidth=1.0, label="Daily Total Rentals")
    ax.plot(rolling.index, rolling.values, color=NAVY, linewidth=2.2, label="14-Day Rolling Mean")
    ax.set_title("Daily Total Bike Rental Demand Over Time (2011–2012)")
    ax.set_xlabel("Date (dteday)")
    ax.set_ylabel("Daily Total Bike Rentals (bikes/day)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=30)
    ax.legend()
    path = out_dir / "09_demand_over_time.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    return saved_paths


def generate_evaluation_figures(
    model: Any,
    X_test: pd.DataFrame,
    y_test: Any,
    test_df: pd.DataFrame,
    figures_dir: str | Path,
) -> list[str]:
    """Generate and save model evaluation figures (10 through 13) at 180 DPI."""
    _configure_plot_style()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    y_true = np.asarray(y_test, dtype=float).ravel()
    y_pred = np.maximum(0.0, np.asarray(model.predict(X_test), dtype=float).ravel())
    metrics = compute_regression_metrics(y_true, y_pred)

    # 10. Actual vs Predicted + 7-day chronological sample overlay
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    max_val = float(max(np.max(y_true), np.max(y_pred), 1.0))
    axes[0].scatter(y_true, y_pred, color=TEAL, alpha=0.35, s=16, edgecolor="none")
    axes[0].plot([0, max_val], [0, max_val], color=NAVY, linestyle="--", linewidth=2.0, label="y = x")
    axes[0].set_title(
        f"Actual vs. Predicted (RMSE={metrics['rmse']:.2f}, R²={metrics['r2']:.3f})"
    )
    axes[0].set_xlabel("Actual Hourly Rentals (bikes/hour)")
    axes[0].set_ylabel("Predicted Hourly Rentals (bikes/hour)")
    axes[0].legend()

    sample_n = min(168, len(y_true))
    hours_idx = np.arange(sample_n)
    axes[1].plot(hours_idx, y_true[:sample_n], color=NAVY, linewidth=1.8, label="Actual")
    axes[1].plot(
        hours_idx,
        y_pred[:sample_n],
        color=TEAL,
        linestyle="--",
        linewidth=1.8,
        label="Predicted",
    )
    axes[1].set_title(f"7-Day Chronological Test Sample ({sample_n} Hours)")
    axes[1].set_xlabel("Elapsed Test Hours (hours)")
    axes[1].set_ylabel("Hourly Rentals (bikes/hour)")
    axes[1].legend()

    path = out_dir / "10_actual_vs_predicted.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 11. Residual distribution + Residuals vs Predicted
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.histplot(residuals, bins=40, kde=True, color=NAVY, alpha=0.75, ax=axes[0])
    if axes[0].lines:
        axes[0].lines[0].set_color(TEAL)
        axes[0].lines[0].set_linewidth(2.0)
    axes[0].axvline(0.0, color=GREEN, linestyle="--", linewidth=1.8, label="Zero Error")
    axes[0].set_title("Residual Distribution (Actual − Predicted)")
    axes[0].set_xlabel("Residual Error (bikes/hour)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    axes[1].scatter(y_pred, residuals, color=SLATE, alpha=0.35, s=16, edgecolor="none")
    axes[1].axhline(0.0, color=NAVY, linestyle="--", linewidth=1.8)
    axes[1].set_title("Residuals vs. Predicted Demand")
    axes[1].set_xlabel("Predicted Hourly Rentals (bikes/hour)")
    axes[1].set_ylabel("Residual Error (bikes/hour)")

    path = out_dir / "11_residual_distribution.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 12. Permutation feature importance on X_test, y_test
    perm = permutation_importance(
        model,
        X_test,
        y_true,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
    )
    feature_names = list(X_test.columns) if isinstance(X_test, pd.DataFrame) else [
        f"feature_{i}" for i in range(X_test.shape[1])
    ]
    order = np.argsort(perm.importances_mean)
    sorted_names = [feature_names[i] for i in order]
    sorted_means = perm.importances_mean[order]
    sorted_stds = perm.importances_std[order]

    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.barh(
        sorted_names,
        sorted_means,
        xerr=sorted_stds,
        color=NAVY,
        ecolor=TEAL,
        capsize=3,
        alpha=0.9,
    )
    ax.set_title("Permutation Feature Importance (Test Set, n_repeats=5)")
    ax.set_xlabel("Mean RMSE Increase When Permuted (bikes/hour)")
    ax.set_ylabel("Input Feature")
    path = out_dir / "12_feature_importance.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    # 13. 3-panel bar chart: MAE by hour, season, and weather condition
    error_analysis = compute_error_analysis(test_df, y_true, y_pred)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    hr_stats = error_analysis["hr"]
    hr_keys = sorted(hr_stats.keys(), key=lambda k: int(k))
    axes[0].bar(hr_keys, [hr_stats[k]["mae"] for k in hr_keys], color=NAVY)
    axes[0].set_title("Test MAE by Hour of Day")
    axes[0].set_xlabel("Hour of Day (hr)")
    axes[0].set_ylabel("MAE (bikes/hour)")
    axes[0].tick_params(axis="x", labelsize=7.5, rotation=45)

    season_stats = error_analysis["season"]
    season_keys = sorted(season_stats.keys(), key=lambda k: int(k))
    season_names = [_SEASON_LABELS.get(int(k), k) for k in season_keys]
    axes[1].bar(season_names, [season_stats[k]["mae"] for k in season_keys], color=TEAL)
    axes[1].set_title("Test MAE by Season")
    axes[1].set_xlabel("Season")
    axes[1].set_ylabel("MAE (bikes/hour)")

    weather_stats = error_analysis["weathersit"]
    weather_keys = sorted(weather_stats.keys(), key=lambda k: int(k))
    weather_names = [_WEATHER_LABELS.get(int(k), k) for k in weather_keys]
    axes[2].bar(weather_names, [weather_stats[k]["mae"] for k in weather_keys], color=GREEN)
    axes[2].set_title("Test MAE by Weather Condition")
    axes[2].set_xlabel("Weather Situation")
    axes[2].set_ylabel("MAE (bikes/hour)")
    axes[2].tick_params(axis="x", labelsize=8.5, rotation=15)

    path = out_dir / "13_error_by_hour_season_weather.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(path))

    return saved_paths
