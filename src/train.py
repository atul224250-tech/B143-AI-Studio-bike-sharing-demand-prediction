"""Training, cross-validation, ablation, evaluation, and artefact persistence."""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.data_loader import (
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    chronological_split,
    load_config,
    load_raw_data,
    save_processed_splits,
    split_features_target,
)
from src.evaluate import (
    compute_error_analysis,
    compute_regression_metrics,
    generate_eda_figures,
    generate_evaluation_figures,
)
from src.features import BikeFeatureEngineer
from src.model_registry import get_next_version, register_model_version
from src.preprocessing import build_preprocessor, compute_reference_statistics

DEFAULT_MONITORING_NUMERICAL: list[str] = ["temp", "atemp", "hum", "windspeed", "hr"]
DEFAULT_MONITORING_CATEGORICAL: list[str] = ["season", "weathersit", "workingday", "holiday"]
DEFAULT_PSI_BINS: int = 10


def build_candidate_pipeline(estimator: Any, include_year: bool = False) -> Pipeline:
    """Build an end-to-end scikit-learn Pipeline combining features, preprocessing, and estimator."""
    return Pipeline(
        steps=[
            ("feature_engineering", BikeFeatureEngineer(include_year=include_year)),
            ("preprocessor", build_preprocessor(include_year=include_year)),
            ("regressor", estimator),
        ]
    )


def _resolve_project_base(config_path: Path) -> Path:
    """Infer repository root directory from a configuration file path."""
    resolved = config_path.resolve()
    if resolved.parent.name == "configs":
        return resolved.parent.parent
    return Path.cwd()


def _resolve_path(path_value: str | Path, base_dir: Path) -> Path:
    """Resolve a path relative to base_dir unless already absolute."""
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return base_dir / candidate


def _save_json(path: Path, payload: Any) -> None:
    """Write JSON data to disk with parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _get_git_commit(repo_dir: Path) -> str | None:
    """Return the current HEAD git commit hash if available, otherwise None."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode == 0:
        commit = result.stdout.strip()
        return commit or None
    return None


def _get_library_versions() -> dict[str, str | None]:
    """Collect installed versions of key runtime and ML dependencies."""
    packages = ("numpy", "pandas", "scikit-learn", "joblib", "fastapi")
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _measure_artefact_size_bytes(pipeline: Pipeline) -> int:
    """Measure compressed joblib serialization size in bytes without touching disk."""
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer, compress=3)
    return int(buffer.tell())


def _load_monitoring_settings(base_dir: Path) -> tuple[list[str], list[str], int]:
    """Load drift reference column lists and PSI bin count from configs/monitoring.yaml."""
    monitoring_cfg_path = base_dir / "configs" / "monitoring.yaml"
    if not monitoring_cfg_path.is_file():
        return (
            list(DEFAULT_MONITORING_NUMERICAL),
            list(DEFAULT_MONITORING_CATEGORICAL),
            DEFAULT_PSI_BINS,
        )

    cfg = load_config(monitoring_cfg_path)
    drift_cfg = cfg.get("monitoring", {}).get("drift", {})
    num_cols = list(drift_cfg.get("numerical_features", DEFAULT_MONITORING_NUMERICAL))
    cat_cols = list(drift_cfg.get("categorical_features", DEFAULT_MONITORING_CATEGORICAL))
    psi_bins = int(drift_cfg.get("psi_bins", DEFAULT_PSI_BINS))
    return num_cols, cat_cols, psi_bins


def _build_candidate_specs(
    config: dict[str, Any],
    seed: int,
) -> list[tuple[str, Any, dict[str, list[Any]]]]:
    """Construct the 4 candidate estimator families and their modest CV hyperparameter grids."""
    candidates_cfg = config.get("modeling", {}).get("candidates", {})

    dummy_strategy = candidates_cfg.get("dummy_median", {}).get("strategy", "median")
    ridge_alphas = list(candidates_cfg.get("ridge", {}).get("alphas", [0.1, 1.0, 10.0]))
    hgbr_cfg = candidates_cfg.get("hist_gradient_boosting", {})

    return [
        (
            "dummy_median",
            DummyRegressor(strategy=dummy_strategy),
            {"regressor__strategy": [dummy_strategy]},
        ),
        (
            "ridge",
            Ridge(random_state=seed),
            {"regressor__alpha": ridge_alphas},
        ),
        (
            "random_forest",
            RandomForestRegressor(random_state=seed, n_jobs=-1),
            {
                "regressor__n_estimators": [100, 150],
                "regressor__max_depth": [12, 18],
                "regressor__min_samples_leaf": [2, 5],
            },
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingRegressor(random_state=seed),
            {
                "regressor__learning_rate": list(hgbr_cfg.get("learning_rate", [0.05, 0.1])),
                "regressor__max_iter": list(hgbr_cfg.get("max_iter", [150, 300])),
                "regressor__max_leaf_nodes": list(hgbr_cfg.get("max_leaf_nodes", [31, 63])),
                "regressor__min_samples_leaf": list(hgbr_cfg.get("min_samples_leaf", [20, 40])),
            },
        ),
    ]


def _extract_clean_params(best_params: dict[str, Any]) -> dict[str, Any]:
    """Strip 'regressor__' prefix from GridSearchCV best_params_ keys."""
    return {key.removeprefix("regressor__"): value for key, value in best_params.items()}


def _build_split_summary(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Summarize row counts and dteday ranges for chronological splits."""
    summary: dict[str, dict[str, Any]] = {}
    for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
        summary[name] = {
            "row_count": len(frame),
            "date_min": str(frame["dteday"].min()),
            "date_max": str(frame["dteday"].max()),
        }
    return summary


def run_training_pipeline(
    config_path: str | Path = "configs/training.yaml",
    raw_data_path: str | Path | None = None,
    generate_plots: bool = True,
    version_override: str | None = None,
) -> dict[str, Any]:
    """Execute end-to-end leakage-free training, selection, ablation, evaluation, and registration."""
    cfg_file = Path(config_path)
    base_dir = _resolve_project_base(cfg_file)
    config = load_config(cfg_file)

    project_cfg = config.get("project", {})
    data_cfg = config.get("data", {})
    split_cfg = config.get("splitting", {})
    modeling_cfg = config.get("modeling", {})

    seed = int(project_cfg.get("random_seed", 42))
    feature_columns = list(data_cfg.get("feature_columns", FEATURE_COLUMNS))
    target_column = str(data_cfg.get("target_column", TARGET_COLUMN))

    raw_path = (
        Path(raw_data_path)
        if raw_data_path is not None
        else _resolve_path(data_cfg.get("raw_path", "data/raw/hour.csv"), base_dir)
    )
    processed_dir = _resolve_path(data_cfg.get("processed_dir", "data/processed"), base_dir)
    models_dir = _resolve_path(modeling_cfg.get("models_dir", "models"), base_dir)
    reports_metrics_dir = base_dir / "reports" / "metrics"
    reports_figures_dir = base_dir / "reports" / "figures"

    # 1. Load, validate, sort, and split chronologically
    raw_df, quality_report, dataset_sha256 = load_raw_data(raw_path)
    train_df, val_df, test_df = chronological_split(
        raw_df,
        train_ratio=float(split_cfg.get("train_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("test_ratio", 0.15)),
    )
    save_processed_splits(train_df, val_df, test_df, quality_report, processed_dir)

    # 2. Compute drift reference statistics strictly on train_df
    num_cols, cat_cols, psi_bins = _load_monitoring_settings(base_dir)
    reference_stats = compute_reference_statistics(
        train_df,
        numerical_cols=num_cols,
        categorical_cols=cat_cols,
        psi_bins=psi_bins,
    )
    reference_stats_path = models_dir / "reference_stats.json"
    _save_json(reference_stats_path, reference_stats)

    # 3. Prepare leakage-free feature matrices and target vectors
    X_train, y_train = split_features_target(
        train_df,
        feature_columns=feature_columns,
        target_column=target_column,
    )
    X_val, y_val = split_features_target(
        val_df,
        feature_columns=feature_columns,
        target_column=target_column,
    )
    X_test, y_test = split_features_target(
        test_df,
        feature_columns=feature_columns,
        target_column=target_column,
    )

    # 4. TimeSeriesSplit hyperparameter search over all 4 candidate families
    requested_splits = int(split_cfg.get("cv_splits", 5))
    cv_splits = min(requested_splits, max(2, len(X_train) - 1))
    tscv = TimeSeriesSplit(n_splits=cv_splits)

    candidate_records: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    best_params_by_model: dict[str, dict[str, Any]] = {}

    for model_name, estimator, param_grid in _build_candidate_specs(config, seed):
        pipeline = build_candidate_pipeline(estimator, include_year=False)
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=tscv,
            refit=True,
            n_jobs=1,
        )
        start_time = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed_s = float(time.perf_counter() - start_time)

        best_pipeline: Pipeline = search.best_estimator_
        fitted_pipelines[model_name] = best_pipeline
        clean_params = _extract_clean_params(search.best_params_)
        best_params_by_model[model_name] = clean_params

        train_metrics = compute_regression_metrics(y_train, best_pipeline.predict(X_train))
        val_metrics = compute_regression_metrics(y_val, best_pipeline.predict(X_val))
        artefact_bytes = _measure_artefact_size_bytes(best_pipeline)

        candidate_records.append(
            {
                "model_name": model_name,
                "cv_rmse": float(-search.best_score_),
                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2"],
                "train_wape": train_metrics["wape"],
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "val_r2": val_metrics["r2"],
                "val_wape": val_metrics["wape"],
                "training_time_s": round(elapsed_s, 4),
                "artefact_size_bytes": artefact_bytes,
                "best_params": clean_params,
            }
        )

    # Sort candidates by validation RMSE ascending and select champion
    candidate_records.sort(key=lambda rec: float(rec["val_rmse"]))
    champion_record = candidate_records[0]
    champion_name = str(champion_record["model_name"])
    champion_pipeline = fitted_pipelines[champion_name]

    # 5. Clean validation ablation: include_year=False vs include_year=True for winning class
    X_train_yr, y_train_yr = split_features_target(
        train_df,
        feature_columns=feature_columns + ["yr"],
        target_column=target_column,
    )
    X_val_yr, y_val_yr = split_features_target(
        val_df,
        feature_columns=feature_columns + ["yr"],
        target_column=target_column,
    )
    winning_estimator_clone = clone(champion_pipeline.named_steps["regressor"])
    year_pipeline = build_candidate_pipeline(winning_estimator_clone, include_year=True)
    year_pipeline.fit(X_train_yr, y_train_yr)
    val_metrics_with_year = compute_regression_metrics(y_val_yr, year_pipeline.predict(X_val_yr))
    val_metrics_without_year = {
        "mae": champion_record["val_mae"],
        "rmse": champion_record["val_rmse"],
        "r2": champion_record["val_r2"],
        "wape": champion_record["val_wape"],
    }
    year_ablation = {
        "winning_model": champion_name,
        "without_year": val_metrics_without_year,
        "with_year": val_metrics_with_year,
        "rmse_delta_with_year": float(val_metrics_with_year["rmse"])
        - float(val_metrics_without_year["rmse"]),
        "r2_delta_with_year": float(val_metrics_with_year["r2"])
        - float(val_metrics_without_year["r2"]),
        "production_policy": "exclude_yr",
    }
    _save_json(reports_metrics_dir / "year_ablation.json", year_ablation)

    # 6. Single unbiased evaluation of champion on held-out test set
    test_preds = champion_pipeline.predict(X_test)
    test_metrics = compute_regression_metrics(y_test, test_preds)
    error_analysis = compute_error_analysis(test_df, y_test, test_preds)

    # 7. Persist champion model, versioned archive, metadata, and registry
    champion_filename = str(modeling_cfg.get("champion_model_filename", "champion_model.joblib"))
    metadata_filename = str(modeling_cfg.get("metadata_filename", "metadata.json"))
    registry_filename = str(modeling_cfg.get("registry_filename", "registry.json"))

    registry_path = models_dir / registry_filename
    metadata_path = models_dir / metadata_filename
    champion_model_path = models_dir / champion_filename

    version = version_override or get_next_version(registry_path)
    version_dir = models_dir / "versions" / version
    archived_model_path = version_dir / "model.joblib"

    models_dir.mkdir(parents=True, exist_ok=True)
    version_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion_pipeline, champion_model_path, compress=3)
    joblib.dump(champion_pipeline, archived_model_path, compress=3)
    artefact_size_bytes = int(champion_model_path.stat().st_size)

    train_champion_metrics = {
        "mae": champion_record["train_mae"],
        "rmse": champion_record["train_rmse"],
        "r2": champion_record["train_r2"],
        "wape": champion_record["train_wape"],
    }

    metadata: dict[str, Any] = {
        "model_version": version,
        "model_type": champion_name,
        "estimator_class": type(champion_pipeline.named_steps["regressor"]).__name__,
        "training_timestamp_utc": datetime.now(UTC).isoformat(),
        "random_seed": seed,
        "python_version": platform.python_version(),
        "library_versions": _get_library_versions(),
        "dataset_sha256": dataset_sha256,
        "git_commit": _get_git_commit(base_dir),
        "feature_columns": feature_columns,
        "feature_schema": {
            "feature_columns": feature_columns,
            "categorical_columns": list(data_cfg.get("categorical_columns", ["season", "weathersit"])),
            "binary_columns": list(data_cfg.get("binary_columns", ["holiday", "workingday"])),
            "numerical_columns": list(
                data_cfg.get(
                    "numerical_columns",
                    ["hr", "mnth", "weekday", "temp", "atemp", "hum", "windspeed"],
                )
            ),
            "target_column": target_column,
            "excluded_columns": list(data_cfg.get("excluded_columns", EXCLUDED_COLUMNS)),
            "leakage_columns": list(data_cfg.get("leakage_columns", LEAKAGE_COLUMNS)),
        },
        "hyperparameters": best_params_by_model[champion_name],
        "split_summary": _build_split_summary(train_df, val_df, test_df),
        "metrics": {
            "train": train_champion_metrics,
            "validation": val_metrics_without_year,
            "test": test_metrics,
        },
        "artefact_size_bytes": artefact_size_bytes,
        "archived_model_path": str(archived_model_path),
    }

    _save_json(metadata_path, metadata)
    _save_json(version_dir / "metadata.json", metadata)
    register_model_version(registry_path, version, metadata, status="champion")

    # 8. Save reports/metrics/*
    reports_metrics_dir.mkdir(parents=True, exist_ok=True)
    comparison_df = pd.DataFrame(
        [
            {
                **{k: v for k, v in rec.items() if k != "best_params"},
                "best_params": json.dumps(rec["best_params"], sort_keys=True),
            }
            for rec in candidate_records
        ]
    )
    comparison_df.to_csv(reports_metrics_dir / "candidate_comparison.csv", index=False)
    _save_json(reports_metrics_dir / "candidate_comparison.json", candidate_records)
    _save_json(
        reports_metrics_dir / "final_test_metrics.json",
        {
            "model_version": version,
            "model_type": champion_name,
            "estimator_class": metadata["estimator_class"],
            "hyperparameters": metadata["hyperparameters"],
            "train": train_champion_metrics,
            "validation": val_metrics_without_year,
            "test": test_metrics,
        },
    )
    _save_json(reports_metrics_dir / "error_analysis.json", error_analysis)

    # 9. Generate EDA and evaluation figures if requested
    figure_paths: list[str] = []
    if generate_plots:
        figure_paths.extend(generate_eda_figures(raw_df, reports_figures_dir))
        figure_paths.extend(
            generate_evaluation_figures(
                champion_pipeline,
                X_test,
                y_test,
                test_df,
                reports_figures_dir,
            )
        )

    return {
        "model_version": version,
        "champion_model": champion_name,
        "train_metrics": train_champion_metrics,
        "validation_metrics": val_metrics_without_year,
        "test_metrics": test_metrics,
        "candidates": candidate_records,
        "year_ablation": year_ablation,
        "artefact_paths": {
            "champion_model": str(champion_model_path),
            "archived_model": str(archived_model_path),
            "metadata": str(metadata_path),
            "registry": str(registry_path),
            "reference_stats": str(reference_stats_path),
        },
        "figure_paths": figure_paths,
    }


def main() -> None:
    """CLI entrypoint for executing the training pipeline."""
    parser = argparse.ArgumentParser(description="Run BikeDemand AI training pipeline.")
    parser.add_argument("--config", default="configs/training.yaml", help="Path to training YAML.")
    parser.add_argument("--raw-data", default=None, help="Optional override path to raw CSV.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures.")
    parser.add_argument("--version", default=None, help="Optional explicit model version tag.")
    args = parser.parse_args()

    result = run_training_pipeline(
        config_path=args.config,
        raw_data_path=args.raw_data,
        generate_plots=not args.no_plots,
        version_override=args.version,
    )
    print(
        json.dumps(
            {
                "model_version": result["model_version"],
                "champion_model": result["champion_model"],
                "validation_metrics": result["validation_metrics"],
                "test_metrics": result["test_metrics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
