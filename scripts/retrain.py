"""Gated model retraining, simulated historical experiments, and version rollback CLI."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_loader import (
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    chronological_split,
    compute_file_sha256,
    load_config,
    split_features_target,
    validate_dataset,
)
from src.evaluate import compute_regression_metrics
from src.model_registry import (
    get_next_version,
    load_registry,
    promote_candidate_if_better,
    register_model_version,
    rollback_to_version,
)
from src.preprocessing import compute_reference_statistics
from src.train import (
    _build_candidate_specs,
    _extract_clean_params,
    _get_git_commit,
    _get_library_versions,
    _load_monitoring_settings,
    _resolve_path,
    _resolve_project_base,
    _save_json,
    build_candidate_pipeline,
)

DEFAULT_EXPERIMENT_REPORT = Path("reports/metrics/retraining_experiment.json")


def _load_and_validate_csv(data_path: Path) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Read raw CSV, validate via validate_dataset, sort chronologically, and hash."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    df = pd.read_csv(data_path)
    validate_dataset(df)

    sorted_df = df.copy()
    sorted_df["dteday"] = pd.to_datetime(sorted_df["dteday"], errors="raise").dt.strftime("%Y-%m-%d")
    sorted_df = sorted_df.sort_values(by=["dteday", "hr"], kind="mergesort").reset_index(drop=True)
    quality_report = validate_dataset(sorted_df)
    dataset_sha256 = compute_file_sha256(data_path)
    return sorted_df, quality_report, dataset_sha256


def _select_best_candidate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: dict[str, Any],
    seed: int,
) -> tuple[str, Pipeline, dict[str, Any], dict[str, float | None], list[dict[str, Any]]]:
    """Train configured candidate families with TimeSeriesSplit CV and pick min val RMSE."""
    cv_splits = min(int(config.get("splitting", {}).get("cv_splits", 5)), max(2, len(X_train) - 1))
    tscv = TimeSeriesSplit(n_splits=cv_splits)

    records: list[dict[str, Any]] = []
    pipelines: dict[str, Pipeline] = {}
    params_by_model: dict[str, dict[str, Any]] = {}
    val_metrics_by_model: dict[str, dict[str, float | None]] = {}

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
        start = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed_s = round(float(time.perf_counter() - start), 4)

        best_pipe: Pipeline = search.best_estimator_
        val_metrics = compute_regression_metrics(y_val, best_pipe.predict(X_val))

        pipelines[model_name] = best_pipe
        params_by_model[model_name] = _extract_clean_params(search.best_params_)
        val_metrics_by_model[model_name] = val_metrics
        records.append(
            {
                "model_name": model_name,
                "cv_rmse": float(-search.best_score_),
                "val_rmse": val_metrics["rmse"],
                "val_mae": val_metrics["mae"],
                "val_r2": val_metrics["r2"],
                "training_time_s": elapsed_s,
            }
        )

    records.sort(key=lambda item: float(item["val_rmse"]))
    winner_name = str(records[0]["model_name"])
    return (
        winner_name,
        pipelines[winner_name],
        params_by_model[winner_name],
        val_metrics_by_model[winner_name],
        records,
    )


def _evaluate_incumbent_on_split(
    champion_model_path: Path,
    metadata_path: Path,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[dict[str, Any] | None, float | None, dict[str, float | None] | None]:
    """Load incumbent metadata and evaluate incumbent model on the shared comparison split."""
    incumbent_meta: dict[str, Any] | None = None
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as handle:
            incumbent_meta = json.load(handle)

    if champion_model_path.is_file():
        incumbent_pipe = joblib.load(champion_model_path)
        incumbent_metrics = compute_regression_metrics(y_val, incumbent_pipe.predict(X_val))
        return incumbent_meta, float(incumbent_metrics["rmse"]), incumbent_metrics

    if incumbent_meta is not None:
        val_block = incumbent_meta.get("metrics", {}).get("validation", {})
        if "rmse" in val_block and val_block["rmse"] is not None:
            return incumbent_meta, float(val_block["rmse"]), val_block

    return incumbent_meta, None, None


def _build_candidate_metadata(
    version: str,
    model_name: str,
    pipeline: Pipeline,
    best_params: dict[str, Any],
    seed: int,
    dataset_sha256: str,
    base_dir: Path,
    config: dict[str, Any],
    feature_columns: list[str],
    target_column: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_metrics: dict[str, float | None],
    val_metrics: dict[str, float | None],
    archived_model_path: Path,
    incumbent_test_metrics: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Construct metadata payload matching models/metadata.json schema."""
    data_cfg = config.get("data", {})
    metrics_block: dict[str, Any] = {
        "train": train_metrics,
        "validation": val_metrics,
    }
    if incumbent_test_metrics is not None:
        metrics_block["test"] = incumbent_test_metrics

    return {
        "model_version": version,
        "model_type": model_name,
        "estimator_class": type(pipeline.named_steps["regressor"]).__name__,
        "training_timestamp_utc": datetime.now(UTC).isoformat(),
        "random_seed": seed,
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
        "hyperparameters": best_params,
        "split_summary": {
            "train": {
                "row_count": len(train_df),
                "date_min": str(train_df["dteday"].min()),
                "date_max": str(train_df["dteday"].max()),
            },
            "validation": {
                "row_count": len(val_df),
                "date_min": str(val_df["dteday"].min()),
                "date_max": str(val_df["dteday"].max()),
            },
        },
        "metrics": metrics_block,
        "artefact_size_bytes": int(archived_model_path.stat().st_size),
        "archived_model_path": str(archived_model_path),
    }


def run_retraining_gate(
    data_path: Path,
    config_path: Path,
    report_path: Path = DEFAULT_EXPERIMENT_REPORT,
) -> dict[str, Any]:
    """Validate dataset, train candidate, evaluate vs incumbent on validation split, and gate."""
    base_dir = _resolve_project_base(config_path)
    config = load_config(config_path)

    project_cfg = config.get("project", {})
    data_cfg = config.get("data", {})
    split_cfg = config.get("splitting", {})
    modeling_cfg = config.get("modeling", {})
    retrain_cfg = config.get("retraining", {})

    seed = int(project_cfg.get("random_seed", 42))
    feature_columns = list(data_cfg.get("feature_columns", FEATURE_COLUMNS))
    target_column = str(data_cfg.get("target_column", TARGET_COLUMN))
    min_improvement_rmse = float(retrain_cfg.get("min_improvement_rmse", 0.0))
    min_r2_threshold = float(retrain_cfg.get("min_r2_threshold", 0.60))

    models_dir = _resolve_path(modeling_cfg.get("models_dir", "models"), base_dir)
    champion_model_path = models_dir / str(
        modeling_cfg.get("champion_model_filename", "champion_model.joblib")
    )
    metadata_path = models_dir / str(modeling_cfg.get("metadata_filename", "metadata.json"))
    registry_path = models_dir / str(modeling_cfg.get("registry_filename", "registry.json"))
    reference_stats_path = models_dir / "reference_stats.json"

    raw_df, quality_report, dataset_sha256 = _load_and_validate_csv(data_path)
    train_df, val_df, _test_df = chronological_split(
        raw_df,
        train_ratio=float(split_cfg.get("train_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("test_ratio", 0.15)),
    )

    X_train, y_train = split_features_target(train_df, feature_columns, target_column)
    X_val, y_val = split_features_target(val_df, feature_columns, target_column)

    incumbent_meta, incumbent_rmse, incumbent_val_metrics = _evaluate_incumbent_on_split(
        champion_model_path=champion_model_path,
        metadata_path=metadata_path,
        X_val=X_val,
        y_val=y_val,
    )

    winner_name, candidate_pipe, best_params, val_metrics, candidate_records = (
        _select_best_candidate(X_train, y_train, X_val, y_val, config, seed)
    )
    train_metrics = compute_regression_metrics(y_train, candidate_pipe.predict(X_train))

    candidate_rmse = float(val_metrics["rmse"])
    candidate_r2 = float(val_metrics["r2"])
    promoted, gate_reason = promote_candidate_if_better(
        registry_path=registry_path,
        candidate_rmse=candidate_rmse,
        candidate_r2=candidate_r2,
        incumbent_rmse=incumbent_rmse,
        min_improvement_rmse=min_improvement_rmse,
        min_r2_threshold=min_r2_threshold,
    )

    candidate_version = get_next_version(registry_path)
    version_dir = models_dir / "versions" / candidate_version
    version_dir.mkdir(parents=True, exist_ok=True)
    archived_model_path = version_dir / "model.joblib"
    joblib.dump(candidate_pipe, archived_model_path, compress=3)

    candidate_metadata = _build_candidate_metadata(
        version=candidate_version,
        model_name=winner_name,
        pipeline=candidate_pipe,
        best_params=best_params,
        seed=seed,
        dataset_sha256=dataset_sha256,
        base_dir=base_dir,
        config=config,
        feature_columns=feature_columns,
        target_column=target_column,
        train_df=train_df,
        val_df=val_df,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        archived_model_path=archived_model_path,
    )
    _save_json(version_dir / "metadata.json", candidate_metadata)

    if promoted:
        models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archived_model_path, champion_model_path)
        _save_json(metadata_path, candidate_metadata)

        num_cols, cat_cols, psi_bins = _load_monitoring_settings(base_dir)
        reference_stats = compute_reference_statistics(
            train_df,
            numerical_cols=num_cols,
            categorical_cols=cat_cols,
            psi_bins=psi_bins,
        )
        _save_json(reference_stats_path, reference_stats)
        register_model_version(registry_path, candidate_version, candidate_metadata, status="champion")
    else:
        register_model_version(registry_path, candidate_version, candidate_metadata, status="rejected")

    active_after = load_registry(registry_path).get("active_version")
    experiment_record: dict[str, Any] = {
        "mode": "gated_retrain",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "data_path": str(data_path),
        "dataset_sha256": dataset_sha256,
        "dataset_validation": {
            "row_count": quality_report["row_count"],
            "date_min": quality_report["date_min"],
            "date_max": quality_report["date_max"],
        },
        "comparison_split": {
            "name": "validation",
            "row_count": len(val_df),
            "date_min": str(val_df["dteday"].min()),
            "date_max": str(val_df["dteday"].max()),
            "held_out_test_untouched": True,
        },
        "incumbent": {
            "model_version": incumbent_meta.get("model_version") if incumbent_meta else None,
            "model_type": incumbent_meta.get("model_type") if incumbent_meta else None,
            "validation_metrics": incumbent_val_metrics,
        },
        "candidate": {
            "model_version": candidate_version,
            "model_type": winner_name,
            "best_params": best_params,
            "validation_metrics": val_metrics,
            "all_candidates": candidate_records,
        },
        "gate_config": {
            "min_improvement_rmse": min_improvement_rmse,
            "min_r2_threshold": min_r2_threshold,
        },
        "decision": {
            "promoted": promoted,
            "status": "promoted" if promoted else "rejected",
            "reason": gate_reason,
            "active_version_after": active_after,
        },
    }
    _save_json(_resolve_path(report_path, base_dir), experiment_record)
    return experiment_record


def run_simulated_historical_experiment(
    data_path: Path,
    config_path: Path,
    report_path: Path = DEFAULT_EXPERIMENT_REPORT,
) -> dict[str, Any]:
    """Run an isolated simulated historical-data retraining, rejection, and rollback experiment."""
    base_dir = _resolve_project_base(config_path)
    config = load_config(config_path)

    project_cfg = config.get("project", {})
    data_cfg = config.get("data", {})
    split_cfg = config.get("splitting", {})
    retrain_cfg = config.get("retraining", {})

    seed = int(project_cfg.get("random_seed", 42))
    feature_columns = list(data_cfg.get("feature_columns", FEATURE_COLUMNS))
    target_column = str(data_cfg.get("target_column", TARGET_COLUMN))
    min_improvement_rmse = float(retrain_cfg.get("min_improvement_rmse", 0.0))
    min_r2_threshold = float(retrain_cfg.get("min_r2_threshold", 0.60))

    raw_df, quality_report, dataset_sha256 = _load_and_validate_csv(data_path)
    train_df, val_df, _held_out_test_df = chronological_split(
        raw_df,
        train_ratio=float(split_cfg.get("train_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("test_ratio", 0.15)),
    )

    # Fixed untouched comparison slice (validation split); held-out test set is untouched.
    X_compare, y_compare = split_features_target(val_df, feature_columns, target_column)

    # Historical training window A: 2011 only (yr == 0 inside pre-validation data)
    window_2011_df = train_df[train_df["yr"] == 0].reset_index(drop=True)
    if window_2011_df.empty:
        window_2011_df = train_df.iloc[: len(train_df) // 2].reset_index(drop=True)
    X_2011, y_2011 = split_features_target(window_2011_df, feature_columns, target_column)

    # Historical training window B: expanding 2011 + early-2012 (full train_df)
    X_expanded, y_expanded = split_features_target(train_df, feature_columns, target_column)

    with tempfile.TemporaryDirectory(prefix="bikedemand_sim_") as tmp_dir:
        sim_dir = Path(tmp_dir)
        sim_registry = sim_dir / "registry.json"
        sim_metadata = sim_dir / "metadata.json"
        sim_champion = sim_dir / "champion_model.joblib"

        # Step 1: Initial incumbent trained on 2011 historical window
        name_a, pipe_a, params_a, metrics_a, _ = _select_best_candidate(
            X_2011, y_2011, X_compare, y_compare, config, seed
        )
        ver_a = get_next_version(sim_registry)
        ver_a_dir = sim_dir / "versions" / ver_a
        ver_a_dir.mkdir(parents=True, exist_ok=True)
        arch_a = ver_a_dir / "model.joblib"
        joblib.dump(pipe_a, arch_a, compress=3)
        joblib.dump(pipe_a, sim_champion, compress=3)
        meta_a = _build_candidate_metadata(
            version=ver_a,
            model_name=name_a,
            pipeline=pipe_a,
            best_params=params_a,
            seed=seed,
            dataset_sha256=dataset_sha256,
            base_dir=base_dir,
            config=config,
            feature_columns=feature_columns,
            target_column=target_column,
            train_df=window_2011_df,
            val_df=val_df,
            train_metrics=compute_regression_metrics(y_2011, pipe_a.predict(X_2011)),
            val_metrics=metrics_a,
            archived_model_path=arch_a,
        )
        _save_json(sim_metadata, meta_a)
        register_model_version(sim_registry, ver_a, meta_a, status="champion")

        # Step 2: Expanding-window retraining (2011 + early-2012) -> promotion path
        name_b, pipe_b, params_b, metrics_b, _ = _select_best_candidate(
            X_expanded, y_expanded, X_compare, y_compare, config, seed
        )
        promoted_b, reason_b = promote_candidate_if_better(
            registry_path=sim_registry,
            candidate_rmse=float(metrics_b["rmse"]),
            candidate_r2=float(metrics_b["r2"]),
            incumbent_rmse=float(metrics_a["rmse"]),
            min_improvement_rmse=min_improvement_rmse,
            min_r2_threshold=min_r2_threshold,
        )
        ver_b = get_next_version(sim_registry)
        ver_b_dir = sim_dir / "versions" / ver_b
        ver_b_dir.mkdir(parents=True, exist_ok=True)
        arch_b = ver_b_dir / "model.joblib"
        joblib.dump(pipe_b, arch_b, compress=3)
        meta_b = _build_candidate_metadata(
            version=ver_b,
            model_name=name_b,
            pipeline=pipe_b,
            best_params=params_b,
            seed=seed,
            dataset_sha256=dataset_sha256,
            base_dir=base_dir,
            config=config,
            feature_columns=feature_columns,
            target_column=target_column,
            train_df=train_df,
            val_df=val_df,
            train_metrics=compute_regression_metrics(y_expanded, pipe_b.predict(X_expanded)),
            val_metrics=metrics_b,
            archived_model_path=arch_b,
        )
        if promoted_b:
            shutil.copy2(arch_b, sim_champion)
            _save_json(sim_metadata, meta_b)
            register_model_version(sim_registry, ver_b, meta_b, status="champion")
        else:
            register_model_version(sim_registry, ver_b, meta_b, status="rejected")

        # Step 3: Underperforming candidate (DummyRegressor baseline) -> rejection path
        weak_pipe = build_candidate_pipeline(DummyRegressor(strategy="median"), include_year=False)
        weak_pipe.fit(X_expanded, y_expanded)
        metrics_c = compute_regression_metrics(y_compare, weak_pipe.predict(X_compare))
        incumbent_for_c = float(metrics_b["rmse"]) if promoted_b else float(metrics_a["rmse"])
        promoted_c, reason_c = promote_candidate_if_better(
            registry_path=sim_registry,
            candidate_rmse=float(metrics_c["rmse"]),
            candidate_r2=float(metrics_c["r2"]),
            incumbent_rmse=incumbent_for_c,
            min_improvement_rmse=min_improvement_rmse,
            min_r2_threshold=min_r2_threshold,
        )
        ver_c = get_next_version(sim_registry)
        ver_c_dir = sim_dir / "versions" / ver_c
        ver_c_dir.mkdir(parents=True, exist_ok=True)
        arch_c = ver_c_dir / "model.joblib"
        joblib.dump(weak_pipe, arch_c, compress=3)
        meta_c = _build_candidate_metadata(
            version=ver_c,
            model_name="dummy_median_degraded_candidate",
            pipeline=weak_pipe,
            best_params={"strategy": "median"},
            seed=seed,
            dataset_sha256=dataset_sha256,
            base_dir=base_dir,
            config=config,
            feature_columns=feature_columns,
            target_column=target_column,
            train_df=train_df,
            val_df=val_df,
            train_metrics=compute_regression_metrics(y_expanded, weak_pipe.predict(X_expanded)),
            val_metrics=metrics_c,
            archived_model_path=arch_c,
        )
        register_model_version(
            sim_registry, ver_c, meta_c, status="champion" if promoted_c else "rejected"
        )
        active_after_rejection = load_registry(sim_registry).get("active_version")

        # Step 4: Rollback verification back to baseline version ver_a
        rolled_back_registry = rollback_to_version(
            registry_path=sim_registry,
            metadata_path=sim_metadata,
            champion_model_path=sim_champion,
            target_version=ver_a,
        )
        with sim_metadata.open("r", encoding="utf-8") as handle:
            rolled_back_meta = json.load(handle)

    experiment_record: dict[str, Any] = {
        "mode": "simulated_historical_data_experiment",
        "experiment_label": "SIMULATED HISTORICAL-DATA EXPERIMENT (2011 vs 2011+early-2012)",
        "disclaimer": (
            "Simulated historical-data retraining experiment using 2011-2012 UCI partitions "
            "in an isolated temporary registry; production models/ and the held-out test set "
            "were left untouched."
        ),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "data_path": str(data_path),
        "dataset_sha256": dataset_sha256,
        "dataset_row_count": quality_report["row_count"],
        "fixed_comparison_slice": {
            "name": "validation_chronological_slice",
            "row_count": len(val_df),
            "date_min": str(val_df["dteday"].min()),
            "date_max": str(val_df["dteday"].max()),
            "held_out_test_untouched": True,
        },
        "scenarios": {
            "baseline_2011_incumbent": {
                "model_version": ver_a,
                "model_type": name_a,
                "train_rows": len(window_2011_df),
                "train_date_range": f"{window_2011_df['dteday'].min()}..{window_2011_df['dteday'].max()}",
                "comparison_metrics": metrics_a,
            },
            "expanding_window_retrain_promotion_path": {
                "model_version": ver_b,
                "model_type": name_b,
                "train_rows": len(train_df),
                "train_date_range": f"{train_df['dteday'].min()}..{train_df['dteday'].max()}",
                "comparison_metrics": metrics_b,
                "promoted": promoted_b,
                "gate_reason": reason_b,
            },
            "degraded_candidate_rejection_path": {
                "model_version": ver_c,
                "model_type": "dummy_median_degraded_candidate",
                "comparison_metrics": metrics_c,
                "promoted": promoted_c,
                "gate_reason": reason_c,
                "active_version_preserved": active_after_rejection,
            },
            "rollback_verification": {
                "target_version": ver_a,
                "active_version_after_rollback": rolled_back_registry.get("active_version"),
                "restored_metadata_version": rolled_back_meta.get("model_version"),
            },
        },
    }
    _save_json(_resolve_path(report_path, base_dir), experiment_record)
    return experiment_record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for retraining, simulated experiment, and rollback."""
    parser = argparse.ArgumentParser(
        description="BikeDemand AI gated retraining, simulated historical experiment, and rollback CLI."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/raw/hour.csv"),
        help="Path to the validated CSV dataset (default: data/raw/hour.csv).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training.yaml"),
        help="Path to training YAML config (default: configs/training.yaml).",
    )
    parser.add_argument(
        "--simulate-updated-split",
        action="store_true",
        help=(
            "Run an isolated simulated historical-data experiment (2011 vs expanding window, "
            "promotion, rejection, and rollback) without modifying production artefacts."
        ),
    )
    parser.add_argument(
        "--rollback",
        type=str,
        default=None,
        metavar="VERSION",
        help="Roll back active champion model & metadata to an archived registry VERSION.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_EXPERIMENT_REPORT,
        help=f"Output JSON path for experiment log (default: {DEFAULT_EXPERIMENT_REPORT}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute rollback, simulated historical experiment, or gated retraining."""
    args = parse_args(argv)

    if args.rollback:
        base_dir = _resolve_project_base(args.config)
        config = load_config(args.config)
        modeling_cfg = config.get("modeling", {})
        models_dir = _resolve_path(modeling_cfg.get("models_dir", "models"), base_dir)
        updated_registry = rollback_to_version(
            registry_path=models_dir / str(modeling_cfg.get("registry_filename", "registry.json")),
            metadata_path=models_dir / str(modeling_cfg.get("metadata_filename", "metadata.json")),
            champion_model_path=models_dir
            / str(modeling_cfg.get("champion_model_filename", "champion_model.joblib")),
            target_version=args.rollback,
        )
        print(
            f"Rollback complete. Active version is now: {updated_registry.get('active_version')}"
        )
        return 0

    if args.simulate_updated_split:
        summary = run_simulated_historical_experiment(
            data_path=args.data,
            config_path=args.config,
            report_path=args.report_path,
        )
        print(f"=== {summary['experiment_label']} ===")
        print(summary["disclaimer"])
        print(json.dumps(summary["scenarios"], indent=2))
        return 0

    result = run_retraining_gate(
        data_path=args.data,
        config_path=args.config,
        report_path=args.report_path,
    )
    print("=== BikeDemand AI Gated Retraining Summary ===")
    print(json.dumps(result["decision"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
