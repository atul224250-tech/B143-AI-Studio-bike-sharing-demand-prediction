"""Structured JSON logging, drift detection, and in-memory prediction telemetry."""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.data_loader import FEATURE_COLUMNS

DEFAULT_STORAGE_NOTE = (
    "In-memory and local JSONL metrics are ephemeral across stateless container restarts "
    "on free-tier hosting."
)
DEFAULT_LIVE_ERROR_NOTE = (
    "Ground-truth rental labels are not available at inference time; "
    "live MAE/RMSE requires delayed actuals."
)


class _JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON objects."""

    _RESERVED_ATTRS: frozenset[str] = frozenset(
        {
            "args",
            "asctime",
            "created",
            "exc_info",
            "exc_text",
            "filename",
            "funcName",
            "levelname",
            "levelno",
            "lineno",
            "module",
            "msecs",
            "message",
            "msg",
            "name",
            "pathname",
            "process",
            "processName",
            "relativeCreated",
            "stack_info",
            "thread",
            "threadName",
            "taskName",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp_utc": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._RESERVED_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_structured_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger configured with a single-line JSON formatter."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not any(isinstance(h.formatter, _JsonLogFormatter) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setLevel(level)
        handler.setFormatter(_JsonLogFormatter())
        logger.addHandler(handler)

    return logger


_LOGGER = get_structured_logger(__name__)


def compute_psi(
    expected_proportions: list[float],
    bin_edges: list[float],
    actual_values: np.ndarray,
    epsilon: float = 1e-6,
) -> float:
    """Compute Population Stability Index with epsilon smoothing to avoid NaN/inf."""
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be positive, got {epsilon}.")

    expected = np.asarray(expected_proportions, dtype=float)
    edges = np.asarray(bin_edges, dtype=float)
    actual = np.asarray(actual_values, dtype=float)
    actual = actual[np.isfinite(actual)]

    if expected.size == 0 or actual.size == 0:
        return 0.0
    if edges.size != expected.size + 1:
        raise ValueError(
            f"bin_edges length ({edges.size}) must equal expected_proportions length + 1 "
            f"({expected.size + 1})."
        )

    clipped_actual = np.clip(actual, edges[0], edges[-1])
    actual_counts, _ = np.histogram(clipped_actual, bins=edges)
    total_actual = float(actual_counts.sum())
    if total_actual <= 0.0:
        return 0.0

    actual_props = actual_counts.astype(float) / total_actual
    expected_clean = np.clip(expected, 0.0, None)
    expected_sum = float(expected_clean.sum())
    if expected_sum > 0.0:
        expected_clean = expected_clean / expected_sum
    else:
        expected_clean = np.full_like(expected_clean, 1.0 / expected_clean.size)

    exp_safe = np.clip(expected_clean, epsilon, None)
    act_safe = np.clip(actual_props, epsilon, None)
    exp_safe = exp_safe / float(exp_safe.sum())
    act_safe = act_safe / float(act_safe.sum())

    psi = float(np.sum((act_safe - exp_safe) * np.log(act_safe / exp_safe)))
    return max(0.0, psi)


def _normalize_category_key(value: Any) -> str:
    """Normalize category labels so integer-like values match string JSON keys."""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and float(value).is_integer():
            return str(int(value))
        return str(float(value))
    text = str(value).strip()
    try:
        num = float(text)
        if num.is_integer():
            return str(int(num))
    except ValueError:
        pass
    return text


def _extract_reference_specs(
    reference_stats: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Extract numerical and categorical reference specifications from reference_stats."""
    if not isinstance(reference_stats, dict):
        return {}, {}

    numerical = reference_stats.get("numerical") or reference_stats.get("numerical_features") or {}
    categorical = (
        reference_stats.get("categorical") or reference_stats.get("categorical_features") or {}
    )

    if numerical or categorical:
        return dict(numerical), dict(categorical)

    # Support flat feature mapping as fallback
    num_out: dict[str, dict[str, Any]] = {}
    cat_out: dict[str, dict[str, Any]] = {}
    for feat_name, spec in reference_stats.items():
        if not isinstance(spec, dict):
            continue
        if "bin_edges" in spec:
            num_out[feat_name] = spec
        elif any(
            key in spec
            for key in ("proportions", "category_proportions", "frequencies", "expected_proportions")
        ):
            cat_out[feat_name] = spec
    return num_out, cat_out


def evaluate_drift(
    reference_stats: dict[str, Any],
    recent_df: pd.DataFrame,
    psi_warning: float = 0.10,
    psi_alert: float = 0.25,
    cat_diff_alert: float = 0.15,
    min_samples: int = 30,
) -> dict[str, Any]:
    """Evaluate numerical PSI drift and categorical proportion shifts against reference stats."""
    sample_count = len(recent_df)
    if sample_count < min_samples:
        return {
            "status": "INSUFFICIENT_DATA",
            "sample_count": sample_count,
            "min_samples_required": int(min_samples),
            "drift_detected": False,
            "features": {},
        }

    numerical_specs, categorical_specs = _extract_reference_specs(reference_stats)
    features_report: dict[str, dict[str, Any]] = {}
    has_warning = False
    has_alert = False

    for feat, spec in numerical_specs.items():
        if feat not in recent_df.columns:
            continue
        bin_edges = spec.get("bin_edges")
        expected_props = spec.get("expected_proportions") or spec.get("proportions")
        if not bin_edges or not expected_props:
            continue

        values = pd.to_numeric(recent_df[feat], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue

        psi = compute_psi(expected_props, bin_edges, values)
        if psi >= psi_alert:
            feat_status = "ALERT"
            has_alert = True
        elif psi >= psi_warning:
            feat_status = "WARNING"
            has_warning = True
        else:
            feat_status = "OK"

        features_report[feat] = {
            "feature_type": "numerical",
            "psi": round(psi, 6),
            "status": feat_status,
            "warning_threshold": float(psi_warning),
            "alert_threshold": float(psi_alert),
        }

    for feat, spec in categorical_specs.items():
        if feat not in recent_df.columns:
            continue
        raw_ref_props = (
            spec.get("proportions")
            or spec.get("category_proportions")
            or spec.get("expected_proportions")
            or spec.get("frequencies")
        )
        if not isinstance(raw_ref_props, dict) or not raw_ref_props:
            continue

        ref_props = {_normalize_category_key(k): float(v) for k, v in raw_ref_props.items()}
        ref_total = sum(ref_props.values())
        if ref_total > 0.0:
            ref_props = {k: v / ref_total for k, v in ref_props.items()}

        series = recent_df[feat].dropna()
        if series.empty:
            continue
        counts = Counter(_normalize_category_key(v) for v in series.tolist())
        total = float(sum(counts.values()))
        actual_props = {k: v / total for k, v in counts.items()}

        all_categories = sorted(set(ref_props.keys()) | set(actual_props.keys()))
        max_abs_diff = max(
            abs(actual_props.get(cat, 0.0) - ref_props.get(cat, 0.0)) for cat in all_categories
        )

        if max_abs_diff >= cat_diff_alert:
            feat_status = "ALERT"
            has_alert = True
        else:
            feat_status = "OK"

        features_report[feat] = {
            "feature_type": "categorical",
            "max_proportion_diff": round(float(max_abs_diff), 6),
            "status": feat_status,
            "alert_threshold": float(cat_diff_alert),
            "reference_proportions": {k: round(v, 6) for k, v in ref_props.items()},
            "actual_proportions": {k: round(v, 6) for k, v in actual_props.items()},
        }

    if has_alert:
        overall_status = "ALERT"
    elif has_warning:
        overall_status = "WARNING"
    else:
        overall_status = "OK"

    return {
        "status": overall_status,
        "sample_count": sample_count,
        "min_samples_required": int(min_samples),
        "drift_detected": bool(has_alert),
        "features": features_report,
    }


def evaluate_ground_truth_performance(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute regression metrics strictly when explicit ground-truth labels are supplied."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        raise ValueError("y_true and y_pred must be non-empty.")
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"y_true and y_pred shapes must match, got {y_true_arr.shape} vs {y_pred_arr.shape}."
        )
    if not (np.all(np.isfinite(y_true_arr)) and np.all(np.isfinite(y_pred_arr))):
        raise ValueError("y_true and y_pred must contain only finite numeric values.")

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(root_mean_squared_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr)) if y_true_arr.size >= 2 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def _load_monitoring_config(
    monitoring_config: dict[str, Any] | str | Path | None,
) -> dict[str, Any]:
    """Normalize monitoring configuration from dict, YAML path, or defaults."""
    if monitoring_config is None:
        return {}
    if isinstance(monitoring_config, (str, Path)):
        cfg_path = Path(monitoring_config)
        if not cfg_path.is_file():
            return {}
        with cfg_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if isinstance(loaded, dict):
            return dict(loaded.get("monitoring", loaded))
        return {}
    if isinstance(monitoring_config, dict):
        return dict(monitoring_config.get("monitoring", monitoring_config))
    return {}


def _load_reference_stats(path: Path | None) -> dict[str, Any]:
    """Load baseline reference statistics JSON if available."""
    if path is None or not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        _LOGGER.warning(
            "Failed to load reference stats; drift evaluation will remain inactive.",
            extra={"event": "reference_stats_load_failed", "path": str(path), "error": str(exc)},
        )
        return {}


class PredictionMonitor:
    """Thread-safe in-memory telemetry, JSONL logging, and drift evaluator."""

    def __init__(
        self,
        reference_stats_path: str | Path | None = None,
        prediction_log_path: str | Path | None = None,
        monitoring_config: dict[str, Any] | str | Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._config = _load_monitoring_config(monitoring_config)
        drift_cfg = self._config.get("drift", {})

        self.max_recent_predictions = int(self._config.get("max_recent_predictions", 1000))
        self.psi_warning = float(drift_cfg.get("psi_warning_threshold", 0.10))
        self.psi_alert = float(drift_cfg.get("psi_alert_threshold", 0.25))
        self.cat_diff_alert = float(drift_cfg.get("cat_proportion_diff_alert", 0.15))
        self.min_samples_for_drift = int(drift_cfg.get("min_samples_for_drift", 30))

        resolved_ref_path = (
            Path(reference_stats_path)
            if reference_stats_path is not None
            else Path(self._config.get("reference_stats_path", "models/reference_stats.json"))
        )
        resolved_log_path = (
            Path(prediction_log_path)
            if prediction_log_path is not None
            else Path(self._config.get("prediction_log_file", "logs/predictions.jsonl"))
        )

        self.reference_stats_path = resolved_ref_path
        self.prediction_log_path = resolved_log_path
        self.reference_stats = _load_reference_stats(resolved_ref_path)

        self._total_requests = 0
        self._successful_predictions = 0
        self._failed_requests = 0
        self._validation_errors = 0
        self._error_counts: Counter[str] = Counter()

        self._latencies_ms: deque[float] = deque(maxlen=self.max_recent_predictions)
        self._recent_predictions: deque[float] = deque(maxlen=self.max_recent_predictions)
        self._recent_features: deque[dict[str, float | int]] = deque(
            maxlen=self.max_recent_predictions
        )

    @staticmethod
    def _sanitize_features(features_dict: dict[str, Any]) -> dict[str, float | int]:
        """Retain only canonical model feature columns to prevent PII leakage."""
        sanitized: dict[str, float | int] = {}
        for col in FEATURE_COLUMNS:
            if col in features_dict:
                val = features_dict[col]
                if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                    sanitized[col] = int(val)
                else:
                    sanitized[col] = float(val)
        return sanitized

    def _append_prediction_log(self, event: dict[str, Any]) -> None:
        """Append sanitized JSONL event, failing gracefully on read-only filesystems."""
        try:
            self.prediction_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.prediction_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\n")
        except OSError as exc:
            _LOGGER.warning(
                "Unable to write prediction log entry.",
                extra={
                    "event": "prediction_log_write_failed",
                    "path": str(self.prediction_log_path),
                    "error": str(exc),
                },
            )

    def record_prediction(
        self,
        features_dict: dict[str, Any],
        predicted_rentals: float,
        latency_ms: float,
        prediction_id: str,
        model_version: str,
    ) -> None:
        """Record a successful prediction event in memory and append to JSONL log."""
        sanitized_features = self._sanitize_features(features_dict)
        latency_val = max(0.0, float(latency_ms))
        pred_val = float(predicted_rentals)

        log_event = {
            "timestamp_utc": datetime.now(tz=UTC).isoformat(),
            "prediction_id": str(prediction_id),
            "model_version": str(model_version),
            "latency_ms": round(latency_val, 3),
            "predicted_rentals": pred_val,
            "features": sanitized_features,
        }

        with self._lock:
            self._total_requests += 1
            self._successful_predictions += 1
            self._latencies_ms.append(latency_val)
            self._recent_predictions.append(pred_val)
            self._recent_features.append(sanitized_features)
            self._append_prediction_log(log_event)

    def record_failure(self, error_type: str, latency_ms: float = 0.0) -> None:
        """Record a failed inference request."""
        latency_val = max(0.0, float(latency_ms))
        with self._lock:
            self._total_requests += 1
            self._failed_requests += 1
            self._error_counts[str(error_type)] += 1
            if latency_val > 0.0:
                self._latencies_ms.append(latency_val)

    def record_validation_error(self) -> None:
        """Record a schema/input validation failure (HTTP 422)."""
        with self._lock:
            self._total_requests += 1
            self._validation_errors += 1

    def get_metrics_summary(self) -> dict[str, Any]:
        """Return thread-safe telemetry, prediction distribution, and drift assessment."""
        with self._lock:
            total_requests = self._total_requests
            successful_predictions = self._successful_predictions
            failed_requests = self._failed_requests
            validation_errors = self._validation_errors
            latencies = list(self._latencies_ms)
            predictions = list(self._recent_predictions)
            features_snapshot = list(self._recent_features)

        error_rate = (
            round((failed_requests + validation_errors) / total_requests, 6)
            if total_requests > 0
            else 0.0
        )

        if latencies:
            lat_arr = np.asarray(latencies, dtype=float)
            latency_summary = {
                "mean": round(float(np.mean(lat_arr)), 3),
                "median": round(float(np.median(lat_arr)), 3),
                "p95": round(float(np.percentile(lat_arr, 95)), 3),
            }
        else:
            latency_summary = {"mean": 0.0, "median": 0.0, "p95": 0.0}

        if predictions:
            pred_arr = np.asarray(predictions, dtype=float)
            prediction_dist: dict[str, float | int] = {
                "count": len(predictions),
                "min": round(float(np.min(pred_arr)), 3),
                "max": round(float(np.max(pred_arr)), 3),
                "mean": round(float(np.mean(pred_arr)), 3),
                "median": round(float(np.median(pred_arr)), 3),
            }
        else:
            prediction_dist = {
                "count": 0,
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
                "median": 0.0,
            }

        recent_df = (
            pd.DataFrame(features_snapshot)
            if features_snapshot
            else pd.DataFrame(columns=FEATURE_COLUMNS)
        )
        drift_assessment = evaluate_drift(
            reference_stats=self.reference_stats,
            recent_df=recent_df,
            psi_warning=self.psi_warning,
            psi_alert=self.psi_alert,
            cat_diff_alert=self.cat_diff_alert,
            min_samples=self.min_samples_for_drift,
        )

        return {
            "total_requests": total_requests,
            "successful_predictions": successful_predictions,
            "failed_requests": failed_requests,
            "validation_errors": validation_errors,
            "error_rate": error_rate,
            "latency_ms": latency_summary,
            "prediction_distribution": prediction_dist,
            "drift_assessment": drift_assessment,
            "live_error_metrics": {
                "available": False,
                "note": DEFAULT_LIVE_ERROR_NOTE,
            },
            "storage_note": DEFAULT_STORAGE_NOTE,
        }
