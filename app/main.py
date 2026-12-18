"""FastAPI inference service, health/metadata endpoints, and telemetry wiring."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictionInput,
    PredictionResponse,
)
from src.data_loader import FEATURE_COLUMNS
from src.monitoring import PredictionMonitor, get_structured_logger

APP_TITLE = "BikeDemand AI — Bike-Sharing Demand Prediction API"
DEFAULT_MODEL_PATH = "models/champion_model.joblib"
DEFAULT_METADATA_PATH = "models/metadata.json"
DEFAULT_MONITORING_CONFIG_PATH = "configs/monitoring.yaml"
DEFAULT_LIMITATIONS_SUMMARY = (
    "Trained on historical 2011-2012 UCI Capital Bikeshare hourly data without the year "
    "feature; assumes stationary weather-demand relationships and requires delayed actuals "
    "for live error monitoring."
)

_APP_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _APP_DIR.parent
_LOGGER = get_structured_logger(__name__)


def _build_monitor(monitoring_config_path: str | Path) -> PredictionMonitor:
    """Construct a PredictionMonitor from YAML config path with safe fallback."""
    cfg_path = Path(monitoring_config_path)
    return PredictionMonitor(monitoring_config=cfg_path if cfg_path.is_file() else None)


def _load_predictor_instance(model_path: str | Path, metadata_path: str | Path) -> Any:
    """Import and load ModelPredictor supporting classmethod or instance .load()."""
    from src.predict import ModelPredictor

    try:
        loaded = ModelPredictor.load(model_path, metadata_path)
    except TypeError:
        instance = ModelPredictor()
        result = instance.load(model_path, metadata_path)
        loaded = result if result is not None else instance
    return loaded


def load_predictor_into_app(
    application: FastAPI,
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> bool:
    """Load or reload the champion ModelPredictor into application.state without crashing."""
    resolved_model = Path(
        model_path or getattr(application.state, "model_path", DEFAULT_MODEL_PATH)
    )
    resolved_metadata = Path(
        metadata_path or getattr(application.state, "metadata_path", DEFAULT_METADATA_PATH)
    )

    try:
        predictor = _load_predictor_instance(resolved_model, resolved_metadata)
        application.state.predictor = predictor
        application.state.model_error = None
        _LOGGER.info(
            "Model predictor loaded successfully.",
            extra={
                "event": "model_loaded",
                "model_path": str(resolved_model),
                "metadata_path": str(resolved_metadata),
                "model_version": getattr(predictor, "model_version", "unknown"),
                "model_type": getattr(predictor, "model_type", "unknown"),
            },
        )
        return True
    except Exception as exc:  # noqa: BLE001 - startup must degrade gracefully to 503
        application.state.predictor = None
        application.state.model_error = str(exc)
        _LOGGER.error(
            "Failed to load model predictor; service will return HTTP 503 until resolved.",
            extra={
                "event": "model_load_failed",
                "model_path": str(resolved_model),
                "metadata_path": str(resolved_metadata),
                "error": str(exc),
            },
        )
        return False


def _extract_prediction_values(raw_result: Any) -> tuple[float, int]:
    """Normalize scalar or dict predictor output into non-negative (raw, integer) rentals."""
    if isinstance(raw_result, dict):
        raw_val = float(
            raw_result.get("raw_prediction", raw_result.get("predicted_rentals", 0.0))
        )
        raw_clamped = max(0.0, raw_val)
        pred_int = int(raw_result.get("predicted_rentals", round(raw_clamped)))
        return raw_clamped, max(0, pred_int)

    raw_clamped = max(0.0, float(raw_result))
    return raw_clamped, max(0, round(raw_clamped))


def _get_monitor(request: Request) -> PredictionMonitor:
    """Retrieve PredictionMonitor from app state, creating a fallback if absent."""
    monitor: PredictionMonitor | None = getattr(request.app.state, "monitor", None)
    if monitor is None:
        cfg_path = getattr(
            request.app.state, "monitoring_config_path", DEFAULT_MONITORING_CONFIG_PATH
        )
        monitor = _build_monitor(cfg_path)
        request.app.state.monitor = monitor
    return monitor


def create_app(
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    monitoring_config_path: str | Path | None = None,
    predictor: Any = None,
    monitor: PredictionMonitor | None = None,
) -> FastAPI:
    """Create and configure the BikeDemand AI FastAPI application."""
    resolved_model_path = str(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
    resolved_metadata_path = str(
        metadata_path or os.getenv("METADATA_PATH", DEFAULT_METADATA_PATH)
    )
    resolved_monitoring_cfg = str(
        monitoring_config_path
        or os.getenv("MONITORING_CONFIG_PATH", DEFAULT_MONITORING_CONFIG_PATH)
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if getattr(application.state, "monitor", None) is None:
            application.state.monitor = _build_monitor(resolved_monitoring_cfg)
        if getattr(application.state, "predictor", None) is None:
            load_predictor_into_app(application, resolved_model_path, resolved_metadata_path)
        yield

    application = FastAPI(title=APP_TITLE, lifespan=lifespan)
    application.state.model_path = resolved_model_path
    application.state.metadata_path = resolved_metadata_path
    application.state.monitoring_config_path = resolved_monitoring_cfg
    application.state.predictor = predictor
    application.state.model_error = None
    application.state.monitor = monitor if monitor is not None else _build_monitor(resolved_monitoring_cfg)

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        monitor_instance = _get_monitor(request)
        monitor_instance.record_validation_error()
        _LOGGER.warning(
            "Request validation failed.",
            extra={
                "event": "validation_error",
                "path": request.url.path,
                "errors": jsonable_encoder(exc.errors()),
            },
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": jsonable_encoder(exc.errors())},
        )

    @application.get("/", include_in_schema=False)
    async def serve_dashboard() -> Any:
        index_path = _APP_DIR / "static" / "index.html"
        if index_path.is_file():
            return FileResponse(index_path)
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": "Dashboard index.html not found."},
        )

    @application.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> Any:
        active_predictor = getattr(request.app.state, "predictor", None)
        if active_predictor is None:
            model_error = getattr(request.app.state, "model_error", None)
            payload = HealthResponse(
                status="unhealthy",
                model_loaded=False,
                detail=model_error or "Champion model is not loaded.",
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )

        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_version=str(getattr(active_predictor, "model_version", "unknown")),
            model_type=str(getattr(active_predictor, "model_type", "unknown")),
        )

    @application.get("/model-info", response_model=ModelInfoResponse)
    async def model_info(request: Request) -> ModelInfoResponse:
        active_predictor = getattr(request.app.state, "predictor", None)
        if active_predictor is None:
            model_error = getattr(request.app.state, "model_error", None)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=model_error or "Champion model is not loaded.",
            )

        metadata: dict[str, Any] = getattr(active_predictor, "metadata", None) or {}
        model_type = str(
            getattr(active_predictor, "model_type", None)
            or metadata.get("model_type")
            or metadata.get("algorithm")
            or "unknown"
        )
        model_version = str(
            getattr(active_predictor, "model_version", None)
            or metadata.get("model_version")
            or "unknown"
        )
        training_timestamp_utc = str(
            metadata.get("training_timestamp_utc") or metadata.get("trained_at_utc") or "unknown"
        )
        dataset_sha256 = str(metadata.get("dataset_sha256") or "unknown")
        feature_columns = list(metadata.get("feature_columns") or FEATURE_COLUMNS)
        evaluation_metrics = dict(
            metadata.get("evaluation_metrics") or metadata.get("metrics") or {}
        )
        limitations_summary = str(
            metadata.get("limitations_summary") or DEFAULT_LIMITATIONS_SUMMARY
        )

        return ModelInfoResponse(
            model_type=model_type,
            model_version=model_version,
            training_timestamp_utc=training_timestamp_utc,
            dataset_sha256=dataset_sha256,
            feature_columns=feature_columns,
            evaluation_metrics=evaluation_metrics,
            limitations_summary=limitations_summary,
        )

    @application.post("/predict", response_model=PredictionResponse)
    async def predict_single(request: Request, payload: PredictionInput) -> PredictionResponse:
        monitor_instance = _get_monitor(request)
        active_predictor = getattr(request.app.state, "predictor", None)
        if active_predictor is None:
            monitor_instance.record_failure("model_not_loaded", 0.0)
            model_error = getattr(request.app.state, "model_error", None)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=model_error or "Champion model is not loaded.",
            )

        start = time.perf_counter()
        try:
            normalized_inputs = payload.to_model_features()
            raw_result = active_predictor.predict_single(normalized_inputs)
            raw_prediction, predicted_rentals = _extract_prediction_values(raw_result)
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            monitor_instance.record_failure(type(exc).__name__, latency_ms)
            _LOGGER.error(
                "Single prediction failed.",
                extra={
                    "event": "prediction_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Prediction inference failed.",
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        prediction_id = str(uuid.uuid4())
        model_version = str(getattr(active_predictor, "model_version", "unknown"))

        monitor_instance.record_prediction(
            features_dict=normalized_inputs,
            predicted_rentals=predicted_rentals,
            latency_ms=latency_ms,
            prediction_id=prediction_id,
            model_version=model_version,
        )

        return PredictionResponse(
            predicted_rentals=predicted_rentals,
            raw_prediction=raw_prediction,
            unit="rentals_per_hour",
            model_version=model_version,
            prediction_id=prediction_id,
            normalized_inputs=normalized_inputs,
        )

    @application.post("/predict/batch", response_model=BatchPredictionResponse)
    async def predict_batch(
        request: Request, payload: BatchPredictionRequest
    ) -> BatchPredictionResponse:
        monitor_instance = _get_monitor(request)
        active_predictor = getattr(request.app.state, "predictor", None)
        if active_predictor is None:
            monitor_instance.record_failure("model_not_loaded", 0.0)
            model_error = getattr(request.app.state, "model_error", None)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=model_error or "Champion model is not loaded.",
            )

        start = time.perf_counter()
        try:
            normalized_records = [item.to_model_features() for item in payload.observations]
            raw_results = active_predictor.predict_batch(normalized_records)
            if len(raw_results) != len(normalized_records):
                raise ValueError(
                    f"Batch prediction length mismatch: expected {len(normalized_records)}, "
                    f"got {len(raw_results)}."
                )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            monitor_instance.record_failure(type(exc).__name__, latency_ms)
            _LOGGER.error(
                "Batch prediction failed.",
                extra={
                    "event": "batch_prediction_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Batch prediction inference failed.",
            ) from exc

        total_latency_ms = (time.perf_counter() - start) * 1000.0
        per_item_latency_ms = total_latency_ms / len(normalized_records)
        model_version = str(getattr(active_predictor, "model_version", "unknown"))
        batch_id = str(uuid.uuid4())

        predictions: list[PredictionResponse] = []
        for norm_inputs, raw_res in zip(normalized_records, raw_results, strict=True):
            raw_prediction, predicted_rentals = _extract_prediction_values(raw_res)
            prediction_id = str(uuid.uuid4())
            monitor_instance.record_prediction(
                features_dict=norm_inputs,
                predicted_rentals=predicted_rentals,
                latency_ms=per_item_latency_ms,
                prediction_id=prediction_id,
                model_version=model_version,
            )
            predictions.append(
                PredictionResponse(
                    predicted_rentals=predicted_rentals,
                    raw_prediction=raw_prediction,
                    unit="rentals_per_hour",
                    model_version=model_version,
                    prediction_id=prediction_id,
                    normalized_inputs=norm_inputs,
                )
            )

        return BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions),
            model_version=model_version,
            batch_id=batch_id,
        )

    @application.get("/metrics", response_model=MetricsResponse)
    async def metrics(request: Request) -> MetricsResponse:
        monitor_instance = _get_monitor(request)
        active_predictor = getattr(request.app.state, "predictor", None)
        summary = monitor_instance.get_metrics_summary()
        return MetricsResponse(
            **summary,
            model_version=(
                str(getattr(active_predictor, "model_version", "unknown"))
                if active_predictor is not None
                else None
            ),
            model_loaded=active_predictor is not None,
        )

    static_dir = _APP_DIR / "static"
    if static_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    figures_dir = _PROJECT_ROOT / "reports" / "figures"
    if figures_dir.is_dir():
        application.mount("/figures", StaticFiles(directory=str(figures_dir)), name="figures")

    return application


app = create_app()
