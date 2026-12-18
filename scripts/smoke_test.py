"""End-to-end smoke test suite for the BikeDemand AI FastAPI service."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

VALID_PREDICT_PAYLOAD: dict[str, Any] = {
    "season": 3,
    "mnth": 8,
    "hr": 17,
    "holiday": 0,
    "weekday": 3,
    "workingday": 1,
    "weathersit": 1,
    "temp": 0.72,
    "atemp": 0.68,
    "hum": 0.55,
    "windspeed": 0.19,
}

BATCH_PAYLOAD: dict[str, Any] = {
    "observations": [
        VALID_PREDICT_PAYLOAD,
        {
            "season": 1,
            "mnth": 1,
            "hr": 3,
            "holiday": 0,
            "weekday": 0,
            "workingday": 0,
            "weathersit": 2,
            "temp": 0.22,
            "atemp": 0.20,
            "hum": 0.78,
            "windspeed": 0.25,
        },
    ]
}

INVALID_PREDICT_PAYLOAD: dict[str, Any] = {
    "season": 99,  # Invalid: allowed 1..4
    "mnth": 8,
    "hr": 25,      # Invalid: allowed 0..23
    "holiday": 0,
    "weekday": 3,
    "workingday": 1,
    "weathersit": 1,
    "temp": 1.5,   # Invalid: normalized mode requires [0.0, 1.0]
    "atemp": 0.68,
    "hum": 0.55,
    "windspeed": 0.19,
}

RequestFn = Callable[[str, str, dict[str, Any] | None], tuple[int, str]]


def _make_http_requester(base_url: str, timeout: float = 15.0) -> RequestFn:
    """Create a stdlib urllib requester targeting a live HTTP base URL."""
    normalized_base = base_url.rstrip("/")

    def _request(
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, str]:
        url = f"{normalized_base}{path}"
        headers: dict[str, str] = {}
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), body
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return int(exc.code), body

    return _request


def run_smoke_checks(requester: RequestFn) -> list[dict[str, Any]]:
    """Execute all API smoke checks and return structured per-check results."""
    results: list[dict[str, Any]] = []

    def _record(name: str, passed: bool, detail: str) -> None:
        results.append({"check": name, "passed": passed, "detail": detail})
        status_label = "PASS" if passed else "FAIL"
        print(f"[{status_label}] {name}: {detail}")

    # 1. GET /health
    code, body = requester("GET", "/health", None)
    try:
        health_data = json.loads(body)
    except json.JSONDecodeError:
        health_data = {}
    health_ok = code == 200 and health_data.get("model_loaded") is True
    _record(
        "GET /health",
        health_ok,
        f"status={code}, model_loaded={health_data.get('model_loaded')}, "
        f"version={health_data.get('model_version')}",
    )

    # 2. GET /model-info
    code, body = requester("GET", "/model-info", None)
    try:
        info_data = json.loads(body)
    except json.JSONDecodeError:
        info_data = {}
    info_ok = (
        code == 200
        and isinstance(info_data.get("model_type"), str)
        and isinstance(info_data.get("feature_columns"), list)
        and len(info_data["feature_columns"]) == 11
    )
    _record(
        "GET /model-info",
        info_ok,
        f"status={code}, model_type={info_data.get('model_type')}, "
        f"model_version={info_data.get('model_version')}",
    )

    # 3. GET / (dashboard HTML)
    code, body = requester("GET", "/", None)
    root_ok = code == 200 and "BikeDemand AI" in body
    _record(
        "GET /",
        root_ok,
        f"status={code}, contains_brand={'BikeDemand AI' in body}, bytes={len(body)}",
    )

    # 4. POST /predict (valid)
    code, body = requester("POST", "/predict", VALID_PREDICT_PAYLOAD)
    try:
        pred_data = json.loads(body)
    except json.JSONDecodeError:
        pred_data = {}
    predicted_rentals = pred_data.get("predicted_rentals")
    predict_ok = (
        code == 200
        and isinstance(predicted_rentals, (int, float))
        and predicted_rentals >= 0
        and bool(pred_data.get("prediction_id"))
    )
    _record(
        "POST /predict (valid)",
        predict_ok,
        f"status={code}, predicted_rentals={predicted_rentals}, "
        f"raw_prediction={pred_data.get('raw_prediction')}",
    )

    # 5. POST /predict/batch (valid)
    code, body = requester("POST", "/predict/batch", BATCH_PAYLOAD)
    try:
        batch_data = json.loads(body)
    except json.JSONDecodeError:
        batch_data = {}
    preds = batch_data.get("predictions", [])
    batch_ok = (
        code == 200
        and isinstance(preds, list)
        and len(preds) == len(BATCH_PAYLOAD["observations"])
        and batch_data.get("count") == len(BATCH_PAYLOAD["observations"])
        and all(
            isinstance(item.get("predicted_rentals"), (int, float))
            and item["predicted_rentals"] >= 0
            for item in preds
        )
    )
    _record(
        "POST /predict/batch (valid)",
        batch_ok,
        f"status={code}, count={batch_data.get('count')}, "
        f"values={[p.get('predicted_rentals') for p in preds]}",
    )

    # 6. GET /metrics
    code, body = requester("GET", "/metrics", None)
    try:
        metrics_data = json.loads(body)
    except json.JSONDecodeError:
        metrics_data = {}
    metrics_ok = (
        code == 200
        and "total_requests" in metrics_data
        and "drift_assessment" in metrics_data
    )
    _record(
        "GET /metrics",
        metrics_ok,
        f"status={code}, total_requests={metrics_data.get('total_requests')}, "
        f"successful_predictions={metrics_data.get('successful_predictions')}",
    )

    # 7. POST /predict (invalid payload -> 422)
    code, body = requester("POST", "/predict", INVALID_PREDICT_PAYLOAD)
    invalid_ok = code == 422
    _record(
        "POST /predict (invalid -> 422)",
        invalid_ok,
        f"status={code}",
    )

    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for smoke test execution."""
    parser = argparse.ArgumentParser(
        description="Run BikeDemand AI API smoke tests against a URL or in-process app."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help=f"Base URL of the running service (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run checks against the FastAPI app in-process via TestClient.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="HTTP request timeout in seconds for live URL checks (default: 15.0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute smoke tests and return 0 only if every check passes."""
    args = parse_args(argv)

    if args.in_process:
        from fastapi.testclient import TestClient

        from app.main import app

        print("Running smoke tests in-process via FastAPI TestClient ...")
        with TestClient(app) as client:

            def _in_process_request(
                method: str,
                path: str,
                payload: dict[str, Any] | None = None,
            ) -> tuple[int, str]:
                resp = client.request(method, path, json=payload)
                return resp.status_code, resp.text

            results = run_smoke_checks(_in_process_request)
    else:
        print(f"Running smoke tests against {args.base_url} ...")
        requester = _make_http_requester(args.base_url, timeout=args.timeout)
        results = run_smoke_checks(requester)

    passed_count = sum(1 for item in results if item["passed"])
    total_count = len(results)
    print(f"\nSmoke test summary: {passed_count}/{total_count} checks passed.")
    return 0 if passed_count == total_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
