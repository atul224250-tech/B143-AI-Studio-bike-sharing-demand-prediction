"""Lightweight concurrent load/latency benchmark for the BikeDemand AI /predict endpoint."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_OUTPUT_PATH = Path("reports/metrics/load_test_local.json")

_SAMPLE_PAYLOADS: tuple[dict[str, Any], ...] = (
    {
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
    },
    {
        "season": 2,
        "mnth": 5,
        "hr": 8,
        "holiday": 0,
        "weekday": 1,
        "workingday": 1,
        "weathersit": 1,
        "temp": 0.56,
        "atemp": 0.54,
        "hum": 0.62,
        "windspeed": 0.15,
    },
    {
        "season": 4,
        "mnth": 11,
        "hr": 13,
        "holiday": 0,
        "weekday": 6,
        "workingday": 0,
        "weathersit": 2,
        "temp": 0.38,
        "atemp": 0.37,
        "hum": 0.70,
        "windspeed": 0.24,
    },
    {
        "season": 1,
        "mnth": 2,
        "hr": 2,
        "holiday": 0,
        "weekday": 4,
        "workingday": 1,
        "weathersit": 3,
        "temp": 0.24,
        "atemp": 0.22,
        "hum": 0.85,
        "windspeed": 0.31,
    },
)


def _compute_percentile(sorted_values: list[float], percentile: float) -> float:
    """Compute a linear-interpolated percentile from a non-empty sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    rank = (percentile / 100.0) * (len(sorted_values) - 1)
    lower_idx = int(rank)
    upper_idx = min(lower_idx + 1, len(sorted_values) - 1)
    fraction = rank - lower_idx
    return float(
        sorted_values[lower_idx]
        + fraction * (sorted_values[upper_idx] - sorted_values[lower_idx])
    )


def _send_single_request(
    predict_url: str,
    payload: dict[str, Any],
    timeout: float,
) -> tuple[bool, float, int | None, str | None]:
    """Send one POST /predict request and return (ok, latency_ms, status_code, error)."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url=predict_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            parsed = json.loads(raw)
            predicted = parsed.get("predicted_rentals")
            if resp.status == 200 and isinstance(predicted, (int, float)) and predicted >= 0:
                return True, elapsed_ms, int(resp.status), None
            return False, elapsed_ms, int(resp.status), "Unexpected response payload"
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return False, elapsed_ms, int(exc.code), f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - capture network/JSON errors for summary
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return False, elapsed_ms, None, f"{type(exc).__name__}: {exc}"


def run_load_test(
    base_url: str,
    total_requests: int,
    concurrency: int,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Execute concurrent POST /predict requests and return aggregated latency/throughput metrics."""
    if total_requests <= 0:
        raise ValueError(f"--requests must be positive, got {total_requests}.")
    if concurrency <= 0:
        raise ValueError(f"--concurrency must be positive, got {concurrency}.")

    predict_url = f"{base_url.rstrip('/')}/predict"
    latencies_ms: list[float] = []
    success_latencies_ms: list[float] = []
    successful_requests = 0
    error_count = 0
    sample_errors: list[str] = []

    wall_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                _send_single_request,
                predict_url,
                _SAMPLE_PAYLOADS[i % len(_SAMPLE_PAYLOADS)],
                timeout,
            )
            for i in range(total_requests)
        ]
        for future in concurrent.futures.as_completed(futures):
            ok, latency_ms, _status, error_msg = future.result()
            latencies_ms.append(latency_ms)
            if ok:
                successful_requests += 1
                success_latencies_ms.append(latency_ms)
            else:
                error_count += 1
                if error_msg and len(sample_errors) < 5:
                    sample_errors.append(error_msg)
    total_elapsed_s = max(time.perf_counter() - wall_start, 1e-9)

    metric_source = sorted(success_latencies_ms if success_latencies_ms else latencies_ms)
    success_rate = successful_requests / total_requests
    error_rate = error_count / total_requests
    throughput_rps = total_requests / total_elapsed_s

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "target_url": predict_url,
        "total_requests": total_requests,
        "concurrency": concurrency,
        "successful_requests": successful_requests,
        "error_count": error_count,
        "success_rate": round(success_rate, 6),
        "error_rate": round(error_rate, 6),
        "total_elapsed_seconds": round(total_elapsed_s, 4),
        "throughput_rps": round(throughput_rps, 3),
        "latency_ms": {
            "min": round(min(metric_source), 3) if metric_source else 0.0,
            "mean": round(statistics.mean(metric_source), 3) if metric_source else 0.0,
            "median": round(statistics.median(metric_source), 3) if metric_source else 0.0,
            "p95": round(_compute_percentile(metric_source, 95.0), 3),
            "max": round(max(metric_source), 3) if metric_source else 0.0,
        },
        "sample_errors": sample_errors,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the load test script."""
    parser = argparse.ArgumentParser(
        description="Run a lightweight concurrent load test against POST /predict."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help=f"Base URL of the running service (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=100,
        help="Total number of POST /predict requests to send (default: 100).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Maximum concurrent worker threads (default: 5).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-request HTTP timeout in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSON file path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the load test, persist JSON results, and print summary statistics."""
    args = parse_args(argv)
    summary = run_load_test(
        base_url=args.base_url,
        total_requests=args.requests,
        concurrency=args.concurrency,
        timeout=args.timeout,
    )

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    lat = summary["latency_ms"]
    print("=== BikeDemand AI Load Test Summary ===")
    print(f"Target URL       : {summary['target_url']}")
    print(f"Total Requests   : {summary['total_requests']} (concurrency={summary['concurrency']})")
    print(f"Success / Errors : {summary['successful_requests']} / {summary['error_count']}")
    print(f"Success Rate     : {summary['success_rate'] * 100:.2f}%")
    print(f"Error Rate       : {summary['error_rate'] * 100:.2f}%")
    print(f"Throughput       : {summary['throughput_rps']:.2f} req/s")
    print(
        "Latency (ms)     : "
        f"min={lat['min']:.2f}, mean={lat['mean']:.2f}, "
        f"median={lat['median']:.2f}, p95={lat['p95']:.2f}, max={lat['max']:.2f}"
    )
    print(f"Saved Results    : {output_path}")

    if summary["successful_requests"] == 0:
        print("Error: All load test requests failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
