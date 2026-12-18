# Monitoring, Drift Detection & Retraining Operations

**System:** BikeDemand AI (`bike-sharing-demand-prediction`)  
**Configuration & Implementation:** [`configs/monitoring.yaml`](../configs/monitoring.yaml), [`src/monitoring.py`](../src/monitoring.py), [`scripts/retrain.py`](../scripts/retrain.py), [`src/model_registry.py`](../src/model_registry.py)

---

## 1. Telemetry & Runtime Metrics (`GET /metrics`)

`PredictionMonitor` (`src/monitoring.py`) wraps in-memory counters and bounded sliding windows (`deque(maxlen=1000)` per `max_recent_predictions: 1000`) under a `threading.Lock()` and exposes them at `GET /metrics` (`app/main.py`):

- **Request & error counts:** `total_requests`, `successful_predictions`, `failed_requests`, `validation_errors` (HTTP 422), and `error_rate` (`(failed_requests + validation_errors) / total_requests`). `configs/monitoring.yaml` defines `error_rate_warning: 0.05` (5%).
- **Inference latency (`latency_ms`):** `mean`, `median`, and `p95` across recent requests. `configs/monitoring.yaml` sets `p95_warning_ms: 150.0`.
- **Prediction distribution (`prediction_distribution`):** `count`, `min`, `max`, `mean`, and `median` of recent `predicted_rentals`.
- **Model status:** `model_version` and `model_loaded` boolean.

---

## 2. Structured JSON Logging Without PII

- **Application logger (`get_structured_logger`):** Emits single-line JSON records to stdout containing `timestamp_utc`, `level`, `logger`, `message`, and structured event fields (`model_loaded`, `validation_error`, `prediction_error`, etc.).
- **Prediction event log (`logs/predictions.jsonl`):** Every successful single or batch item prediction appends one JSON line containing `timestamp_utc`, `prediction_id` (UUID), `model_version`, `latency_ms`, `predicted_rentals`, and `features`.
- **PII protection:** `PredictionMonitor._sanitize_features` copies **only** the 11 canonical `FEATURE_COLUMNS` (`season`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`). No rider identifiers, IP addresses, headers, or extra payload attributes are logged. If the container filesystem is read-only, `_append_prediction_log` logs a warning and continues serving without crashing.

---

## 3. Data Drift Detection: PSI & Categorical Shift

Drift is evaluated against baseline statistics computed strictly from the training split (`models/reference_stats.json`, `12,165` training rows, `psi_bins: 10`) once at least **`min_samples_for_drift: 30`** predictions have accumulated in the active sliding window. Below `30` samples, `GET /metrics` returns `drift_assessment.status = "INSUFFICIENT_DATA"` and `drift_detected = false`.

### 3.1 Numerical Feature Drift (Population Stability Index)

Monitored features (`configs/monitoring.yaml`): `temp`, `atemp`, `hum`, `windspeed`, `hr`.

`compute_psi` (`src/monitoring.py`) bins recent observed values against the training quantile `bin_edges` (clipping outliers to `[edges[0], edges[-1]]`), applies $\epsilon = 10^{-6}$ smoothing to both expected ($p_{\text{exp}}$) and actual ($p_{\text{act}}$) bin proportions, renormalizes each vector to sum to `1.0`, and computes:

$$\text{PSI} = \sum_{i=1}^{B} \left(p_{\text{act}, i} - p_{\text{exp}, i}\right) \ln\left(\frac{p_{\text{act}, i}}{p_{\text{exp}, i}}\right)$$

clamped to $\max(0.0, \text{PSI})$.

| PSI Range | Feature Status | Interpretation & Action |
| :--- | :--- | :--- |
| `< 0.10` | `OK` | Distribution closely matches training baseline; continue normal operation. |
| `0.10 <= PSI < 0.25` | `WARNING` | Moderate input shift (e.g., seasonal weather transition); monitor trend and inspect slice outputs. |
| `>= 0.25` | `ALERT` | Significant distribution shift (`drift_detected = true`); investigate feature inputs and trigger retraining evaluation (`scripts/retrain.py`). |

### 3.2 Categorical Feature Drift (Maximum Proportion Shift)

Monitored features (`configs/monitoring.yaml`): `season`, `weathersit`, `workingday`, `holiday`.

`evaluate_drift` compares normalized category proportions in the recent window against `models/reference_stats.json` across the union of observed and reference categories:

$$\Delta_{\max} = \max_{c \in C} \left| p_{\text{act}}(c) - p_{\text{exp}}(c) \right|$$

- **`< 0.15`:** `OK`
- **`>= 0.15` (`cat_proportion_diff_alert: 0.15`):** `ALERT` (`drift_detected = true`)

Overall `drift_assessment.status` is `"ALERT"` if any feature triggers `ALERT`, `"WARNING"` if any numerical feature triggers `WARNING` (without an `ALERT`), and `"OK"` otherwise.

---

## 4. Delayed Ground-Truth Evaluation Policy

Actual hourly rental counts (`cnt`) are not available when `POST /predict` executes. Consequently:
- `GET /metrics` sets `live_error_metrics.available = false` with the explicit note:
  > *"Ground-truth rental labels are not available at inference time; live MAE/RMSE requires delayed actuals."*
- Once post-hour ground-truth counts are collected offline, [`src/monitoring.py::evaluate_ground_truth_performance(y_true, y_pred)`](../src/monitoring.py) computes `mae`, `rmse`, and `r2` on aligned `(y_true, y_pred)` arrays after validating non-emptiness, matching shapes, and finite values.

---

## 5. Gated Retraining & Rollback Workflow (`scripts/retrain.py`)

### 5.1 Retraining Promotion Gate

Executing gated retraining:

```bash
python scripts/retrain.py --data data/raw/hour.csv --config configs/training.yaml
```

Workflow (`run_retraining_gate`):
1. Validates raw CSV via `validate_dataset` and sorts chronologically by `("dteday", "hr")`.
2. Splits chronologically `70% / 15% / 15%` (`train` / `validation` / `test`), keeping the held-out test slice untouched.
3. Evaluates the current incumbent (`models/champion_model.joblib`) and newly tuned candidate pipelines (`TimeSeriesSplit(n_splits=5)`) on the shared validation split.
4. Enforces `promote_candidate_if_better` (`src/model_registry.py`) using thresholds from `configs/training.yaml`:
   - `candidate_r2 >= min_r2_threshold` (`0.60`)
   - `incumbent_rmse - candidate_rmse >= min_improvement_rmse` (`0.0`) *(Note: `configs/training.yaml` also records `max_regression_tolerance_rmse: 0.5`.)*
5. Archives the candidate to `models/versions/<version>/model.joblib` and `metadata.json`.
   - **If promoted:** Copies candidate to `models/champion_model.joblib`, updates `models/metadata.json`, recomputes `models/reference_stats.json`, and registers `status: "champion"` in `models/registry.json`.
   - **If rejected:** Preserves the incumbent `champion_model.joblib` and `metadata.json`, and logs the candidate with `status: "rejected"` in `models/registry.json`.
6. Writes an audit summary to `reports/metrics/retraining_experiment.json`.

An isolated dry-run demonstrating historical 2011 vs. expanding-window promotion, degraded-candidate rejection (`DummyRegressor`), and rollback verification without touching `models/` can be executed via:

```bash
python scripts/retrain.py --simulate-updated-split
```

### 5.2 Model Rollback Workflow

To restore a previously archived champion version (e.g., `v1.0.0`):

```bash
python scripts/retrain.py --rollback v1.0.0
```

`rollback_to_version` (`src/model_registry.py`) locates `target_version` in `models/registry.json`, copies its archived `models/versions/<version>/model.joblib` back to `models/champion_model.joblib`, reconstructs `models/metadata.json` from the archived `metadata_snapshot` (recording `rolled_back_at_utc`), and updates `active_version` in `models/registry.json`. Redeploying or restarting the FastAPI service loads the restored champion.

---

## 6. Ephemeral Free-Tier Storage Caveats

- On stateless free-tier hosting (`render.yaml`, `plan: free`), both in-memory `PredictionMonitor` buffers (`max_recent_predictions: 1000`) and local `logs/predictions.jsonl` reside inside ephemeral container storage.
- Any container restart, spin-down due to inactivity, or new deployment clears recent prediction history and resets `drift_assessment.status` to `"INSUFFICIENT_DATA"` until `30` new predictions are observed.
- For durable multi-week drift auditing in a production upgrade, forward stdout JSON logs to an external log aggregator and persist `logs/predictions.jsonl` to an external database or mounted persistent volume.
