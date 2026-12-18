# Stage 2: System Architecture, Data Interfaces, and Engineering Setup

**System Name:** BikeDemand AI (Bike-Sharing Demand Prediction: An End-to-End AI and MLOps System)  
**Project Identifier:** `bike-sharing-demand-prediction`  
**Configuration Sources:** `configs/training.yaml`, `configs/monitoring.yaml`, `data/README.md`  

---

## 1. End-to-End Architecture Overview

BikeDemand AI is structured as a modular, configuration-driven MLOps system comprising two tightly coupled lifecycles linked by immutable model artefacts:

1. **Offline Training, Evaluation & Retraining Lifecycle (`src/`, `scripts/`, `configs/`):**
   Ingests the immutable raw UCI dataset (`data/raw/hour.csv`), validates schema/domain invariants, drops leakage and non-predictive columns (`casual`, `registered`, `instant`, `dteday`, `yr`), performs deterministic chronological splitting (`70%` train / `15%` validation / `15%` test), fits candidate regression pipelines (`dummy_median`, `ridge`, `random_forest`, `hist_gradient_boosting`) using `TimeSeriesSplit(n_splits=5)` and a unified `sklearn.pipeline.Pipeline` (`BikeFeatureEngineer` + `ColumnTransformer`), selects the champion minimizing validation `rmse`, evaluates once on the held-out test set, and exports versioned artefacts (`models/champion_model.joblib`, `models/metadata.json`, `models/reference_stats.json`, `models/registry.json`). Automated retraining (`scripts/retrain.py`) enforces promotion gates before replacing the active champion.

2. **Online Inference, Dashboard & Monitoring Lifecycle (`app/`, `src/monitoring.py`, CI/CD & Cloud):**
   Packages the FastAPI service (`app/main.py`, `app/schemas.py`), static **BikeDemand AI** dashboard (`app/static/`), and serialized champion pipeline inside a non-root Docker container (`Dockerfile`). Incoming requests are validated via Pydantic v2, transformed by the exact training-time scikit-learn pipeline, logged to `logs/predictions.jsonl`, and continuously evaluated by `src/monitoring.py` against `models/reference_stats.json` for Population Stability Index (PSI) drift, categorical shift, p95 latency, and error rates. Quality gates run automatically via GitLab CI/CD (`.gitlab-ci.yml`) prior to Render cloud deployment (`render.yaml`).

---

## 2. System Architecture Diagram

```mermaid
flowchart TD
    raw["Raw Dataset (data/raw/hour.csv)"] --> loader["Data Validation and Chronological Split (src/data_loader.py)"]
    cfg_train["Training Config (configs/training.yaml)"] --> loader
    cfg_train --> train["Training and Model Selection (src/train.py, src/evaluate.py)"]

    loader -->|"70/15/15 chronological splits (data/processed/)"| feat["Feature Engineering and Preprocessing (src/features.py, src/preprocessing.py)"]
    feat -->|"Unified sklearn Pipeline"| train

    train --> registry["Model Registry and Artefacts (models/champion_model.joblib, models/metadata.json, models/reference_stats.json, models/registry.json)"]

    registry -->|"Load champion pipeline and metadata"| api["FastAPI Inference Service (app/main.py, app/schemas.py)"]
    ui["BikeDemand AI Dashboard (app/static/)"] <-->|"REST JSON over HTTP"| api

    api -->|"Log predictions and latency (logs/predictions.jsonl)"| monitor["Monitoring and Drift Detection (src/monitoring.py)"]
    cfg_mon["Monitoring Config (configs/monitoring.yaml)"] --> monitor
    registry -->|"Baseline reference distributions"| monitor
    monitor -->|"Drift, PSI, latency metrics (/metrics)"| api

    api --> docker["Docker Container (Dockerfile, non-root user)"]
    registry --> docker
    docker --> ci["GitLab CI/CD (.gitlab-ci.yml: ruff, pytest, build)"]
    ci --> render["Render Deployment (render.yaml)"]

    monitor -->|"Drift alert or scheduled refresh"| retrain["Retraining Workflow (scripts/retrain.py)"]
    raw --> retrain
    retrain -->|"Promotion gate check (RMSE, R2)"| registry
```

---

## 3. Prediction Request & Monitoring Flow

The sequence diagram below illustrates single-record inference (`POST /predict`), validation error handling (`HTTP 422`), prediction logging, and observability reporting (`GET /metrics`):

```mermaid
sequenceDiagram
    autonumber
    actor Operator as "Operations Planner / Client"
    participant UI as "BikeDemand AI Dashboard (app/static/)"
    participant API as "FastAPI Service (app/main.py)"
    participant Schema as "Pydantic Validator (app/schemas.py)"
    participant Model as "Champion Pipeline (models/champion_model.joblib)"
    participant Monitor as "Monitoring Engine (src/monitoring.py)"
    participant Log as "Prediction Log (logs/predictions.jsonl)"

    Operator->>UI: Enter weather and calendar inputs (Celsius, %, km/h, hour)
    UI->>UI: Convert to UCI normalized [0, 1] scales
    UI->>API: POST /predict (JSON payload)
    API->>Schema: Validate types, required fields, and domain bounds

    alt Invalid payload (out of range or wrong type)
        Schema-->>API: ValidationError
        API->>Monitor: Record request error metric
        API-->>UI: HTTP 422 Unprocessable Entity
        UI-->>Operator: Display field validation error
    else Valid payload
        Schema-->>API: Validated PredictionRequest
        API->>API: Build DataFrame matching training feature_columns
        API->>Model: pipeline.predict(X)
        Model-->>API: Raw continuous prediction
        API->>API: Clamp rentals_per_hour = max(0.0, raw_pred)
        API->>API: Generate prediction_id (UUID) and measure latency_ms
        API->>Monitor: record_prediction(features, rentals_per_hour, latency_ms, prediction_id)
        Monitor->>Log: Append JSONL event (tail window <= 1000)
        API-->>UI: HTTP 200 OK (rentals_per_hour, model_version, prediction_id)
        UI-->>Operator: Render hourly demand forecast
    end

    Note over Operator,Log: Asynchronous or on-demand observability check
    Operator->>API: GET /metrics
    API->>Monitor: compute_metrics_summary()
    Monitor->>Log: Read recent predictions (up to max_recent_predictions: 1000)
    Monitor->>Monitor: Compare against models/reference_stats.json (PSI and cat shift)
    Monitor-->>API: Latency p95, error rate, drift status
    API-->>Operator: HTTP 200 OK (JSON monitoring summary)
```

---

## 4. Component-by-Component Breakdown & Dependencies

### 4.1 Configuration Layer (`configs/`)
- **`configs/training.yaml`:** Single source of truth for `random_seed: 42`, raw/processed paths, target (`cnt`), `sort_columns` (`dteday`, `hr`), `leakage_columns` (`casual`, `registered`), `excluded_columns` (`instant`, `dteday`, `yr`), `feature_columns` (11 features), `splitting` ratios (`0.70 / 0.15 / 0.15`, `cv_splits: 5`), candidate hyperparameter grids (`dummy_median`, `ridge`, `random_forest`, `hist_gradient_boosting`), and `retraining` promotion gates.
- **`configs/monitoring.yaml`:** Governs `reference_stats_path` (`models/reference_stats.json`), `prediction_log_file` (`logs/predictions.jsonl`), sliding window size (`max_recent_predictions: 1000`), PSI drift parameters (`psi_bins: 10`, `psi_warning_threshold: 0.10`, `psi_alert_threshold: 0.25`), categorical shift alert (`cat_proportion_diff_alert: 0.15`), minimum sample threshold (`min_samples_for_drift: 30`), and latency/error thresholds (`p95_warning_ms: 150.0`, `error_rate_warning: 0.05`).

### 4.2 Data Validation & Chronological Splitting (`src/data_loader.py`)
- **Responsibilities:** Loads `data/raw/hour.csv` (read-only), validates all 17 expected columns, checks null absence and numeric/categorical domain ranges, verifies `casual + registered == cnt` integrity prior to dropping leakage columns, sorts strictly by `["dteday", "hr"]`, strips `leakage_columns` and `excluded_columns`, and writes deterministic chronological splits (`data/processed/train.csv`, `validation.csv`, `test.csv`).
- **Dependencies:** `pandas`, `pyyaml`, `configs/training.yaml`.

### 4.3 Feature Engineering & Preprocessing (`src/features.py`, `src/preprocessing.py`)
- **`src/features.py` (`BikeFeatureEngineer`):** Custom scikit-learn `BaseEstimator` / `TransformerMixin` generating domain-informed features from the 11 validated raw inputs without data leakage—including cyclical trigonometric encodings (`sin`/`cos`) for `hr` (period 24), `mnth` (period 12), and `weekday` (period 7), plus interaction/contextual indicators (e.g., rush-hour or working-day/hour interaction, temperature-humidity comfort relationships) deterministically inside `.transform()`.
- **`src/preprocessing.py`:** Builds a `ColumnTransformer` applying `OneHotEncoder(handle_unknown="ignore")` to `categorical_columns` (`season`, `weathersit`), passthrough/numeric scaling (e.g., `StandardScaler` where appropriate for linear models) to numerical/cyclical features, and passthrough to `binary_columns` (`holiday`, `workingday`).
- **Dependencies:** `scikit-learn`, `numpy`, `pandas`.

### 4.4 Training, Evaluation & Reference Baseline Generation (`src/train.py`, `src/evaluate.py`)
- **`src/train.py`:** Orchestrates grid/parameter evaluation across all four configured model families (`dummy_median`, `ridge`, `random_forest`, `hist_gradient_boosting`) using `TimeSeriesSplit(n_splits=5)` on the training set, evaluates each candidate on the chronological validation split, selects the champion minimizing validation `rmse`, executes a single unbiased evaluation on the held-out `test` split, computes baseline distribution statistics from the training split into `models/reference_stats.json`, and saves `models/champion_model.joblib`, `models/metadata.json`, and `models/registry.json`.
- **`src/evaluate.py`:** Computes standardized regression metrics (`rmse`, `mae`, `r2`, `mape` or bounded error metrics), slice diagnostics (e.g., peak vs. off-peak, working day vs. weekend, weather severity), and residual checks.
- **Dependencies:** `scikit-learn`, `joblib`, `src/data_loader.py`, `src/features.py`, `src/preprocessing.py`.

### 4.5 FastAPI Inference Service & Schemas (`app/main.py`, `app/schemas.py`)
- **`app/schemas.py`:** Defines strict Pydantic v2 models for single requests, batch requests, prediction responses, model info responses, health responses, and metrics summaries.
- **`app/main.py`:** Loads `models/champion_model.joblib` and `models/metadata.json` during application lifespan startup, serves `app/static/` on `GET /`, and exposes `/health`, `/model-info`, `/predict`, `/predict/batch`, and `/metrics`. Enforces `max(0.0, prediction)` non-negativity and integrates `src/monitoring.py` hooks.
- **Dependencies:** `fastapi`, `uvicorn`, `pydantic`, `joblib`, `pandas`, `src/monitoring.py`.

### 4.6 BikeDemand AI Dashboard (`app/static/`)
- **Responsibilities:** Zero-build or lightweight static web UI (HTML/CSS/JS) served directly by FastAPI at `/`. Accepts human-readable meteorological inputs (°C, %, km/h), performs deterministic unit normalization (`temp/41`, `atemp/50`, `hum/100`, `windspeed/67`), submits requests to `/predict` (or `/predict/batch`), and displays forecasted `rentals_per_hour`, `model_version`, `prediction_id`, and live `/metrics` / `/model-info` status.

### 4.7 Monitoring & Drift Detection (`src/monitoring.py`)
- **Responsibilities:** Appends structured JSONL records to `logs/predictions.jsonl`, reads the most recent `max_recent_predictions: 1000` events, calculates numerical **Population Stability Index (PSI)** across 10 reference quantile/histogram bins (`temp`, `atemp`, `hum`, `windspeed`, `hr`) and **categorical proportion differences** (`season`, `weathersit`, `workingday`, `holiday`) once `min_samples_for_drift: 30` observations exist, and computes rolling `p95` latency and error rate alerts.
- **Dependencies:** `numpy`, `pyyaml`, `configs/monitoring.yaml`, `models/reference_stats.json`.

### 4.8 Retraining Workflow (`scripts/retrain.py`)
- **Responsibilities:** End-to-end automated retraining entrypoint. Re-validates source data, executes candidate selection, evaluates the candidate against the incumbent champion stored in `models/metadata.json`, enforces `configs/training.yaml` promotion gates (`min_improvement_rmse >= 0.0`, regression tolerance `<= 0.5` RMSE, `R² >= 0.60`), and conditionally promotes or rejects the candidate while appending an audit record to `models/registry.json`.

### 4.9 Packaging, CI/CD & Cloud Deployment
- **`Dockerfile` & `.dockerignore`:** Multi-stage or slim Python 3.12 container packaging `app/`, `src/`, `configs/`, `models/`, and `requirements.txt` while excluding `.venv`, raw datasets (if not needed at runtime), tests, and local caches. Executes Uvicorn under an unprivileged non-root user.
- **`.gitlab-ci.yml`:** Automated pipeline stages for static analysis (`ruff`), unit/integration/API tests (`pytest` with `httpx`), and container build verification.
- **`render.yaml`:** Infrastructure-as-code blueprint configuring the web service build/start command (`uvicorn app.main:app --host 0.0.0.0 --port $PORT`), health check path (`/health`), and free-tier environment settings.

---

## 5. Explicit Input & Output Data Contracts

### 5.1 Training Data Contract (`data/raw/hour.csv` -> Model `X, y`)
- **Raw File:** `17` columns, `17,379` rows, sorted chronologically by `["dteday", "hr"]`.
- **Target (`y`):** `cnt` (`int >= 0`).
- **Dropped Before Feature Engineering:**
  - Leakage columns: `casual`, `registered`
  - Excluded columns: `instant`, `dteday`, `yr`
- **Canonical 11 Model Input Features (`configs/training.yaml` `data.feature_columns`):**
  `["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]`

### 5.2 Inference Request Schema (`POST /predict`)

| Field | JSON Type | Constraints / Allowed Domain | Scale / Encoding Notes |
| :--- | :--- | :--- | :--- |
| `season` | `integer` | `1 <= season <= 4` | `1`: Springer, `2`: Summer, `3`: Fall, `4`: Winter |
| `mnth` | `integer` | `1 <= mnth <= 12` | Calendar month (`1`–`12`) |
| `hr` | `integer` | `0 <= hr <= 23` | Hour of day (`0`–`23`) |
| `holiday` | `integer` | `0` or `1` | `1` if public holiday, else `0` |
| `weekday` | `integer` | `0 <= weekday <= 6` | Day of week (`0`=Sunday .. `6`=Saturday) |
| `workingday` | `integer` | `0` or `1` | `1` if neither weekend nor holiday, else `0` |
| `weathersit` | `integer` | `1 <= weathersit <= 4` | `1`: Clear, `2`: Mist/Cloudy, `3`: Light Rain/Snow, `4`: Heavy Rain/Ice/Fog |
| `temp` | `number` | `0.0 <= temp <= 1.0` | Normalized temperature (`Celsius / 41.0`) |
| `atemp` | `number` | `0.0 <= atemp <= 1.0` | Normalized feeling temperature (`Celsius / 50.0`) |
| `hum` | `number` | `0.0 <= hum <= 1.0` | Normalized humidity (`% / 100.0`) |
| `windspeed` | `number` | `0.0 <= windspeed <= 1.0` | Normalized wind speed (`km/h / 67.0`) |

**Example Request Payload:**
```json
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
  "windspeed": 0.19
}
```

### 5.3 Inference Response Schema (`POST /predict`)

| Field | JSON Type | Guarantee / Description |
| :--- | :--- | :--- |
| `rentals_per_hour` | `number` | Predicted hourly rental demand (`>= 0.0`, non-negative clamped) |
| `model_version` | `string` | Active champion version identifier from `models/metadata.json` |
| `prediction_id` | `string` | Unique UUID per prediction request for log correlation |

**Example Response Payload (illustrative schema shape, non-measured example value):**
```json
{
  "rentals_per_hour": 0.0,
  "model_version": "v1.0.0",
  "prediction_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

### 5.4 Batch Request & Response Schema (`POST /predict/batch`)
- **Request:**
  ```json
  {
    "records": [
      { "...11 feature fields..." }
    ]
  }
  ```
  Requires a non-empty bounded list of valid single-record payloads. Every item undergoes full Pydantic validation before inference begins.
- **Response:**
  ```json
  {
    "predictions": [
      {
        "rentals_per_hour": 0.0,
        "model_version": "v1.0.0",
        "prediction_id": "..."
      }
    ],
    "count": 1,
    "model_version": "v1.0.0"
  }
  ```

### 5.5 Error Response Schema
- **HTTP `422 Unprocessable Entity` (Validation Failure):** Standard FastAPI/Pydantic structured error array identifying offending field path (`loc`), message (`msg`), and error type (`type`).
- **HTTP `503 Service Unavailable` (Model Not Loaded / Unready):** Returned if `champion_model.joblib` failed to load at startup, containing `{"detail": "..."}` diagnostic context.

### 5.6 Unit Conversion Reference Table (UI vs. API)

| Feature | Human-Readable UI Range | Conversion to API Normalized Value | Inverse Conversion (API -> UI Display) |
| :--- | :--- | :--- | :--- |
| `temp` | `0.0 °C` – `41.0 °C` | `temp = temp_c / 41.0` | `temp_c = temp * 41.0` |
| `atemp` | `0.0 °C` – `50.0 °C` | `atemp = atemp_c / 50.0` | `atemp_c = atemp * 50.0` |
| `hum` | `0 %` – `100 %` | `hum = hum_pct / 100.0` | `hum_pct = hum * 100.0` |
| `windspeed` | `0.0 km/h` – `67.0 km/h` | `windspeed = wind_kmh / 67.0` | `wind_kmh = windspeed * 67.0` |

---

## 6. Feature Consistency Guarantee (Zero Train-Serve Skew)

Training-serving skew occurs when offline training scripts and online API handlers implement separate feature-transformation code that diverges over time. BikeDemand AI eliminates this failure mode structurally:

1. **Single Serialized Pipeline:** Both `BikeFeatureEngineer` (`src/features.py`) and `ColumnTransformer` (`src/preprocessing.py`) are encapsulated inside one `sklearn.pipeline.Pipeline` together with the final regression estimator (`("features", BikeFeatureEngineer()) -> ("preprocessor", ColumnTransformer(...)) -> ("regressor", Estimator)`).
2. **Atomic Persistence via `joblib`:** `src/train.py` fits the entire pipeline strictly on the training split (`X_train, y_train`) and serializes the fitted object—including fitted `OneHotEncoder` categories, scaler statistics, and column alignments—into `models/champion_model.joblib`.
3. **Pass-Through Inference:** At serving time, `app/main.py` performs **no manual feature engineering or encoding**. It validates the 11 raw input fields via `app/schemas.py`, orders them into a single-row or multi-row `pandas.DataFrame` matching `configs/training.yaml` `data.feature_columns`, and invokes `champion_model.predict(df)`. Any feature update automatically propagates to inference whenever a new `champion_model.joblib` is promoted.

---

## 7. Model Versioning & Artefact Lifecycle

All model artefacts reside in `models/` and follow a deterministic lifecycle across training, retraining, and serving:

### 7.1 `models/metadata.json` (Active Champion Manifest)
Tracks complete provenance for the currently deployed `models/champion_model.joblib`:
- `model_version`: Unique version tag (e.g., semantic + timestamp/run identifier).
- `algorithm` / `model_name`: Winning candidate family (`hist_gradient_boosting`, `random_forest`, `ridge`, or `dummy_median`).
- `hyperparameters`: Selected hyperparameter dictionary from CV.
- `trained_at_utc`: ISO-8601 UTC timestamp.
- `random_seed`: Seed used (`42`).
- `feature_columns`: Ordered list of the 11 expected input columns.
- `excluded_columns` & `leakage_columns`: Explicitly logged exclusions (`casual`, `registered`, `instant`, `dteday`, `yr`).
- `split_summary`: Row counts and date ranges (`dteday` min/max) for `train`, `validation`, and `test`.
- `metrics`: Validation and test `rmse`, `mae`, and `r2` recorded during the training run.

### 7.2 `models/registry.json` (Model Lineage & Promotion Ledger)
Maintains an ordered audit history of every candidate/champion training run:
- Each entry records `model_version`, `timestamp`, `algorithm`, `validation_rmse`, `test_rmse`, `test_r2`, `status` (`champion`, `promoted`, `rejected`, or `archived`), and `gate_evaluation` details from `scripts/retrain.py` (showing whether `min_improvement_rmse`, `max_regression_tolerance_rmse`, and `min_r2_threshold` passed).
- Enables rapid rollback by identifying prior validated versions and comparing historical performance across iterations.

### 7.3 `models/reference_stats.json` (Drift Detection Baseline)
Generated strictly from the training split (`X_train`) during `src/train.py` / `scripts/retrain.py`:
- **Numerical features (`temp`, `atemp`, `hum`, `windspeed`, `hr`):** Stores `10` histogram bin edges and expected reference proportions used by `src/monitoring.py` to calculate PSI.
- **Categorical features (`season`, `weathersit`, `workingday`, `holiday`):** Stores reference category frequency distributions used to compute maximum absolute proportion differences (`cat_proportion_diff_alert: 0.15`).

### 7.4 Lifecycle State Transitions
1. **Initial Training (`src/train.py`):** Produces initial `champion_model.joblib`, `metadata.json`, `reference_stats.json`, and initializes `registry.json`.
2. **Retraining & Gate Evaluation (`scripts/retrain.py`):** Evaluates a newly trained challenger against the incumbent champion. Only if `challenger_r2 >= 0.60`, `challenger_rmse <= incumbent_rmse + 0.5` (regression tolerance), and `incumbent_rmse - challenger_rmse >= 0.0` (improvement gate) does the challenger overwrite `champion_model.joblib`, `metadata.json`, and `reference_stats.json` and receive `champion` status in `registry.json`. Rejected challengers are logged in `registry.json` without disrupting the production artefact.
3. **CI/CD & Deployment (`.gitlab-ci.yml` -> `Dockerfile` -> `render.yaml`):** Verified artefacts are packaged into the immutable non-root Docker image and deployed to Render, where `GET /model-info` exposes `metadata.json` directly to operators.
