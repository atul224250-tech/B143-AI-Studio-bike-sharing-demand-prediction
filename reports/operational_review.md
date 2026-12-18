# Stage 9: End-to-End Operational Review & System Assessment

**System:** BikeDemand AI (`bike-sharing-demand-prediction`)  
**Active Champion:** `HistGradientBoostingRegressor v1.0.0` (`models/champion_model.joblib`, `452,306` bytes)  
**Live Cloud Deployment:** <https://bikedemand-ai-hzsy.onrender.com> (Render Blueprint `exs-dciinhflot8c73atu2h0`, commit `e3d3933`)  
**Repositories:** [GitHub (`main`)](https://github.com/atul224250-tech/B143-AI-Studio-bike-sharing-demand-prediction) · [GitLab (`main`, Project ID `90476401`)](https://gitlab.com/gisma-group6760851/B143-AI-Studio-bike-sharing-demand-prediction)  
**Review Scope:** Complete 9-stage MLOps lifecycle verification across code, tests, local API/UI runtime, live Render cloud deployment, and GitHub/GitLab repository sync

---

## 1. Implemented Features & Key Architecture Decisions

BikeDemand AI delivers a modular, configuration-driven demand forecasting system backed by strict leakage prevention and training-serving parity:

1. **Leakage-Free Data & Chronological Governance (`src/data_loader.py`, `configs/training.yaml`):**
   - Validates `data/raw/hour.csv` (`17,379` rows, `17` columns, zero missing values, zero duplicate `(dteday, hr)` keys) and enforces `casual + registered == cnt`.
   - Drops leakage decompositions (`casual`, `registered`) and excluded columns (`instant`, `dteday`, `yr`) before modeling.
   - Enforces deterministic chronological sorting by `("dteday", "hr")` and `70% / 15% / 15%` sequential splitting (`12,165` train / `2,606` val / `2,608` test).
2. **Unified Training-Serving Pipeline (`src/features.py`, `src/preprocessing.py`, `src/train.py`):**
   - Encapsulates `BikeFeatureEngineer` (cyclical `sin`/`cos` encodings for `hr`, `mnth`, `weekday`; `is_weekend`; `temp_atemp_diff`; `temp_hum_interaction`) and `ColumnTransformer` (`OneHotEncoder` with explicit categories `[1..4]` for `season` and `weathersit`, `StandardScaler` on numerical features, passthrough binary indicators) inside a single serialized `sklearn.pipeline.Pipeline` (`models/champion_model.joblib`).
   - Excludes `yr` (`production_policy: exclude_yr`) because a binary `0/1` (`2011/2012`) indicator does not extrapolate to future years.
3. **Production FastAPI Service & Interactive Dashboard (`app/main.py`, `app/schemas.py`, `app/static/`):**
   - Exposes `GET /` (responsive **BikeDemand AI** UI in `index.html`, `script.js`, `styles.css`), `GET /health`, `GET /model-info`, `POST /predict`, `POST /predict/batch`, `GET /metrics`, and OpenAPI/Swagger UI at `/docs`.
   - Supports dual input unit modes (`normalized` `[0.0, 1.0]` and `metric` °C / % / km/h), rejects extra/leakage fields (`extra="forbid"` -> HTTP `422`), degrades gracefully to `HTTP 503` if model loading fails, and clamps predictions with `max(0.0, raw_prediction)`.
4. **Observability, Drift Detection & Gated Retraining (`src/monitoring.py`, `src/model_registry.py`, `scripts/retrain.py`):**
   - Thread-safe `PredictionMonitor` tracks request counts, validation/failure error rates, rolling `mean`/`median`/`p95` latency, PII-sanitized `logs/predictions.jsonl`, and PSI / categorical drift against `models/reference_stats.json`.
   - `ModelRegistry` implements semantic versioning (`v1.0.0`, `v1.0.1`, ...), promotion gates (`min_r2_threshold: 0.60`, `min_improvement_rmse: 0.0`), and atomic rollback to prior versions.
5. **Packaging & CI/CD Blueprints (`Dockerfile`, `.dockerignore`, `.gitlab-ci.yml`, `render.yaml`):**
   - Non-root `python:3.12-slim` container (`appuser`), 6-stage GitLab CI/CD pipeline (`lint`, `test`, `train_and_gate`, `package`, `deploy`, `smoke_test`), and Render Blueprint (`plan: free`, `PORT=10000`, `healthCheckPath: /health`).

---

## 2. Actual Model Performance, Automated Tests & Code Quality

### 2.1 Champion Model Metrics (`v1.0.0`)

| Partition | MAE | RMSE | R² | WAPE | Reference |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Train** (`12,165` rows) | `21.3184` | `33.1434` | `0.9528` | `13.33%` | [`models/metadata.json`](../models/metadata.json) |
| **Validation** (`2,606` rows) | `93.1846` | `125.5273` | `0.6838` | `33.17%` | [`reports/metrics/candidate_comparison.csv`](metrics/candidate_comparison.csv) |
| **Held-Out Test** (`2,608` rows) | **`89.2901`** | **`126.6987`** | **`0.6531`** | **`37.87%`** | [`reports/metrics/final_test_metrics.json`](metrics/final_test_metrics.json) |

### 2.2 Pytest & Ruff Verification Results

- **Static Linting (`ruff`):** Observed in [`reports/evidence/ruff_results.txt`](evidence/ruff_results.txt): `All checks passed!` (0 errors).
- **Automated Test Suite (`pytest`):** Observed in [`reports/evidence/pytest_results.txt`](evidence/pytest_results.txt): **`85 passed, 15 warnings in 17.99s`** across `tests/test_api.py`, `tests/test_data.py`, `tests/test_features.py`, `tests/test_integration.py`, `tests/test_model.py`, `tests/test_monitoring.py`, `tests/test_prediction.py`, and `tests/test_preprocessing.py` (warnings are upstream Starlette `TestClient` / `HTTP_422_UNPROCESSABLE_ENTITY` deprecation notices).
- **Observed Statement Coverage (`66%` total, `1,487` statements, `509` missed):**
  - Core serving & pipeline modules have high coverage: `app/__init__.py` (`100%`), `src/__init__.py` (`100%`), `app/schemas.py` (`99%`), `src/features.py` (`99%`), `src/predict.py` (`98%`), `src/preprocessing.py` (`96%`), `src/model_registry.py` (`93%`), `app/main.py` (`89%`), `src/monitoring.py` (`88%`), `src/data_loader.py` (`85%`).
  - CLI/plotting orchestration modules account for most uncovered lines: `src/evaluate.py` (`20%`, 228 missed—matplotlib figure functions) and `src/train.py` (`0%`, 191 missed—executed directly via `scripts/run_pipeline.py` rather than unit-tested).

---

## 3. Local Runtime Verification (API, Load Test & Browser UI)

1. **Smoke Checks (`scripts/smoke_test.py` — 7/7 Checks & `reports/evidence/api_evidence.json`):**
   - `GET /health` -> `200 OK` (`status: "healthy"`, `model_loaded: true`, `model_version: "v1.0.0"`, `model_type: "hist_gradient_boosting"`)
   - `GET /model-info` -> `200 OK` (returns `11` `feature_columns`, `dataset_sha256`, `evaluation_metrics`, and `limitations_summary`)
   - `GET /` -> `200 OK` (serves `BikeDemand AI` dashboard HTML)
   - `POST /predict` (metric mode) -> `200 OK` (`predicted_rentals: 580`, `raw_prediction: 579.78`, UUID `prediction_id`, normalized inputs logged)
   - `POST /predict/batch` -> `200 OK` (`count: 2`, predictions `[464, 10]`, `batch_id` returned)
   - `GET /metrics` -> `200 OK` (`total_requests: 108`, `successful_predictions: 106`, `validation_errors: 2`, `error_rate: 0.018519`, server-side latency `mean: 27.553 ms`, `median: 25.313 ms`, `p95: 39.689 ms`)
   - `POST /predict` (invalid leakage field `casual: 50` and out-of-range test payload) -> `422 Unprocessable Entity` (`extra_forbidden`)
2. **Local Concurrent Load Test (`scripts/load_test.py` -> [`reports/metrics/load_test_local.json`](metrics/load_test_local.json)):**
   - Target: `http://127.0.0.1:8000/predict`, `100` requests at `concurrency = 5`
   - Reliability: **`100 / 100` successful (`success_rate = 1.0`, `error_rate = 0.0`, `sample_errors = []`)**
   - Throughput: **`31.261` requests/s** (`total_elapsed_seconds = 3.1989 s`)
   - Client-side end-to-end HTTP latency: `min = 109.551 ms`, `mean = 154.991 ms`, `median = 146.746 ms`, `p95 = 223.115 ms`, `max = 340.22 ms` (compare against server-side handler latency `p95 = 39.689 ms` captured in `api_evidence.json`).
3. **Browser Playwright Visual & Functional Verification:**
   - [`reports/evidence/dashboard_initial.png`](evidence/dashboard_initial.png): Confirmed `Healthy · v1.0.0` badge, metric-to-UCI live normalization display, empty initial prediction card, `/model-info` provenance, `/metrics` telemetry (`108` requests), 4 embedded EDA/evaluation charts, and Responsible AI limitations banner.
   - [`reports/evidence/dashboard_prediction.png`](evidence/dashboard_prediction.png): Confirmed live `Morning Rush (Weekday)` prediction submission returning **`499 bikes / hour`** (`raw_prediction: 499.38`), `prediction_id: 754773e8-97b5-4911-9a54-fead608131d8`, normalized feature vector readout, and live telemetry increment (`108 -> 109` requests, `106 -> 107` predictions).
   - [`reports/evidence/swagger_docs.png`](evidence/swagger_docs.png): Confirmed `/docs` OAS 3.1 Swagger interface displaying all 5 endpoints and 9 Pydantic schemas.

---

## 4. Live Cloud Verification & External Service Status

### 4.1 Verified Render Cloud Deployment (`https://bikedemand-ai-hzsy.onrender.com`)

1. **Deployment & Container Runtime:**
   - Render Blueprint ID `exs-dciinhflot8c73atu2h0` (Oregon region, Docker runtime, Free plan) deployed from GitHub `main` at commit `e3d3933` in `1m 27s`.
   - Render built `Dockerfile` (`python:3.12-slim`, non-root `appuser`, `pip install -r requirements.txt`) in Linux container infrastructure and started Uvicorn on `0.0.0.0:10000` with startup log `"Model predictor loaded successfully."` (`v1.0.0`) and `GET /health` `200 OK`.
2. **Cloud Smoke Checks (`scripts/smoke_test.py --base-url https://bikedemand-ai-hzsy.onrender.com` — 7/7 Passed):**
   - `GET /health` -> `200` (`healthy`, `v1.0.0`)
   - `GET /model-info` -> `200`
   - `GET /` -> `200` (`24,369` bytes)
   - `POST /predict` -> `200` (`602`)
   - `POST /predict/batch` -> `200` (`[602, 15]`)
   - `GET /metrics` -> `200`
   - Invalid `POST /predict` -> `422` (`extra_forbidden`)
   - Full captured cloud API responses saved in [`reports/evidence/cloud_api_evidence.json`](evidence/cloud_api_evidence.json) (observing `total_requests: 38`, `successful_predictions: 36`, `validation_errors: 2`, server-side `latency_ms`: `mean = 107.206`, `median = 79.562`, `p95 = 205.685`).
3. **Cloud Modest Load Test (`scripts/load_test.py --requests 30 --concurrency 3` -> [`reports/metrics/load_test_cloud.json`](metrics/load_test_cloud.json)):**
   - Target: `https://bikedemand-ai-hzsy.onrender.com/predict`, `30` requests at `concurrency = 3`
   - Reliability: **`30 / 30` successful (`100.00%`, `0.00%` error rate, `sample_errors = []`)**
   - Throughput: **`5.03 req/s`** (`5.026` req/s, `total_elapsed_seconds = 5.9693 s`)
   - Client-side end-to-end HTTP latency: `min = 302.97 ms` (`302.968`), `mean = 584.79 ms` (`584.788`), `median = 411.70 ms` (`411.700`), `p95 = 1145.70 ms` (`1145.696`), `max = 1225.15 ms` (`1225.148`).
   - *Local vs. Cloud Comparison:* Explicitly distinct from the local loopback benchmark (`100/100`, `31.261 req/s`, client `p95 = 223.115 ms`), as cloud requests traverse public HTTPS/TLS and Render Free Tier shared CPU.
4. **Cloud Browser Verification (Playwright on `/` and `/docs`):**
   - [`reports/evidence/cloud_dashboard_prediction.png`](evidence/cloud_dashboard_prediction.png): Confirmed live `Healthy · v1.0.0` badge and `Sunny Weekend Afternoon` preset returning **`439 bikes / hour`** (`raw_prediction: 439.08`).
   - [`reports/evidence/cloud_swagger_docs.png`](evidence/cloud_swagger_docs.png): Confirmed live `/docs` OpenAPI 3.1 Swagger UI served from `https://bikedemand-ai-hzsy.onrender.com/docs`.

### 4.2 Environment & External Service Summary

| Environment / Target | Current Status | Details & Evidence Basis |
| :--- | :--- | :--- |
| **Local Python Virtual Environment (`.venv`)** | **VERIFIED** | Training pipeline, 13 figures, 85/85 pytest, ruff 0 errors, smoke checks, 100-req local load test, and local Playwright UI/Swagger checks executed. |
| **Docker Build & Linux Container Runtime** | **BUILT & RUN ON RENDER (Not Installed Locally)** | `docker --version` failed (`CommandNotFoundException`) on Windows; **however**, `Dockerfile` (`python:3.12-slim`, non-root `appuser`, `pip install -r requirements.txt`, `uvicorn` on `0.0.0.0:10000`) was built and executed in Linux container infrastructure by Render (`GET /health` `200 OK`). |
| **GitHub Repository (`main`)** | **SYNCED & DEPLOYED** | <https://github.com/atul224250-tech/B143-AI-Studio-bike-sharing-demand-prediction> (`main` at commit `e3d3933` linked to Render Blueprint `exs-dciinhflot8c73atu2h0`). |
| **GitLab Repository & SaaS CI/CD Pipeline** | **REPO SYNCED; SAAS CI BLOCKED BY VERIFICATION** | <https://gitlab.com/gisma-group6760851/B143-AI-Studio-bike-sharing-demand-prediction> (Project ID `90476401`, `main` synced). `.gitlab-ci.yml` validated locally, while triggering GitLab.com SaaS shared runners via API returned `Identity verification is required in order to run CI jobs` — **not executed on GitLab SaaS**. |
| **Render Public Cloud Deployment & Cloud Verification** | **VERIFIED** | Live at <https://bikedemand-ai-hzsy.onrender.com>; `7/7` cloud smoke checks, `30/30` cloud modest load test (`load_test_cloud.json`), and Playwright UI/Swagger evidence (`cloud_dashboard_prediction.png`, `cloud_swagger_docs.png`, `cloud_api_evidence.json`). |

---

## 5. Complete 9-Stage Assessment Compliance Mapping

| Stage | Assessment Scope | Primary Implemented Artefacts | Verification Status |
| :--- | :--- | :--- | :--- |
| **Stage 1** | AI Product Discovery, Problem Framing & Requirements | [`reports/requirements.md`](requirements.md) (FR-1..FR-10, NFR-1..NFR-6, stakeholders, scope) | **Verified** (documented & traced) |
| **Stage 2** | System Architecture, Data Interfaces & Engineering Setup | [`reports/architecture.md`](architecture.md), [`configs/training.yaml`](../configs/training.yaml), [`configs/monitoring.yaml`](../configs/monitoring.yaml), [`pyproject.toml`](../pyproject.toml), [`data/README.md`](../data/README.md) | **Verified** (static & runtime config loading) |
| **Stage 3** | Data Acquisition, Validation, EDA & Leakage Prevention | [`scripts/download_data.py`](../scripts/download_data.py), [`src/data_loader.py`](../src/data_loader.py), [`notebooks/exploratory_data_analysis.ipynb`](../notebooks/exploratory_data_analysis.ipynb), [`reports/evidence/data_quality_report.json`](evidence/data_quality_report.json), [`reports/figures/`](figures/) (`01`–`09`) | **Verified** (`test_data.py` + `17,379` row validation) |
| **Stage 4** | Feature Engineering, Preprocessing & Training-Serving Parity | [`src/features.py`](../src/features.py), [`src/preprocessing.py`](../src/preprocessing.py), [`src/predict.py`](../src/predict.py), `models/reference_stats.json` | **Verified** (`test_features.py`, `test_preprocessing.py`, `test_prediction.py`) |
| **Stage 5** | Candidate Model Training, Tuning, Selection & `yr` Ablation | [`src/train.py`](../src/train.py), [`src/evaluate.py`](../src/evaluate.py), [`scripts/run_pipeline.py`](../scripts/run_pipeline.py), `models/champion_model.joblib`, [`reports/experiment_results.md`](experiment_results.md), [`reports/figures/`](figures/) (`10`–`13`) | **Verified** (`candidate_comparison.csv`, `year_ablation.json`, `final_test_metrics.json`, `error_analysis.json`) |
| **Stage 6** | FastAPI Inference Service, Schemas & Web Dashboard | [`app/main.py`](../app/main.py), [`app/schemas.py`](../app/schemas.py), [`app/static/`](../app/static/) (`index.html`, `script.js`, `styles.css`), [`scripts/smoke_test.py`](../scripts/smoke_test.py), [`scripts/load_test.py`](../scripts/load_test.py) | **Verified Locally & In Cloud** (`test_api.py`, `api_evidence.json`, `load_test_local.json`, `cloud_api_evidence.json`, `load_test_cloud.json`, local & cloud Playwright screenshots) |
| **Stage 7** | Containerization, GitLab CI/CD & Cloud Blueprint | [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore), [`.gitlab-ci.yml`](../.gitlab-ci.yml), [`render.yaml`](../render.yaml), [`reports/deployment.md`](deployment.md) | **Verified on Render & Repositories Synced (GitLab SaaS CI Blocked)** (`Dockerfile` built & executed on Render `exs-dciinhflot8c73atu2h0`, live `7/7` cloud smoke checks passed, GitHub `main` `e3d3933` & GitLab `90476401` `main` synced; GitLab SaaS runners blocked by `Identity verification is required in order to run CI jobs`) |
| **Stage 8** | Monitoring, Drift Detection, Gated Retraining & Governance | [`src/monitoring.py`](../src/monitoring.py), [`src/model_registry.py`](../src/model_registry.py), [`scripts/retrain.py`](../scripts/retrain.py), [`scripts/run_monitoring_experiment.py`](../scripts/run_monitoring_experiment.py), [`reports/monitoring.md`](monitoring.md), [`reports/responsible_ai.md`](responsible_ai.md), [`reports/limitations.md`](limitations.md) | **Verified Offline/Locally** (`test_monitoring.py`, `test_model.py`, simulated drift/retraining/shadow JSONs) |
| **Stage 9** | End-to-End Operational Review & Evidence Manifest | [`reports/operational_review.md`](operational_review.md), [`reports/evidence_manifest.md`](evidence_manifest.md), [`reports/evidence/`](evidence/) | **Verified** (all local & live cloud evidence inventoried; GitLab SaaS runner identity verification block explicitly documented) |

---

## 6. Known Defects, Operational Risks, Limitations & Prioritized Future Improvements

### 6.1 Observed Issues & Known Defects

1. **Unrecorded `git_commit: null` in `models/metadata.json`:** Because the workspace had no initialized Git history when `scripts/run_pipeline.py` generated `v1.0.0`, `git_commit` was logged as `null` in the serialized metadata file (the repository is now committed and deployed from GitHub `main` commit `e3d3933` and synced to GitLab `main`).
2. **Low Unit-Test Coverage on `src/train.py` (`0%`) and `src/evaluate.py` (`20%`):** Although both modules executed end-to-end during `scripts/run_pipeline.py` and `compute_regression_metrics` / `compute_error_analysis` are tested via `tests/test_model.py`, the `GridSearchCV` orchestration and matplotlib figure builders lack direct unit tests (`pytest` total coverage `66%`).
3. **Client-Side Load-Test `p95` (`223.115 ms` Local / `1145.70 ms` Cloud) vs. `150.0 ms` Warning Threshold:** FastAPI's internal handler latency remained low locally (`p95 = 39.689 ms`), while Windows localhost concurrency pushed local client `p95` to `223.115 ms`, and public HTTPS + Render Free Tier shared-CPU transit pushed cloud client `p95` to `1145.70 ms` (`server-side /metrics p95 = 205.685 ms` in `cloud_api_evidence.json`).
4. **Systematic Under-Prediction Bias (`mean_bias < 0`) on Late-2012 Test Data:** Excluding `yr` leaves test predictions biased downward by `-184.73` rentals/hr at `08:00` and `-206.37` rentals/hr at `17:00` due to the `+63.2%` 2011→2012 ridership expansion.
5. **GitLab.com SaaS Shared Runner Account Gate:** Triggering `.gitlab-ci.yml` on GitLab.com SaaS shared runners via API returned `Identity verification is required in order to run CI jobs`, leaving GitLab SaaS CI execution blocked until account verification is completed (or a self-hosted runner is attached).

### 6.2 Operational Risks & Limitations

- **Historical Staleness (2011–2012):** Post-2012 e-bike adoption, station expansion, and hybrid commuting shifts are absent until retrained on contemporary operational counts.
- **System-Wide Spatial Aggregation:** Predicts city-wide hourly checkouts (`cnt`), not station-level bike/dock availability.
- **Sparse Severe Weather (`weathersit = 4`):** Only `3` occurrences exist in `hour.csv` (all in `train`, `0` in `validation`/`test`).
- **Free-Tier Stateless Telemetry Ephemerality:** On Render Free Tier (`plan: free`), container restarts wipe in-memory `PredictionMonitor` buffers and `logs/predictions.jsonl`, resetting drift status to `INSUFFICIENT_DATA` until 30 new predictions arrive.
- **Delayed Ground-Truth Actuals:** `GET /metrics` reports `live_error_metrics.available = false`; live MAE/RMSE requires post-hour reconciliation via `evaluate_ground_truth_performance`.

### 6.3 Prioritized Future Improvements

| Priority | Improvement | Rationale & Target Components |
| :--- | :--- | :--- |
| **P0 (Immediate)** | Unblock GitLab CI/CD shared runners | Complete GitLab.com account identity verification (or attach a self-hosted runner) on Project `90476401`, configure `$RENDER_DEPLOY_HOOK_URL` and `$DEPLOYED_BASE_URL`, and run the 6-stage `.gitlab-ci.yml` pipeline end-to-end. |
| **P1 (High)** | Externalize telemetry & delayed actuals ingestion | Persist `logs/predictions.jsonl` to an external log/DB sink (e.g., Postgres/S3) and schedule hourly reconciliation jobs calling `evaluate_ground_truth_performance`. |
| **P1 (High)** | Add rolling recent-window retraining on contemporary data | Capture post-deployment counts and run `scripts/retrain.py` with recency weighting to eliminate the 2011→2012 negative baseline bias. |
| **P2 (Medium)** | Add unit tests for `src/train.py` & `src/evaluate.py` plotting | Raise `pytest --cov` total statement coverage from `66%` to `>= 85%` using small synthetic fixtures. |
| **P2 (Medium)** | Station-level GBFS integration & weather API adapter | Extend from macro system-wide hourly totals to dock-level rebalancing risk scores and automated live weather fetching. |
