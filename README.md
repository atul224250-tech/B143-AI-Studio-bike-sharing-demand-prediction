# BikeDemand AI — Bike-Sharing Demand Prediction: An End-to-End AI and MLOps System

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Problem](#2-business-problem)
3. [Features](#3-features)
4. [System Architecture Diagram](#4-system-architecture-diagram)
5. [Dataset Source](#5-dataset-source)
6. [Dataset Description](#6-dataset-description)
7. [Technology Stack](#7-technology-stack)
8. [Project Directory Structure](#8-project-directory-structure)
9. [Installation Procedure](#9-installation-procedure)
10. [Environment Setup](#10-environment-setup)
11. [Data Preparation Instructions](#11-data-preparation-instructions)
12. [Model Training Instructions](#12-model-training-instructions)
13. [Model Evaluation Instructions](#13-model-evaluation-instructions)
14. [Actual Model Comparison Results](#14-actual-model-comparison-results)
15. [Running the API Locally](#15-running-the-api-locally)
16. [Example API Requests and Responses](#16-example-api-requests-and-responses)
17. [Frontend Usage](#17-frontend-usage)
18. [Running Automated Tests](#18-running-automated-tests)
19. [Docker Build and Run Commands](#19-docker-build-and-run-commands)
20. [GitLab CI/CD Workflow](#20-gitlab-cicd-workflow)
21. [Render Deployment Procedure](#21-render-deployment-procedure)
22. [Monitoring and Retraining Procedures](#22-monitoring-and-retraining-procedures)
23. [Responsible AI Considerations](#23-responsible-ai-considerations)
24. [Limitations](#24-limitations)
25. [Future Improvements](#25-future-improvements)
26. [Dataset Attribution](#26-dataset-attribution)

---

## 1. Project Overview

**BikeDemand AI** (`bike-sharing-demand-prediction`) is an end-to-end machine learning and MLOps system that predicts **system-wide hourly bike rental demand (`cnt`)** from calendar context and meteorological conditions.

It pairs a leakage-free, configuration-driven scikit-learn training and evaluation pipeline with a production-ready FastAPI inference service, a static operational dashboard (`BikeDemand AI`), Population Stability Index (PSI) and categorical shift monitoring, semantic-versioned model registry and gated retraining workflows, Docker containerization, GitLab CI/CD automation, and Render Blueprint deployment definitions.

- **Live Cloud Deployment (Render):** <https://bikedemand-ai-hzsy.onrender.com> (Dashboard `/`, API Docs `/docs`, Health `/health`)
- **GitHub Repository:** <https://github.com/atul224250-tech/B143-AI-Studio-bike-sharing-demand-prediction>
- **GitLab Repository:** <https://gitlab.com/gisma-group6760851/B143-AI-Studio-bike-sharing-demand-prediction> (Project ID `90476401`)

---

## 2. Business Problem

Urban bike-sharing operators face continuous fleet-imbalance pressures: morning and evening commuter peaks empty high-demand residential or transit hubs while saturating central business district docks, and abrupt shifts in temperature, humidity, wind, or precipitation drive rapid fluctuations in ridership.

Without reliable hourly demand context:
- Rebalancing crews operate reactively rather than pre-staging bicycles before commuter surges.
- Maintenance and field-shift staffing is misallocated during low-demand weather events or weekend leisure peaks.

**BikeDemand AI** acts as a **human-in-the-loop decision-support tool** that translates hourly calendar and weather forecasts into calibrated system-wide demand estimates (`rentals_per_hour`) to inform fleet readiness and shift planning alongside live dock telemetry.

---

## 3. Features

- **Leakage-Free Chronological Pipeline:** Deterministic 70% / 15% / 15% chronological split (`train` / `validation` / `test`) sorted by `("dteday", "hr")` with `TimeSeriesSplit(n_splits=5)` cross-validation and strict exclusion of target-decomposition columns (`casual`, `registered`), identifiers (`instant`, `dteday`), and the non-extrapolating year flag (`yr`).
- **Unified Feature Engineering & Preprocessing:** Custom `BikeFeatureEngineer` (`src/features.py`) inside a single serialized `sklearn.pipeline.Pipeline` generating cyclical trigonometric encodings (`hr_sin`, `hr_cos`, `mnth_sin`, `mnth_cos`, `weekday_sin`, `weekday_cos`), `is_weekend`, `temp_atemp_diff`, and `temp_hum_interaction`, paired with `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`).
- **Multi-Family Model Benchmarking & Year Ablation:** Compares `hist_gradient_boosting`, `random_forest`, `ridge`, and `dummy_median`, plus an automated `yr` feature ablation experiment.
- **FastAPI Inference Service (`app/main.py`):** Exposes `/`, `/health`, `/model-info`, `/predict`, `/predict/batch` (1–500 observations), `/metrics`, and interactive OpenAPI docs (`/docs`), with Pydantic v2 domain/unit validation (`normalized` `[0, 1]` and `metric` `°C` / `%` / `km/h`), `extra="forbid"` leakage protection, graceful `HTTP 503` degradation if artefacts fail to load, and non-negative output clamping.
- **Interactive Web Dashboard (`app/static/`):** Scenario presets, optional date helper, automatic metric-to-UCI normalized conversion previews, live API health badge, model provenance card, and runtime drift telemetry panel.
- **Observability & Drift Monitoring (`src/monitoring.py`):** Thread-safe in-memory sliding window (`deque(maxlen=1000)`), PII-free JSONL event logging (`logs/predictions.jsonl`), PSI numerical drift (`OK < 0.10 <= WARNING < 0.25 <= ALERT`), categorical max-proportion shift (`>= 0.15`), and explicit delayed ground-truth disclosure.
- **Model Registry, Gated Retraining & Rollback (`src/model_registry.py`, `scripts/retrain.py`):** Semantic versioning (`v1.0.0`, `v1.0.1`, ...), promotion gating (`min_r2_threshold: 0.60`, `min_improvement_rmse: 0.0`), isolated historical simulation (`--simulate-updated-split`), and instant `--rollback`.
- **Container & CI/CD Ready:** Non-root `Dockerfile`, 6-stage `.gitlab-ci.yml` pipeline, and `render.yaml` Blueprint.

---

## 4. System Architecture Diagram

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
    docker --> ci["GitLab CI/CD (.gitlab-ci.yml: lint, test, train_and_gate, package, deploy, smoke_test)"]
    ci --> render["Render Deployment (render.yaml)"]

    monitor -->|"Drift alert or scheduled refresh"| retrain["Retraining Workflow (scripts/retrain.py)"]
    raw --> retrain
    retrain -->|"Promotion gate check (RMSE, R2)"| registry
```

---

## 5. Dataset Source

- **Official UCI Repository Page:** <https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset>
- **Direct Archive Download (ZIP):** <https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip>
- **Dataset SHA-256 (`data/raw/hour.csv`):** `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`

---

## 6. Dataset Description

The raw hourly dataset (`data/raw/hour.csv`) contains **17,379 hourly records** and **17 columns** spanning **2011-01-01 to 2012-12-31** (Capital Bikeshare, Washington, D.C.) with **0 missing values** and **0 duplicate `(dteday, hr)` records** (`data/processed/data_quality_report.json`).

- **Target (`cnt`):** Total hourly bike rentals (`min = 1.0`, `max = 977.0`, `mean = 189.46`, `std = 181.39`).
- **Chronological Splits (`70% / 15% / 15%`):**
  - **Train:** `12,165` rows (`2011-01-01` to `2012-05-27`)
  - **Validation:** `2,606` rows (`2012-05-27` to `2012-09-12`)
  - **Held-Out Test:** `2,608` rows (`2012-09-12` to `2012-12-31`)

### Column Policy & Leakage Prevention

| Category | Columns | Policy | Rationale |
| :--- | :--- | :--- | :--- |
| **Model Input Features (11)** | `season`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed` | **Included** | Available prior to the forecast hour; normalized UCI scales for `temp` (`/41`), `atemp` (`/50`), `hum` (`/100`), `windspeed` (`/67`). |
| **Leakage Columns (2)** | `casual`, `registered` | **Excluded** (`extra="forbid"` at API) | `casual + registered == cnt` (exact target decomposition unavailable at prediction time). |
| **Identifier / Date Columns (2)** | `instant`, `dteday` | **Excluded** (used only for chronological sorting) | Monotonic row index and calendar date string do not generalize to future unseen dates. |
| **Year Indicator (1)** | `yr` (`0=2011`, `1=2012`) | **Excluded in production** (`exclude_yr`) | See `yr` ablation rationale below. |
| **Target (1)** | `cnt` | **Target** | Total hourly checkouts (`casual + registered`). |

### Rationale for Excluding `yr` (Year Ablation Policy)

In `data/raw/hour.csv`, system ridership grew by **63.2%** from 2011 (`mean = 143.79`) to 2012 (`mean = 234.67`). Because `yr` is a binary `0/1` flag encoding only 2011 vs. 2012, including it boosts 2012 validation `R²` artificially (see [Section 14](#14-actual-model-comparison-results)) but **cannot extrapolate to 2013+ or modern years**. Therefore, `configs/training.yaml` sets `excluded_columns: ["instant", "dteday", "yr"]` so the deployed model learns calendar/weather elasticities without relying on a stale binary year indicator, while secular volume shifts are handled through periodic retraining (`scripts/retrain.py`).

---

## 7. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & Runtime** | Python `3.12+` |
| **Data & Modeling** | `numpy`, `pandas`, `scikit-learn` (`HistGradientBoostingRegressor`, `RandomForestRegressor`, `Ridge`, `DummyRegressor`, `TimeSeriesSplit`, `GridSearchCV`), `joblib`, `pyyaml` |
| **API & Validation** | `fastapi`, `uvicorn[standard]`, `pydantic` v2 |
| **Frontend Dashboard** | Vanilla HTML5, CSS3, ES6+ JavaScript (`app/static/`) |
| **Visualization & Notebooks** | `matplotlib`, `seaborn`, `nbformat`, Jupyter (`notebooks/exploratory_data_analysis.ipynb`) |
| **Testing & Code Quality** | `pytest`, `pytest-cov`, `httpx`, `ruff` |
| **Packaging & Deployment** | `Dockerfile` (`python:3.12-slim`, non-root `appuser`), GitLab CI/CD (`.gitlab-ci.yml`), Render Blueprint (`render.yaml`) |

---

## 8. Project Directory Structure

```text
bike-sharing-demand-prediction/
├── .dockerignore
├── .gitlab-ci.yml                         # 6-stage GitLab CI/CD pipeline
├── Dockerfile                             # Non-root python:3.12-slim runtime image
├── LICENSE                                # MIT License + UCI dataset attribution
├── README.md                              # Project documentation
├── pyproject.toml                         # Ruff & pytest configuration
├── render.yaml                            # Render Blueprint web service spec
├── requirements.txt                       # Production runtime dependencies
├── requirements-dev.txt                   # Development, test, lint & plot dependencies
├── app/
│   ├── __init__.py
│   ├── main.py                            # FastAPI app, endpoints & telemetry wiring
│   ├── schemas.py                         # Pydantic v2 request/response schemas
│   └── static/
│       ├── index.html                     # BikeDemand AI dashboard UI
│       ├── script.js                      # Preset, conversion, API & monitor logic
│       └── styles.css                     # Dashboard styling
├── configs/
│   ├── monitoring.yaml                    # PSI, categorical drift & latency thresholds
│   └── training.yaml                      # Paths, splits, feature schema & grids
├── data/
│   ├── README.md                          # Data contract & leakage policy
│   ├── raw/
│   │   ├── Readme.txt                     # Original UCI dataset readme
│   │   ├── day.csv
│   │   └── hour.csv                       # Immutable raw UCI hourly dataset (17,379 rows)
│   └── processed/
│       ├── data_quality_report.json
│       ├── train.csv                      # 12,165 rows (2011-01-01..2012-05-27)
│       ├── validation.csv                 # 2,606 rows (2012-05-27..2012-09-12)
│       └── test.csv                       # 2,608 rows (2012-09-12..2012-12-31)
├── logs/
│   └── predictions.jsonl                  # Append-only sanitized inference event log
├── models/
│   ├── champion_model.joblib              # Active serialized champion pipeline
│   ├── metadata.json                      # Champion provenance, schema & metrics
│   ├── reference_stats.json               # Training baseline quantiles & proportions
│   ├── registry.json                      # Versioned model history & promotion audit
│   └── versions/
│       └── v1.0.0/                        # Archived version artefacts
├── notebooks/
│   └── exploratory_data_analysis.ipynb    # Executed EDA notebook
├── reports/
│   ├── architecture.md
│   ├── deployment.md
│   ├── limitations.md
│   ├── monitoring.md
│   ├── requirements.md
│   ├── responsible_ai.md
│   ├── evidence/                          # Saved test, lint, API, screenshot & experiment evidence
│   ├── figures/                           # 13 EDA & evaluation PNG figures
│   └── metrics/                           # Candidate comparison, test, ablation, drift, shadow & load JSON/CSV
├── scripts/
│   ├── download_data.py                   # Verify SHA-256 / download UCI dataset
│   ├── load_test.py                       # Concurrent load & latency benchmark
│   ├── retrain.py                         # Gated retraining, simulated split & rollback CLI
│   ├── run_monitoring_experiment.py       # Offline PSI drift & shadow challenger experiment
│   ├── run_pipeline.py                    # End-to-end training & evaluation CLI
│   └── smoke_test.py                      # 7-check API smoke test (--in-process or --base-url)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                     # Ingestion, validation & chronological splitting
│   ├── evaluate.py                        # Metrics, error slices, permutation importance & plots
│   ├── features.py                        # BikeFeatureEngineer & unit conversion helpers
│   ├── model_registry.py                  # Semver registration, promotion gate & rollback
│   ├── monitoring.py                      # PredictionMonitor, PSI & categorical shift
│   ├── predict.py                         # ModelPredictor inference wrapper
│   ├── preprocessing.py                   # ColumnTransformer & reference baseline stats
│   └── train.py                           # TimeSeriesSplit GridSearchCV & champion export
└── tests/
    ├── test_api.py
    ├── test_data.py
    ├── test_features.py
    ├── test_integration.py
    ├── test_model.py
    ├── test_monitoring.py
    ├── test_prediction.py
    └── test_preprocessing.py
```

---

## 9. Installation Procedure

1. **Clone the repository and enter the project directory:**
   ```bash
   git clone https://github.com/atul224250-tech/B143-AI-Studio-bike-sharing-demand-prediction.git
   # Or from GitLab:
   # git clone https://gitlab.com/gisma-group6760851/B143-AI-Studio-bike-sharing-demand-prediction.git
   cd bike-sharing-demand-prediction
   ```
2. **Verify Python `3.12+` is installed:**
   ```bash
   python --version
   ```
3. **Create and activate a virtual environment** (see [Section 10](#10-environment-setup)), then install dependencies:
   - **Full development setup (training, plots, tests, linting, notebooks):**
     ```bash
     pip install --upgrade pip
     pip install -r requirements-dev.txt
     ```
   - **Runtime-only API serving setup:**
     ```bash
     pip install --upgrade pip
     pip install -r requirements.txt
     ```

---

## 10. Environment Setup

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

*(If PowerShell execution policy blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` or invoke executables directly via `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\uvicorn.exe`.)*

### Linux / macOS (bash / zsh)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### Optional Runtime Environment Variables

All runtime paths have safe defaults in `app/main.py`:
- `MODEL_PATH` (default: `models/champion_model.joblib`)
- `METADATA_PATH` (default: `models/metadata.json`)
- `MONITORING_CONFIG_PATH` (default: `configs/monitoring.yaml`)
- `PORT` (used by container/cloud entrypoint; default `8000` in `Dockerfile`, `10000` in `render.yaml`)

---

## 11. Data Preparation Instructions

Verify that `data/raw/hour.csv` exists, passes the expected SHA-256 checksum (`e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`), and satisfies all 17-column domain checks—or automatically download and extract it from the official UCI archive if missing:

```bash
python scripts/download_data.py --raw-path data/raw/hour.csv --download
```

To verify an existing local copy without downloading:

```bash
python scripts/download_data.py --raw-path data/raw/hour.csv
```

---

## 12. Model Training Instructions

Run the end-to-end training, candidate selection, `yr` ablation, held-out test evaluation, reference baseline generation, and artefact registration pipeline:

```bash
python scripts/run_pipeline.py --config configs/training.yaml
```

Useful options:
- Skip figure generation (faster CI execution):
  ```bash
  python scripts/run_pipeline.py --config configs/training.yaml --skip-plots
  ```
- Override raw CSV path:
  ```bash
  python scripts/run_pipeline.py --config configs/training.yaml --raw-data data/raw/hour.csv
  ```

Executing `scripts/run_pipeline.py` writes:
- Processed splits & quality report: `data/processed/train.csv`, `validation.csv`, `test.csv`, `data_quality_report.json`
- Model artefacts: `models/champion_model.joblib`, `models/metadata.json`, `models/reference_stats.json`, `models/registry.json`, `models/versions/v1.0.0/`
- Metrics & plots: `reports/metrics/` and `reports/figures/`

---

## 13. Model Evaluation Instructions

All evaluation metrics, slice error diagnostics, and visual figures are generated during `scripts/run_pipeline.py`:

- **Tabular Metrics (`reports/metrics/`):**
  - `reports/metrics/candidate_comparison.csv` & `.json` — CV RMSE, train/validation MAE, RMSE, R², WAPE, training time, artefact size, and best hyperparameters across all 4 model families.
  - `reports/metrics/year_ablation.json` — Validation metrics comparing production (`without_year`) vs. offline ablation (`with_year`).
  - `reports/metrics/final_test_metrics.json` — Single unbiased evaluation of the champion (`v1.0.0`) on the held-out test set (`2,608` rows).
  - `reports/metrics/error_analysis.json` — Slice-level `MAE`, `RMSE`, `mean_bias`, and counts broken down by `hr`, `season`, and `weathersit`.
- **Figures (`reports/figures/`):**
  - EDA figures (`01_target_distribution.png` through `09_demand_over_time.png`)
  - Model diagnostics (`10_actual_vs_predicted.png`, `11_residual_distribution.png`, `12_feature_importance.png`, `13_error_by_hour_season_weather.png`)
- **Exploratory Data Analysis Notebook:**
  Open `notebooks/exploratory_data_analysis.ipynb` in JupyterLab / VS Code to inspect interactive EDA cells and dataset distribution findings.

---

## 14. Actual Model Comparison Results

The results below are directly observed from `reports/metrics/candidate_comparison.csv`, `reports/metrics/year_ablation.json`, and `reports/metrics/final_test_metrics.json` (random seed `42`, chronological split `12,165` train / `2,606` validation / `2,608` test, 5-fold `TimeSeriesSplit`).

### Candidate Model Benchmark (Production Feature Set, `yr` Excluded)

| Model | CV RMSE | Train MAE | Train RMSE | Train R² | Train WAPE | Val MAE | Val RMSE | Val R² | Val WAPE | Train Time (s) | Artefact Size | Best Hyperparameters |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`hist_gradient_boosting`** (Champion) | **85.334** | 21.318 | 33.143 | 0.9528 | 13.33% | 93.185 | **125.527** | **0.6838** | 33.17% | 353.50 | 452,306 B | `learning_rate=0.1, max_iter=300, max_leaf_nodes=31, min_samples_leaf=20` |
| `random_forest` | 87.819 | 15.974 | 26.011 | 0.9709 | 9.99% | **92.689** | 125.744 | 0.6827 | **32.99%** | 76.06 | 16,590,668 B | `max_depth=18, min_samples_leaf=2, n_estimators=150` |
| `ridge` | 128.133 | 78.192 | 111.065 | 0.4701 | 48.89% | 128.385 | 190.686 | 0.2703 | 45.70% | 0.65 | 2,418 B | `alpha=10.0` |
| `dummy_median` | 175.814 | 115.633 | 157.969 | -0.0720 | 72.30% | 209.345 | 275.793 | -0.5263 | 74.51% | 0.33 | 2,110 B | `strategy="median"` |

### Year (`yr`) Feature Ablation (Validation Set, `hist_gradient_boosting`)

| Configuration | Val MAE | Val RMSE | Val R² | Val WAPE | Policy |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Without `yr` (Production)** | 93.185 | 125.527 | 0.6838 | 33.17% | **`exclude_yr`** (deployed) |
| **With `yr` (Offline Ablation)** | 45.515 | 68.673 | 0.9054 | 16.20% | Offline diagnostic only |
| **Delta (`with_year - without_year`)** | -47.670 | **-56.855** | **+0.2216** | -16.97 pp | Confirms 2011→2012 growth shift |

### Held-Out Test Set Evaluation (`models/metadata.json` / `reports/metrics/final_test_metrics.json`)

| Model Version | Model Type | Test MAE | Test RMSE | Test R² | Test WAPE |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `v1.0.0` | `hist_gradient_boosting` | **89.290** | **126.699** | **0.6531** | **37.87%** |

### Local Concurrent Load Test (`reports/metrics/load_test_local.json`)

Executed via `python scripts/load_test.py --base-url http://127.0.0.1:8000 --requests 100 --concurrency 5`:
- **Success / Errors:** `100 / 100` (`100.0%` success rate, `0` errors)
- **Throughput:** `31.261` requests/sec (`3.1989` s total)
- **Latency (ms):** min `109.551`, mean `154.991`, median `146.746`, p95 `223.115`, max `340.220`

### Cloud Modest Load Test (`reports/metrics/load_test_cloud.json`)

Executed against the live Render deployment via `python scripts/load_test.py --base-url https://bikedemand-ai-hzsy.onrender.com --requests 30 --concurrency 3`:
- **Success / Errors:** `30 / 30` (`100.00%` success rate, `0.00%` error rate)
- **Throughput:** `5.03` requests/sec (`5.026` req/s, `5.9693` s total)
- **Client HTTP Latency (ms):** min `302.97` (`302.968`), mean `584.79` (`584.788`), median `411.70` (`411.700`), p95 `1145.70` (`1145.696`), max `1225.15` (`1225.148`) — reflects public HTTPS TLS and Render Free Tier shared-CPU transit overhead rather than local loopback performance.

---

## 15. Running the API Locally

Start the FastAPI service with Uvicorn from the project root:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On Windows PowerShell without activating `.venv`, you can run:

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000
```

Once running:
- **Dashboard UI:** `http://127.0.0.1:8000/`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Verify with smoke tests:**
  ```bash
  python scripts/smoke_test.py --base-url http://127.0.0.1:8000
  ```
  *(Or run `python scripts/smoke_test.py --in-process` without starting a separate server.)*

---

## 16. Example API Requests and Responses

### 16.1 `GET /health`

```bash
curl -s http://127.0.0.1:8000/health
```

Observed response (`200 OK`, from `reports/evidence/api_evidence.json`):

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "v1.0.0",
  "model_type": "hist_gradient_boosting",
  "detail": null
}
```

### 16.2 `GET /model-info`

```bash
curl -s http://127.0.0.1:8000/model-info
```

Observed response (`200 OK`, from `reports/evidence/api_evidence.json`):

```json
{
  "model_type": "hist_gradient_boosting",
  "model_version": "v1.0.0",
  "training_timestamp_utc": "2026-12-18T12:11:08.150170+00:00",
  "dataset_sha256": "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f",
  "feature_columns": [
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
    "windspeed"
  ],
  "evaluation_metrics": {
    "train": {
      "mae": 21.31842237455654,
      "rmse": 33.14340405428659,
      "r2": 0.9528113265157512,
      "wape": 0.13329540566114306
    },
    "validation": {
      "mae": 93.18459643102119,
      "rmse": 125.52734621221086,
      "r2": 0.6838001057110523,
      "wape": 0.3316721321383965
    },
    "test": {
      "mae": 89.2900579532724,
      "rmse": 126.6986715611527,
      "r2": 0.6531383055568935,
      "wape": 0.37869718197836205
    }
  },
  "limitations_summary": "Trained on historical 2011-2012 UCI Capital Bikeshare hourly data without the year feature; assumes stationary weather-demand relationships and requires delayed actuals for live error monitoring."
}
```

### 16.3 `POST /predict` — `normalized` Unit Mode (Default)

`input_unit_mode: "normalized"` expects weather values scaled to `[0.0, 1.0]`:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "season": 2,
    "mnth": 6,
    "hr": 8,
    "holiday": 0,
    "weekday": 1,
    "workingday": 1,
    "weathersit": 1,
    "input_unit_mode": "normalized",
    "temp": 0.55,
    "atemp": 0.52,
    "hum": 0.60,
    "windspeed": 0.15
  }'
```

Response (`200 OK`, matching `PredictionResponse` schema and batch observation 1 in `reports/evidence/api_evidence.json`):

```json
{
  "predicted_rentals": 464,
  "raw_prediction": 463.95,
  "unit": "rentals_per_hour",
  "model_version": "v1.0.0",
  "prediction_id": "2e9d18fc-0b6a-455d-8934-adb889678a02",
  "normalized_inputs": {
    "season": 2,
    "mnth": 6,
    "hr": 8,
    "holiday": 0,
    "weekday": 1,
    "workingday": 1,
    "weathersit": 1,
    "temp": 0.55,
    "atemp": 0.52,
    "hum": 0.6,
    "windspeed": 0.15
  }
}
```

### 16.4 `POST /predict` — `metric` Unit Mode

`input_unit_mode: "metric"` accepts `temp` (`0–41 °C`), `atemp` (`0–50 °C`), `hum` (`0–100 %`), and `windspeed` (`0–67 km/h`) and converts them deterministically using UCI scaling divisors before inference:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "season": 2,
    "mnth": 6,
    "hr": 17,
    "holiday": 0,
    "weekday": 2,
    "workingday": 1,
    "weathersit": 1,
    "input_unit_mode": "metric",
    "temp": 24.5,
    "atemp": 26.0,
    "hum": 55.0,
    "windspeed": 12.0
  }'
```

Observed response (`200 OK`, from `reports/evidence/api_evidence.json`):

```json
{
  "predicted_rentals": 580,
  "raw_prediction": 579.78,
  "unit": "rentals_per_hour",
  "model_version": "v1.0.0",
  "prediction_id": "33d0999e-8b17-4412-9fe1-0ae53ba52866",
  "normalized_inputs": {
    "season": 2,
    "mnth": 6,
    "hr": 17,
    "holiday": 0,
    "weekday": 2,
    "workingday": 1,
    "weathersit": 1,
    "temp": 0.5975609756097561,
    "atemp": 0.52,
    "hum": 0.55,
    "windspeed": 0.1791044776119403
  }
}
```

### 16.5 `POST /predict/batch`

Accepts `observations` list (`1..500` items):

```bash
curl -s -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "observations": [
      {
        "season": 2, "mnth": 6, "hr": 8, "holiday": 0, "weekday": 1,
        "workingday": 1, "weathersit": 1, "input_unit_mode": "normalized",
        "temp": 0.55, "atemp": 0.52, "hum": 0.60, "windspeed": 0.15
      },
      {
        "season": 4, "mnth": 12, "hr": 3, "holiday": 0, "weekday": 0,
        "workingday": 0, "weathersit": 3, "input_unit_mode": "normalized",
        "temp": 0.22, "atemp": 0.20, "hum": 0.85, "windspeed": 0.30
      }
    ]
  }'
```

Observed response (`200 OK`, from `reports/evidence/api_evidence.json`):

```json
{
  "predictions": [
    {
      "predicted_rentals": 464,
      "raw_prediction": 463.95,
      "unit": "rentals_per_hour",
      "model_version": "v1.0.0",
      "prediction_id": "2e9d18fc-0b6a-455d-8934-adb889678a02",
      "normalized_inputs": {
        "season": 2,
        "mnth": 6,
        "hr": 8,
        "holiday": 0,
        "weekday": 1,
        "workingday": 1,
        "weathersit": 1,
        "temp": 0.55,
        "atemp": 0.52,
        "hum": 0.6,
        "windspeed": 0.15
      }
    },
    {
      "predicted_rentals": 10,
      "raw_prediction": 10.01,
      "unit": "rentals_per_hour",
      "model_version": "v1.0.0",
      "prediction_id": "93ec68ab-cea5-4971-bf6d-8fdd54a49dfc",
      "normalized_inputs": {
        "season": 4,
        "mnth": 12,
        "hr": 3,
        "holiday": 0,
        "weekday": 0,
        "workingday": 0,
        "weathersit": 3,
        "temp": 0.22,
        "atemp": 0.2,
        "hum": 0.85,
        "windspeed": 0.3
      }
    }
  ],
  "count": 2,
  "model_version": "v1.0.0",
  "batch_id": "493efe86-f4fd-4fca-811e-ab2d1f9ee486"
}
```

### 16.6 `GET /metrics`

```bash
curl -s http://127.0.0.1:8000/metrics
```

Observed response (`200 OK`, abbreviated feature map from `reports/evidence/api_evidence.json` after 108 requests):

```json
{
  "total_requests": 108,
  "successful_predictions": 106,
  "failed_requests": 0,
  "validation_errors": 2,
  "error_rate": 0.018519,
  "latency_ms": {
    "mean": 27.553,
    "median": 25.313,
    "p95": 39.689
  },
  "prediction_distribution": {
    "count": 106,
    "min": 5.0,
    "max": 602.0,
    "mean": 333.943,
    "median": 475.5
  },
  "drift_assessment": {
    "status": "ALERT",
    "sample_count": 106,
    "min_samples_required": 30,
    "drift_detected": true,
    "features": {
      "temp": {
        "feature_type": "numerical",
        "psi": 6.694898,
        "status": "ALERT",
        "warning_threshold": 0.1,
        "alert_threshold": 0.25
      },
      "season": {
        "feature_type": "categorical",
        "max_proportion_diff": 0.081885,
        "status": "OK",
        "alert_threshold": 0.15
      }
    }
  },
  "live_error_metrics": {
    "available": false,
    "note": "Ground-truth rental labels are not available at inference time; live MAE/RMSE requires delayed actuals."
  },
  "storage_note": "In-memory and local JSONL metrics are ephemeral across stateless container restarts on free-tier hosting.",
  "model_version": "v1.0.0",
  "model_loaded": true
}
```

### 16.7 Validation Rejection (`422 Unprocessable Entity`)

Sending leakage fields (`casual`, `registered`, `cnt`) or out-of-range parameters is rejected with HTTP `422` (`extra="forbid"`):

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "season": 2, "mnth": 6, "hr": 17, "holiday": 0, "weekday": 2,
    "workingday": 1, "weathersit": 1, "temp": 0.59, "atemp": 0.52,
    "hum": 0.55, "windspeed": 0.18, "casual": 50
  }'
```

Observed response (`422 Unprocessable Entity`, from `reports/evidence/api_evidence.json`):

```json
{
  "detail": [
    {
      "type": "extra_forbidden",
      "loc": [
        "body",
        "casual"
      ],
      "msg": "Extra inputs are not permitted",
      "input": 50
    }
  ]
}
```

---

## 17. Frontend Usage

Open `http://127.0.0.1:8000/` in a browser for the **BikeDemand AI** dashboard, or `http://127.0.0.1:8000/docs` for interactive Swagger API documentation.

- **Metric-to-UCI Normalized Conversion:** The UI accepts human-readable metric inputs (`temp` in `0–41 °C`, `atemp` in `0–50 °C`, `hum` in `0–100 %`, `windspeed` in `0–67 km/h`), displays live normalized preview pills (`÷ 41`, `÷ 50`, `÷ 100`, `÷ 67`) directly beneath each input, and converts values to the `[0, 1]` UCI scale before calling `POST /predict`.
- **Quick Scenario Presets (`app/static/script.js`):**
  - **Morning Rush (Weekday)** (`morning-rush`): June, Wednesday (`weekday=2`), `08:00`, `workingday=1`, Clear (`weathersit=1`), `22.0 °C`, `55%` humidity, `12.0 km/h` wind.
  - **Sunny Weekend Afternoon** (`weekend-afternoon`): July, Saturday (`weekday=6`), `15:00`, `workingday=0`, Clear (`weathersit=1`), `28.0 °C`, `45%` humidity, `10.0 km/h` wind.
  - **Rainy Winter Evening** (`rainy-winter`): December, Thursday (`weekday=4`), `18:00`, `workingday=1`, Light Rain/Snow (`weathersit=3`), `5.0 °C`, `88%` humidity, `24.0 km/h` wind.
- **Date Helper & Telemetry Panels:** Selecting a calendar date auto-populates `mnth`, `weekday`, `season`, and `workingday`, while the lower cards surface `/model-info` provenance and `/metrics` drift/latency telemetry.

---

## 18. Running Automated Tests

Run the full test suite with coverage and static linting:

```bash
pytest --cov=src --cov=app --cov-report=term-missing
ruff check src app tests scripts
```

Observed results (`reports/evidence/pytest_results.txt` and `reports/evidence/ruff_results.txt`):
- **`pytest`:** **85/85 passed** (`85 passed` in `17.99s`), `66%` combined statement coverage across `src/` and `app/` (`app/schemas.py` 99%, `src/features.py` 99%, `src/predict.py` 98%, `src/preprocessing.py` 96%, `src/model_registry.py` 93%, `app/main.py` 89%, `src/monitoring.py` 88%, `src/data_loader.py` 85%).
- **`ruff check src app tests scripts`:** `All checks passed!`

---

## 19. Docker Build and Run Commands

The repository includes a non-root production `Dockerfile` (`python:3.12-slim`, `appuser`) and `.dockerignore`. Ensure trained artefacts exist in `models/` (`champion_model.joblib`, `metadata.json`, `reference_stats.json`, `registry.json`), then build and run locally on an environment with Docker Engine installed:

```bash
docker build -t bikedemand-ai:latest .
docker run --rm -p 8000:8000 -e PORT=8000 --name bikedemand-ai bikedemand-ai:latest
```

Verify the container health check and smoke suite:

```bash
curl -s http://127.0.0.1:8000/health
python scripts/smoke_test.py --base-url http://127.0.0.1:8000
```

> **Note:** Docker Engine is not installed locally in the Windows build environment; however, the `Dockerfile` (`python:3.12-slim`, non-root `appuser`, `pip install -r requirements.txt`, `uvicorn` on `0.0.0.0:10000`, `GET /health` `200 OK`) was built and executed in Linux container infrastructure by Render.

---

## 20. GitLab CI/CD Workflow

`.gitlab-ci.yml` defines **6 sequential stages** using `python:3.12-slim` (with `.venv` and pip caching keyed on `requirements-dev.txt`):

1. **`lint`:** Runs `ruff check src app tests scripts`.
2. **`test`:** Runs `pytest --cov=src --cov=app --cov-report=term-missing --junitxml=report.xml` and archives the JUnit report (30-day expiry).
3. **`train_and_gate`:**
   - Default/branch job (`train_and_gate`): Downloads `data/raw/hour.csv`, runs `scripts/run_pipeline.py --config configs/training.yaml --skip-plots`, verifies `models/champion_model.joblib` and `models/metadata.json`, and enforces `test R² >= 0.60`.
   - Scheduled/manual retraining job (`retrain`, triggered when `$CI_PIPELINE_SOURCE == "schedule"` or `"web"`): Downloads data and executes `scripts/retrain.py --data data/raw/hour.csv --config configs/training.yaml`.
4. **`package`** (default branch only, after `lint`, `test`, `train_and_gate`): Logs into `$CI_REGISTRY` via `docker:24` + `docker:24-dind`, builds and pushes `$CI_REGISTRY_IMAGE:$CI_COMMIT_SHORT_SHA` and `$CI_REGISTRY_IMAGE:latest`.
5. **`deploy`** (default branch): Triggers Render deployment by posting to `$RENDER_DEPLOY_HOOK_URL` (auto when variable is set; manual fallback otherwise).
6. **`smoke_test`** (default branch when `$DEPLOYED_BASE_URL` is set): Runs `python scripts/smoke_test.py --base-url "$DEPLOYED_BASE_URL"` (`allow_failure: false`).

### Required GitLab CI/CD Variables

Configure under **GitLab → Settings → CI/CD → Variables**:
- `$RENDER_DEPLOY_HOOK_URL` — **Protected** and **Masked** (Render deploy hook webhook URL).
- `$DEPLOYED_BASE_URL` — **Protected** (deployed Render HTTPS URL used by `smoke_test.py`).

### GitLab Sync & Runner Execution Status

- **GitLab Repository:** <https://gitlab.com/gisma-group6760851/B143-AI-Studio-bike-sharing-demand-prediction> (Project ID `90476401`, branch `main` synced)
- **GitHub Repository:** <https://github.com/atul224250-tech/B143-AI-Studio-bike-sharing-demand-prediction>
- **CI/CD Status:** `.gitlab-ci.yml` was validated locally, while triggering GitLab.com SaaS shared runners via API returned `Identity verification is required in order to run CI jobs`. Accordingly, the GitLab CI/CD pipeline has **not** been executed on GitLab SaaS shared runners and remains blocked by GitLab account identity verification.

---

## 21. Render Deployment Procedure

`render.yaml` defines a Render Blueprint Docker web service (`bikedemand-ai`, `plan: free`, `autoDeploy: true`, `healthCheckPath: /health`):

1. Push this repository (including `Dockerfile`, `render.yaml`, and trained `models/` artefacts) to GitHub / GitLab.
2. In the **Render Dashboard**, select **New → Blueprint** (or **New → Web Service**), connect the repository, and let Render parse `render.yaml`.
3. Confirm the configured environment variables (`PORT=10000`, `MODEL_PATH=models/champion_model.joblib`, `METADATA_PATH=models/metadata.json`, `MONITORING_CONFIG_PATH=configs/monitoring.yaml`) and health check path (`/health`).
4. *(Optional)* Copy the Render **Deploy Hook URL** into GitLab CI/CD variable `$RENDER_DEPLOY_HOOK_URL` and the assigned `https://<service>.onrender.com` URL into `$DEPLOYED_BASE_URL` so GitLab CI/CD can trigger deploys and run `scripts/smoke_test.py` after passing pipelines.

### Verified Live Render Cloud Deployment

- **Public URL:** <https://bikedemand-ai-hzsy.onrender.com>
- **Render Blueprint ID:** `exs-dciinhflot8c73atu2h0` (Oregon region, Docker runtime, Free plan, deployed from GitHub `main` at commit `e3d3933`, deploy duration `1m 27s`, Uvicorn on `0.0.0.0:10000`, `"Model predictor loaded successfully."` `v1.0.0`, `GET /health` `200 OK`)
- **Cloud Smoke Test (`python scripts/smoke_test.py --base-url https://bikedemand-ai-hzsy.onrender.com`):** **`7/7` checks passed** (`GET /health` `200`, `GET /model-info` `200`, `GET /` `200` `24,369` bytes, `POST /predict` `200` `602`, `POST /predict/batch` `200` `[602, 15]`, `GET /metrics` `200`, invalid `POST /predict` `422`).
- **Cloud Modest Load Test (`reports/metrics/load_test_cloud.json`, `--requests 30 --concurrency 3`):** **`30/30` successful** (`100.00%`, `0.00%` error rate), throughput `5.03 req/s` (`5.026 req/s`), client HTTP latency `min=302.97 ms`, `mean=584.79 ms`, `median=411.70 ms`, `p95=1145.70 ms`, `max=1225.15 ms`.
- **Cloud Browser Verification (Playwright on `/` and `/docs`):** Confirmed `Healthy · v1.0.0` badge, `Sunny Weekend Afternoon` preset returning `439 bikes / hour` (`439.08`), screenshots saved to `reports/evidence/cloud_dashboard_prediction.png` and `reports/evidence/cloud_swagger_docs.png`, and live API responses saved to `reports/evidence/cloud_api_evidence.json`.

---

## 22. Monitoring and Retraining Procedures

### Online Monitoring & Offline Drift / Shadow Experiments

- **Runtime Telemetry (`src/monitoring.py`):** Tracks `total_requests`, `successful_predictions`, `failed_requests`, `validation_errors`, `error_rate`, `latency_ms` (`mean`, `median`, `p95`), `prediction_distribution`, numerical PSI (`temp`, `atemp`, `hum`, `windspeed`, `hr` against `models/reference_stats.json`), and categorical shift (`season`, `weathersit`, `workingday`, `holiday`) once `min_samples_for_drift: 30` is reached.
- **Run Simulated Drift & Shadow Challenger Experiment (`scripts/run_monitoring_experiment.py`):**
  ```bash
  python scripts/run_monitoring_experiment.py
  ```
  Writes `reports/metrics/monitoring_drift_experiment.json` (natural `test.csv` slice vs. synthetically shifted heatwave/humidity/rain slice) and `reports/metrics/shadow_experiment.json` (champion `v1.0.0` vs. `RandomForestRegressor` shadow challenger across `2,608` test rows: correlation `0.9868`, mean abs diff `14.96` rentals/hr).

### Gated Retraining & Version Rollback (`scripts/retrain.py`)

- **Run gated retraining against an updated validated dataset:**
  ```bash
  python scripts/retrain.py --data data/raw/hour.csv --config configs/training.yaml
  ```
  Promotes the candidate only if `candidate_r2 >= 0.60` (`min_r2_threshold`) and `incumbent_rmse - candidate_rmse >= 0.0` (`min_improvement_rmse`), keeping `models/versions/` archived.
- **Run isolated historical simulation (2011 vs. 2011+early-2012, promotion, degraded rejection, and rollback without touching production `models/`):**
  ```bash
  python scripts/retrain.py --simulate-updated-split
  ```
- **Roll back the active champion to an archived semantic version:**
  ```bash
  python scripts/retrain.py --rollback v1.0.0
  ```

---

## 23. Responsible AI Considerations

Detailed analysis is documented in [reports/responsible_ai.md](reports/responsible_ai.md):
- **Privacy & PII Minimization:** Dataset contains strictly system-wide aggregate hourly counts (`cnt`); `PredictionMonitor._sanitize_features` logs only the 11 canonical `FEATURE_COLUMNS` with zero user IDs, IPs, or headers.
- **Explainability:** Deterministic, human-interpretable features (`BikeFeatureEngineer`), test-set permutation importance (`reports/figures/12_feature_importance.png`), slice error analysis (`hr`, `season`, `weathersit`), and runtime provenance disclosure on `/model-info`.
- **Human-in-the-Loop Decision Support:** Intended strictly for fleet readiness and scheduling context alongside live station telemetry; never for autonomous vehicle routing or punitive staffing decisions.
- **Fairness & Rare-Condition Transparency:** Explicitly highlights sparse `weathersit = 4` support (3 rows total in 2011–2012, 0 in validation/test) and heteroscedastic error across peak commuter vs. overnight hours.

---

## 24. Limitations

Detailed analysis is documented in [reports/limitations.md](reports/limitations.md):
- **2011–2012 Historical Baseline & Geographic Specificity:** Trained solely on 2011–2012 Washington, D.C. Capital Bikeshare data; post-2012 e-bikes, dockless micromobility, network expansion, and hybrid work shifts are not represented without retraining on current local data.
- **System-Wide Aggregation:** Predicts aggregate city-wide hourly demand (`cnt`), not per-station dock availability or origin-destination flows.
- **No Exogenous Shock Signals:** Cannot anticipate concerts, transit strikes, software outages, or extreme events (e.g., Hurricane Sandy) absent from the 11 weather/calendar inputs.
- **Rare Severe Weather (`weathersit = 4`):** Only `3` training observations (`0.017%`) and `0` validation/test observations exist for `weathersit = 4`.
- **Delayed Ground-Truth & Ephemeral Free-Tier Telemetry:** `GET /metrics` reports `live_error_metrics.available: false` until post-hour actuals are reconciled via `evaluate_ground_truth_performance()`, and in-memory / local `logs/predictions.jsonl` telemetry resets on stateless free-tier container restarts.

---

## 25. Future Improvements

- **Post-Deployment Ground-Truth Reconciliation Pipeline:** Automated hourly ingestion of actual trip counts paired with `evaluate_ground_truth_performance()` for continuous live MAE/RMSE/R² tracking.
- **Persistent Telemetry & Object Storage:** External PostgreSQL / Prometheus / S3 logging sink so prediction logs and drift history survive stateless container restarts.
- **Station-Level & Geospatial Demand Modeling:** Incorporate station metadata, neighborhood land-use, and live GBFS dock capacity feeds for station-level rebalancing recommendations.
- **Rolling Multi-Year & Exogenous Feature Integration:** Retrain on current multi-year operational logs with holiday/event calendars and real-time transit disruption indicators.

---

## 26. Dataset Attribution

The Bike Sharing Dataset (`data/raw/hour.csv`, `data/raw/day.csv`) is sourced from the UCI Machine Learning Repository:

> Fanaee-T, Hadi, and Gama, Joao (2013). *Event labeling combining ensemble detectors and background knowledge.* Progress in Artificial Intelligence, pp. 1–15, Springer Berlin Heidelberg. DOI: [10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3).

```bibtex
@article{fanaee2013event,
  title={Event labeling combining ensemble detectors and background knowledge},
  author={Fanaee-T, Hadi and Gama, Joao},
  journal={Progress in Artificial Intelligence},
  pages={1--15},
  year={2013},
  publisher={Springer Berlin Heidelberg},
  doi={10.1007/s13748-013-0040-3}
}
```

### License

This codebase is licensed under the **MIT License** — see [LICENSE](LICENSE) for full terms and dataset attribution details.
