# Stage 1: AI Product Discovery, Problem Framing, and System Requirements

**System Name:** BikeDemand AI (Bike-Sharing Demand Prediction: An End-to-End AI and MLOps System)  
**Project Identifier:** `bike-sharing-demand-prediction`  
**Document Status:** Baseline Specification (Pre-Verification Measurement)  

---

## 1. Executive Summary & Real-World Business Problem

Urban dock-based bike-sharing networks—exemplified by Capital Bikeshare in Washington, D.C.—operate as dynamic, distributed mobility systems whose demand fluctuates sharply by hour of day, day of week, season, and meteorological conditions. Without proactive demand forecasting, fleet operators face four recurring operational failures:

1. **Bicycle Availability Imbalances (Stock-Outs & Dock Saturation):** Morning and evening commuter peaks rapidly deplete bicycles at residential stations and saturate docks at commercial hubs, causing lost ridership and failed trip returns.
2. **Reactive Fleet Rebalancing & Suboptimal Truck Routing:** Without advance hourly demand visibility, rebalancing trucks are dispatched reactively after stations empty or overflow, increasing vehicle-miles traveled, fuel costs, and service delays.
3. **Inefficient Staffing & Maintenance Scheduling:** Field technicians, customer support staff, and workshop repair shifts risk being under-allocated during high-utilization afternoons/weekends or over-allocated during low-demand overnight/inclement-weather windows.
4. **Seasonal & Weather-Event Operational Planning:** Sudden weather shifts (rain, high humidity, cold fronts) and public holidays alter commuter vs. recreational demand profiles; operators require quantitative forecasts to adjust daily fleet readiness and operational buffers.

**BikeDemand AI** addresses these challenges by transforming historical hourly ridership and meteorological records into a production-ready predictive service and operations dashboard that delivers calibrated hourly system-wide rental forecasts (`rentals_per_hour`) alongside automated drift monitoring and reproducible MLOps lifecycle governance.

---

## 2. Project Objectives & Scope

### 2.1 Primary Objectives
- **Accurate Hourly Demand Forecasting:** Train, evaluate, and serve a machine learning regression pipeline predicting total hourly bike rentals (`cnt`) using the historical UCI Bike Sharing Dataset (`data/raw/hour.csv`, 17,379 hourly records spanning 2011–2012 from Capital Bikeshare, Washington, D.C.).
- **Leakage-Free, Chronologically Valid Modeling:** Enforce strict temporal data splitting (`train` / `validation` / `test` ordered by `dteday` and `hr`) and eliminate post-hoc target decomposition columns (`casual`, `registered`).
- **Production-Grade Serving & Interactive UI:** Expose single and batch forecasting via a validated FastAPI REST API (`app/main.py`) and an intuitive **BikeDemand AI** operations dashboard (`app/static/`) supporting human-readable weather and calendar inputs.
- **Continuous Observability & Gated Retraining:** Provide automated data drift (Population Stability Index and categorical shift checks), latency tracking, structured prediction logging, and a metric-gated retraining workflow (`scripts/retrain.py`).
- **Portable, Reproducible Delivery:** Package the system in a hardened non-root Docker container with automated CI/CD verification (`.gitlab-ci.yml`) and cloud deployment readiness (`render.yaml`) suitable for both a standard local PC and Render Free Tier hosting.

### 2.2 Scope Boundaries

| In Scope | Out of Scope |
| :--- | :--- |
| System-wide hourly aggregate rental demand prediction (`cnt`) | Station-level origin-destination trip routing or dock-by-dock capacity optimization |
| Historical UCI Capital Bikeshare dataset (`data/raw/hour.csv`, 17,379 rows) | Live real-time ingestion from external transit feeds (GBFS) or live weather APIs |
| Single-hour (`POST /predict`) and multi-hour (`POST /predict/batch`) REST endpoints | Automated autonomous dispatch of rebalancing vehicles without human approval |
| Interactive web dashboard with human-readable meteorological inputs | User authentication, multi-tenant RBAC, or billing/payment subsystems |
| Offline drift detection, latency metrics (`GET /metrics`), and gated retraining | Distributed multi-node streaming (Kafka/Spark) or persistent cloud object-store databases |

---

## 3. Intended Users & Stakeholders

| Stakeholder Role | Primary Goals & Usage | Key System Touchpoints |
| :--- | :--- | :--- |
| **Fleet Operations Planners** | Estimate hourly and 24-hour system demand under forecasted weather/calendar conditions to plan fleet capacity and shift staffing. | BikeDemand AI Dashboard (`/`), Batch Prediction API (`POST /predict/batch`) |
| **Station Rebalancing Teams** | Identify upcoming commuter surge hours vs. weather-induced demand drops to schedule pre-emptive redistribution runs. | Dashboard hourly forecast outputs, `POST /predict` |
| **System Administrators / MLOps Engineers** | Monitor API availability, p95 inference latency, error rates, input feature drift, model metadata, and retraining promotion gates. | `GET /health`, `GET /model-info`, `GET /metrics`, `logs/predictions.jsonl`, `scripts/retrain.py`, Docker / CI/CD |
| **Academic Reviewers & Technical Evaluators** | Audit problem framing, leakage prevention, chronological validation rigor, architectural clarity, test coverage, and Responsible AI disclosures. | `reports/`, `configs/training.yaml`, `configs/monitoring.yaml`, `src/`, `tests/` |

---

## 4. Functional Requirements

| ID | Requirement Name | Detailed Specification | Source / Config Reference |
| :--- | :--- | :--- | :--- |
| **FR-1** | **Data Ingestion & Validation** | The pipeline shall ingest `data/raw/hour.csv` (17,379 hourly records, 17 columns) without modifying the raw file in place. It shall verify required column presence, non-null integrity, data types, and domain bounds (e.g., `hr` in `0..23`, `mnth` in `1..12`, `season` in `1..4`, `weathersit` in `1..4`, normalized weather features in `[0.0, 1.0]`, and `cnt >= 0`), failing fast on schema violations. | `configs/training.yaml` (`data.raw_path`), `src/data_loader.py` |
| **FR-2** | **Target Leakage & Non-Predictive Column Exclusion** | The system shall strictly drop `casual` and `registered` prior to feature transformation because `casual + registered == cnt` (direct target decomposition). It shall also exclude `instant` (row index), raw `dteday` (used only for chronological ordering), and `yr` (`0=2011, 1=2012`) from the production feature matrix. | `configs/training.yaml` (`leakage_columns`, `excluded_columns`), `data/README.md` |
| **FR-3** | **Deterministic Chronological Splitting** | The data loader shall sort records deterministically by `["dteday", "hr"]` and partition them sequentially into `70%` training, `15%` validation, and `15%` test splits (`train.csv`, `validation.csv`, `test.csv`), with zero random shuffling across time. Hyperparameter search on the training split shall use `TimeSeriesSplit(n_splits=5)`. | `configs/training.yaml` (`splitting`), `src/data_loader.py` |
| **FR-4** | **Feature Engineering, Training & Model Selection** | The training pipeline shall construct a unified `sklearn.pipeline.Pipeline` combining `BikeFeatureEngineer` and `ColumnTransformer`, evaluate configured candidates (`dummy_median`, `ridge`, `random_forest`, `hist_gradient_boosting`) using `random_seed: 42`, select the champion minimizing validation `rmse`, evaluate once on the held-out test split, and persist `models/champion_model.joblib`, `models/metadata.json`, `models/reference_stats.json`, and `models/registry.json`. | `configs/training.yaml` (`modeling`), `src/features.py`, `src/preprocessing.py`, `src/train.py`, `src/evaluate.py` |
| **FR-5** | **Service Root, Health & Model Info Endpoints** | The FastAPI service shall expose: `GET /` serving the BikeDemand AI HTML dashboard; `GET /health` reporting service liveness, model load readiness, and active `model_version`; and `GET /model-info` returning serialized champion metadata, algorithm details, evaluation metrics, and expected feature schema. | `app/main.py` |
| **FR-6** | **Single-Record Demand Prediction** | `POST /predict` shall accept a validated JSON payload of the 11 production input features, run the serialized champion pipeline, clamp predicted output to be non-negative (`rentals_per_hour >= 0`), log the prediction event, and return `rentals_per_hour`, `model_version`, and a unique `prediction_id`. | `app/main.py`, `app/schemas.py` |
| **FR-7** | **Batch Demand Prediction** | `POST /predict/batch` shall accept an ordered list of hourly feature payloads (e.g., a 24-hour operational horizon), validate every record atomically, execute vectorized pipeline inference, and return per-record predictions with `rentals_per_hour >= 0`, `model_version`, and request/item identifiers. | `app/main.py`, `app/schemas.py` |
| **FR-8** | **Interactive Operations Dashboard** | The web UI (`app/static/`) served at `GET /` shall allow operations planners to enter human-readable values (temperature in °C, feeling temperature in °C, humidity %, wind speed in km/h, hour, month, weekday, season, weather situation, holiday, working day), automatically convert them to UCI normalized scales before calling `/predict`, and display clear demand forecasts and operational guidance. | `app/static/` |
| **FR-9** | **Observability, Logging & Drift Monitoring** | Each prediction shall be appended to `logs/predictions.jsonl` (bounded/tailed to `max_recent_predictions: 1000` for drift evaluation). `GET /metrics` and `src/monitoring.py` shall compute Population Stability Index (PSI across `psi_bins: 10`) for numerical features (`temp`, `atemp`, `hum`, `windspeed`, `hr`) against `models/reference_stats.json` (warning `>= 0.10`, alert `>= 0.25`), categorical proportion shift (`cat_proportion_diff_alert: 0.15`) for `season`, `weathersit`, `workingday`, `holiday` once `min_samples_for_drift: 30` is reached, plus latency `p95` and error rate summaries. | `configs/monitoring.yaml`, `src/monitoring.py`, `app/main.py` |
| **FR-10** | **Gated Retraining & Promotion Workflow** | `scripts/retrain.py` shall re-run validation, splitting, and candidate training on updated or designated datasets, compare the challenger against the active champion, and promote the challenger to `champion_model.joblib` and `registry.json` only if it satisfies all configured promotion gates (`min_improvement_rmse: 0.0`, `max_regression_tolerance_rmse: 0.5`, `min_r2_threshold: 0.60`). | `configs/training.yaml` (`retraining`), `scripts/retrain.py` |

---

## 5. Non-Functional Requirements

| ID | Category | Requirement Specification | Verification / Design Mechanism |
| :--- | :--- | :--- | :--- |
| **NFR-1** | **Inference Latency** | Single-record `POST /predict` inference latency should remain below `150.0 ms` at the 95th percentile (`p95_warning_ms: 150.0` in `configs/monitoring.yaml`) under standard single-instance CPU load. | Lightweight `joblib`-loaded scikit-learn pipeline kept resident in FastAPI app state; measured in `logs/predictions.jsonl` and `GET /metrics`. |
| **NFR-2** | **Reproducibility & Determinism** | Repeated training runs on identical raw data and configuration must produce deterministic splits, deterministic candidate rankings, and reproducible metrics (`random_seed: 42`). Dependencies are bounded in `requirements.txt` and `requirements-dev.txt`. | Fixed `random_seed: 42`, deterministic `["dteday", "hr"]` sort, pinned dependency ranges. |
| **NFR-3** | **Container Security & Least Privilege** | Production container images shall run under a dedicated non-root user, exclude development files/caches via `.dockerignore`, and contain zero embedded secrets or credentials. | `Dockerfile` non-root `USER`, `.dockerignore`, static hygiene checks. |
| **NFR-4** | **Input Validation & Reliability** | All API endpoints shall enforce strict type and range validation via Pydantic v2 (`app/schemas.py`), returning HTTP `422 Unprocessable Entity` on invalid requests without crashing the worker process. Operational error rate shall trigger warnings above `5%` (`error_rate_warning: 0.05`). | Pydantic field constraints, FastAPI exception handling, API test suite. |
| **NFR-5** | **Portability & Resource Efficiency** | The full training and serving stack shall execute on CPU-only hardware—both on a standard consumer PC (Python virtual environment or local Docker) and within Render Free Tier memory/CPU quotas—without GPU dependencies. | Pure CPU scikit-learn + FastAPI + Uvicorn stack (`requirements.txt`). |
| **NFR-6** | **Training-Serving Parity** | Zero duplicate feature-engineering logic may exist between training scripts and the serving API; raw inference inputs must traverse the exact fitted `sklearn.pipeline.Pipeline` serialized during training. | Single `champion_model.joblib` encapsulating `BikeFeatureEngineer` + `ColumnTransformer` + estimator. |
| **NFR-7** | **Auditability & Traceability** | Every served prediction shall carry a unique `prediction_id` and `model_version`, traceable to `models/metadata.json` and `models/registry.json` containing exact training timestamps, split sizes, and hyperparameter lineage. | Structured JSONL logs, immutable model metadata/registry artefacts. |
| **NFR-8** | **Code Quality & CI/CD Automation** | Codebase changes shall pass automated static linting (`ruff`) and automated test execution (`pytest` across data, features, training, monitoring, and API contracts) in CI prior to deployment. | `.gitlab-ci.yml`, `requirements-dev.txt` (`ruff`, `pytest`, `httpx`). |

---

## 6. Input Data Requirements & Explicit Scale Documentation

### 6.1 Raw Dataset Schema (`data/raw/hour.csv`)
The authoritative raw dataset contains **17,379 hourly records** across **17 columns**. Each column's role in BikeDemand AI is governed by `configs/training.yaml` and `data/raw/Readme.txt`:

| Column | Raw Type / Domain | Role in System | Policy & Rationale |
| :--- | :--- | :--- | :--- |
| `instant` | Integer (`1..17379`) | **Excluded** | Arbitrary sequential row index; carries no physical signal. |
| `dteday` | Date string (`2011-01-01` .. `2012-12-31`) | **Ordering Only / Excluded from Features** | Used solely to sort chronologically and verify split boundaries without temporal overlap. |
| `yr` | Binary (`0=2011`, `1=2012`) | **Excluded from Production Features** | See **Section 6.3 (`yr` Exclusion Decision)** below. |
| `season` | Categorical (`1`: Springer, `2`: Summer, `3`: Fall, `4`: Winter) | **Model Input (Categorical)** | Encoded via `OneHotEncoder` inside `ColumnTransformer`. |
| `mnth` | Integer (`1..12`) | **Model Input (Numerical / Cyclical)** | Transformed via cyclical sine/cosine encoding in `BikeFeatureEngineer`. |
| `hr` | Integer (`0..23`) | **Model Input (Numerical / Cyclical)** | Primary intraday demand driver; transformed via cyclical sine/cosine encoding and rush-hour indicators. |
| `holiday` | Binary (`0`: No, `1`: Yes) | **Model Input (Binary)** | Extracted from D.C. holiday schedule (`dchr.dc.gov`). |
| `weekday` | Integer (`0..6`) | **Model Input (Numerical / Cyclical)** | Day of week (`0`=Sunday .. `6`=Saturday in UCI data); encoded cyclically. |
| `workingday` | Binary (`0`: Weekend/Holiday, `1`: Working Day) | **Model Input (Binary)** | Distinguishes commuter vs. leisure hourly demand curves. |
| `weathersit` | Categorical (`1..4`) | **Model Input (Categorical)** | `1`: Clear/Partly cloudy; `2`: Mist/Cloudy; `3`: Light Snow/Rain; `4`: Heavy Rain/Ice/Snow+Fog. |
| `temp` | Float (`[0.0, 1.0]`) | **Model Input (Numerical)** | Normalized ambient temperature (`temp_celsius / 41.0`). |
| `atemp` | Float (`[0.0, 1.0]`) | **Model Input (Numerical)** | Normalized feeling temperature (`atemp_celsius / 50.0`). |
| `hum` | Float (`[0.0, 1.0]`) | **Model Input (Numerical)** | Normalized relative humidity (`humidity_pct / 100.0`). |
| `windspeed` | Float (`[0.0, 1.0]`) | **Model Input (Numerical)** | Normalized wind speed (`windspeed_kmh / 67.0`). |
| `casual` | Integer (`>= 0`) | **Strictly Excluded (Leakage)** | Count of non-registered users; `casual + registered == cnt`. |
| `registered` | Integer (`>= 0`) | **Strictly Excluded (Leakage)** | Count of registered members; `casual + registered == cnt`. |
| `cnt` | Integer (`>= 0`) | **Target Variable (`y`)** | Total hourly bicycle rentals (`casual + registered`). |

### 6.2 UCI Normalized Scales vs. Human-Readable UI Inputs
Per `data/raw/Readme.txt`, the UCI dataset stores meteorological variables as normalized values in `[0.0, 1.0]` divided by fixed domain maxima. Expecting fleet planners to manually compute fractions of `41` or `67` is error-prone; therefore, the **BikeDemand AI Dashboard** (`app/static/`) accepts intuitive human-readable units and converts them deterministically prior to calling the REST API, while the REST API (`POST /predict`, `POST /predict/batch`) accepts the canonical UCI normalized `[0.0, 1.0]` scale matching the trained pipeline:

| Feature | Human-Readable UI Input (Unit & Range) | Conversion Formula to API / Model Scale | API & Model Scale (`[0.0, 1.0]`) | Example Conversion |
| :--- | :--- | :--- | :--- | :--- |
| `temp` | Ambient Temperature in **°C** (`0.0` to `41.0 °C`) | `temp = temp_celsius / 41.0` | Normalized float in `[0.0, 1.0]` | `20.5 °C` -> `0.5000` |
| `atemp` | Feeling Temperature in **°C** (`0.0` to `50.0 °C`) | `atemp = atemp_celsius / 50.0` | Normalized float in `[0.0, 1.0]` | `25.0 °C` -> `0.5000` |
| `hum` | Relative Humidity in **%** (`0` to `100 %`) | `hum = humidity_pct / 100.0` | Normalized float in `[0.0, 1.0]` | `65 %` -> `0.6500` |
| `windspeed` | Wind Speed in **km/h** (`0.0` to `67.0 km/h`) | `windspeed = windspeed_kmh / 67.0` | Normalized float in `[0.0, 1.0]` | `13.4 km/h` -> `0.2000` |

### 6.3 Leakage Prevention & Rationale for Excluding `yr`
1. **Target Leakage (`casual`, `registered`):** Including either column would allow a trivial identity mapping (`cnt = casual + registered`), yielding artificially near-zero error in offline benchmarks while failing completely at inference time when real-time user-type counts are unavailable ahead of the hour. Both columns are programmatically dropped upon load.
2. **Row Identifiers (`instant`, `dteday`):** `instant` encodes monotonic time order in the CSV; raw date strings encode calendar year implicitly. Both are stripped prior to feature engineering.
3. **Production Exclusion of `yr` (`0=2011, 1=2012`):** Capital Bikeshare ridership grew substantially between 2011 (`yr=0`) and 2012 (`yr=1`). While including `yr` improves historical fit across the 2011–2012 split, `yr` is a binary indicator tied strictly to two historical years rather than a physical or cyclical driver. Excluding `yr` from the 11 production `feature_columns` (as documented in `configs/training.yaml` and `data/README.md`) ensures the deployed model generalizes cleanly to arbitrary future forecast dates based solely on cyclical calendar structure and weather conditions—while explicitly motivating periodic retraining (`scripts/retrain.py`) when newer multi-year ridership data is ingested. (An offline ablation comparing with/without `yr` is reserved for Stage 3 experimentation.)

---

## 7. Expected Outputs

Every inference call produces structured, non-negative demand outputs:

- **Primary Forecast (`rentals_per_hour`):** A non-negative continuous or rounded hourly rental count (`max(0.0, raw_prediction)`), representing expected system-wide bike checkouts during the specified hour (`cnt`). Negative raw linear/ensemble extrapolations under severe conditions are clamped at `0.0` because negative rental counts are physically impossible.
- **Provenance (`model_version`):** Version string matching the active champion entry in `models/metadata.json` so operators and logs can trace every forecast to exact training parameters and data boundaries.
- **Traceability (`prediction_id`):** Unique identifier (UUID) generated per prediction request for end-to-end auditability across `GET /predict`, `logs/predictions.jsonl`, and `GET /metrics`.
- **Batch Outputs (`POST /predict/batch`):** An ordered list of prediction items preserving the caller's input sequence (e.g., 24 consecutive hours for daily staffing plans) alongside `model_version` and batch count metadata.

---

## 8. Measurable Acceptance Criteria

> [!IMPORTANT]
> **Measurement Integrity Policy:** The **Proposed Target** column below defines engineering and scientific acceptance gates established prior to/during design. Actual measured values are **not** fabricated here; they are recorded only after executing the training pipeline, `pytest` suite, and runtime checks in `reports/experiment_results.md` and `reports/operational_review.md`.

| Criterion ID | Req. Ref | Metric / Verification Method | Proposed Target | Actual Measured Value (Status) |
| :--- | :--- | :--- | :--- | :--- |
| **AC-1** | FR-1, FR-2 | Raw dataset validation & leakage check (`casual`, `registered`, `instant`, `dteday`, `yr` absent from model features) | `17,379` raw rows validated; `0` leakage columns in `X`; `11` production features | **Passed** — `17,379` rows, `0` missing, `0` duplicates, `11` production features (`data_quality_report.json`) |
| **AC-2** | FR-3 | Chronological split monotonicity (`max(train.dteday) <= min(val.dteday)` and `max(val.dteday) <= min(test.dteday)`) | Strict `70% / 15% / 15%` temporal ordering; `0` overlapping timestamps | **Passed** — Train `12,165` (`2011-01-01..2012-05-27`), Val `2,606` (`2012-05-27..2012-09-12`), Test `2,608` (`2012-09-12..2012-12-31`) |
| **AC-3** | FR-4 | Champion model beats `dummy_median` baseline and achieves production quality gate (`R² >= 0.60` per `configs/training.yaml` under `exclude_yr` policy) | Test `R² >= 0.60`; Champion RMSE substantially below Dummy baseline RMSE | **Passed** — `HistGradientBoostingRegressor`: Val RMSE `125.53` (`R²=0.6838`) vs Dummy `275.79` (`R²=-0.5263`); Test MAE `89.29`, RMSE `126.70`, `R²=0.6531` |
| **AC-4** | FR-6, FR-7 | Non-negative output invariant & schema validity on valid/invalid inputs | `rentals_per_hour >= 0` on all valid inputs; HTTP `422` on out-of-range inputs | **Passed** — Verified in `pytest` (`test_api.py`, `test_prediction.py`) & live `/predict` (`422` on `casual` leakage & out-of-range inputs) |
| **AC-5** | NFR-1 | Single-request `POST /predict` p95 inference latency | `p95 <= 150.0 ms` (per `configs/monitoring.yaml`) | **Measured** — Server inference p95 `39.69 ms` (mean `27.55 ms`); client 5-concurrency HTTP p95 `223.12 ms` (mean `154.99 ms`, `100%` success over 100 requests) |
| **AC-6** | NFR-2 | Reproducibility across repeated runs with `random_seed: 42` | Identical validation/test RMSE across consecutive training runs | **Passed** — Deterministic splits, seed `42`, SHA-256 `e03de4ee...` and library versions logged in `models/metadata.json` |
| **AC-7** | FR-9 | Drift detection trigger validation (PSI & categorical shift after `>= 30` samples) | Correctly flags `warning` (`PSI >= 0.10`) and `alert` (`PSI >= 0.25`) on shifted batches | **Passed** — Verified in `test_monitoring.py` & `monitoring_drift_experiment.json` (flagged `ALERT` on seasonal & synthetic heatwave/storm shifts) |
| **AC-8** | FR-10 | Retraining promotion gate enforcement (`scripts/retrain.py`) | Rejects regressions `> 0.5 RMSE` or `R² < 0.60`; promotes valid improvements | **Passed** — `retrain.py --simulate-updated-split` promoted `2011+early-2012` (`RMSE 125.53` vs `126.86`), rejected degraded `DummyRegressor` (`R²=-0.5263`), and verified rollback to `v1.0.0` |
| **AC-9** | NFR-3, NFR-8 | Automated CI quality gates (`ruff` lint + `pytest` suite + non-root Docker build) | `0` lint errors; `100%` test pass rate; non-root container UID `!= 0` | **Partial (Local Verified / Docker Pending)** — `ruff` `0` errors; `pytest` `85/85` passed; `Dockerfile` defines non-root `appuser`, Docker Engine not installed locally |

---

## 9. System Limitations, Operational Risks, and Responsible AI Considerations

### 9.1 Data & Modeling Limitations
1. **Historical Data Staleness (2011–2012 Baseline):** The UCI dataset reflects Washington, D.C. ridership patterns from 2011–2012. Secular growth in cycling adoption, electric bike (e-bike) fleet introductions, dockless competitors, fare structure updates, and post-2020 hybrid work patterns are not represented in the historical training distribution. Absolute rental volumes in modern operations will likely exceed 2011–2012 levels unless retrained on current operational logs.
2. **Geographical & Cultural Specificity:** Relationships learned between `season`, `holiday` (U.S. District of Columbia public holidays), `temp`, and `hr` are specific to Washington, D.C.'s climate and commuter geography. Deploying the pre-trained champion directly to another city without local retraining will introduce severe domain shift.
3. **System-Wide Aggregate Only (Non-Real-Time Inventory Warning):** Predictions represent *aggregate system-wide hourly demand*, not station-level dock availability or real-time bicycle health. Operators must not treat a high `rentals_per_hour` forecast as confirmation that bicycles are physically docked at a specific station; forecasts must be paired with live dock telemetry before dispatching trucks.
4. **Rare Weather & Extreme Event Error Variance:** Category `weathersit = 4` (Heavy Rain + Ice Pallets + Thunderstorm + Mist, Snow + Fog) and extreme events (such as Hurricane Sandy on `2012-10-30`, noted in `data/raw/Readme.txt`) occur very rarely in the 17,379-hour dataset. Consequently, model error variance is higher during severe weather alerts and anomalous civic events.

### 9.2 Infrastructure & Operational Risks
5. **Stateless Free-Tier Monitoring Persistence:** When deployed on ephemeral cloud instances such as Render's free tier, container restarts, spin-downs during inactivity, or redeployments reset local filesystem files—including `logs/predictions.jsonl`. Long-term historical drift auditing on stateless hosting requires forwarding logs to an external persistent store or object bucket; local monitoring reflects only the active container lifecycle.
6. **Silent Unit Mismatch Risk for Direct API Consumers:** Because the REST API accepts normalized UCI values (`temp / 41`, `hum / 100`) while human operators think in °C and `%`, direct API integrations that mistakenly send unnormalized values (e.g., `temp=25.0`) will fail Pydantic `[0.0, 1.0]` validation (HTTP `422`), whereas subtle mis-scaling inside `[0.0, 1.0]` (e.g., dividing Celsius by `100` instead of `41`) would produce biased forecasts. Explicit schema documentation and dashboard auto-conversion mitigate this risk.

### 9.3 Responsible AI & Governance Considerations
- **Privacy & Fairness:** The system ingests strictly aggregated hourly counts and environmental/calendar attributes. Zero personally identifiable information (PII), rider IDs, trip origin/destination GPS traces, or demographic attributes are collected or processed.
- **Human-in-the-Loop Decision Support:** BikeDemand AI is designed as an operational *decision-support tool* for planners and rebalancing teams, not an autonomous control system. Forecasts should be reviewed alongside live weather advisories, special event calendars, and real-time dock status.
- **Transparency & Uncertainty Disclosure:** The UI and `/model-info` endpoint expose the active model version, training data vintage (2011–2012 UCI Capital Bikeshare), and validation error metrics so operational stakeholders understand expected forecast uncertainty before committing fleet resources.
