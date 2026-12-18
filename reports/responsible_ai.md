# Responsible AI & Governance Assessment

**System:** BikeDemand AI (`bike-sharing-demand-prediction`)  
**Dataset Baseline:** UCI Bike Sharing Dataset (`data/raw/hour.csv`, Capital Bikeshare, Washington D.C., 2011–2012)  
**Scope:** System-wide hourly bike rental demand forecasting (`cnt`) for fleet operations decision support

---

## 1. Historical Data Limitations & Temporal Staleness

The model is trained exclusively on **17,379 hourly records** collected from Capital Bikeshare in Washington, D.C. between **2011-01-01 and 2012-12-31** (`731` unique days).

- **Rapid baseline growth even within 2011–2012:** In `data/raw/hour.csv`, mean hourly demand increased by **63.2%** between 2011 (`yr=0`, `n=8,645`, mean `143.79` rentals/hour, median `109.0`) and 2012 (`yr=1`, `n=8,734`, mean `234.67` rentals/hour, median `191.0`).
- **Structural shift risk since 2012:** Modern urban mobility has changed substantially since 2012 due to:
  - Fleet expansion and electric-assist bicycle (e-bike) adoption, which alters distance tolerance, hill/weather sensitivity, and peak throughput.
  - Post-pandemic hybrid and remote work schedules, which flatten or shift traditional Monday–Friday 08:00 and 17:00–18:00 commuter peaks.
  - Dockless scooters/e-bikes, new bike-lane infrastructure, and updated fare or membership structures.
- **Implication:** Predictions reflect 2011–2012 conditional demand relationships and will systematically underestimate absolute volume in modern expanded systems unless retrained on current operational logs via [`scripts/retrain.py`](../scripts/retrain.py).

---

## 2. Geographical & Cultural Generalisability Risks

- **Single-city training distribution:** All weather-to-demand and calendar-to-demand relationships were learned from **Washington, D.C.** climate patterns, urban commuter corridors, and U.S. District of Columbia public holidays (`holiday` extracted from `dchr.dc.gov` per `data/raw/Readme.txt`).
- **Cross-city transfer risk:** Deploying the pre-trained model directly to cities with different climates (e.g., tropical humidity, severe winter snowfalls), different workweek calendars, different public holiday schedules, or tourism-dominated vs. commuter-dominated ridership will introduce severe domain shift.
- **UCI season encoding:** Note that `season` in the UCI dataset uses fixed calendar/dataset labels (`1=Spring`, `2=Summer`, `3=Fall`, `4=Winter`), which assume Northern Hemisphere seasonal alignment.

---

## 3. Weather & Seasonal Performance Disparities

Exploratory analysis and dataset profiling reveal sharp distributional skew and extreme category sparsity across operating conditions:

- **Severe weather sparsity (`weathersit = 4`):** Across all `17,379` rows in `data/raw/hour.csv`, `weathersit` is distributed as:
  - `1` (Clear / Partly cloudy): **11,413 rows** (`65.67%`, mean `204.87`, median `159.0`)
  - `2` (Mist / Cloudy): **4,544 rows** (`26.15%`, mean `175.17`, median `133.0`)
  - `3` (Light Snow / Light Rain): **1,419 rows** (`8.17%`, mean `111.58`, median `63.0`)
  - `4` (Heavy Rain / Ice Pallets / Thunderstorm / Mist / Snow+Fog): **3 rows** (`0.017%`, values `23`, `36`, `164`; mean `74.33`, median `36.0`)
- **Zero-sample risk in validation/test partitions:** In the chronological 70/15/15 split (`models/reference_stats.json`), all `3` occurrences of `weathersit = 4` fall inside the `12,165`-row training partition, leaving **0 observations** of `weathersit = 4` in the validation or test slices.
- **Seasonal variance:** Winter/early-year (`season = 1` in UCI labels) exhibits substantially lower mean demand (`111.11` rentals/hour) than Fall (`season = 3`, mean `236.02` rentals/hour).
- **Mitigation:** `src/preprocessing.py` configures `OneHotEncoder(categories=[[1,2,3,4], [1,2,3,4]], handle_unknown="ignore")` so valid rare categories do not crash inference, while operators are explicitly warned that forecasts during `weathersit = 4` or extreme weather advisories carry high epistemic uncertainty.

---

## 4. Uneven Error Across Operating Conditions

Because hourly demand `cnt` spans `1` to `977` rentals/hour (`mean = 189.46`, `std = 181.39`, right-skewed), prediction error is inherently heteroscedastic across operating regimes:

- **Rush hour vs. overnight off-peak:** Peak commuter windows (`hr = 17` mean `461.45`, `hr = 18` mean `425.51`, `hr = 8` mean `359.01`) experience much larger absolute count variance than overnight hours (`hr = 4` mean `6.35`, `hr = 3` mean `11.73`).
- **Diagnostic tooling:** [`src/evaluate.py`](../src/evaluate.py) implements `compute_error_analysis`, which decomposes `MAE`, `RMSE`, `mean_bias` (`predicted - actual`), and slice `count` across `hr`, `season`, and `weathersit` (visualised in `reports/figures/13_error_by_hour_season_weather.png`) so operators can inspect slice-level bias rather than relying solely on aggregate `R²` or `RMSE`.

---

## 5. Explainability & Transparency

BikeDemand AI avoids opaque feature pipelines and exposes interpretable drivers:

- **Transparent domain features (`src/features.py`):** `BikeFeatureEngineer` transforms the 11 validated inputs into human-interpretable cyclical encodings (`hr_sin`, `hr_cos`, `mnth_sin`, `mnth_cos`, `weekday_sin`, `weekday_cos`), weekend indicator (`is_weekend`), and physical comfort interactions (`temp_atemp_diff`, `temp_hum_interaction`) inside a single serialized `sklearn.pipeline.Pipeline`.
- **Permutation feature importance:** `src/evaluate.py` (`generate_evaluation_figures`) computes test-set permutation importance (`scoring="neg_root_mean_squared_error"`, `n_repeats=5`, `random_state=42`) into `12_feature_importance.png` to quantify each input feature's contribution to RMSE.
- **Runtime disclosure:** `GET /model-info` (`app/main.py`) exposes `model_type`, `model_version`, `training_timestamp_utc`, `dataset_sha256`, `feature_columns`, `evaluation_metrics`, and `limitations_summary` directly to the dashboard and API clients.

---

## 6. Human Oversight & Decision-Support Framing

BikeDemand AI is strictly a **human-in-the-loop decision-support system**, not an autonomous operational controller:

- **Operator-in-the-loop workflow:** Fleet planners and rebalancing teams combine system-wide hourly forecasts with live station dock telemetry (GBFS), local weather advisories, municipal event calendars, and field technician constraints before dispatching rebalancing trucks or modifying shift schedules.
- **No autonomous dispatch or staffing:** Model outputs are never wired directly to automated vehicle routing, crew scheduling engines, or employee performance/disciplinary systems.

---

## 7. Privacy & Data Minimisation

- **Zero rider PII:** The UCI training dataset contains strictly **system-wide aggregate hourly rental counts** (`cnt`, `casual`, `registered`) and public weather/calendar attributes. There are **zero** rider names, account IDs, payment records, trip origin/destination GPS traces, or demographic attributes.
- **Sanitised runtime telemetry (`src/monitoring.py`):** `PredictionMonitor._sanitize_features` filters logged payloads strictly to the 11 canonical `FEATURE_COLUMNS` before appending to `logs/predictions.jsonl`. No client IP addresses, user-agent strings, authentication headers, or extra JSON fields are persisted (and `app/schemas.py` sets `ConfigDict(extra="forbid")` to reject unexpected fields).

---

## 8. Reliability & Fail-Safe Design

Implemented safeguards in `app/main.py`, `app/schemas.py`, and `src/predict.py`:

1. **Graceful degradation on missing/corrupt model (`HTTP 503`):** `load_predictor_into_app` catches startup load exceptions without crashing the FastAPI process; `/health`, `/model-info`, `/predict`, and `/predict/batch` return `HTTP 503 Service Unavailable` with diagnostic status until a valid champion model is available.
2. **Strict input validation (`HTTP 422`):** `PredictionInput` and `BatchPredictionRequest` enforce type checks, finite numbers (`allow_inf_nan=False`), exact categorical/calendar bounds (`season` 1–4, `mnth` 1–12, `hr` 0–23, `holiday` 0–1, `weekday` 0–6, `workingday` 0–1, `weathersit` 1–4), unit-mode bounds (`[0.0, 1.0]` for `normalized`; physical bounds for `metric`), `extra="forbid"`, and bounded batch size (`1..500`). Invalid requests return `HTTP 422 Unprocessable Entity` and increment `validation_errors` in telemetry.
3. **Non-negative output clamping:** Both `ModelPredictor._format_prediction` and `app/main.py::_extract_prediction_values` clamp predictions via `max(0.0, raw_prediction)` so physically impossible negative bike counts are never emitted.

---

## 9. Appropriate vs. Inappropriate Uses

| Appropriate Uses (In Scope) | Inappropriate / Prohibited Uses (Out of Scope) |
| :--- | :--- |
| Short-term planning of **aggregate system-wide** hourly fleet readiness and shift staffing in Washington, D.C.-like dock networks (as a decision-support input). | Claiming **real-time dock or station-level inventory** availability (the model predicts aggregate city-wide hourly checkouts, not per-station bikes or empty docks). |
| Scenario exploration ("what-if" sensitivity across temperature, rain, hour, and working day) on the BikeDemand AI dashboard. | **Automated punitive staffing, shift-cutting, or worker disciplinary decisions** based solely on model forecasts. |
| Demonstrating leakage-free MLOps architecture, drift detection, and gated retraining on historical mobility data. | Deploying **un-retrained** 2011–2012 weights as an authoritative production forecast for modern e-bike fleets or other cities without local recalibration. |
| Pre-event baseline comparison paired with human dispatch judgment and live GBFS station feeds. | Relying on model outputs during **extreme weather emergencies** (`weathersit = 4`, hurricanes, transit strikes) without manual override. |
