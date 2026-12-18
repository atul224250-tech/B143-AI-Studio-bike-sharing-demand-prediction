# Engineering & Modeling Limitations

**System:** BikeDemand AI (`bike-sharing-demand-prediction`)  
**Sources:** `configs/training.yaml`, `configs/monitoring.yaml`, `src/data_loader.py`, `src/monitoring.py`, `app/main.py`, `data/raw/Readme.txt`

---

## 1. Temporal Staleness (2011–2012 Historical Baseline)

- The sole training and evaluation dataset (`data/raw/hour.csv`) spans **2011-01-01 to 2012-12-31** (`17,379` rows, `731` days) from Capital Bikeshare in Washington, D.C.
- Post-2012 structural shifts—including e-bike fleet adoption, station network expansion, dockless micromobility competition, and post-2020 hybrid work patterns—are absent from the training distribution.
- Until fresh post-deployment operational data is collected and passed through [`scripts/retrain.py`](../scripts/retrain.py), forecasts represent historical 2011–2012 demand elasticity rather than current absolute ridership volume.

---

## 2. Exclusion of `yr` & Lack of Exogenous Shock Awareness

- **Intentional `yr` exclusion:** `configs/training.yaml` (`data.excluded_columns`) excludes `yr` (`0=2011`, `1=2012`) from the 11 production `FEATURE_COLUMNS`. While `yr` captures the 63.2% year-over-year volume jump between 2011 (mean `143.79`) and 2012 (mean `234.67`), keeping a binary 2011/2012 flag would not extrapolate meaningfully to arbitrary future years. Consequently, the production model cannot model secular multi-year ridership trends without periodic retraining.
- **No exogenous shock inputs:** The 11 model features (`season`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`) contain no signal for:
  - Major city events, concerts, marathons, or protests
  - Public transit strikes or Metro outages
  - Pandemics or public health restrictions
  - System-wide software/dock outages or extreme weather anomalies (e.g., Hurricane Sandy on `2012-10-30`, noted in `data/raw/Readme.txt`)

---

## 3. Spatial Aggregation (System-Wide vs. Per-Station)

- The target variable `cnt` is the **total system-wide hourly rental count** across all Capital Bikeshare stations combined.
- The model has **no station IDs, geospatial coordinates, dock capacities, or origin-destination flow features**.
- Therefore, BikeDemand AI cannot forecast individual station stock-outs, dock saturation, or neighborhood-level rebalancing routes; it provides macro hourly demand context only.

---

## 4. Rare Category Sparsity (`weathersit = 4`)

- In `data/raw/hour.csv` (`17,379` rows), severe weather category `weathersit = 4` (Heavy Rain + Ice Pallets + Thunderstorm + Mist, Snow + Fog) occurs **only 3 times** (`0.017%` of rows, with `cnt` values `23`, `36`, `164`).
- All 3 occurrences appear in the chronological training split (`models/reference_stats.json`), leaving **zero** test or validation samples for `weathersit = 4`.
- Model predictions under `weathersit = 4` rely on minimal empirical support and exhibit high uncertainty.

---

## 5. Stateless Free-Tier Monitoring Ephemerality

- By default (`configs/monitoring.yaml` and `src/monitoring.py`), `PredictionMonitor` maintains rolling telemetry in process memory (`deque(maxlen=1000)`) and appends structured JSON lines to local container storage (`logs/predictions.jsonl`).
- As explicitly disclosed in `src/monitoring.py` (`DEFAULT_STORAGE_NOTE`) and surfaced in `GET /metrics`:
  > *"In-memory and local JSONL metrics are ephemeral across stateless container restarts on free-tier hosting."*
- On Render Free Tier (`render.yaml`, `plan: free`), instance spin-downs during inactivity, container restarts, or new deployments wipe both in-memory counters and local `logs/predictions.jsonl` unless an external persistent disk or log-forwarding sink is attached.
- Furthermore, because `PredictionMonitor` evaluates drift over the in-memory `deque` populated during the current process lifetime, `drift_assessment.status` resets to `"INSUFFICIENT_DATA"` after every container restart until at least `min_samples_for_drift: 30` new predictions arrive.

---

## 6. Delayed Ground-Truth Evaluation Limitation

- At inference time (`POST /predict` and `POST /predict/batch`), actual rental counts (`cnt`) for that future or ongoing hour are unknown.
- Accordingly, `GET /metrics` explicitly reports:
  ```json
  "live_error_metrics": {
    "available": false,
    "note": "Ground-truth rental labels are not available at inference time; live MAE/RMSE requires delayed actuals."
  }
  ```
- Live online monitoring can therefore track **input feature drift (PSI and categorical shifts)**, **prediction output distribution**, **latency**, and **validation/inference error rates**, while true online accuracy (`MAE`, `RMSE`, `R²`) can only be computed retrospectively via `src.monitoring.evaluate_ground_truth_performance(y_true, y_pred)` once post-hour actuals are reconciled.

---

## 7. Direct API Unit-Scaling Responsibility

- The FastAPI schema (`app/schemas.py::PredictionInput`) defaults to `input_unit_mode="normalized"` expecting UCI `[0.0, 1.0]` values (`temp / 41.0`, `atemp / 50.0`, `hum / 100.0`, `windspeed / 67.0`).
- Although the dashboard (`app/static/`) and `input_unit_mode="metric"` perform deterministic conversion automatically, an external API client sending `input_unit_mode="normalized"` with mis-scaled values inside `[0.0, 1.0]` (for example dividing °C by `100` instead of `41`) will pass schema validation and receive biased predictions.
