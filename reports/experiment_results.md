# Experiment Results & Model Evaluation Report

**System:** BikeDemand AI (`bike-sharing-demand-prediction`)  
**Champion Artefact:** `models/champion_model.joblib` (`HistGradientBoostingRegressor`, version `v1.0.0`)  
**Dataset:** `data/raw/hour.csv` (`17,379` rows, `17` columns, `2011-01-01` to `2012-12-31`, SHA-256 `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`)  
**Observed Sources:** [`models/metadata.json`](../models/metadata.json), [`reports/metrics/candidate_comparison.csv`](metrics/candidate_comparison.csv), [`reports/metrics/year_ablation.json`](metrics/year_ablation.json), [`reports/metrics/final_test_metrics.json`](metrics/final_test_metrics.json), [`reports/metrics/error_analysis.json`](metrics/error_analysis.json), [`reports/metrics/retraining_experiment.json`](metrics/retraining_experiment.json), [`reports/metrics/monitoring_drift_experiment.json`](metrics/monitoring_drift_experiment.json), [`reports/metrics/shadow_experiment.json`](metrics/shadow_experiment.json)

---

## 1. Chronological Split Summary

To prevent temporal data leakage, the raw dataset (`17,379` hourly observations across `731` unique days) was sorted deterministically by `("dteday", "hr")` and partitioned chronologically at `70% / 15% / 15%` into [`data/processed/train.csv`](../data/processed/train.csv), [`data/processed/validation.csv`](../data/processed/validation.csv), and [`data/processed/test.csv`](../data/processed/test.csv). All preprocessing statistics (`models/reference_stats.json`), feature transformers (`BikeFeatureEngineer` + `ColumnTransformer`), and `TimeSeriesSplit(n_splits=5)` cross-validation grids were fit strictly on the training split.

| Partition | Row Count | Share | Exact Date Span (`date_min` .. `date_max`) | Role in Lifecycle |
| :--- | ---: | ---: | :--- | :--- |
| **Train** | `12,165` | `70.00%` | `2011-01-01` to `2012-05-27` | Pipeline fitting, `TimeSeriesSplit(n_splits=5)` grid search, baseline reference stats |
| **Validation** | `2,606` | `15.00%` | `2012-05-27` to `2012-09-12` | Candidate ranking, champion selection (min `val_rmse`), and `yr` feature ablation |
| **Held-Out Test** | `2,608` | `15.01%` | `2012-09-12` to `2012-12-31` | Single final out-of-time evaluation, slice error analysis, and offline shadow replay |
| **Total** | `17,379` | `100.00%` | `2011-01-01` to `2012-12-31` | Immutable UCI Capital Bikeshare hourly dataset |

*Note on boundary dates:* Both `2012-05-27` and `2012-09-12` appear as boundary dates across adjacent splits because the 70/15/15 index cut falls mid-day across sequential hourly rows sorted by `("dteday", "hr")` without any cross-split row duplication. Leakage columns (`casual`, `registered`) and non-predictive/excluded columns (`instant`, `dteday`, `yr`) are excluded from all production feature matrices, leaving 11 canonical input features (`season`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`).

---

## 2. Candidate Model Comparison & Selection Rationale

Four regression model families were tuned using `TimeSeriesSplit(n_splits=5)` (`random_seed: 42`, scoring `neg_root_mean_squared_error`) inside identical `sklearn.pipeline.Pipeline` wrappers (`BikeFeatureEngineer` + `ColumnTransformer`) and evaluated on the `2,606`-row chronological validation set.

### 2.1 Candidate Comparison Table

Observed from [`reports/metrics/candidate_comparison.csv`](metrics/candidate_comparison.csv) and [`reports/metrics/candidate_comparison.json`](metrics/candidate_comparison.json):

| Model (`model_name`) | CV RMSE | Train MAE | Train RMSE | Train R² | Train WAPE | Val MAE | Val RMSE | Val R² | Val WAPE | Training Time (s) | Artefact Size (bytes) | Tuned Hyperparameters (`best_params`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`hist_gradient_boosting`** | **85.3345** | 21.3184 | 33.1434 | 0.9528 | 0.1333 | 93.1846 | **125.5273** | **0.6838** | 0.3317 | 353.5004 | **452,306** | `{"learning_rate": 0.1, "max_iter": 300, "max_leaf_nodes": 31, "min_samples_leaf": 20}` |
| `random_forest` | 87.8192 | 15.9740 | 26.0108 | 0.9709 | 0.0999 | **92.6886** | 125.7440 | 0.6827 | **0.3299** | 76.0647 | 16,590,668 | `{"max_depth": 18, "min_samples_leaf": 2, "n_estimators": 150}` |
| `ridge` | 128.1331 | 78.1922 | 111.0647 | 0.4701 | 0.4889 | 128.3851 | 190.6857 | 0.2703 | 0.4570 | 0.6534 | 2,418 | `{"alpha": 10.0}` |
| `dummy_median` | 175.8145 | 115.6329 | 157.9688 | -0.0720 | 0.7230 | 209.3454 | 275.7931 | -0.5263 | 0.7451 | 0.3339 | 2,110 | `{"strategy": "median"}` |

### 2.2 Champion Selection Rationale (`HistGradientBoostingRegressor v1.0.0`)

`hist_gradient_boosting` (`HistGradientBoostingRegressor`, version `v1.0.0`) was selected as the production champion for four converging technical reasons:

1. **Primary Selection Criterion (Lowest Validation & CV RMSE):** It achieved the best time-series cross-validation RMSE (`85.3345` vs. `87.8192` for Random Forest) and the best validation RMSE (`125.5273` vs. `125.7440` for Random Forest) and highest validation $R^2$ (`0.6838` vs. `0.6827`). Both tree ensembles dramatically outperformed linear `ridge` (`190.6857` RMSE, $R^2 = 0.2703$) and the `dummy_median` baseline (`275.7931` RMSE, $R^2 = -0.5263$), confirming strongly non-linear hour-by-workingday-by-weather demand interactions.
2. **36.7× Smaller Serialized Artefact Size:** `HistGradientBoostingRegressor` serializes to **`452,306` bytes (~0.45 MB)** (`models/champion_model.joblib`), compared to **`16,590,668` bytes (16.59 MB)** for `random_forest` (`max_depth=18, n_estimators=150`). A compact 452 KB artefact lowers container image size, speeds up cold starts on Render Free Tier (512 MB RAM), and avoids memory pressure during model loading and concurrent FastAPI serving.
3. **Lower Overfitting Gap:** `random_forest` fits the training slice tighter (`train_rmse = 26.01`, `train_r2 = 0.9709`) yet generalizes slightly worse on `val_rmse` (`125.74`), whereas `hist_gradient_boosting` retains slightly stronger regularization (`min_samples_leaf=20`, `max_leaf_nodes=31`).
4. **Acceptable One-Time Training Cost:** Although `GridSearchCV` across 16 parameter combinations × 5 folds took `353.50 s` offline, inference runs in milliseconds and does not impact online serving latency.

---

## 3. `yr` Feature Ablation Analysis

Observed from [`reports/metrics/year_ablation.json`](metrics/year_ablation.json):

| Configuration (`hist_gradient_boosting`) | Val MAE | Val RMSE | Val R² | Val WAPE | Production Policy |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`without_year` (Production Champion)** | `93.1846` | `125.5273` | `0.6838` | `0.3317` | **`exclude_yr`** |
| **`with_year` (Offline Ablation Only)** | `45.5151` | `68.6725` | `0.9054` | `0.1620` | Excluded from inference |
| **Delta (`with_year - without_year`)** | `-47.6695` | **`-56.8548`** | **`+0.2216`** | `-0.1697` | — |

### Why `yr` Causes a Large Metric Shift—and Why It Must Remain Excluded in Production

- **Underlying ~63.2% Year-over-Year Growth:** Between 2011 (`yr=0`, `8,645` rows, mean `143.79` rentals/hr) and 2012 (`yr=1`, `8,734` rows, mean `234.67` rentals/hr), Capital Bikeshare experienced roughly 60%+ system-wide ridership growth (exact mean increase: `+63.2%`).
- **Why `with_year` jumps to `R² = 0.9054`:** Because the training set spans `2011-01-01` to `2012-05-27` (`71.1%` 2011 rows, `28.9%` 2012 rows) while the validation set spans `2012-05-27` to `2012-09-12` (`100%` 2012 rows), providing `yr=1` lets the tree branch directly onto the higher 2012 baseline, slashing validation RMSE by `56.85` rentals/hr (`125.53 -> 68.67`) and boosting $R^2$ by `+0.2216`.
- **Why `yr` is excluded (`production_policy: exclude_yr`):** In the UCI schema, `yr` is a **binary 2011/2012 indicator (`0` or `1`)**, not a continuous calendar year or secular growth model. Including `yr` in production inference would force any future deployment (e.g., 2013, 2024, 2026) either to hard-code `yr=1` (freezing predictions at 2012 levels) or to feed out-of-range values that tree splits cannot extrapolate. Excluding `yr` keeps the production API grounded in transferable calendar and meteorological relationships while transparently exposing the resulting baseline offset in offline evaluation.

---

## 4. Held-Out Test Evaluation & Non-Negative Clipping

Once `HistGradientBoostingRegressor (v1.0.0)` was finalized on the validation split, it was evaluated **once** on the untouched chronological test set (`2,608` rows, `2012-09-12` to `2012-12-31`). Observed from [`reports/metrics/final_test_metrics.json`](metrics/final_test_metrics.json):

| Split | MAE | RMSE | R² | WAPE |
| :--- | ---: | ---: | ---: | ---: |
| **Train** (`12,165` rows) | `21.3184` | `33.1434` | `0.9528` | `13.33%` (`0.1333`) |
| **Validation** (`2,606` rows) | `93.1846` | `125.5273` | `0.6838` | `33.17%` (`0.3317`) |
| **Held-Out Test** (`2,608` rows) | **`89.2901`** | **`126.6987`** | **`0.6531`** | **`37.87%`** (`0.3787`) |

- **Non-Negative Clipping Guarantee:** Both offline metric computation (`src/evaluate.py::compute_regression_metrics` and `compute_error_analysis`) and online inference (`src/predict.py::ModelPredictor` and `app/main.py::_extract_prediction_values`) apply `max(0.0, y_pred)` clipping before computing metrics or returning `predicted_rentals` / `raw_prediction`. Consequently, physically impossible negative bike rental forecasts can never be emitted.
- **Generalization Stability:** Held-out test RMSE (`126.70`) closely tracks validation RMSE (`125.53`), and held-out test $R^2$ (`0.6531`) exceeds the CI/CD and retraining promotion floor (`min_r2_threshold = 0.60`), while test MAE (`89.29`) is slightly lower than validation MAE (`93.18`) due to cooler late-autumn/winter temperatures in Nov–Dec 2012.

---

## 5. Slice Error Analysis (Hour, Season, Weather)

Observed from [`reports/metrics/error_analysis.json`](metrics/error_analysis.json), where `mean_bias = mean(predicted - actual)` on the `2,608`-row held-out test set:

### 5.1 Systematic Negative Bias Explained by `yr` Exclusion

Across **every single hour (`0..23`)**, **every observed season (`1, 3, 4`)**, and **every observed weather category (`1, 2, 3`)** in the test set, `mean_bias` is strictly negative. This is the direct, expected consequence of excluding `yr`: the training split (`2011-01-01..2012-05-27`) is dominated by lower-volume 2011 ridership, whereas the test split (`2012-09-12..2012-12-31`) consists entirely of late-2012 observations (~63.2% higher baseline volume). Consequently, the model captures hourly and weather shape accurately (`R² = 0.6531`) while systematically under-predicting absolute volume in late 2012.

### 5.2 Key Hour (`hr`), Season, and Weather (`weathersit`) Slices

| Dimension | Slice Key | Count (`test`) | MAE | RMSE | Mean Bias (`pred - actual`) | Operational Observation |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Hour (`hr`)** | `4` (04:00 AM, lowest volume) | `107` | `3.7546` | `4.7223` | `-0.4632` | Near-zero error and bias during overnight trough |
| **Hour (`hr`)** | `3` (03:00 AM) | `105` | `7.0996` | `11.1185` | `-3.4618` | Minimal overnight variance |
| **Hour (`hr`)** | `8` (08:00 AM morning rush) | `108` | `204.3137` | `240.8743` | **`-184.7295`** | Large commuter peak under-prediction due to 2011→2012 growth |
| **Hour (`hr`)** | `17` (05:00 PM evening rush) | `110` | **`213.7342`** | **`241.0780`** | **`-206.3663`** | Highest absolute MAE, RMSE, and negative bias across all hours |
| **Hour (`hr`)** | `18` (06:00 PM evening rush) | `110` | `189.8869` | `216.0658` | `-176.9156` | Second-largest evening peak under-prediction |
| **Hour (`hr`)** | `12` (Noon) | `108` | `126.1672` | `147.2746` | `-123.1839` | Midday error scales proportionally with midday volume |
| **Season** | `1` (Spring / late Dec) | `262` | `33.5776` | `52.5510` | `-16.8035` | Lower winter-solstice demand (`2012-12-21..2012-12-31` & early-season days) |
| **Season** | `3` (Fall — mid/late Sep) | `248` | `115.2149` | `153.2390` | `-113.6681` | Warm late-summer/early-fall 2012 peak volume |
| **Season** | `4` (Winter — Oct–Dec) | `2,098` | `93.1830` | `129.7463` | `-88.3649` | Majority of chronological test slice (`80.4%` of test rows) |
| **Weather** | `1` (Clear / Few Clouds) | `1,560` | `94.9090` | `132.4402` | `-90.4560` | Highest demand regime -> largest absolute error |
| **Weather** | `2` (Mist / Cloudy) | `862` | `84.1705` | `120.7455` | `-79.0477` | Moderate demand and error |
| **Weather** | `3` (Light Rain / Snow) | `186` | `65.8897` | `101.9837` | `-46.9425` | Lower ridership under precipitation compresses absolute error |

*Missing slice keys:* `season = 2` (Summer) and `weathersit = 4` (Heavy Rain/Ice) have `0` rows in the chronological test span (`2012-09-12` to `2012-12-31`) and therefore do not appear in `error_analysis.json`.

---

## 6. Evaluation & Diagnostic Visualisations (`reports/figures/`)

The pipeline generated 13 figures at 180 DPI in [`reports/figures/`](figures/):

- **Evaluation Figures (`10`–`13`):**
  - [`10_actual_vs_predicted.png`](figures/10_actual_vs_predicted.png): Scatter plot of actual vs. predicted rentals against the $y = x$ diagonal (`RMSE = 126.70`, $R^2 = 0.653$) plus a 7-day chronological test window (`168` hours) tracking bimodal diurnal peaks.
  - [`11_residual_distribution.png`](figures/11_residual_distribution.png): Residual (`predicted - actual`) histogram and residual-vs-predicted diagnostic, visually confirming the negative bias tail at high demand.
  - [`12_feature_importance.png`](figures/12_feature_importance.png): Test-set permutation importance (`scoring="neg_root_mean_squared_error"`, `n_repeats=5`, `random_state=42`), quantifying `hr` as the dominant predictive driver followed by `temp`/`atemp`, `workingday`, `weathersit`, `hum`, and calendar features.
  - [`13_error_by_hour_season_weather.png`](figures/13_error_by_hour_season_weather.png): Multi-panel MAE/RMSE and mean bias breakdown across `hr` (`0..23`), `season`, and `weathersit`.
- **Exploratory Data Analysis Figures (`01`–`09`):** [`01_target_distribution.png`](figures/01_target_distribution.png), [`02_hourly_demand.png`](figures/02_hourly_demand.png), [`03_monthly_demand.png`](figures/03_monthly_demand.png), [`04_seasonal_demand.png`](figures/04_seasonal_demand.png), [`05_weather_demand.png`](figures/05_weather_demand.png), [`06_workingday_comparison.png`](figures/06_workingday_comparison.png), [`07_temp_vs_demand.png`](figures/07_temp_vs_demand.png), [`08_correlation_heatmap.png`](figures/08_correlation_heatmap.png), and [`09_demand_over_time.png`](figures/09_demand_over_time.png).

---

## 7. Simulated Retraining, Promotion Gate & Rollback Experiment

Observed from [`reports/metrics/retraining_experiment.json`](metrics/retraining_experiment.json) (executed via `scripts/retrain.py --simulate-updated-split` at `2026-12-18T12:20:11.048191+00:00`):

> **Simulation Notice:** As explicitly recorded in the artefact disclaimer, this is a **simulated historical-data experiment** (`mode: simulated_historical_data_experiment`) using 2011–2012 UCI partitions in an **isolated temporary registry**; production `models/` and the held-out test set (`2,608` rows) were left untouched. All scenarios were evaluated on the fixed `2,606`-row validation slice (`2012-05-27` to `2012-09-12`).

| Scenario | Candidate Version | Model Type & Training Data | Val MAE | Val RMSE | Val R² | Val WAPE | Gate Decision & Outcome |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **1. Baseline Incumbent** | `v1.0.0` | `hist_gradient_boosting` (`8,645` rows, `2011-01-01..2011-12-31`) | `94.6637` | `126.8637` | `0.6770` | `0.3369` | Initial active champion in isolated registry |
| **2. Expanding-Window Retrain** | `v1.0.1` | `hist_gradient_boosting` (`12,165` rows, `2011-01-01..2012-05-27`) | `93.1846` | `125.5273` | `0.6838` | `0.3317` | **PROMOTED (`true`):** RMSE improved by `1.3364` (`>= 0.0000`) with `R2 = 0.6838 >= 0.6000` |
| **3. Degraded Candidate** | `v1.0.2` | `dummy_median_degraded_candidate` | `209.3454` | `275.7931` | `-0.5263` | `0.7451` | **REJECTED (`false`):** `R2 (-0.5263) < 0.6000`; active version preserved at `v1.0.1` |
| **4. Rollback Verification** | `v1.0.0` (target) | `rollback_to_version("v1.0.0")` | — | — | — | — | **VERIFIED:** `active_version_after_rollback = "v1.0.0"`, `restored_metadata_version = "v1.0.0"` |

---

## 8. Simulated Drift Detection & Offline Shadow Experiment

Observed from [`reports/metrics/monitoring_drift_experiment.json`](metrics/monitoring_drift_experiment.json) and [`reports/metrics/shadow_experiment.json`](metrics/shadow_experiment.json) (executed via `scripts/run_monitoring_experiment.py`):

> **Offline Simulation Notice:** Both experiments are **offline simulations** run against chronological `data/processed/test.csv` (and a synthetically perturbed weather batch), **not** live production user or A/B traffic.

### 8.1 Offline Drift Detection Simulation (`monitoring_drift_experiment.json`)

Thresholds from `configs/monitoring.yaml`: `psi_warning = 0.10`, `psi_alert = 0.25`, `cat_proportion_diff_alert = 0.15`, `min_samples_for_drift = 30`, sample size `200` rows.

| Feature | Type | Natural Test Slice (`head(200)`) Metric & Status | Intentionally Shifted Slice (`+0.35 temp/atemp`, `+0.25 hum`, `weathersit=3`) Metric & Status |
| :--- | :--- | :--- | :--- |
| `temp` | Numerical (PSI) | `5.076412` (**`ALERT`**) | `12.089472` (**`ALERT`**) |
| `atemp` | Numerical (PSI) | `5.226615` (**`ALERT`**) | `12.040856` (**`ALERT`**) |
| `hum` | Numerical (PSI) | `0.206869` (**`WARNING`**) | `5.226212` (**`ALERT`**) |
| `windspeed` | Numerical (PSI) | `0.109759` (**`WARNING`**) | `0.109759` (**`WARNING`**) |
| `hr` | Numerical (PSI) | `0.002752` (`OK`) | `0.002752` (`OK`) |
| `season` | Categorical ($\Delta_{\max}$) | `0.815865` (**`ALERT`**, 100% `season=3`) | `0.815865` (**`ALERT`**, 100% `season=3`) |
| `weathersit` | Categorical ($\Delta_{\max}$) | `0.057554` (`OK`) | `0.911221` (**`ALERT`**, 100% `weathersit=3`) |
| `workingday` | Categorical ($\Delta_{\max}$) | `0.075413` (`OK`) | `0.075413` (`OK`) |
| `holiday` | Categorical ($\Delta_{\max}$) | `0.027374` (`OK`) | `0.027374` (`OK`) |
| **Overall Status** | — | **`ALERT`** (`drift_detected = true`) | **`ALERT`** (`drift_detected = true`) |

*Interpretation:* Even the unperturbed `natural_test_slice` triggers `ALERT` because its 200 rows fall entirely in warm mid-September (`season = 3`, `100%` vs. `18.41%` in training), causing large seasonal temperature and season-proportion shifts relative to the 17-month training baseline. The synthetically shifted batch cleanly amplifies `temp`/`atemp`/`hum` PSI and flips `weathersit` from `OK` (`0.0576`) to `ALERT` (`0.9112`).

### 8.2 Offline Shadow Champion-Challenger Replay (`shadow_experiment.json`)

Evaluated offline across all `2,608` rows of `data/processed/test.csv`:

| Role | Model | Hyperparameters | Test MAE | Test RMSE | Test R² | Test WAPE |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Champion** | `hist_gradient_boosting` (`v1.0.0`) | `lr=0.1, max_iter=300, max_leaf_nodes=31, min_samples_leaf=20` | **89.2901** | **126.6987** | **0.6531** | **0.3787** |
| **Shadow Challenger** | `random_forest_shadow` | `n_estimators=100, max_depth=16, min_samples_leaf=3` | 90.8095 | 130.0154 | 0.6347 | 0.3851 |

- **Prediction Disagreement:** `mean_abs_diff_rentals = 14.9562`, `median_abs_diff_rentals = 9.5448`, `p95_abs_diff_rentals = 46.8686`, and `correlation = 0.986797`.
- **Conclusion:** The champion `hist_gradient_boosting` outperforms the shadow Random Forest challenger across every metric (`-3.32` RMSE, `+0.0184` $R^2$) while maintaining `0.9868` prediction correlation.
