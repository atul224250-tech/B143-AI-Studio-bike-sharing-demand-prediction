# Deployment, Packaging & CI/CD Guide

**System:** BikeDemand AI (`bike-sharing-demand-prediction`)  
**Live Render URL:** <https://bikedemand-ai-hzsy.onrender.com> (Blueprint ID `exs-dciinhflot8c73atu2h0`)  
**Repositories:** [GitHub (`main`)](https://github.com/atul224250-tech/B143-AI-Studio-bike-sharing-demand-prediction) · [GitLab (`main`, ID `90476401`)](https://gitlab.com/gisma-group6760851/B143-AI-Studio-bike-sharing-demand-prediction)  
**Configuration Files:** [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore), [`render.yaml`](../render.yaml), [`.gitlab-ci.yml`](../.gitlab-ci.yml), [`scripts/smoke_test.py`](../scripts/smoke_test.py), [`scripts/load_test.py`](../scripts/load_test.py)

---

## 1. Local API Execution & Verification

### 1.1 Starting the Service Locally

From the project root with the Python virtual environment active:

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

Environment variables (all have safe defaults in `app/main.py`):
- `MODEL_PATH` (default: `models/champion_model.joblib`)
- `METADATA_PATH` (default: `models/metadata.json`)
- `MONITORING_CONFIG_PATH` (default: `configs/monitoring.yaml`)
- `PORT` (used by container/cloud command; defaults to `8000` in `Dockerfile`, `10000` in `render.yaml`)

### 1.2 Local Smoke & Load Tests

- **In-process smoke check** (runs all 7 checks—`GET /health`, `GET /model-info`, `GET /`, `POST /predict`, `POST /predict/batch`, `GET /metrics`, and `POST /predict` invalid `422`—via FastAPI `TestClient`):
  ```powershell
  .\.venv\Scripts\python.exe scripts\smoke_test.py --in-process
  ```
- **Live HTTP smoke check** against a running server:
  ```powershell
  .\.venv\Scripts\python.exe scripts\smoke_test.py --base-url http://127.0.0.1:8000
  ```
- **Concurrent load/latency benchmark** (writes summary JSON to `reports/metrics/load_test_local.json` by default):
  ```powershell
  .\.venv\Scripts\python.exe scripts\load_test.py --base-url http://127.0.0.1:8000 --requests 100 --concurrency 5
  ```

---

## 2. Docker Packaging & Non-Root Runtime

### 2.1 Container Specification (`Dockerfile` & `.dockerignore`)

- **Base image:** `python:3.12-slim` (`ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8000`)
- **Runtime dependencies:** Installs `requirements.txt` only (omits dev/test/plotting packages).
- **Non-root security:** Creates system group/user `appuser`, sets ownership on `/app` (including `/app/logs`), and switches to `USER appuser` before runtime.
- **Included artefacts:** `app/`, `src/`, `configs/`, `models/champion_model.joblib`, `models/metadata.json`, `models/reference_stats.json`, `models/registry.json`, and `reports/figures/`.
- **Excluded via `.dockerignore`:** `.venv/`, `venv/`, `.git/`, `notebooks/`, `tests/`, `reports/*` (except `!reports/figures/`), `scripts/`, `*.md` (except `!models/metadata.json`), `.env*`, `logs/`, `tmp/`.
- **Healthcheck & Entrypoint:**
  - `HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3` querying `http://127.0.0.1:${PORT:-8000}/health`
  - `CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]`

### 2.2 Docker Build & Run Commands

*(Note: Docker requires `models/champion_model.joblib`, `models/metadata.json`, `models/reference_stats.json`, and `models/registry.json` to exist from a completed training run.)*

```bash
docker build -t bikedemand-ai:latest .
docker run --rm -p 8000:8000 --name bikedemand-ai bikedemand-ai:latest
```

To verify non-root UID inside the running container and run smoke checks against the container:

```bash
docker exec bikedemand-ai id -u
python scripts/smoke_test.py --base-url http://127.0.0.1:8000
```

> **Environment Note (Local vs. Cloud Docker Build Status):** `docker --version` was checked in this local Windows workspace and **Docker Engine is not installed locally** (`CommandNotFoundException`), so no local `docker build` or `docker run` was executed on Windows. However, the production `Dockerfile` (`python:3.12-slim`, non-root `appuser`, `pip install -r requirements.txt`, `uvicorn` on `0.0.0.0:10000`, `GET /health` `200 OK`) **was built and executed in Linux container infrastructure by Render** during live deployment (Blueprint `exs-dciinhflot8c73atu2h0`, commit `e3d3933`).

---

## 3. GitLab CI/CD Pipeline (`.gitlab-ci.yml`)

The pipeline defines **6 sequential stages** on `python:3.12-slim` (with `.venv` and pip caching keyed on `requirements-dev.txt`):

| Stage | Job(s) | Trigger / Rules | Actions & Quality Gates |
| :--- | :--- | :--- | :--- |
| `lint` | `lint` | All pipelines | Runs `ruff check src app tests scripts`. |
| `test` | `test` | All pipelines | Runs `pytest --cov=src --cov=app --cov-report=term-missing --junitxml=report.xml`; uploads JUnit report (30-day expiry). |
| `train_and_gate` | `train_and_gate` | All pipelines | Downloads `data/raw/hour.csv`, runs `scripts/run_pipeline.py --config configs/training.yaml --skip-plots`, asserts `models/champion_model.joblib` and `models/metadata.json` exist, and enforces `test R² >= 0.60`; publishes `models/` and `reports/metrics/` artefacts. |
| `train_and_gate` | `retrain` | `schedule` or `web` triggers | Downloads `data/raw/hour.csv` and runs `scripts/retrain.py --data data/raw/hour.csv --config configs/training.yaml`. |
| `package` | `package` | Default branch (`$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH`), needs `lint`, `test`, `train_and_gate` | Uses `docker:24` + `docker:24-dind`, logs into `$CI_REGISTRY`, ensures `reports/figures/` exists, builds and pushes `$CI_REGISTRY_IMAGE:$CI_COMMIT_SHORT_SHA` and `:latest`. |
| `deploy` | `deploy` | Default branch (auto if `$RENDER_DEPLOY_HOOK_URL` set; manual fallback with `allow_failure: true` otherwise) | Uses `curlimages/curl:8.10.1` to POST to `$RENDER_DEPLOY_HOOK_URL`. |
| `smoke_test` | `smoke_test` | Default branch when `$DEPLOYED_BASE_URL` is set (`allow_failure: false`) | Runs `python scripts/smoke_test.py --base-url "$DEPLOYED_BASE_URL"`. |

### Required Protected & Masked GitLab CI/CD Variables

Configure the following variables in GitLab (**Settings → CI/CD → Variables**), marking secrets as **Masked** and **Protected** (scoped to the protected default branch):
- `$RENDER_DEPLOY_HOOK_URL` (**Protected + Masked**): Render service deploy hook URL triggered by the `deploy` job.
- `$DEPLOYED_BASE_URL` (**Protected**): Public HTTPS base URL of the deployed Render service (e.g., `https://<service>.onrender.com`) targeted by `smoke_test`.
- Built-in registry credentials (`$CI_REGISTRY_USER`, `$CI_REGISTRY_PASSWORD`, `$CI_REGISTRY`, `$CI_REGISTRY_IMAGE`) are provided automatically by GitLab Container Registry.

### Repository Sync & GitLab SaaS Runner Status

- **GitHub Repository:** <https://github.com/atul224250-tech/B143-AI-Studio-bike-sharing-demand-prediction> (source of live Render deployment at `main` commit `e3d3933`)
- **GitLab Repository:** <https://gitlab.com/gisma-group6760851/B143-AI-Studio-bike-sharing-demand-prediction> (Project ID `90476401`, branch `main` synced)
- **GitLab CI/CD Runner Execution:** `.gitlab-ci.yml` was validated locally, while triggering GitLab.com SaaS shared runners via API returned `Identity verification is required in order to run CI jobs`. Accordingly, GitLab CI/CD jobs were **not** executed on GitLab SaaS shared runners and remain transparently documented as blocked by GitLab account identity verification.

---

## 4. Render Blueprint Deployment (`render.yaml`) & Live Cloud Service

`render.yaml` declares a Render Blueprint web service:
- **Service name / Blueprint ID:** `bikedemand-ai` / `exs-dciinhflot8c73atu2h0`
- **Public URL:** <https://bikedemand-ai-hzsy.onrender.com>
- **Region, runtime & source:** Oregon region, `type: web`, `runtime: docker`, `dockerfilePath: ./Dockerfile`, deployed from GitHub `main` at commit `e3d3933` (deploy duration `1m 27s`)
- **Plan & resources:** `plan: free` — Render Free Tier web services run with **512 MB RAM** and shared CPU (0.1 CPU) and **spin down after inactivity**, causing cold-start latency on the first request after idle periods.
- **Startup, health check & auto-deploy:** `healthCheckPath: /health`, `autoDeploy: true`, Uvicorn serving on `0.0.0.0:10000`, startup log `"Model predictor loaded successfully."` (`v1.0.0`), `GET /health` `200 OK`
- **Environment variables:**
  - `PORT=10000` (overrides the `Dockerfile` default `8000`)
  - `MODEL_PATH=models/champion_model.joblib`
  - `METADATA_PATH=models/metadata.json`
  - `MONITORING_CONFIG_PATH=configs/monitoring.yaml`
- **Ephemeral filesystem caveat:** Render Free Tier instances have no persistent disk attached by default; `logs/predictions.jsonl` and in-memory telemetry reset on container spin-down, restart, or redeployment.

---

## 5. Verification Status: Local, Docker/CI & Live Cloud

| Verification Layer | Current Status | Observed Results & Notes |
| :--- | :--- | :--- |
| **Static Config & Script Inspection** | **VERIFIED** | `Dockerfile`, `.dockerignore`, `render.yaml`, `.gitlab-ci.yml`, `scripts/smoke_test.py`, and `scripts/load_test.py` validated locally. |
| **Local Python / API / Training / Load Test** | **VERIFIED** | `85/85` `pytest`, `ruff` 0 errors, `7/7` local smoke checks, and local load test (`100/100`, `31.261 req/s`, client `p95 = 223.115 ms` in `reports/metrics/load_test_local.json`). |
| **Docker Image Build & Container Execution** | **BUILT & RUN ON RENDER (Not Run Locally)** | Local Windows host lacks Docker Engine (`CommandNotFoundException`), **but** Render built `Dockerfile` (`python:3.12-slim`, non-root `appuser`, `pip install -r requirements.txt`) and ran Uvicorn on `0.0.0.0:10000` (`"Model predictor loaded successfully."` `v1.0.0`, `GET /health` `200 OK`). |
| **GitHub & GitLab Repository Sync** | **VERIFIED (GitLab SaaS CI Blocked)** | GitHub (`main` `e3d3933`) and GitLab (Project ID `90476401`, `main` synced) are live. Triggering GitLab.com SaaS shared runners via API returned `Identity verification is required in order to run CI jobs`; CI jobs were **not** executed on GitLab SaaS. |
| **Render Public Cloud Deployment & Smoke Test** | **EXECUTED & VERIFIED** | <https://bikedemand-ai-hzsy.onrender.com> (`exs-dciinhflot8c73atu2h0`, Oregon, Free plan, `1m 27s` deploy): `python scripts/smoke_test.py --base-url https://bikedemand-ai-hzsy.onrender.com` passed **`7/7` checks** (`GET /health` `200`, `GET /model-info` `200`, `GET /` `200` `24,369` bytes, `POST /predict` `200` `602`, `POST /predict/batch` `200` `[602, 15]`, `GET /metrics` `200`, invalid `POST /predict` `422`). |
| **Cloud Modest Load Test (`load_test_cloud.json`)** | **EXECUTED & VERIFIED** | `python scripts/load_test.py --base-url https://bikedemand-ai-hzsy.onrender.com --requests 30 --concurrency 3`: **`30/30` successful** (`100.00%`, `0.00%` error rate), `5.03 req/s` (`5.026 req/s`), client latency `min=302.97 ms`, `mean=584.79 ms`, `median=411.70 ms`, `p95=1145.70 ms`, `max=1225.15 ms`. |
| **Cloud Browser Verification (Playwright)** | **EXECUTED & VERIFIED** | Verified `/` (`Healthy · v1.0.0`, `Sunny Weekend Afternoon` -> `439 bikes / hour` / `439.08`) and `/docs` on `https://bikedemand-ai-hzsy.onrender.com`; saved [`reports/evidence/cloud_dashboard_prediction.png`](evidence/cloud_dashboard_prediction.png), [`reports/evidence/cloud_swagger_docs.png`](evidence/cloud_swagger_docs.png), and [`reports/evidence/cloud_api_evidence.json`](evidence/cloud_api_evidence.json). |
