# Deployment, Packaging & CI/CD Guide

**System:** BikeDemand AI (`bike-sharing-demand-prediction`)  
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

> **Environment Note (Local Docker Availability):** `docker --version` was checked in this Windows workspace and **Docker is not installed** (`CommandNotFoundException`). Accordingly, `Dockerfile` and `.dockerignore` were inspected statically, and no local `docker build` or `docker run` execution was performed in this environment.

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

---

## 4. Render Blueprint Deployment (`render.yaml`)

`render.yaml` declares a Render Blueprint web service:
- **Service name / runtime:** `bikedemand-ai`, `type: web`, `runtime: docker`, `dockerfilePath: ./Dockerfile`
- **Plan & resources:** `plan: free` — Render Free Tier web services run with **512 MB RAM** and shared CPU (0.1 CPU) and **spin down after inactivity**, causing cold-start latency on the first request after idle periods.
- **Health check & auto-deploy:** `healthCheckPath: /health`, `autoDeploy: true`
- **Environment variables:**
  - `PORT=10000` (overrides the `Dockerfile` default `8000`)
  - `MODEL_PATH=models/champion_model.joblib`
  - `METADATA_PATH=models/metadata.json`
  - `MONITORING_CONFIG_PATH=configs/monitoring.yaml`
- **Ephemeral filesystem caveat:** Render Free Tier instances have no persistent disk attached by default; `logs/predictions.jsonl` and in-memory telemetry reset on container spin-down, restart, or redeployment.

---

## 5. Verification Status: Local vs. Pending Cloud Verification

| Verification Layer | Status in Current Environment | Notes |
| :--- | :--- | :--- |
| **Static Config & Script Inspection** | Inspected | `Dockerfile`, `.dockerignore`, `render.yaml`, `.gitlab-ci.yml`, `scripts/smoke_test.py`, and `scripts/load_test.py` reviewed directly. |
| **Local Python / API / Training Verification** | Environment-ready (`.venv` present; see pipeline & test reports) | Note that `models/champion_model.joblib` and `models/metadata.json` must be generated by `scripts/run_pipeline.py` prior to running the API or building the Docker image. |
| **Local Docker Build & Container Run** | **Not Executed (Docker Not Installed)** | `docker --version` failed (`CommandNotFoundException`); must be executed in an environment with Docker Engine or via GitLab `docker:24-dind`. |
| **Cloud Deployment (Render) & Live `smoke_test.py`** | **Pending Cloud Deployment** | Requires pushing to GitLab default branch with `$RENDER_DEPLOY_HOOK_URL` and `$DEPLOYED_BASE_URL` configured, or importing `render.yaml` into Render. |
