# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Service Commands

Start each process separately (all require `INTELLIGENCE_PATH` env var pointing to a directory):

```bash
python setup_service.py web [--port PORT]       # FastAPI + NiceGUI webserver (default port 80)
python setup_service.py worker                  # Celery worker
python setup_service.py scheduler               # Celery Beat scheduler
```

**Docker (local dev):**
```bash
GITHUB_TOKEN=<token> docker compose -f docker-compose-local.yaml up --build
```
Webserver maps to `localhost:8080`. Requires `project_data/` directory for `INTELLIGENCE_PATH`.

## Running Tests

```bash
pytest automl/tests/                        # All AutoML tests
pytest features/tests/                      # Feature pipeline tests
pytest automl/tests/test_2_pipeline.py      # Single test file
pytest automl/tests/test_2_pipeline.py::TestClass::test_method  # Single test
```

## Linting & Formatting

Pre-commit hooks enforce: `black`, `ruff` (auto-fix), `pylint` (rcfile: `pylint.rc`), `bandit`. Run manually:

```bash
uv run black .
uv run ruff check --fix .
uv run pylint --rcfile=pylint.rc <file>
pre-commit run --all-files
```

**Copyright header** is required on every Python file — enforced by `insert-license` hook using `copyright.txt` as template. Pre-commit will add it automatically on commit.

**Protected branches:** commits to `master`, `dit`, `sit` are blocked by pre-commit hook.

## Architecture Overview

### Three-Process Model
- **Webserver:** FastAPI + NiceGUI (admin console). Entry: `webserver.py` → `api_routes.py` mounts all routers, `admin/console.py` sets up NiceGUI pages.
- **Worker:** Celery with solo pool (Windows) or threads pool (Linux). Long-running ML tasks (36h timeout for training).
- **Scheduler:** Celery Beat for periodic model monitoring tasks.

All three share the same MSSQL database (result backend) and RabbitMQ broker.

### API Structure (`api_routes.py`)
| Prefix | Router | Module |
|--------|--------|--------|
| `/api/auth` | `auth_router` | JWT token issue & refresh |
| `/api/automl` | `automl_router` | Model training, prediction, explainability |
| `/api/features` | `feature_router` | Anomaly feature execution |
| `/api` | `butler_router` | Task status (`/api/task`), health check |

All endpoints require JWT Bearer token. Module, Submodule, clientId, projectId are passed as HTTP headers.

### AutoML Pipeline (`automl/training_pipeline.py`)
sklearn `Pipeline` with these steps in order:
1. `PreProcess` — cleaning, imputation, rare label handling, cardinality reduction
2. `DatetimeEncoder` / `TextEncoder` — feature decomposition from datetime/text columns
3. `FeatureBuilder` — automated feature engineering
4. `FeatureSelection` — mutual information-based selection
5. `BinaryRiskClassifier` — LightGBM/XGBoost with Optuna hyperparameter tuning

Model persistence is handled by `model_tracker.py` (JSON + pickle, no MLflow). SHAP explainability in `explainer.py`.

### Feature Detection Registry (`features/feature_mapping_registry.py`)
`FEATURE_REGISTRY` dict: `{module → submodule → pattern_id → FeatureClass}`

Features inherit from `BaseFeature` (from `intelligence_base`). To add a new feature:
1. Create class in `features/p2p/` or `features/te/`
2. Register it in `FEATURE_REGISTRY`

Current domains: **P2P** (14 features: invoice/payment/PO anomalies) and **T&E** (5 features: expense anomalies).

### Key Dependencies
- `intelligence_base` (private: `github.com/covasant/KonaAI-ML_Base`, branch: `sesha`) — provides `GlobalSettings`, `BaseFeature`, `BaseSubmodule`, Celery app, DB access, `Status` logger, `EmailNotification`, `TaskQueue`
- Installed via `uv` with `GITHUB_TOKEN` for authentication

### Data Flow
1. Client sends request with JWT + headers (module, submodule, clientId, projectId)
2. API endpoint queues Celery task (`tasks.py` in `automl/` or `features/`)
3. Worker executes task, stores result in MSSQL via `TaskQueue`
4. Client polls `/api/task` with `taskId` header to get status/result

### Admin Console (`admin/`)
NiceGUI web UI with 17 pages for managing: instances, DB/broker config, JWT certs, global settings, logs, task management, backup/restore, health checks.

### Environment
- Python 3.12, managed with `uv`
- `INTELLIGENCE_PATH` — required env var, path to `project_data/` directory
- `SERVICE_NAME` — set automatically by `setup_service.py`
- `GITHUB_TOKEN` — required at build time for `intelligence_base` installation
