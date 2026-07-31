# Student and Faculty Predictive Analytics

A complete synthetic-data machine-learning project for student and faculty analytics. It contains a 1-million-row, 288-column dataset, eight ready-to-use gradient-boosted tree models, a CLI, and a deploy-ready FastAPI service with optional bearer authentication.

> All data and predictions are synthetic demonstrations. They must not be used for real high-stakes academic decisions.

## Ready predictions

| Prediction | ML task | Status |
|---|---|---|
| GPA | Regression | Ready |
| Subject score | Regression | Experimental |
| Pass/fail risk | Classification | Experimental |
| Semester-failure risk | Classification | Supporting |
| Attendance risk | Classification | Recommended |
| Academic-probation risk | Classification | Recommended |
| Topic mastery | Regression | Recommended |
| Faculty class pass-rate forecast | Regression | Recommended |

The dataset supports all 15 planned analytics modules. See the [predictive-analysis guide](docs/PREDICTIVE_ANALYSIS_GUIDE.md) and the [project report](docs/PROJECT_REPORT.md).

## Quick start

Install Python 3.11 or newer, then run:

```powershell
git clone https://github.com/tharun77714/IDEAS.git
cd IDEAS
python -m pip install -r app\requirements.txt
python app\predict_cli.py --list-models
python app\predict_cli.py --model gpa_prediction --input-file app\examples\gpa_prediction.json
```

The trained `.joblib` files are included, so prediction users do not need to retrain anything.

## Start the FastAPI service

Open mode is convenient for a local demonstration:

```powershell
python app\api_server.py --host 127.0.0.1 --port 8000
```

Open these URLs:

- Health: <http://127.0.0.1:8000/health>
- Interactive Swagger UI: <http://127.0.0.1:8000/docs>
- OpenAPI specification: <http://127.0.0.1:8000/openapi.json>

Run a curl prediction from a second PowerShell window:

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  --data-binary "@app\examples\api_gpa_request.json"
```

## Optional bearer authentication

The authentication hook is disabled when `API_BEARER_TOKEN` is unset. Enable it before starting the API:

```powershell
$env:API_BEARER_TOKEN = "replace-with-a-long-random-secret"
$env:ALLOWED_ORIGINS = "http://localhost:3000"
python app\api_server.py --host 127.0.0.1 --port 8000
```

`/health` and `/docs` remain public. `/models` and `/predict` then require a bearer token:

```powershell
curl.exe http://127.0.0.1:8000/models `
  -H "Authorization: Bearer $env:API_BEARER_TOKEN"

curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Authorization: Bearer $env:API_BEARER_TOKEN" `
  -H "Content-Type: application/json" `
  --data-binary "@app\examples\api_gpa_request.json"
```

This token check is a deployment placeholder, not a complete student identity system. A production institution should replace or extend it with its real OAuth/JWT provider, roles, token rotation, audit logging, rate limits, and HTTPS termination.

## Deploy with Docker

Build and run the same API anywhere Docker is supported:

```powershell
docker build -t student-analytics-api .
docker run --rm -p 8000:8000 `
  -e API_BEARER_TOKEN="replace-with-a-long-random-secret" `
  -e ALLOWED_ORIGINS="https://your-frontend.example" `
  student-analytics-api
```

The included `Procfile` provides an alternative launch command for platforms that use a `PORT` environment variable.

## Repository layout

| Path | Contents |
|---|---|
| `app/` | FastAPI, CLI, training pipeline, examples, reports, and eight saved models |
| `tests/` | API health, prediction, and bearer-authentication checks |
| `data/full/` | 40 Git LFS partitions containing all 1,000,000 rows |
| `data/sample/` | 2,000-row CSV that opens easily in Excel |
| `data/metadata/` | Data dictionary, generation summary, and model-view definitions |
| `data/generate_student_analytics.py` | Reproducible synthetic-data generator |
| `docs/` | Project report and guides |
| `Dockerfile` | Portable API container |

## Full dataset

The full dataset is about 400 MB compressed and is stored in Git LFS. If the partition files appear as tiny text pointers, install [Git LFS](https://git-lfs.com/) and run:

```powershell
git lfs pull
```

The 40 partitions contain the complete million rows. Redundant 1.3 GB uncompressed and duplicate single-file copies are intentionally excluded.

## Optional retraining

```powershell
python app\train_high_accuracy.py --dataset data\full --output-dir app
```

Use a different output directory if you want to preserve the included trained models. Target columns and `cluster_id_reference` must never be used as prediction inputs.

## Test the API

```powershell
python -m pip install -r app\requirements-dev.txt
python -m pytest -q
```

Detailed metrics, feature importance, limitations, reproducibility steps, and conclusions are in the [submission report](docs/PROJECT_REPORT.md).
