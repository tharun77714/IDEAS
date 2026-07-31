# High-Accuracy Synthetic Student and Faculty Analytics

The saved models are exposed through FastAPI with automatic documentation at `/docs`. Optional bearer-token protection is enabled by setting `API_BEARER_TOKEN`; see the repository root README for deployment instructions.

## Project objective

Use a large synthetic education dataset to generate accurate, explainable insights and predictions for students and faculty. Saved models are loaded through a command-line interface or a curl-compatible HTTP API that answers a user query.

These results demonstrate recovery of relationships intentionally embedded in synthetic data. They are not claims about real students and must not be used for high-stakes academic decisions.

## Models and algorithms

Regression forecasts use `HistGradientBoostingRegressor`:

- GPA prediction
- Subject-score prediction
- Topic-mastery prediction
- Faculty class pass-rate forecast

Risk classifications use `HistGradientBoostingClassifier`:

- Pass/fail prediction, with failure as the positive risk class
- Semester-failure prediction
- Attendance-risk prediction
- Academic-probation prediction

GPA, subject score, pass/fail, semester failure, and probation labels are consolidated so the same student entity has one future outcome across all snapshot weeks.

## Install

```powershell
python -m pip install -r requirements.txt
```

## Command-line interface

Open PowerShell in this folder.

List models:

```powershell
python predict_cli.py --list-models
```

Run a prediction:

```powershell
python predict_cli.py --model pass_fail_prediction --input-file examples\pass_fail_prediction.json
```

## curl-compatible API

Start the API and keep the window open:

```powershell
python api_server.py --host 127.0.0.1 --port 8000
```

In a second PowerShell window:

```powershell
curl.exe http://127.0.0.1:8000/health
```

List models:

```powershell
curl.exe http://127.0.0.1:8000/models
```

Prediction request:

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"pass_fail_prediction\",\"features\":{\"snapshot_week\":8,\"attendance_pct_to_date\":82,\"quiz_average_score\":70,\"assignment_completion_rate\":0.9,\"assignment_average_score\":74,\"assessments_missed\":0,\"late_submission_count\":1,\"midterm_score\":68,\"exam_readiness_score\":70,\"previous_backlog_count\":0,\"topic_mastery_average\":0.7,\"attendance_risk_score\":0.15,\"academic_readiness_index\":0.72,\"academic_load_index\":0.95}}"
```

The response includes the prediction, probability, threshold, main model drivers, and a synthetic-data notice.
