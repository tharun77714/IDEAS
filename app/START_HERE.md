# Start Here — Synthetic Student Analytics ML

## Project objective

Use a large synthetic education dataset to generate accurate, explainable insights and predictions for students and faculty. The trained models are saved to disk and exposed through:

1. A command-line interface.
2. A curl-compatible HTTP prediction API.

The metrics demonstrate recovery of relationships intentionally embedded in synthetic data. They are not findings about real students and are not suitable for real high-stakes academic decisions.

## Data used

- 1,000,000 snapshot rows.
- 288 columns in the master dataset.
- 4,167 students represented in the selected one-million-row slice.
- Train/test split performed by student ID.
- Week 16 was treated as the final outcome.
- Final labels were made consistent across Weeks 2–16 for the same student entity.

## Algorithms used

### HistGradientBoostingRegressor

Used for:

- GPA prediction.
- Subject-score prediction.
- Topic-mastery prediction.
- Faculty class pass-rate forecast.

### HistGradientBoostingClassifier

Used for:

- Pass/fail risk.
- Semester-failure risk.
- Attendance risk.
- Academic-probation risk.

## Recommended project models

| Model | Main test result | Recommendation |
|---|---:|---|
| GPA prediction | MAE 0.331 GPA | Recommended |
| Attendance-risk prediction | ROC-AUC 0.970, risk recall 93.3% | Recommended |
| Academic-probation prediction | ROC-AUC 0.870, risk recall 80.5% | Recommended |
| Topic-mastery prediction | R² 0.683, MAE 0.056 | Recommended |
| Faculty pass-rate forecast | R² 0.968 | Recommended |
| Semester-failure prediction | ROC-AUC 0.747 | Use as supporting/experimental |
| Pass/fail prediction | ROC-AUC 0.690 | Experimental; improve dataset before final claim |
| Subject-score prediction | R² 0.146 | Experimental; improve dataset before final claim |

Classification risk models use thresholds chosen to detect minority risk cases. Because of this, their raw accuracy may be lower than a model that predicts the majority class for almost everyone.

## Step 1 — Install packages

Open PowerShell in this folder:

```powershell
cd "C:\Users\Kotha\Documents\Codex\2026-07-25\so\outputs\student_analytics_ml_high_accuracy"
python -m pip install -r requirements.txt
```

## Step 2 — Use the command line

List every model:

```powershell
python predict_cli.py --list-models
```

Run a GPA prediction:

```powershell
python predict_cli.py --model gpa_prediction --input-file examples\gpa_prediction.json
```

Run an attendance-risk prediction:

```powershell
python predict_cli.py --model attendance_risk_prediction --input-file examples\attendance_risk_prediction.json
```

## Step 3 — Start the HTTP API

```powershell
python api_server.py --host 127.0.0.1 --port 8000
```

Keep this PowerShell window open.

## Step 4 — Call the API using curl

Open a second PowerShell window.

Health check:

```powershell
curl.exe http://127.0.0.1:8000/health
```

List models:

```powershell
curl.exe http://127.0.0.1:8000/models
```

Example prediction:

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"attendance_risk_prediction\",\"features\":{\"snapshot_week\":8,\"attendance_pct_to_date\":68,\"attendance_last_2_weeks_pct\":62,\"attendance_last_4_weeks_pct\":66,\"attendance_trend\":-4,\"attendance_slope\":-0.5,\"consecutive_absences\":3,\"days_since_last_attendance\":5,\"commute_distance_km\":12,\"study_schedule_consistency\":0.45,\"lms_engagement_score\":0.4,\"attendance_consistency_score\":0.42}}"
```

## API request format

```json
{
  "model": "model_name",
  "features": {
    "required_feature": 123
  }
}
```

## API response format

```json
{
  "model": "attendance_risk_prediction",
  "algorithm": "HistGradientBoostingClassifier",
  "prediction": "Low-attendance risk",
  "positive_probability": 0.91,
  "threshold": 0.48,
  "main_model_drivers": []
}
```

## Files

- `models/` — saved trained model files.
- `examples/` — valid input JSON for every model.
- `predict_cli.py` — command-line prediction interface.
- `api_server.py` — HTTP API.
- `INSIGHTS_REPORT.md` — metrics and feature importance.
- `training_report.json` — machine-readable training results.
- `train_high_accuracy.py` — reproducible training pipeline.
