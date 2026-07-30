# Student and Faculty Predictive Analytics

This repository is a complete synthetic-data ML project for helping students and faculty understand academic performance patterns. It includes a 1-million-row, 288-column synthetic dataset, ready-to-use trained models, a command-line predictor, and a local HTTP API.

> Important: every row and prediction is synthetic. This project demonstrates ML workflows and intentionally embedded patterns; it must not be used to make real high-stakes academic decisions.

## What a user can do immediately

After installing the packages, a user can run a prediction without training anything again. The saved models are already in `app/models/`.

The ready API provides these predictions:

| Prediction | Type |
|---|---|
| GPA prediction | Regression |
| Subject-score prediction | Regression |
| Topic-mastery prediction | Regression |
| Faculty class pass-rate forecast | Regression |
| Pass/fail risk | Classification |
| Semester-failure risk | Classification |
| Attendance risk | Classification |
| Academic-probation risk | Classification |

The dataset and documentation also support all 15 planned analytics modules, including backlog, improvement, weak-topic detection, intervention effectiveness, clustering, and learning recommendations. See [the predictive-analysis guide](docs/PREDICTIVE_ANALYSIS_GUIDE.md).

## Quick start on Windows

Install Python 3.11 or newer, then open PowerShell and run:

```powershell
git clone https://github.com/tharun77714/IDEAS.git
cd IDEAS
python -m pip install -r app\requirements.txt
python app\predict_cli.py --list-models
```

Run a ready GPA prediction:

```powershell
python app\predict_cli.py --model gpa_prediction --input-file app\examples\gpa_prediction.json
```

## Start the prediction API

Run this once and keep the PowerShell window open:

```powershell
python app\api_server.py --host 127.0.0.1 --port 8000
```

Open a second PowerShell window and check that it is working:

```powershell
curl.exe http://127.0.0.1:8000/health
```

Ask for a GPA prediction:

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"gpa_prediction\",\"features\":{\"snapshot_week\":8,\"attendance_pct_to_date\":82,\"quiz_average_score\":70,\"assignment_completion_rate\":0.9,\"assignment_average_score\":74,\"assessments_missed\":0,\"late_submission_count\":1,\"midterm_score\":68,\"exam_readiness_score\":70,\"previous_backlog_count\":0,\"topic_mastery_average\":0.7,\"attendance_risk_score\":0.15,\"academic_readiness_index\":0.72,\"academic_load_index\":0.95}}"
```

`curl` is only a terminal tool for calling the API. A website, Android app, Postman, or Python program can send the same JSON request to `/predict`.

## Repository layout

| Folder | Contents |
|---|---|
| `app/` | Saved models, API, CLI, training code, metrics, and valid example inputs |
| `data/full/` | 40 compressed Git LFS partitions containing all 1,000,000 rows |
| `data/sample/` | A 2,000-row ordinary CSV that opens easily in Excel |
| `data/metadata/` | Data dictionary, generation summary, and machine-readable model views |
| `data/generate_student_analytics.py` | Reproducible synthetic dataset generator |
| `docs/` | Dataset details and the guide for all planned predictive analyses |

## Dataset download note

The 1-million-row dataset is stored as 40 compressed Git LFS files, totalling about 400 MB. If your clone shows tiny pointer files rather than real `.csv.gz` files, install [Git LFS](https://git-lfs.com/) and run:

```powershell
git lfs pull
```

The uncompressed 1.3 GB CSV and its duplicate compressed single-file copy are intentionally not included, because the 40 partitions contain the same complete data in a GitHub-friendly form.

## Retrain the models (optional)

Training is not needed for ordinary predictions. To train new models from the complete partitioned dataset:

```powershell
python app\train_high_accuracy.py --dataset data\full --output-dir app
```

This overwrites the saved model files in `app/models/`; use a different `--output-dir` if you want to preserve the included models.

## Project results

The final models use gradient-boosted decision trees. This is an ensemble of decision trees, selected because it handles the non-linear relationships in academic tabular data well. Read [the insights report](app/INSIGHTS_REPORT.md) and [the training report](app/training_report.json) for metrics and limitations.

## For a website or mobile app

Start the API, then send JSON to `POST /predict`. The request must contain a model name and every required numeric feature. `GET /models` lists the required features for each saved model. The default address, `127.0.0.1`, works only on the computer that starts the API. Deploy it to a secured server before allowing external users to access it.
