# Synthetic Student and Faculty Predictive Analytics

## Project Report

| Submission field | Details |
|---|---|
| Submitted by | `[Student name]` |
| Registration number | `[Registration number]` |
| Institution and department | `[Institution / Department]` |
| Faculty guide | `[Guide name]` |
| Submission date | `[Submission date]` |

## Abstract

This project develops a reproducible machine-learning platform for predictive student and faculty analytics using a large synthetic education dataset. The dataset contains 1,000,000 snapshot records and 288 attributes covering academic history, attendance, assessment performance, engagement, topic mastery, learning behaviour, interventions, contextual factors, and class-level faculty indicators. Eight trained gradient-boosted decision-tree models are supplied through a command-line interface and a deploy-ready FastAPI service. The service includes automatic OpenAPI documentation, input validation, optional bearer-token protection, configurable CORS, saved-model caching, and Docker deployment support. Results measure how accurately the models recover relationships intentionally embedded in synthetic data; they are not claims about real students or institutions.

## 1. Introduction

Educational institutions collect information across attendance systems, learning-management systems, assessments, student records, and faculty course delivery. These sources can support early risk identification, personalized learning support, topic-level remediation, and class planning. Real institutional data, however, is sensitive and may be unavailable during prototyping. This project therefore uses synthetic data to demonstrate an end-to-end workflow without exposing real student records.

### 1.1 Objective

The main objective is to generate useful and explainable predictive insights from a large synthetic student/faculty dataset, save the trained models, and expose them through interfaces that another application or user can call without retraining.

### 1.2 Intended users

- Students: performance forecasts, risk awareness, topic mastery, and future recommendations.
- Faculty: class forecasts, weak-topic identification, and intervention planning.
- Project evaluators and developers: reproducible generation, training, metrics, and API demonstrations.

## 2. Dataset Design

| Property | Value |
|---|---:|
| Total rows | 1,000,000 |
| Total columns | 288 |
| Compressed partitions | 40 |
| Generator student population | 50,000 |
| Unique students represented in the trained one-million-row slice | 4,167 |
| Semesters represented by the generator | 6 |
| Subjects per semester | 5 |
| Snapshot weeks | 2, 4, 6, 8, 10, 12, 14, 16 |
| Random seed | 20260725 |

The grain of one record is one student, one subject, one semester, and one prediction snapshot week. The feature groups include identifiers and time, academic history, attendance, assessment progress, LMS engagement, study habits, wellbeing proxies, attention/focus indicators, topic mastery, intervention history, faculty/class aggregates, and future prediction targets.

The generator defines a larger 50,000-student population. The selected sequential one-million-row training slice represents 4,167 distinct students because each student contributes multiple subject, semester, and snapshot records.

### 2.1 Leakage controls

- Every `target_*` column is excluded from model inputs.
- `cluster_id_reference` is reserved for checking synthetic clusters and is excluded from clustering inputs.
- Student models are split by `student_id`, preventing the same student from appearing in both training and test groups.
- Semester-level future labels are consolidated across snapshots for consistent evaluation.
- Faculty forecasting is aggregated at offering, section, and snapshot level.

## 3. Predictive Analytics Scope

| No. | Planned analysis | Current delivery |
|---:|---|---|
| 1 | GPA prediction | Trained model and API |
| 2 | Subject-score prediction | Experimental trained model and API |
| 3 | Grade classification | Dataset and view definition ready |
| 4 | Pass/fail prediction | Experimental trained model and API |
| 5 | Improvement prediction | Dataset and view definition ready |
| 6 | Semester-failure prediction | Supporting trained model and API |
| 7 | Backlog prediction | Dataset and view definition ready |
| 8 | Attendance-risk prediction | Recommended trained model and API |
| 9 | Academic-probation prediction | Recommended trained model and API |
| 10 | Topic-mastery prediction | Recommended trained model and API |
| 11 | Learning recommendation | Dataset and view definition ready |
| 12 | Faculty class forecast | Recommended trained model and API |
| 13 | Weak-topic detection | Dataset and view definition ready |
| 14 | Intervention-effectiveness prediction | Dataset and view definition ready |
| 15 | Student clustering | Dataset and reference grouping ready |

The distinction between “trained” and “dataset ready” is intentional. The repository does not claim that all fifteen modules are already implemented as production models.

## 4. Methodology

### 4.1 Algorithms

Numeric forecasts use `HistGradientBoostingRegressor`, while risk outputs use `HistGradientBoostingClassifier`. These algorithms are ensembles of decision trees trained sequentially so later trees correct earlier errors. They were selected because the dataset is tabular, large, and contains non-linear interactions between academic, behavioural, attendance, and engagement variables.

Classification models apply balanced class weighting. Their decision thresholds are chosen to improve minority-risk detection rather than maximize raw accuracy by predicting the majority class. Permutation importance provides a consistent explanation of the most influential inputs.

### 4.2 Training and evaluation

The pipeline reads only required columns in chunks, creates consistent future labels, performs a deterministic student-level split, trains the eight estimators, evaluates held-out records, and serializes complete model artifacts with `joblib`. Each artifact contains the estimator, required features, target, task type, metrics, decision threshold where relevant, and feature-importance results.

## 5. Results

| Model | Main held-out result | Interpretation |
|---|---:|---|
| GPA prediction | MAE 0.331; R2 0.570 | Useful demonstration |
| Subject-score prediction | MAE 10.378; R2 0.146 | Weak; experimental only |
| Pass/fail prediction | ROC-AUC 0.690; recall 0.639 | Experimental risk signal |
| Semester-failure prediction | ROC-AUC 0.747; recall 0.685 | Supporting signal |
| Attendance-risk prediction | ROC-AUC 0.970; recall 0.933 | Strongest student risk model |
| Academic-probation prediction | ROC-AUC 0.870; recall 0.805 | Recommended demonstration |
| Topic-mastery prediction | MAE 0.056; R2 0.683 | Recommended demonstration |
| Faculty class pass-rate forecast | MAE 0.0022; R2 0.968 | Strong synthetic forecast |

### 5.1 Main synthetic-data insights

- Previous-semester GPA is the strongest GPA predictor in the generated relationships.
- Current attendance percentage dominates future low-attendance risk.
- Previous academic performance and current assessment scores contribute strongly to probation risk.
- Prerequisite mastery is the leading input for future topic mastery.
- Class high-risk count is the strongest class pass-rate forecast input.

These are recovered properties of the synthetic generator, not empirical conclusions about real learners.

## 6. System Architecture

```text
Synthetic generator -> 1M-row partitioned dataset -> training pipeline
                                                    |
                                                    v
                                            saved .joblib models
                                                    |
                         +--------------------------+-------------------------+
                         |                                                    |
                         v                                                    v
                 command-line predictor                              FastAPI service
                                                                      /health
                                                                      /models
                                                                      /predict
                                                                      /docs
```

The API loads each saved artifact once per process and reuses it for later requests. Clients send a model name and required numeric features. Responses contain a prediction, probabilities or units, important model drivers, and a synthetic-data notice.

## 7. API, Authentication, and Deployment

FastAPI supplies request validation and interactive Swagger documentation at `/docs`. `/health` is public for deployment monitoring. `/models` and `/predict` use an optional HTTP Bearer security dependency.

If `API_BEARER_TOKEN` is unset, the application runs in open demonstration mode. When the environment variable is set, protected routes require `Authorization: Bearer <token>`. The comparison is constant-time and the secret is not committed to Git. `ALLOWED_ORIGINS` controls browser origins, while `MODELS_DIR`, `HOST`, `PORT`, and Docker files support deployment configuration.

This bearer token is a placeholder boundary, not a complete identity platform. A production implementation should integrate institutional OAuth/OIDC or signed JWTs, roles for students and faculty, secret rotation, HTTPS, audit logs, request limits, monitoring, and data-governance controls.

## 8. Reproducibility

Install and run locally:

```powershell
python -m pip install -r app\requirements.txt
python app\api_server.py --host 127.0.0.1 --port 8000
```

Run tests:

```powershell
python -m pip install -r app\requirements-dev.txt
python -m pytest -q
```

Retrain from all partitions:

```powershell
python app\train_high_accuracy.py --dataset data\full --output-dir app
```

## 9. Limitations and Responsible Use

- Synthetic accuracy can be high because the generator intentionally embeds learnable relationships.
- Synthetic results do not establish validity, fairness, or causal effects in a real institution.
- Subject-score and pass/fail performance are not strong enough for primary project claims.
- Attention, focus, character, or intelligence must never be treated as fixed personal worth or used to label students.
- Real deployment requires consent, privacy assessment, bias testing, human review, drift monitoring, and an appeal process.
- Predictions should support conversations and interventions, never automatically punish or exclude a learner.

## 10. Conclusion

The project meets its demonstration objective: it provides a large reproducible synthetic dataset, eight saved tree-based models, measurable and explainable predictions, a CLI, and a deploy-ready FastAPI boundary that other applications can call without retraining. The strongest project claims should focus on attendance risk, academic probation, topic mastery, GPA, and faculty class forecasting. Future work should validate the schema with domain experts, improve weaker targets, implement the remaining seven modules, and evaluate safely on governed institutional data before any real use.

## Appendix: Repository Evidence

- `data/metadata/data_dictionary.csv`: definition and role of all columns.
- `data/metadata/model_view_definitions.json`: machine-readable views for all planned analyses.
- `app/training_report.json`: full machine-readable model results.
- `app/INSIGHTS_REPORT.md`: feature importance and metrics.
- `app/models/`: eight reusable trained artifacts.
- `app/api_server.py`: FastAPI service and bearer-authentication placeholder.
- `tests/test_api.py`: API and authentication verification.
