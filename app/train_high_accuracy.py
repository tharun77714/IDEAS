from __future__ import annotations

import argparse
import gc
import glob
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


MODEL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "gpa_prediction": {
        "task": "regression",
        "description": "Predicts consistent end-of-semester GPA.",
        "target": "consistent_final_gpa",
        "source_target": "target_final_gpa",
        "consistency_group": ["student_id", "semester_id"],
        "features": [
            "snapshot_week", "previous_semester_gpa", "previous_cumulative_gpa", "gpa_trend",
            "attendance_pct_to_date", "quiz_average_score", "assignment_average_score",
            "midterm_score", "study_hours_weekly", "lms_engagement_score",
            "topic_mastery_average", "academic_load_index", "academic_readiness_index",
        ],
        "clip": [0.0, 10.0],
        "unit": "GPA (0-10)",
        "round_digits": 2,
    },
    "subject_score_prediction": {
        "task": "regression",
        "description": "Predicts one consistent final score per student-subject-semester.",
        "target": "consistent_subject_score",
        "source_target": "target_subject_final_score",
        "consistency_group": ["student_id", "semester_id", "subject_id"],
        "features": [
            "snapshot_week", "previous_semester_gpa", "previous_related_subject_score",
            "attendance_pct_to_date", "quiz_average_score", "assignment_average_score",
            "midterm_score", "study_hours_weekly", "lms_engagement_score",
            "topic_mastery_average", "exam_readiness_score", "academic_readiness_index",
            "attendance_risk_score", "academic_load_index",
        ],
        "clip": [0.0, 100.0],
        "unit": "score (0-100)",
        "round_digits": 2,
    },
    "pass_fail_prediction": {
        "task": "classification",
        "description": "Predicts failure risk from a consistent final subject outcome.",
        "target": "consistent_fail_flag",
        "derived_from": "consistent_subject_score",
        "positive_label": "Fail risk",
        "negative_label": "Likely pass",
        "features": [
            "snapshot_week", "attendance_pct_to_date", "quiz_average_score",
            "assignment_completion_rate", "assignment_average_score", "assessments_missed",
            "late_submission_count", "midterm_score", "exam_readiness_score",
            "previous_backlog_count", "topic_mastery_average", "attendance_risk_score",
            "academic_readiness_index", "academic_load_index",
        ],
    },
    "semester_failure_prediction": {
        "task": "classification",
        "description": "Predicts a consistent semester-failure risk label.",
        "target": "consistent_semester_failure",
        "source_target": "target_semester_failure_flag",
        "consistency_group": ["student_id", "semester_id"],
        "positive_label": "Semester failure risk",
        "negative_label": "Likely semester pass",
        "features": [
            "snapshot_week", "previous_cumulative_gpa", "current_backlog_count",
            "credits_failed_previous_semester", "attendance_pct_to_date",
            "quiz_average_score", "assignment_average_score", "midterm_score",
            "lms_engagement_score", "academic_load_index", "attendance_risk_score",
            "exam_readiness_score", "topic_mastery_average",
        ],
    },
    "attendance_risk_prediction": {
        "task": "classification",
        "description": "Predicts whether final attendance will fall below the requirement.",
        "target": "target_future_low_attendance_flag",
        "source_target": "target_future_low_attendance_flag",
        "positive_label": "Low-attendance risk",
        "negative_label": "Attendance likely sufficient",
        "features": [
            "snapshot_week", "attendance_pct_to_date", "attendance_last_2_weeks_pct",
            "attendance_last_4_weeks_pct", "attendance_trend", "attendance_slope",
            "consecutive_absences", "days_since_last_attendance", "commute_distance_km",
            "study_schedule_consistency", "lms_engagement_score",
            "attendance_consistency_score",
        ],
    },
    "academic_probation_prediction": {
        "task": "classification",
        "description": "Predicts a consistent semester-level academic-probation risk.",
        "target": "consistent_academic_probation",
        "source_target": "target_academic_probation_flag",
        "consistency_group": ["student_id", "semester_id"],
        "positive_label": "Academic probation risk",
        "negative_label": "Probation unlikely",
        "features": [
            "snapshot_week", "previous_cumulative_gpa", "previous_semester_gpa",
            "current_backlog_count", "previous_backlog_count",
            "credits_completed_previous_semester", "credits_failed_previous_semester",
            "attendance_risk_score", "academic_load_index", "quiz_average_score",
            "assignment_average_score", "midterm_score", "topic_mastery_average",
        ],
    },
    "topic_mastery_prediction": {
        "task": "regression",
        "description": "Predicts future topic mastery.",
        "target": "target_future_topic_mastery",
        "source_target": "target_future_topic_mastery",
        "features": [
            "snapshot_week", "topic_previous_mastery", "topic_accuracy",
            "topic_attempt_count", "topic_correct_count", "topic_average_response_time",
            "topic_hints_used", "topic_retries", "topic_days_since_last_practice",
            "topic_prerequisite_mastery", "concept_learning_rate",
            "learning_gain_rate", "lms_engagement_score",
        ],
        "clip": [0.0, 1.0],
        "unit": "mastery score (0-1)",
        "round_digits": 3,
    },
}

FACULTY_MODEL = {
    "name": "faculty_class_pass_rate_forecast",
    "task": "regression",
    "description": "Forecasts final class pass rate for faculty planning.",
    "target": "target_final_class_pass_rate",
    "source_target": "target_final_class_pass_rate",
    "features": [
        "snapshot_week", "class_average_previous_gpa", "class_average_attendance",
        "class_attendance_stddev", "class_quiz_average", "class_quiz_stddev",
        "class_assignment_completion_rate", "class_late_submission_rate",
        "class_midterm_average", "class_engagement_average",
        "class_topic_mastery_average", "class_high_risk_student_count",
        "class_intervention_count", "syllabus_completion_pct", "sessions_completed_pct",
    ],
    "clip": [0.0, 1.0],
    "unit": "pass rate (0-1)",
    "round_digits": 3,
}


def classification_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = probability >= threshold
    auc = float(roc_auc_score(y_true, probability)) if len(np.unique(y_true)) == 2 else 0.5
    return {
        "accuracy": round(float(accuracy_score(y_true, prediction)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, prediction)), 6),
        "precision": round(float(precision_score(y_true, prediction, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, prediction, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, prediction, zero_division=0)), 6),
        "roc_auc": round(auc, 6),
        "positive_rate": round(float(np.mean(y_true)), 6),
    }


def regression_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, prediction)), 6),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, prediction))), 6),
        "r2": round(float(r2_score(y_true, prediction)), 6),
    }


def best_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    best_value = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.10, 0.90, 81):
        prediction = probability >= threshold
        score = balanced_accuracy_score(y_true, prediction)
        if score > best_score:
            best_score = float(score)
            best_value = float(threshold)
    return round(best_value, 2)


def model_importance(
    estimator: Any,
    x_test: np.ndarray,
    y_test: np.ndarray,
    features: list[str],
    task: str,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    sample_size = min(20_000, len(x_test))
    sample = rng.choice(len(x_test), size=sample_size, replace=False)
    scoring = (
        "r2"
        if task == "regression"
        else ("roc_auc" if len(np.unique(y_test[sample])) == 2 else "accuracy")
    )
    result = permutation_importance(
        estimator,
        x_test[sample],
        y_test[sample],
        scoring=scoring,
        n_repeats=2,
        random_state=seed,
        # Keep retraining usable on ordinary laptops instead of spawning one
        # process per CPU core solely for the explanatory importance report.
        n_jobs=4,
    )
    order = np.argsort(result.importances_mean)[::-1]
    return [
        {
            "feature": features[int(index)],
            "importance": round(float(result.importances_mean[int(index)]), 6),
        }
        for index in order
    ]


def prepare_consistent_targets(data: pd.DataFrame) -> None:
    print("Creating consistent future labels across snapshots", flush=True)
    final_week = data["snapshot_week"] == 16
    data["_week16_gpa"] = data["target_final_gpa"].where(final_week)
    data["_week16_score"] = data["target_subject_final_score"].where(final_week)
    data["_week16_semester_failure"] = data["target_semester_failure_flag"].where(final_week)
    data["_week16_probation"] = data["target_academic_probation_flag"].where(final_week)
    data["consistent_final_gpa"] = data.groupby(
        ["student_id", "semester_id"], sort=False
    )["_week16_gpa"].transform("mean")
    data["consistent_subject_score"] = data.groupby(
        ["student_id", "semester_id", "subject_id"], sort=False
    )["_week16_score"].transform("max")
    data["consistent_fail_flag"] = (data["consistent_subject_score"] < 40).astype(np.int8)
    data["consistent_semester_failure"] = (
        data.groupby(["student_id", "semester_id"], sort=False)[
            "_week16_semester_failure"
        ].transform("mean")
        >= 0.4
    ).astype(np.int8)
    data["consistent_academic_probation"] = (
        data.groupby(["student_id", "semester_id"], sort=False)[
            "_week16_probation"
        ].transform("mean")
        >= 0.4
    ).astype(np.int8)


def fit_model(
    name: str,
    definition: dict[str, Any],
    data: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    output_dir: Path,
    seed: int,
) -> dict[str, Any]:
    print(f"Training {name} with HistGradientBoosting", flush=True)
    features = definition["features"]
    x_train = data.loc[train_mask, features].to_numpy(dtype=np.float32)
    x_test = data.loc[test_mask, features].to_numpy(dtype=np.float32)
    y_train = data.loc[train_mask, definition["target"]].to_numpy()
    y_test = data.loc[test_mask, definition["target"]].to_numpy()

    if definition["task"] == "regression":
        estimator = HistGradientBoostingRegressor(
            learning_rate=0.08,
            max_iter=240,
            max_leaf_nodes=31,
            min_samples_leaf=80,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
        estimator.fit(x_train, y_train)
        prediction = estimator.predict(x_test)
        if definition.get("clip"):
            prediction = np.clip(prediction, definition["clip"][0], definition["clip"][1])
        metrics = regression_metrics(y_test, prediction)
        threshold = None
    else:
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=240,
            max_leaf_nodes=31,
            min_samples_leaf=80,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
        estimator.fit(x_train, y_train)
        train_probability = estimator.predict_proba(x_train)[:, 1]
        threshold = best_threshold(y_train, train_probability)
        probability = estimator.predict_proba(x_test)[:, 1]
        metrics = classification_metrics(y_test, probability, threshold)

    importance = model_importance(estimator, x_test, y_test, features, definition["task"], seed)
    artifact = {
        "name": name,
        "algorithm": estimator.__class__.__name__,
        "task": definition["task"],
        "description": definition["description"],
        "target": definition["target"],
        "features": features,
        "estimator": estimator,
        "metrics": metrics,
        "feature_importance": importance,
        "threshold": threshold,
        "positive_label": definition.get("positive_label"),
        "negative_label": definition.get("negative_label"),
        "clip": definition.get("clip"),
        "unit": definition.get("unit"),
        "round_digits": definition.get("round_digits", 3),
        "training_rows": int(np.sum(train_mask)),
        "test_rows": int(np.sum(test_mask)),
        "synthetic_data_objective": (
            "Produce accurate, explainable demonstration predictions and insights from synthetic "
            "student/faculty data through a loadable model, CLI, and HTTP API."
        ),
    }
    joblib.dump(artifact, output_dir / "models" / f"{name}.joblib", compress=3)
    del x_train, x_test, y_train, y_test, estimator
    gc.collect()
    return artifact


def fit_faculty_model(data: pd.DataFrame, output_dir: Path, seed: int) -> dict[str, Any]:
    group_columns = ["offering_id", "section_id", "snapshot_week"]
    columns = [
        column
        for column in FACULTY_MODEL["features"] + [FACULTY_MODEL["target"]]
        if column not in group_columns
    ]
    grouped = data[group_columns + columns].groupby(group_columns, as_index=False).mean()
    offering_number = grouped["offering_id"].str[1:].astype(int).to_numpy()
    train_mask = offering_number % 5 != 0
    test_mask = ~train_mask
    return fit_model(
        FACULTY_MODEL["name"],
        FACULTY_MODEL,
        grouped,
        train_mask,
        test_mask,
        output_dir,
        seed,
    )


def write_reports(output_dir: Path, data: pd.DataFrame, artifacts: list[dict[str, Any]]) -> None:
    report = {
        "project_objective": (
            "Use a large synthetic education dataset to generate accurate, explainable insights "
            "and predictions for students and faculty, then expose saved models through a CLI "
            "and a curl-compatible HTTP API."
        ),
        "important_interpretation": (
            "Metrics validate recovery of relationships intentionally embedded in synthetic data. "
            "They are not evidence about real students or a real institution."
        ),
        "rows_used": int(len(data)),
        "unique_students": int(data["student_id"].nunique()),
        "target_consistency": (
            "GPA, subject score, pass/fail, semester failure, and probation labels were consolidated "
            "so the same entity has one final outcome across snapshot weeks."
        ),
        "models": {
            artifact["name"]: {
                "algorithm": artifact["algorithm"],
                "task": artifact["task"],
                "target": artifact["target"],
                "metrics": artifact["metrics"],
                "feature_importance": artifact["feature_importance"][:8],
            }
            for artifact in artifacts
        },
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# High-Accuracy Synthetic Student Analytics",
        "",
        "## Project objective",
        "",
        report["project_objective"],
        "",
        "## Interpretation",
        "",
        report["important_interpretation"],
        "",
        f"- Rows used: {report['rows_used']:,}",
        f"- Unique students: {report['unique_students']:,}",
        f"- Target consistency: {report['target_consistency']}",
        "",
        "## Models and test results",
        "",
        "| Model | Algorithm | Target | Metrics |",
        "|---|---|---|---|",
    ]
    for artifact in artifacts:
        metrics = ", ".join(f"{key}={value}" for key, value in artifact["metrics"].items())
        lines.append(
            f"| {artifact['name']} | {artifact['algorithm']} | `{artifact['target']}` | {metrics} |"
        )
    lines.extend(["", "## Most influential attributes", ""])
    for artifact in artifacts:
        drivers = ", ".join(
            f"`{item['feature']}` ({item['importance']})"
            for item in artifact["feature_importance"][:5]
        )
        lines.extend([f"### {artifact['name']}", "", drivers, ""])
    (output_dir / "INSIGHTS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_examples(output_dir: Path, data: pd.DataFrame, artifacts: list[dict[str, Any]]) -> None:
    examples = output_dir / "examples"
    examples.mkdir(parents=True, exist_ok=True)
    row = data.iloc[0]
    for artifact in artifacts:
        payload = {feature: float(row[feature]) for feature in artifact["features"]}
        (examples / f"{artifact['name']}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )


def resolve_dataset_paths(dataset: str) -> list[Path]:
    """Accept one CSV file, a glob, or a folder of CSV/CSV.GZ partitions."""
    candidate = Path(dataset)
    if candidate.is_dir():
        paths = sorted(candidate.glob("*.csv")) + sorted(candidate.glob("*.csv.gz"))
    elif any(character in dataset for character in "*?["):
        paths = [Path(path) for path in sorted(glob.glob(dataset))]
    elif candidate.is_file():
        paths = [candidate]
    else:
        paths = []
    if not paths:
        raise FileNotFoundError(
            "Dataset not found. Provide a CSV file, a glob, or a folder containing .csv/.csv.gz partitions."
        )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Train high-accuracy synthetic education models.")
    parser.add_argument(
        "--dataset",
        required=True,
        help="CSV file, wildcard, or directory containing CSV/CSV.GZ partitions.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260730)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)

    identifiers = ["student_id", "semester_id", "subject_id", "offering_id", "section_id", "snapshot_week"]
    features = {
        feature
        for definition in MODEL_DEFINITIONS.values()
        for feature in definition["features"]
    } | set(FACULTY_MODEL["features"])
    source_targets = {
        definition.get("source_target")
        for definition in MODEL_DEFINITIONS.values()
        if definition.get("source_target")
    } | {FACULTY_MODEL["source_target"], "target_subject_final_score", "target_final_gpa"}
    use_columns = sorted(set(identifiers) | features | source_targets)

    chunks = []
    dataset_paths = resolve_dataset_paths(args.dataset)
    print(
        f"Loading {len(use_columns)} selected columns from {len(dataset_paths)} dataset file(s)",
        flush=True,
    )
    chunk_number = 0
    for dataset_path in dataset_paths:
        for chunk in pd.read_csv(
            dataset_path,
            usecols=use_columns,
            chunksize=args.chunk_size,
            low_memory=False,
        ):
            chunk_number += 1
            chunks.append(chunk)
            print(
                f"  loaded {dataset_path.name}, chunk {chunk_number}: {len(chunk):,} rows",
                flush=True,
            )
    data = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    prepare_consistent_targets(data)
    student_number = data["student_id"].str[1:].astype(int).to_numpy()
    train_mask = student_number % 5 != 0
    test_mask = ~train_mask

    artifacts = []
    for index, (name, definition) in enumerate(MODEL_DEFINITIONS.items()):
        artifacts.append(
            fit_model(
                name,
                definition,
                data,
                train_mask,
                test_mask,
                output_dir,
                args.seed + index,
            )
        )
    artifacts.append(fit_faculty_model(data, output_dir, args.seed + 100))
    write_reports(output_dir, data, artifacts)
    write_examples(output_dir, data, artifacts)
    print(json.dumps({
        "rows_used": len(data),
        "models": [artifact["name"] for artifact in artifacts],
        "report": str(output_dir / "INSIGHTS_REPORT.md"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
