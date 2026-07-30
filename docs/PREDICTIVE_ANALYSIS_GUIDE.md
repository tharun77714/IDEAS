# Predictive Analysis Guide

This guide maps the master synthetic dataset to the 15 requested student and faculty analytics modules.

## Dataset summary

| Item | Value |
|---|---:|
| Total rows | 1,000,000 |
| Total columns | 288 |
| Input and metadata columns | 265 |
| Future target columns | 22 |
| Clustering reference columns | 1 |
| Student population | 50,000 |
| Prediction snapshots | Weeks 2, 4, 6, 8, 10, 12, 14 and 16 |
| Primary grain | One student + one subject + one semester + one snapshot week |

## Predictive-analysis mapping

| No. | Analysis | ML task | Important input attributes | Target or output | Recommended models |
|---:|---|---|---|---|---|
| 1 | GPA prediction | Regression | `previous_semester_gpa`, `previous_cumulative_gpa`, `gpa_trend`, `attendance_pct_to_date`, `quiz_average_score`, `assignment_average_score`, `midterm_score`, `study_hours_weekly`, `lms_engagement_score`, `topic_mastery_average`, `academic_load_index` | `target_final_gpa`, `target_final_cgpa` | Linear Regression, Random Forest, XGBoost, LightGBM, CatBoost |
| 2 | Subject score prediction | Regression | `previous_subject_score`, `previous_related_subject_score`, `attendance_pct_to_date`, `quiz_average_score`, `assignment_average_score`, `midterm_score`, `laboratory_average_score`, `practical_average_score`, `study_hours_weekly`, `subject_difficulty_level` | `target_subject_final_score` | Random Forest, XGBoost, LightGBM, CatBoost |
| 3 | Grade classification | Multiclass classification | Subject-score features plus `credit_count`, `topic_accuracy`, `exam_readiness_score`, `current_backlog_count` | `target_final_grade` | Logistic Regression, Random Forest, XGBoost, CatBoost |
| 4 | Pass/fail prediction | Binary classification | `attendance_pct_to_date`, `quiz_average_score`, `assignment_completion_rate`, `assessments_missed`, `late_submission_count`, `midterm_score`, `exam_readiness_score`, `previous_backlog_count`, `withdrawal_flag` | `target_subject_pass_flag` | Logistic Regression, Random Forest, XGBoost |
| 5 | Improvement prediction | Regression and binary classification | `previous_semester_gpa`, `previous_two_semester_gpa`, `previous_three_semester_gpa`, `gpa_trend`, `previous_improvement_flag`, `engagement_trend`, `study_hours_weekly`, `learning_gain_rate`, `previous_intervention_gain` | `target_gpa_change`, `target_improved_flag` | Linear Regression, Logistic Regression, Random Forest, XGBoost |
| 6 | Semester failure prediction | Binary classification | `previous_cumulative_gpa`, `current_backlog_count`, `credits_failed_previous_semester`, `attendance_pct_to_date`, `quiz_average_score`, `assignment_average_score`, `midterm_score`, `lms_engagement_score`, `academic_load_index` | `target_semester_failure_flag` | Logistic Regression, Random Forest, XGBoost |
| 7 | Backlog prediction | Binary classification and count prediction | `attendance_pct_to_date`, `quiz_score_trend`, `assignment_completion_rate`, `assessments_missed`, `late_submission_count`, `midterm_score`, `topic_mastery_average`, `previous_backlog_count`, `subject_difficulty_level` | `target_backlog_flag`, `target_new_backlog_count` | Logistic Regression, Random Forest, XGBoost, Poisson Regression |
| 8 | Attendance-risk prediction | Binary classification | `attendance_pct_to_date`, `attendance_last_2_weeks_pct`, `attendance_last_4_weeks_pct`, `attendance_trend`, `attendance_slope`, `consecutive_absences`, `days_since_last_attendance`, `commute_distance_km`, `study_schedule_consistency`, `lms_engagement_score` | `target_future_low_attendance_flag` | Logistic Regression, Random Forest, XGBoost |
| 9 | Academic-probation prediction | Binary classification | `previous_cumulative_gpa`, `previous_semester_gpa`, `current_backlog_count`, `previous_backlog_count`, `credits_completed_previous_semester`, `credits_failed_previous_semester`, `attendance_risk_score`, `academic_load_index` | `target_academic_probation_flag` | Logistic Regression, Random Forest, XGBoost |
| 10 | Topic-mastery prediction | Regression and multiclass classification | `topic_previous_mastery`, `topic_accuracy`, `topic_attempt_count`, `topic_correct_count`, `topic_average_response_time`, `topic_hints_used`, `topic_retries`, `topic_days_since_last_practice`, `topic_prerequisite_mastery`, `concept_learning_rate`, `learning_gain_rate` | `target_future_topic_mastery`, `target_topic_status` | Random Forest, XGBoost, CatBoost |
| 11 | Learning recommendation | Recommendation system | `topic_current_mastery`, `weak_topic_count`, `strong_topic_count`, `revision_needed_flag`, `topic_difficulty_attempted`, `topic_prerequisite_mastery`, `resource_completion_rate`, `video_completion_rate`, `days_since_last_login`, `study_hours_weekly` | Next topic, revision topic, resource, difficulty and practice count | Rule engine, content-based filtering, collaborative filtering |
| 12 | Faculty class forecast | Multi-output regression and classification | `class_average_previous_gpa`, `class_average_attendance`, `class_attendance_stddev`, `class_quiz_average`, `class_assignment_completion_rate`, `class_midterm_average`, `class_engagement_average`, `class_topic_mastery_average`, `class_high_risk_student_count`, `class_intervention_count`, `syllabus_completion_pct` | `target_final_class_average`, `target_final_class_pass_rate`, `target_class_failure_count`, `target_class_backlog_count` | Random Forest, XGBoost, LightGBM |
| 13 | Weak-topic detection | Binary classification | `topic_accuracy`, `topic_current_mastery`, `topic_incorrect_count`, `topic_quiz_score`, `topic_assignment_score`, `topic_practice_score`, `topic_average_response_time`, `topic_hints_used`, `topic_prerequisite_mastery`, `class_topic_mastery_average` | `target_weak_topic_flag` | Logistic Regression, Random Forest, XGBoost |
| 14 | Intervention effectiveness | Binary classification and regression | Pre-intervention attendance, academic history, risk attributes, intervention flags, `score_before_previous_intervention`, `attendance_before_previous_intervention`, `previous_intervention_count` | `target_intervention_success_flag`, `target_score_gain_after_intervention` | Logistic Regression, Random Forest, XGBoost |
| 15 | Student clustering | Unsupervised clustering | Aggregated GPA, attendance, quiz, assignment, LMS engagement, study hours, topic mastery, backlogs, submission reliability, on-task engagement and academic readiness | Cluster ID and student learning profile | K-Means, Hierarchical Clustering, DBSCAN |

## Important modelling rules

1. Never use any `target_*` column as a model input.
2. Do not use `cluster_id_reference` as a clustering input. It is only for checking the synthetic clusters after training.
3. Split train, validation and test data by `student_id`, not by random rows.
4. Use only information available up to `snapshot_week`.
5. Aggregate faculty forecasting data to one row per `offering_id` and `snapshot_week`.
6. Filter intervention-effectiveness training data to records where `previous_intervention_count > 0`.
7. Exclude fairness-only attributes such as `gender_category` from prediction inputs.

## Suggested implementation order

1. Pass/fail prediction
2. GPA prediction
3. At-risk and semester-failure prediction
4. Backlog prediction
5. Topic-mastery prediction
6. Learning recommendation
7. Faculty class forecast
8. Remaining advanced analyses

The complete column definitions are available in `data_dictionary.csv`, and the machine-readable view definitions are available in `model_view_definitions.json`.
