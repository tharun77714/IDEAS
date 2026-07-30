# High-Accuracy Synthetic Student Analytics

## Project objective

Use a large synthetic education dataset to generate accurate, explainable insights and predictions for students and faculty, then expose saved models through a CLI and a curl-compatible HTTP API.

## Interpretation

Metrics validate recovery of relationships intentionally embedded in synthetic data. They are not evidence about real students or a real institution.

- Rows used: 1,000,000
- Unique students: 4,167
- Target consistency: GPA, subject score, pass/fail, semester failure, and probation labels were consolidated so the same entity has one final outcome across snapshot weeks.

## Models and test results

| Model | Algorithm | Target | Metrics |
|---|---|---|---|
| gpa_prediction | HistGradientBoostingRegressor | `consistent_final_gpa` | mae=0.331409, rmse=0.415198, r2=0.570033 |
| subject_score_prediction | HistGradientBoostingRegressor | `consistent_subject_score` | mae=10.378478, rmse=12.991675, r2=0.145527 |
| pass_fail_prediction | HistGradientBoostingClassifier | `consistent_fail_flag` | accuracy=0.633108, balanced_accuracy=0.635862, precision=0.181487, recall=0.63942, f1=0.282728, roc_auc=0.690473, positive_rate=0.113085 |
| semester_failure_prediction | HistGradientBoostingClassifier | `consistent_semester_failure` | accuracy=0.676646, balanced_accuracy=0.679938, precision=0.300084, recall=0.684911, f1=0.417324, roc_auc=0.746616, positive_rate=0.169068 |
| attendance_risk_prediction | HistGradientBoostingClassifier | `target_future_low_attendance_flag` | accuracy=0.88731, balanced_accuracy=0.908111, precision=0.417598, recall=0.933013, f1=0.57696, roc_auc=0.969809, positive_rate=0.082363 |
| academic_probation_prediction | HistGradientBoostingClassifier | `consistent_academic_probation` | accuracy=0.7744, balanced_accuracy=0.788789, precision=0.206623, recall=0.805466, f1=0.328879, roc_auc=0.870491, positive_rate=0.068627 |
| topic_mastery_prediction | HistGradientBoostingRegressor | `target_future_topic_mastery` | mae=0.056243, rmse=0.070493, r2=0.683076 |
| faculty_class_pass_rate_forecast | HistGradientBoostingRegressor | `target_final_class_pass_rate` | mae=0.002216, rmse=0.002823, r2=0.967976 |

## Most influential attributes

### gpa_prediction

`previous_semester_gpa` (0.769178), `academic_readiness_index` (0.069561), `midterm_score` (0.011302), `quiz_average_score` (0.008736), `assignment_average_score` (0.006457)

### subject_score_prediction

`previous_semester_gpa` (0.042449), `exam_readiness_score` (0.036221), `academic_readiness_index` (0.034693), `snapshot_week` (0.02699), `academic_load_index` (0.024068)

### pass_fail_prediction

`exam_readiness_score` (0.035069), `academic_readiness_index` (0.033084), `academic_load_index` (0.016368), `snapshot_week` (0.0078), `assessments_missed` (0.004661)

### semester_failure_prediction

`previous_cumulative_gpa` (0.079789), `exam_readiness_score` (0.041468), `lms_engagement_score` (0.016746), `credits_failed_previous_semester` (0.007343), `attendance_pct_to_date` (0.005467)

### attendance_risk_prediction

`attendance_pct_to_date` (0.434955), `study_schedule_consistency` (0.000403), `attendance_last_4_weeks_pct` (0.000206), `attendance_last_2_weeks_pct` (0.000201), `attendance_slope` (7.1e-05)

### academic_probation_prediction

`previous_semester_gpa` (0.160732), `midterm_score` (0.017039), `assignment_average_score` (0.014462), `quiz_average_score` (0.014424), `credits_completed_previous_semester` (0.009227)

### topic_mastery_prediction

`topic_prerequisite_mastery` (0.601608), `topic_previous_mastery` (0.066732), `topic_accuracy` (0.045406), `concept_learning_rate` (0.005658), `learning_gain_rate` (0.004164)

### faculty_class_pass_rate_forecast

`class_high_risk_student_count` (1.122747), `class_average_previous_gpa` (0.050362), `class_topic_mastery_average` (0.037575), `class_intervention_count` (0.01615), `class_midterm_average` (0.005858)
