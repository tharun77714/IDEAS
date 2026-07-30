from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


WEEKS = np.array([2, 4, 6, 8, 10, 12, 14, 16], dtype=np.int16)


def clip(x, lo, hi):
    return np.clip(x, lo, hi)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_fields() -> list[str]:
    return [
        # Record and time
        "record_id", "record_type", "student_id", "faculty_id", "department_id",
        "program_id", "batch_id", "semester_id", "semester_number",
        "academic_year", "term_name", "offering_id", "section_id", "subject_id",
        "topic_id", "snapshot_week", "snapshot_date", "prediction_horizon_days",
        # Student profile
        "student_age_band", "gender_category", "admission_type",
        "previous_qualification_score", "entrance_exam_score", "primary_language",
        "residence_type", "commute_distance_km", "internet_access_level",
        "device_access_type", "scholarship_flag", "first_generation_student_flag",
        "enrollment_status", "study_mode",
        # Programme and subject
        "degree_level", "subject_type", "credit_count", "theory_hours",
        "practical_hours", "subject_difficulty_level", "subject_prerequisite_count",
        "topic_count", "estimated_subject_hours", "minimum_pass_score",
        "minimum_attendance_pct", "course_delivery_mode", "faculty_experience_years",
        "class_size", "section_capacity",
        # Academic history
        "previous_semester_gpa", "previous_two_semester_gpa",
        "previous_three_semester_gpa", "current_cumulative_gpa",
        "previous_cumulative_gpa", "gpa_trend", "gpa_change_last_semester",
        "previous_subject_score", "previous_related_subject_score",
        "historical_subject_average", "previous_pass_count", "previous_fail_count",
        "previous_backlog_count", "current_backlog_count", "repeated_subject_count",
        "credits_registered_previous_semester", "credits_completed_previous_semester",
        "credits_failed_previous_semester", "previous_improvement_flag",
        "previous_probation_flag",
        # Workload and enrolment
        "registered_credits", "completed_credits_to_date", "subjects_registered",
        "subjects_completed", "subjects_in_progress", "weekly_class_hours",
        "weekly_practical_hours", "total_course_load", "difficult_subject_count",
        "repeat_subject_flag", "attempt_number", "withdrawal_flag", "academic_load_index",
        # Attendance
        "classes_scheduled_to_date", "classes_attended_to_date",
        "classes_missed_to_date", "attendance_pct_to_date",
        "attendance_last_2_weeks_pct", "attendance_last_4_weeks_pct",
        "attendance_previous_semester_pct", "attendance_trend", "attendance_slope",
        "consecutive_absences", "maximum_consecutive_absences", "late_attendance_count",
        "partial_attendance_count", "excused_absence_count", "average_late_minutes",
        "days_since_last_attendance", "projected_final_attendance_pct",
        "attendance_consistency_score", "attendance_decline_flag", "attendance_risk_score",
        # Assessments
        "assessments_scheduled_to_date", "assessments_completed_to_date",
        "assessments_missed", "assessment_completion_rate", "quiz_count",
        "quiz_attempt_count", "quiz_average_score", "quiz_minimum_score",
        "quiz_maximum_score", "quiz_score_stddev", "quiz_score_trend",
        "quiz_last_score", "quiz_improvement_rate", "midterm_score",
        "midterm_percentage", "laboratory_average_score", "practical_average_score",
        "mock_test_average_score", "exam_readiness_score", "question_attempt_rate",
        "question_accuracy_rate", "question_skip_rate", "average_response_time_seconds",
        "assessment_time_management_score", "hint_usage_rate", "retry_rate",
        "assessment_confidence_score",
        # Assignments
        "assignments_assigned", "assignments_submitted", "assignments_missing",
        "assignment_completion_rate", "assignment_average_score",
        "assignment_minimum_score", "assignment_maximum_score",
        "assignment_score_trend", "late_submission_count", "average_days_late",
        "maximum_days_late", "on_time_submission_rate", "resubmission_count",
        "feedback_received_count", "feedback_usage_rate", "assignment_quality_score",
        "assignment_consistency_score",
        # LMS engagement
        "lms_login_count", "lms_active_days", "lms_active_minutes", "lms_pages_viewed",
        "resources_opened", "resources_completed", "resource_completion_rate",
        "videos_started", "videos_completed", "video_completion_rate",
        "video_watch_minutes", "notes_downloaded", "practice_questions_attempted",
        "discussion_posts", "discussion_replies", "faculty_messages_sent",
        "days_since_last_login", "unique_topics_accessed", "engagement_trend",
        "engagement_consistency_score", "lms_engagement_score",
        # Learning sessions and academic behaviour
        "study_session_count", "study_hours_weekly", "average_session_duration",
        "active_time_minutes", "idle_time_minutes", "active_time_ratio",
        "video_pause_count", "video_replay_count", "resource_switch_count",
        "session_interruption_count", "session_dropout_count", "session_completion_rate",
        "practice_completion_rate", "rapid_guess_count", "correct_answer_streak",
        "incorrect_answer_streak", "average_learning_session_score",
        "study_schedule_consistency", "on_task_engagement_score", "engagement_level",
        "deadline_adherence_rate", "submission_reliability_score",
        "task_completion_rate", "practice_persistence_score",
        "retry_after_failure_rate", "help_seeking_frequency", "self_correction_rate",
        "feedback_response_rate", "resource_follow_through_rate",
        "participation_frequency", "learning_consistency_index",
        "academic_responsibility_index", "independent_practice_score",
        "study_plan_adherence_rate",
        # Academic readiness and topic performance
        "baseline_assessment_score", "prerequisite_mastery_score",
        "prior_subject_knowledge_score", "concept_learning_rate",
        "problem_solving_score", "reasoning_question_accuracy",
        "application_question_accuracy", "higher_order_question_accuracy",
        "learning_gain_rate", "topic_mastery_average", "topic_mastery_minimum",
        "topic_mastery_maximum", "topic_mastery_trend", "knowledge_gap_count",
        "prerequisite_gap_count", "academic_readiness_index", "topic_attempt_count",
        "topic_correct_count", "topic_incorrect_count", "topic_accuracy",
        "topic_quiz_score", "topic_assignment_score", "topic_practice_score",
        "topic_average_response_time", "topic_hints_used", "topic_retries",
        "topic_days_since_last_practice", "topic_previous_mastery",
        "topic_current_mastery", "topic_mastery_change", "topic_difficulty_attempted",
        "topic_difficulty_experienced", "topic_prerequisite_mastery",
        "weak_topic_count", "strong_topic_count", "revision_needed_flag", "topic_status",
        # Faculty/class aggregates
        "class_average_previous_gpa", "class_average_attendance",
        "class_attendance_stddev", "class_attendance_trend", "class_quiz_average",
        "class_quiz_stddev", "class_assignment_completion_rate",
        "class_late_submission_rate", "class_midterm_average",
        "class_engagement_average", "class_topic_mastery_average",
        "class_weak_topic_count", "class_high_risk_student_count",
        "class_medium_risk_student_count", "class_low_risk_student_count",
        "class_intervention_count", "syllabus_completion_pct",
        "sessions_completed_pct", "cancelled_session_count",
        # Previous interventions
        "previous_intervention_count", "previous_counselling_flag",
        "previous_remedial_class_flag", "previous_attendance_warning_flag",
        "previous_extra_practice_flag", "score_before_previous_intervention",
        "score_after_previous_intervention", "attendance_before_previous_intervention",
        "attendance_after_previous_intervention", "previous_intervention_gain",
        # Future targets / synthetic labels
        "target_final_gpa", "target_final_cgpa", "target_subject_final_score",
        "target_final_grade", "target_subject_pass_flag", "target_gpa_change",
        "target_improved_flag", "target_semester_failure_flag",
        "target_new_backlog_count", "target_backlog_flag",
        "target_future_low_attendance_flag", "target_academic_probation_flag",
        "target_future_topic_mastery", "target_topic_status",
        "target_recommended_difficulty", "target_final_class_average",
        "target_final_class_pass_rate", "target_class_failure_count",
        "target_class_backlog_count", "target_weak_topic_flag",
        "target_intervention_success_flag", "target_score_gain_after_intervention",
        "cluster_id_reference",
    ]


def describe_fields(fields: list[str]) -> list[dict[str, str]]:
    descriptions = {
        "record_id": "Unique master row identifier.",
        "record_type": "STUDENT_SUBJECT_WEEK for the primary modeling grain.",
        "student_id": "Synthetic student identifier.",
        "snapshot_week": "Prediction snapshot week; only data up to this week is input.",
        "target_final_gpa": "End-of-semester GPA target on a 0-10 scale.",
        "target_subject_final_score": "End-of-semester subject score target on a 0-100 scale.",
        "target_final_grade": "End-of-semester categorical grade target.",
        "target_subject_pass_flag": "Whether the subject is passed at semester end.",
        "target_gpa_change": "End-of-semester GPA minus previous-semester GPA.",
        "target_semester_failure_flag": "Synthetic semester failure label.",
        "target_backlog_flag": "Whether the subject becomes a backlog.",
        "target_future_low_attendance_flag": "Whether projected final attendance falls below the threshold.",
        "target_academic_probation_flag": "Whether the end-of-semester result meets probation criteria.",
        "target_future_topic_mastery": "Future mastery score for the selected topic.",
        "target_recommended_difficulty": "Difficulty level generated from future learning need.",
        "target_final_class_average": "End-of-semester class average target.",
        "target_final_class_pass_rate": "End-of-semester class pass-rate target.",
        "target_weak_topic_flag": "Whether the selected topic is weak at the snapshot.",
        "target_intervention_success_flag": "Whether a prior intervention is followed by measurable gain.",
        "cluster_id_reference": "Reference grouping for validating unsupervised clustering; exclude from clustering inputs.",
    }
    out = []
    for f in fields:
        out.append({
            "column_name": f,
            "description": descriptions.get(f, "Synthetic feature for student and faculty analytics."),
            "role": "target" if f.startswith("target_") else ("reference_output" if f == "cluster_id_reference" else "feature"),
        })
    return out


def model_view_definitions() -> dict[str, dict[str, object]]:
    common_exclusions = [
        "target_*",
        "cluster_id_reference",
        "gender_category",
    ]
    return {
        "gpa_prediction_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_final_gpa", "target_final_cgpa"],
            "exclude_from_features": common_exclusions,
        },
        "subject_score_prediction_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_subject_final_score"],
            "exclude_from_features": common_exclusions,
        },
        "grade_classification_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_final_grade"],
            "exclude_from_features": common_exclusions,
        },
        "pass_fail_prediction_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_subject_pass_flag"],
            "exclude_from_features": common_exclusions,
        },
        "improvement_prediction_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_gpa_change", "target_improved_flag"],
            "exclude_from_features": common_exclusions,
        },
        "semester_failure_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_semester_failure_flag"],
            "exclude_from_features": common_exclusions,
        },
        "backlog_prediction_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_new_backlog_count", "target_backlog_flag"],
            "exclude_from_features": common_exclusions,
        },
        "attendance_risk_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_future_low_attendance_flag"],
            "exclude_from_features": common_exclusions,
        },
        "academic_probation_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_academic_probation_flag"],
            "exclude_from_features": common_exclusions,
        },
        "topic_mastery_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_future_topic_mastery", "target_topic_status"],
            "exclude_from_features": common_exclusions,
        },
        "learning_recommendation_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_recommended_difficulty"],
            "exclude_from_features": common_exclusions,
        },
        "faculty_class_forecast_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": [
                "target_final_class_average",
                "target_final_class_pass_rate",
                "target_class_failure_count",
                "target_class_backlog_count",
            ],
            "exclude_from_features": common_exclusions,
            "training_note": "Aggregate to one row per offering_id and snapshot_week before training.",
        },
        "weak_topic_detection_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": ["target_weak_topic_flag"],
            "exclude_from_features": common_exclusions,
        },
        "intervention_effectiveness_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": [
                "target_intervention_success_flag",
                "target_score_gain_after_intervention",
            ],
            "exclude_from_features": common_exclusions,
            "training_note": "Filter to previous_intervention_count > 0.",
        },
        "student_clustering_dataset": {
            "record_type": "STUDENT_SUBJECT_WEEK",
            "targets": [],
            "exclude_from_features": common_exclusions,
            "evaluation_reference": "cluster_id_reference",
        },
    }


def generate_chunk(start: int, end: int, args, rng, latent: dict[str, np.ndarray]) -> pd.DataFrame:
    idx = np.arange(start, end, dtype=np.int64)
    per_student = args.semesters * args.subjects_per_semester * args.snapshots
    student_ix = idx // per_student
    remainder = idx % per_student
    semester_ix = remainder // (args.subjects_per_semester * args.snapshots)
    remainder = remainder % (args.subjects_per_semester * args.snapshots)
    subject_ix = remainder // args.snapshots
    snapshot_ix = remainder % args.snapshots

    ability = latent["ability"][student_ix]
    consistency = latent["consistency"][student_ix]
    engagement = latent["engagement"][student_ix]
    attendance_tendency = latent["attendance"][student_ix]
    learning_speed = latent["learning_speed"][student_ix]
    support_need = latent["support_need"][student_ix]

    semester_no = semester_ix + 1
    week = WEEKS[snapshot_ix]
    subject_global = semester_ix * args.subjects_per_semester + subject_ix
    difficulty = clip(0.40 + 0.12 * np.sin(subject_global * 1.7) + rng.normal(0, 0.05, end - start), 0.15, 0.85)
    difficulty_level = np.where(difficulty < 0.38, "Easy", np.where(difficulty < 0.62, "Medium", "Hard"))
    topic_number = ((student_ix + subject_global * 13 + snapshot_ix * 7) % 24) + 1

    previous_gpa = clip(5.5 + ability * 1.7 + 0.35 * semester_ix + rng.normal(0, 0.45, end - start), 2.0, 9.8)
    previous_two = clip(previous_gpa - rng.normal(0.05, 0.35, end - start), 1.5, 9.8)
    previous_three = clip(previous_two - rng.normal(0.05, 0.40, end - start), 1.0, 9.8)
    prior_backlogs = np.maximum(0, np.rint(3.2 - ability * 1.8 - consistency * 1.2 + rng.normal(0, 1.0, end - start)).astype(int))
    current_backlogs = np.maximum(0, prior_backlogs - (semester_ix > 0) * rng.binomial(1, 0.15, end - start))
    attendance = clip(71 + 17 * attendance_tendency + 5 * consistency + 2 * ability - 3.5 * difficulty
                      + rng.normal(0, 6.0, end - start) - 1.5 * (week / 16), 35, 100)
    attendance_2w = clip(attendance + rng.normal(0, 5, end - start), 25, 100)
    attendance_4w = clip(attendance + rng.normal(0, 3.5, end - start), 25, 100)
    projected_attendance = clip(attendance + 1.8 * consistency - 2.5 * support_need + rng.normal(0, 3.0, end - start), 30, 100)

    study_hours = clip(4.5 + 3.0 * consistency + 2.0 * ability + 2.0 * engagement - 1.1 * difficulty
                        + rng.normal(0, 2.0, end - start), 0.5, 18)
    quiz_avg = clip(43 + 22 * ability + 10 * consistency + 5 * engagement - 11 * difficulty
                    + rng.normal(0, 9.0, end - start) + 0.8 * week, 0, 100)
    assignment_avg = clip(47 + 17 * ability + 12 * consistency + 5 * engagement - 8 * difficulty
                           + rng.normal(0, 8.0, end - start) + 0.5 * week, 0, 100)
    midterm = clip(39 + 27 * ability + 8 * consistency - 14 * difficulty + rng.normal(0, 10, end - start), 0, 100)
    baseline = clip(43 + 26 * ability + rng.normal(0, 9, end - start), 0, 100)

    active_days = np.maximum(0, np.rint(week * (0.7 + 2.5 * engagement + rng.normal(0, 0.25, end - start))).astype(int))
    login_count = np.maximum(active_days, np.rint(active_days * (1.4 + 2.0 * engagement) + rng.normal(0, 2, end - start)).astype(int))
    active_minutes = np.maximum(10, np.rint(active_days * (28 + 50 * engagement + rng.normal(0, 8, end - start))).astype(int))
    topic_mastery = clip(0.35 * (quiz_avg / 100) + 0.25 * (assignment_avg / 100) + 0.2 * (baseline / 100)
                          + 0.14 * engagement + 0.12 * consistency - 0.12 * difficulty
                          + rng.normal(0, 0.08, end - start), 0, 1)
    topic_mastery_min = clip(topic_mastery - rng.uniform(0.05, 0.25, end - start), 0, 1)
    topic_mastery_max = clip(topic_mastery + rng.uniform(0.05, 0.25, end - start), 0, 1)
    weak_topics = np.maximum(0, np.rint((1 - topic_mastery) * 7 + rng.normal(0, 1.2, end - start)).astype(int))
    strong_topics = np.maximum(0, np.rint(topic_mastery * 6 + rng.normal(0, 1, end - start)).astype(int))
    topic_accuracy = clip(topic_mastery * 100 + rng.normal(0, 9, end - start), 0, 100)

    raw_score = clip(
        0.20 * (previous_gpa * 10)
        + 0.18 * attendance
        + 0.20 * quiz_avg
        + 0.15 * assignment_avg
        + 0.12 * midterm
        + 0.08 * (study_hours / 18 * 100)
        + 0.07 * (topic_mastery * 100)
        - 8 * difficulty
        + rng.normal(0, 7.0, end - start),
        0,
        100,
    )
    # Widen the outcome distribution and retain a realistic lower-performing tail.
    # This avoids a synthetic dataset in which nearly every student passes.
    score = clip((raw_score - 65) * 1.65 + 54, 0, 100)
    final_gpa = clip(
        0.55 * previous_gpa + 0.45 * (score / 10) + rng.normal(0, 0.20, end - start),
        0,
        10,
    )
    final_cgpa = clip((previous_gpa * semester_ix + final_gpa) / (semester_ix + 1), 0, 10)
    gpa_change = final_gpa - previous_gpa
    grade = np.select(
        [score >= 90, score >= 80, score >= 70, score >= 60, score >= 50, score >= 40],
        ["O", "A+", "A", "B+", "B", "C"],
        default="F",
    )
    pass_flag = score >= 40
    future_low_attendance = projected_attendance < 75
    semester_failure = (score < 42) | ((attendance < 60) & (previous_gpa < 5.2))
    probation = (final_gpa < 5.0) | ((prior_backlogs >= 3) & (final_gpa < 6.0))

    intervention_flag = rng.random(end - start) < sigmoid(1.4 * support_need + 0.9 * (1 - ability) - 1.1)
    previous_interventions = intervention_flag.astype(int) * rng.integers(1, 3, end - start)
    intervention_gain = np.where(intervention_flag, clip(1.2 * consistency + 0.8 * engagement + rng.normal(0.5, 1.2, end - start), -3, 8), 0)
    intervention_success = intervention_flag & (intervention_gain > 1.0)

    engagement_level = np.select(
        [engagement < 0.2, engagement < 0.4, engagement < 0.65, engagement < 0.82],
        ["Very low", "Low", "Moderate", "High"],
        default="Very high",
    )
    cluster = np.select(
        [ (ability > 0.68) & (engagement > 0.60),
          (ability > 0.60) & (engagement <= 0.60),
          (ability <= 0.55) & (attendance_tendency < 0.45),
          (ability <= 0.55) & (consistency > 0.55) ],
        ["C1_high_performer", "C2_high_potential_low_engagement",
         "C3_attendance_risk", "C4_consistent_struggler"],
        default="C5_developing",
    )
    predicted_difficulty = np.select(
        [topic_mastery < 0.35, topic_mastery < 0.60],
        ["Beginner", "Intermediate"],
        default="Advanced",
    )
    topic_status = np.select(
        [topic_mastery < 0.35, topic_mastery < 0.60, topic_mastery < 0.80],
        ["Weak", "Developing", "Proficient"],
        default="Mastered",
    )
    future_mastery = clip(topic_mastery + 0.08 * learning_speed + 0.04 * study_hours / 18 - 0.04 * difficulty
                           + rng.normal(0, 0.06, end - start), 0, 1)
    future_topic_status = np.select(
        [future_mastery < 0.35, future_mastery < 0.60, future_mastery < 0.80],
        ["Weak", "Developing", "Proficient"],
        default="Mastered",
    )

    n = end - start
    class_size = np.maximum(25, np.rint(42 + rng.normal(0, 8, n)).astype(int))
    class_avg_prev = clip(previous_gpa + rng.normal(0, 0.35, n), 2, 9.8)
    class_avg_att = clip(attendance + rng.normal(0, 4.5, n), 35, 100)
    class_quiz = clip(quiz_avg + rng.normal(0, 5, n), 0, 100)
    class_assignment = clip(assignment_avg + rng.normal(0, 5, n), 0, 100)
    class_midterm = clip(midterm + rng.normal(0, 5, n), 0, 100)
    class_engagement = clip((engagement * 100) + rng.normal(0, 8, n), 0, 100)
    class_avg_final = clip(score + rng.normal(0, 5, n), 0, 100)
    class_pass_rate = clip(0.52 + 0.004 * (class_avg_final - 50) + rng.normal(0, 0.04, n), 0.05, 0.99)

    frame = pd.DataFrame({
        "record_id": [f"R{i:010d}" for i in idx],
        "record_type": "STUDENT_SUBJECT_WEEK",
        "student_id": [f"S{int(x)+1:07d}" for x in student_ix],
        "faculty_id": [f"F{int(x)+1:05d}" for x in (subject_global % 4000)],
        "department_id": [f"D{int(x % 12)+1:03d}" for x in subject_global],
        "program_id": [f"P{int(x % 36)+1:03d}" for x in subject_global],
        "batch_id": [f"B{2022 + int(x % 5)}" for x in student_ix],
        "semester_id": [f"SEM{int(x)+1:02d}" for x in semester_ix],
        "semester_number": semester_no,
        "academic_year": [2022 + int(x % 5) for x in student_ix],
        "term_name": np.where(semester_no % 2, "Odd", "Even"),
        "offering_id": [f"O{int(x)+1:06d}" for x in subject_global],
        "section_id": [f"SEC{int(x % 8)+1:02d}" for x in student_ix],
        "subject_id": [f"SUB{int(x)+1:04d}" for x in subject_global],
        "topic_id": [f"TOP{int(x)*100 + int(y):06d}" for x, y in zip(subject_global, topic_number)],
        "snapshot_week": week,
        "snapshot_date": [f"{2025 + int(x % 2)}-{((int(y)-1)//4)+1:02d}-{((int(y)-1)%4)*7+1:02d}" for x, y in zip(student_ix, week)],
        "prediction_horizon_days": (16 - week) * 7,
        "student_age_band": np.where(semester_no <= 2, "18-20", np.where(semester_no <= 5, "21-23", "24-26")),
        "gender_category": rng.choice(["Category_A", "Category_B", "Category_C"], n, p=[0.48, 0.48, 0.04]),
        "admission_type": rng.choice(["Regular", "Lateral", "Transfer"], n, p=[0.82, 0.12, 0.06]),
        "previous_qualification_score": clip(58 + 24 * ability + rng.normal(0, 8, n), 30, 100).round(2),
        "entrance_exam_score": clip(50 + 35 * ability + rng.normal(0, 10, n), 0, 100).round(2),
        "primary_language": rng.choice(["English", "Hindi", "Regional"], n, p=[0.45, 0.25, 0.30]),
        "residence_type": rng.choice(["Hostel", "Home", "Shared"], n, p=[0.35, 0.45, 0.20]),
        "commute_distance_km": clip(rng.gamma(2.0, 4.0, n), 0.2, 45).round(1),
        "internet_access_level": np.select([engagement < 0.25, engagement < 0.55], ["Limited", "Standard"], default="Reliable"),
        "device_access_type": rng.choice(["Laptop", "Mobile", "Shared"], n, p=[0.50, 0.40, 0.10]),
        "scholarship_flag": rng.random(n) < (0.15 + 0.10 * support_need),
        "first_generation_student_flag": rng.random(n) < 0.18,
        "enrollment_status": "Active",
        "study_mode": rng.choice(["Full-time", "Part-time"], n, p=[0.92, 0.08]),
        "degree_level": "Undergraduate",
        "subject_type": rng.choice(["Theory", "Laboratory", "Elective", "Practical"], n, p=[0.58, 0.16, 0.16, 0.10]),
        "credit_count": rng.choice([2, 3, 4], n, p=[0.15, 0.70, 0.15]),
        "theory_hours": rng.integers(2, 5, n),
        "practical_hours": rng.integers(0, 4, n),
        "subject_difficulty_level": difficulty_level,
        "subject_prerequisite_count": np.maximum(0, np.rint(2 * difficulty + rng.normal(0, 0.6, n)).astype(int)),
        "topic_count": 24,
        "estimated_subject_hours": np.rint(30 + 25 * difficulty).astype(int),
        "minimum_pass_score": 40,
        "minimum_attendance_pct": 75,
        "course_delivery_mode": rng.choice(["In-person", "Hybrid", "Online"], n, p=[0.70, 0.20, 0.10]),
        "faculty_experience_years": np.clip(2 + (subject_global % 18) + rng.normal(0, 2, n), 1, 28).round(1),
        "class_size": class_size,
        "section_capacity": class_size + rng.integers(2, 15, n),
        "previous_semester_gpa": previous_gpa.round(2),
        "previous_two_semester_gpa": previous_two.round(2),
        "previous_three_semester_gpa": previous_three.round(2),
        "current_cumulative_gpa": clip(previous_gpa + 0.15 * semester_ix + rng.normal(0, 0.12, n), 0, 10).round(2),
        "previous_cumulative_gpa": clip(previous_gpa - 0.10 + rng.normal(0, 0.15, n), 0, 10).round(2),
        "gpa_trend": (previous_gpa - previous_three).round(2),
        "gpa_change_last_semester": rng.normal(0.15, 0.45, n).round(2),
        "previous_subject_score": clip(previous_gpa * 10 + rng.normal(0, 8, n), 0, 100).round(2),
        "previous_related_subject_score": clip(previous_gpa * 10 + ability * 5 + rng.normal(0, 8, n), 0, 100).round(2),
        "historical_subject_average": clip(48 + 25 * ability - 10 * difficulty + rng.normal(0, 7, n), 0, 100).round(2),
        "previous_pass_count": np.maximum(0, np.rint(semester_ix * (0.7 + ability * 0.3)).astype(int)),
        "previous_fail_count": prior_backlogs,
        "previous_backlog_count": prior_backlogs,
        "current_backlog_count": current_backlogs,
        "repeated_subject_count": np.maximum(0, prior_backlogs - 1),
        "credits_registered_previous_semester": np.where(semester_ix == 0, 0, 18 + (student_ix % 5)),
        "credits_completed_previous_semester": np.where(semester_ix == 0, 0, np.maximum(0, 18 + (student_ix % 5) - prior_backlogs * 3)),
        "credits_failed_previous_semester": prior_backlogs * 3,
        "previous_improvement_flag": previous_gpa > previous_three,
        "previous_probation_flag": previous_gpa < 5.0,
        "registered_credits": 18 + (subject_global % 5),
        "completed_credits_to_date": np.maximum(0, semester_ix * 18 - prior_backlogs * 3),
        "subjects_registered": 5,
        "subjects_completed": np.maximum(0, 5 - prior_backlogs),
        "subjects_in_progress": 5,
        "weekly_class_hours": np.rint(12 + 3 * difficulty).astype(int),
        "weekly_practical_hours": np.rint(2 + 2 * (subject_global % 2)).astype(int),
        "total_course_load": clip(0.7 + 0.15 * (18 + (subject_global % 5)) / 20 + 0.1 * difficulty, 0.5, 1.4).round(2),
        "difficult_subject_count": np.maximum(0, np.rint(semester_ix + difficulty * 3 + rng.normal(0, 1, n)).astype(int)),
        "repeat_subject_flag": prior_backlogs > 0,
        "attempt_number": 1 + (prior_backlogs > 0).astype(int),
        "withdrawal_flag": False,
        "academic_load_index": clip(0.8 + 0.25 * difficulty + 0.08 * (18 + (subject_global % 5)) / 20, 0.5, 1.5).round(2),
        "classes_scheduled_to_date": np.maximum(1, np.rint(week * (3 + difficulty)).astype(int)),
        "classes_attended_to_date": np.maximum(0, np.rint(np.maximum(1, week * (3 + difficulty)) * attendance / 100).astype(int)),
        "classes_missed_to_date": np.maximum(0, np.rint(np.maximum(1, week * (3 + difficulty)) * (1 - attendance / 100)).astype(int)),
        "attendance_pct_to_date": attendance.round(2),
        "attendance_last_2_weeks_pct": attendance_2w.round(2),
        "attendance_last_4_weeks_pct": attendance_4w.round(2),
        "attendance_previous_semester_pct": clip(attendance + rng.normal(0, 5, n), 35, 100).round(2),
        "attendance_trend": (attendance_2w - attendance_4w).round(2),
        "attendance_slope": rng.normal(0, 0.4, n).round(3),
        "consecutive_absences": np.maximum(0, np.rint((100 - attendance) / 12 + rng.normal(0, 1, n)).astype(int)),
        "maximum_consecutive_absences": np.maximum(0, np.rint((100 - attendance) / 8 + rng.normal(0, 1.5, n)).astype(int)),
        "late_attendance_count": np.maximum(0, np.rint((100 - attendance) / 18 + rng.normal(0, 1, n)).astype(int)),
        "partial_attendance_count": np.maximum(0, np.rint((100 - attendance) / 22 + rng.normal(0, 1, n)).astype(int)),
        "excused_absence_count": rng.poisson(0.4, n),
        "average_late_minutes": clip((100 - attendance) / 4 + rng.normal(0, 3, n), 0, 30).round(1),
        "days_since_last_attendance": np.maximum(0, np.rint((100 - attendance) / 10 + rng.normal(0, 1.5, n)).astype(int)),
        "projected_final_attendance_pct": projected_attendance.round(2),
        "attendance_consistency_score": clip(0.4 + 0.5 * attendance_tendency + 0.1 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "attendance_decline_flag": projected_attendance < attendance - 3,
        "attendance_risk_score": clip((80 - attendance) / 35 + support_need * 0.25, 0, 1).round(3),
        "assessments_scheduled_to_date": np.maximum(1, np.rint(week / 4 * 3).astype(int)),
        "assessments_completed_to_date": np.maximum(0, np.rint(week / 4 * 3 * (0.75 + 0.25 * consistency)).astype(int)),
        "assessments_missed": np.maximum(0, np.rint((week / 4 * 3) * (1 - consistency) * 0.5).astype(int)),
        "assessment_completion_rate": clip(0.75 + 0.25 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "quiz_count": np.maximum(1, np.rint(week / 3).astype(int)),
        "quiz_attempt_count": np.maximum(1, np.rint(week / 3 * (0.8 + 0.4 * consistency)).astype(int)),
        "quiz_average_score": quiz_avg.round(2),
        "quiz_minimum_score": clip(quiz_avg - rng.uniform(12, 28, n), 0, 100).round(2),
        "quiz_maximum_score": clip(quiz_avg + rng.uniform(5, 20, n), 0, 100).round(2),
        "quiz_score_stddev": clip(15 - consistency * 8 + rng.normal(0, 2, n), 1, 25).round(2),
        "quiz_score_trend": rng.normal(0.25, 1.2, n).round(3),
        "quiz_last_score": clip(quiz_avg + rng.normal(0, 10, n), 0, 100).round(2),
        "quiz_improvement_rate": rng.normal(0.08 + 0.12 * learning_speed, 0.1, n).round(3),
        "midterm_score": midterm.round(2),
        "midterm_percentage": midterm.round(2),
        "laboratory_average_score": clip(assignment_avg + rng.normal(2, 7, n), 0, 100).round(2),
        "practical_average_score": clip(assignment_avg + rng.normal(0, 8, n), 0, 100).round(2),
        "mock_test_average_score": clip(quiz_avg + rng.normal(0, 10, n), 0, 100).round(2),
        "exam_readiness_score": clip(0.45 * quiz_avg + 0.35 * midterm + 0.20 * assignment_avg, 0, 100).round(2),
        "question_attempt_rate": clip(0.65 + 0.25 * engagement + rng.normal(0, 0.08, n), 0, 1).round(3),
        "question_accuracy_rate": (topic_accuracy / 100).round(3),
        "question_skip_rate": clip(0.18 - 0.12 * ability + rng.normal(0, 0.04, n), 0, 1).round(3),
        "average_response_time_seconds": clip(65 - 20 * ability + 12 * difficulty + rng.normal(0, 10, n), 8, 180).round(1),
        "assessment_time_management_score": clip(0.45 + 0.35 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "hint_usage_rate": clip(0.35 - 0.18 * ability + 0.12 * difficulty + rng.normal(0, 0.05, n), 0, 1).round(3),
        "retry_rate": clip(0.2 + 0.25 * consistency + rng.normal(0, 0.07, n), 0, 1).round(3),
        "assessment_confidence_score": clip(0.35 + 0.45 * ability + 0.1 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "assignments_assigned": np.maximum(1, np.rint(week / 4 * 2).astype(int)),
        "assignments_submitted": np.maximum(0, np.rint(week / 4 * 2 * (0.72 + 0.28 * consistency)).astype(int)),
        "assignments_missing": np.maximum(0, np.rint(week / 4 * 2 * (1 - consistency) * 0.45).astype(int)),
        "assignment_completion_rate": clip(0.72 + 0.28 * consistency + rng.normal(0, 0.07, n), 0, 1).round(3),
        "assignment_average_score": assignment_avg.round(2),
        "assignment_minimum_score": clip(assignment_avg - rng.uniform(10, 25, n), 0, 100).round(2),
        "assignment_maximum_score": clip(assignment_avg + rng.uniform(5, 18, n), 0, 100).round(2),
        "assignment_score_trend": rng.normal(0.12, 0.9, n).round(3),
        "late_submission_count": np.maximum(0, np.rint((1 - consistency) * 4 + rng.normal(0, 1, n)).astype(int)),
        "average_days_late": clip((1 - consistency) * 3 + rng.normal(0, 0.7, n), 0, 7).round(2),
        "maximum_days_late": clip((1 - consistency) * 7 + rng.normal(0, 1.5, n), 0, 15).round(2),
        "on_time_submission_rate": clip(0.65 + 0.35 * consistency + rng.normal(0, 0.07, n), 0, 1).round(3),
        "resubmission_count": np.maximum(0, np.rint((1 - ability) * 2 + rng.normal(0, 0.8, n)).astype(int)),
        "feedback_received_count": np.maximum(0, np.rint(week / 5 * 2).astype(int)),
        "feedback_usage_rate": clip(0.3 + 0.5 * consistency + rng.normal(0, 0.1, n), 0, 1).round(3),
        "assignment_quality_score": clip(assignment_avg / 100 + rng.normal(0, 0.07, n), 0, 1).round(3),
        "assignment_consistency_score": clip(0.4 + 0.5 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "lms_login_count": login_count,
        "lms_active_days": active_days,
        "lms_active_minutes": active_minutes,
        "lms_pages_viewed": np.maximum(0, np.rint(active_minutes / 4 + rng.normal(0, 5, n)).astype(int)),
        "resources_opened": np.maximum(0, np.rint(active_days * (1 + 3 * engagement)).astype(int)),
        "resources_completed": np.maximum(0, np.rint(active_days * (0.7 + 2.5 * engagement)).astype(int)),
        "resource_completion_rate": clip(0.45 + 0.4 * engagement + rng.normal(0, 0.08, n), 0, 1).round(3),
        "videos_started": np.maximum(0, np.rint(active_days * (0.4 + 1.5 * engagement)).astype(int)),
        "videos_completed": np.maximum(0, np.rint(active_days * (0.3 + 1.2 * engagement)).astype(int)),
        "video_completion_rate": clip(0.35 + 0.5 * engagement + rng.normal(0, 0.08, n), 0, 1).round(3),
        "video_watch_minutes": np.maximum(0, np.rint(active_minutes * 0.35).astype(int)),
        "notes_downloaded": np.maximum(0, np.rint(active_days * (0.2 + 0.8 * engagement)).astype(int)),
        "practice_questions_attempted": np.maximum(0, np.rint(active_days * (2 + 8 * engagement)).astype(int)),
        "discussion_posts": np.maximum(0, np.rint(week * engagement * 0.4).astype(int)),
        "discussion_replies": np.maximum(0, np.rint(week * engagement * 0.6).astype(int)),
        "faculty_messages_sent": np.maximum(0, np.rint(support_need * 2 + rng.normal(0, 0.8, n)).astype(int)),
        "days_since_last_login": np.maximum(0, np.rint((1 - engagement) * 8 + rng.normal(0, 1, n)).astype(int)),
        "unique_topics_accessed": np.maximum(1, np.rint(week * (0.5 + engagement)).astype(int)),
        "engagement_trend": rng.normal(0.2 * (engagement - 0.5), 0.15, n).round(3),
        "engagement_consistency_score": clip(0.3 + 0.55 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "lms_engagement_score": clip(0.4 * engagement + 0.35 * consistency + 0.25 * (active_days / np.maximum(1, week)), 0, 1).round(3),
        "study_session_count": np.maximum(1, np.rint(week * (0.5 + 2.2 * consistency)).astype(int)),
        "study_hours_weekly": study_hours.round(2),
        "average_session_duration": clip(30 + 40 * consistency + rng.normal(0, 10, n), 10, 120).round(1),
        "active_time_minutes": np.maximum(5, np.rint(study_hours * 60 * (0.55 + 0.35 * engagement)).astype(int)),
        "idle_time_minutes": np.maximum(0, np.rint(study_hours * 60 - study_hours * 60 * (0.55 + 0.35 * engagement)).astype(int)),
        "active_time_ratio": clip(0.55 + 0.35 * engagement + rng.normal(0, 0.07, n), 0, 1).round(3),
        "video_pause_count": np.maximum(0, np.rint((1 - consistency) * 5 + rng.normal(0, 1.2, n)).astype(int)),
        "video_replay_count": np.maximum(0, np.rint((1 - ability) * 3 + rng.normal(0, 1, n)).astype(int)),
        "resource_switch_count": np.maximum(0, np.rint((1 - consistency) * 4 + rng.normal(0, 1.2, n)).astype(int)),
        "session_interruption_count": np.maximum(0, np.rint((1 - consistency) * 3 + rng.normal(0, 0.8, n)).astype(int)),
        "session_dropout_count": np.maximum(0, np.rint((1 - engagement) * 3 + rng.normal(0, 0.7, n)).astype(int)),
        "session_completion_rate": clip(0.5 + 0.4 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "practice_completion_rate": clip(0.45 + 0.45 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "rapid_guess_count": np.maximum(0, np.rint((1 - ability) * 4 + rng.normal(0, 1, n)).astype(int)),
        "correct_answer_streak": np.maximum(0, np.rint(2 + 8 * ability + rng.normal(0, 2, n)).astype(int)),
        "incorrect_answer_streak": np.maximum(0, np.rint(1 + 5 * (1 - ability) + rng.normal(0, 1.5, n)).astype(int)),
        "average_learning_session_score": clip(topic_accuracy + rng.normal(0, 8, n), 0, 100).round(2),
        "study_schedule_consistency": clip(0.35 + 0.55 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "on_task_engagement_score": clip(0.25 + 0.5 * engagement + 0.25 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "engagement_level": engagement_level,
        "deadline_adherence_rate": clip(0.45 + 0.5 * consistency + rng.normal(0, 0.07, n), 0, 1).round(3),
        "submission_reliability_score": clip(0.4 + 0.5 * consistency + rng.normal(0, 0.07, n), 0, 1).round(3),
        "task_completion_rate": clip(0.45 + 0.45 * consistency + 0.1 * engagement + rng.normal(0, 0.06, n), 0, 1).round(3),
        "practice_persistence_score": clip(0.35 + 0.5 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "retry_after_failure_rate": clip(0.2 + 0.55 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "help_seeking_frequency": clip(0.1 + 0.6 * support_need + rng.normal(0, 0.1, n), 0, 1).round(3),
        "self_correction_rate": clip(0.2 + 0.55 * ability + rng.normal(0, 0.08, n), 0, 1).round(3),
        "feedback_response_rate": clip(0.3 + 0.55 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "resource_follow_through_rate": clip(0.35 + 0.5 * engagement + rng.normal(0, 0.08, n), 0, 1).round(3),
        "participation_frequency": clip(0.2 + 0.65 * engagement + rng.normal(0, 0.08, n), 0, 1).round(3),
        "learning_consistency_index": clip(0.35 + 0.45 * consistency + 0.2 * engagement + rng.normal(0, 0.07, n), 0, 1).round(3),
        "academic_responsibility_index": clip(0.35 + 0.55 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "independent_practice_score": clip(0.25 + 0.6 * ability + 0.15 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "study_plan_adherence_rate": clip(0.35 + 0.55 * consistency + rng.normal(0, 0.08, n), 0, 1).round(3),
        "baseline_assessment_score": baseline.round(2),
        "prerequisite_mastery_score": clip(baseline / 100 - 0.15 * difficulty + rng.normal(0, 0.06, n), 0, 1).round(3),
        "prior_subject_knowledge_score": clip(0.5 + 0.4 * ability + rng.normal(0, 0.08, n), 0, 1).round(3),
        "concept_learning_rate": clip(0.25 + 0.6 * learning_speed + rng.normal(0, 0.08, n), 0, 1).round(3),
        "problem_solving_score": clip(0.35 + 0.55 * ability + rng.normal(0, 0.08, n), 0, 1).round(3),
        "reasoning_question_accuracy": clip(0.35 + 0.5 * ability + rng.normal(0, 0.08, n), 0, 1).round(3),
        "application_question_accuracy": clip(0.35 + 0.5 * ability - 0.08 * difficulty + rng.normal(0, 0.08, n), 0, 1).round(3),
        "higher_order_question_accuracy": clip(0.25 + 0.5 * ability - 0.12 * difficulty + rng.normal(0, 0.08, n), 0, 1).round(3),
        "learning_gain_rate": clip(0.15 + 0.55 * learning_speed + rng.normal(0, 0.08, n), 0, 1).round(3),
        "topic_mastery_average": topic_mastery.round(3),
        "topic_mastery_minimum": topic_mastery_min.round(3),
        "topic_mastery_maximum": topic_mastery_max.round(3),
        "topic_mastery_trend": rng.normal(0.02 + 0.08 * learning_speed, 0.04, n).round(3),
        "knowledge_gap_count": weak_topics,
        "prerequisite_gap_count": np.maximum(0, np.rint((1 - baseline / 100) * 4 + rng.normal(0, 0.8, n)).astype(int)),
        "academic_readiness_index": clip(0.45 * ability + 0.25 * learning_speed + 0.2 * consistency + 0.1 * engagement + rng.normal(0, 0.07, n), 0, 1).round(3),
        "topic_attempt_count": np.maximum(1, np.rint(1 + 5 * engagement + rng.normal(0, 1, n)).astype(int)),
        "topic_correct_count": np.maximum(0, np.rint(np.maximum(1, np.rint(1 + 5 * engagement)) * topic_accuracy / 100).astype(int)),
        "topic_incorrect_count": np.maximum(0, np.rint(1 + 5 * engagement).astype(int) - np.rint(np.maximum(1, np.rint(1 + 5 * engagement)) * topic_accuracy / 100).astype(int)),
        "topic_accuracy": topic_accuracy.round(2),
        "topic_quiz_score": clip(quiz_avg + rng.normal(0, 7, n), 0, 100).round(2),
        "topic_assignment_score": clip(assignment_avg + rng.normal(0, 7, n), 0, 100).round(2),
        "topic_practice_score": clip(topic_accuracy + rng.normal(0, 7, n), 0, 100).round(2),
        "topic_average_response_time": clip(75 - 20 * ability + 15 * difficulty + rng.normal(0, 10, n), 8, 180).round(1),
        "topic_hints_used": np.maximum(0, np.rint((1 - ability) * 4 + rng.normal(0, 1, n)).astype(int)),
        "topic_retries": np.maximum(0, np.rint(consistency * 4 + rng.normal(0, 1, n)).astype(int)),
        "topic_days_since_last_practice": np.maximum(0, np.rint((1 - engagement) * 10 + rng.normal(0, 2, n)).astype(int)),
        "topic_previous_mastery": clip(topic_mastery - rng.normal(0.04, 0.08, n), 0, 1).round(3),
        "topic_current_mastery": topic_mastery.round(3),
        "topic_mastery_change": rng.normal(0.03 + 0.06 * learning_speed, 0.05, n).round(3),
        "topic_difficulty_attempted": predicted_difficulty,
        "topic_difficulty_experienced": np.select([difficulty < 0.38, difficulty < 0.62], ["Easy", "Medium"], default="Hard"),
        "topic_prerequisite_mastery": clip(topic_mastery - 0.08 * difficulty + rng.normal(0, 0.05, n), 0, 1).round(3),
        "weak_topic_count": weak_topics,
        "strong_topic_count": strong_topics,
        "revision_needed_flag": topic_mastery < 0.60,
        "topic_status": topic_status,
        "class_average_previous_gpa": class_avg_prev.round(2),
        "class_average_attendance": class_avg_att.round(2),
        "class_attendance_stddev": clip(5 + (1 - consistency) * 6 + rng.normal(0, 1, n), 1, 18).round(2),
        "class_attendance_trend": rng.normal(0, 0.6, n).round(3),
        "class_quiz_average": class_quiz.round(2),
        "class_quiz_stddev": clip(7 + (1 - ability) * 6 + rng.normal(0, 1.5, n), 2, 20).round(2),
        "class_assignment_completion_rate": clip(0.65 + 0.25 * consistency + rng.normal(0, 0.06, n), 0, 1).round(3),
        "class_late_submission_rate": clip(0.30 - 0.20 * consistency + rng.normal(0, 0.05, n), 0, 1).round(3),
        "class_midterm_average": class_midterm.round(2),
        "class_engagement_average": class_engagement.round(2),
        "class_topic_mastery_average": clip(topic_mastery * 100 + rng.normal(0, 6, n), 0, 100).round(2),
        "class_weak_topic_count": np.maximum(0, np.rint(weak_topics + rng.normal(0, 2, n)).astype(int)),
        "class_high_risk_student_count": np.maximum(0, np.rint(class_size * (1 - class_pass_rate) * 0.45).astype(int)),
        "class_medium_risk_student_count": np.maximum(0, np.rint(class_size * (1 - class_pass_rate) * 0.35).astype(int)),
        "class_low_risk_student_count": np.maximum(0, class_size - np.rint(class_size * (1 - class_pass_rate) * 0.8).astype(int)),
        "class_intervention_count": np.maximum(0, np.rint(class_size * support_need * 0.12).astype(int)),
        "syllabus_completion_pct": clip(week / 16 * 100 + rng.normal(0, 4, n), 0, 100).round(2),
        "sessions_completed_pct": clip(week / 16 * 100 + rng.normal(0, 3, n), 0, 100).round(2),
        "cancelled_session_count": np.maximum(0, rng.poisson(0.4, n)),
        "previous_intervention_count": previous_interventions,
        "previous_counselling_flag": intervention_flag & (rng.random(n) < 0.40),
        "previous_remedial_class_flag": intervention_flag & (rng.random(n) < 0.30),
        "previous_attendance_warning_flag": intervention_flag & (rng.random(n) < 0.35),
        "previous_extra_practice_flag": intervention_flag & (rng.random(n) < 0.50),
        "score_before_previous_intervention": clip(score - intervention_gain, 0, 100).round(2),
        "score_after_previous_intervention": score.round(2),
        "attendance_before_previous_intervention": clip(attendance - intervention_gain * 0.8, 0, 100).round(2),
        "attendance_after_previous_intervention": attendance.round(2),
        "previous_intervention_gain": intervention_gain.round(2),
        "target_final_gpa": final_gpa.round(2),
        "target_final_cgpa": final_cgpa.round(2),
        "target_subject_final_score": score.round(2),
        "target_final_grade": grade,
        "target_subject_pass_flag": pass_flag,
        "target_gpa_change": gpa_change.round(2),
        "target_improved_flag": gpa_change > 0.20,
        "target_semester_failure_flag": semester_failure,
        "target_new_backlog_count": (~pass_flag).astype(int),
        "target_backlog_flag": ~pass_flag,
        "target_future_low_attendance_flag": future_low_attendance,
        "target_academic_probation_flag": probation,
        "target_future_topic_mastery": future_mastery.round(3),
        "target_topic_status": future_topic_status,
        "target_recommended_difficulty": predicted_difficulty,
        "target_final_class_average": class_avg_final.round(2),
        "target_final_class_pass_rate": class_pass_rate.round(3),
        "target_class_failure_count": np.maximum(0, np.rint(class_size * (1 - class_pass_rate)).astype(int)),
        "target_class_backlog_count": np.maximum(0, np.rint(class_size * (1 - class_pass_rate) * 0.75).astype(int)),
        "target_weak_topic_flag": topic_mastery < 0.60,
        "target_intervention_success_flag": intervention_success,
        "target_score_gain_after_intervention": intervention_gain.round(2),
        "cluster_id_reference": cluster,
    })
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a large synthetic student/faculty analytics master dataset.")
    parser.add_argument("--output-dir", default="outputs/student_faculty_analytics", help="Output directory.")
    parser.add_argument("--rows", type=int, default=100_000, help="Rows to generate. Use 24000000 for the full suggested scale.")
    parser.add_argument("--students", type=int, default=10_000, help="Synthetic students available in the generated population.")
    parser.add_argument("--semesters", type=int, default=6)
    parser.add_argument("--subjects-per-semester", type=int, default=5)
    parser.add_argument("--snapshots", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260725)
    args = parser.parse_args()

    args.rows = min(args.rows, args.students * args.semesters * args.subjects_per_semester * args.snapshots)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    latent = {
        "ability": clip(rng.beta(5, 3, args.students), 0.05, 0.98),
        "consistency": clip(rng.beta(4, 3, args.students), 0.05, 0.98),
        "engagement": clip(rng.beta(3, 3, args.students), 0.03, 0.98),
        "attendance": clip(rng.beta(5, 2, args.students), 0.05, 0.98),
        "learning_speed": clip(rng.beta(4, 4, args.students), 0.05, 0.98),
        "support_need": clip(rng.beta(3, 5, args.students), 0.02, 0.98),
    }

    master_dir = out / "master_dataset"
    master_dir.mkdir(parents=True, exist_ok=True)
    fields = make_fields()
    part_files = []
    for part_number, start in enumerate(range(0, args.rows, args.chunk_size), start=1):
        end = min(args.rows, start + args.chunk_size)
        chunk = generate_chunk(start, end, args, rng, latent)
        chunk = chunk.reindex(columns=fields)
        part_path = master_dir / f"part_{part_number:05d}.csv.gz"
        chunk.to_csv(part_path, index=False, compression="gzip")
        part_files.append(str(part_path))
        print(f"generated {end:,}/{args.rows:,} rows")
        del chunk
        gc.collect()

    dictionary_path = out / "data_dictionary.csv"
    pd.DataFrame(describe_fields(fields)).to_csv(dictionary_path, index=False)
    view_path = out / "model_view_definitions.json"
    with view_path.open("w", encoding="utf-8") as f:
        json.dump(model_view_definitions(), f, indent=2)
    summary = {
        "rows": args.rows,
        "columns": len(fields),
        "seed": args.seed,
        "student_population": args.students,
        "semesters": args.semesters,
        "subjects_per_semester": args.subjects_per_semester,
        "prediction_snapshots": WEEKS[:args.snapshots].tolist(),
        "grain": "one student + one subject + one semester + one prediction snapshot week",
        "master_directory": str(master_dir),
        "master_parts": len(part_files),
        "master_file_pattern": "master_dataset/part_*.csv.gz",
        "dictionary_file": str(dictionary_path),
        "model_view_definitions": str(view_path),
        "note": "Target columns represent future outcomes. Do not use target_* or cluster_id_reference as model inputs.",
    }
    with (out / "generation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
