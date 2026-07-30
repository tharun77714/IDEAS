# Student and Faculty Analytics Synthetic Dataset

This folder contains a reproducible, million-row synthetic master dataset for the student/faculty predictive-analytics project.

## Dataset grain

Each row represents:

`one student + one subject + one semester + one prediction snapshot week`

The master data is split into compressed partitions:

`master_dataset/part_*.csv.gz`

There are 40 partitions with 25,000 rows each, 288 columns, and 1,000,000 total rows.

## Included prediction targets

- GPA prediction
- Subject score prediction
- Grade classification
- Pass/fail prediction
- Improvement prediction
- Semester failure prediction
- Backlog prediction
- Attendance risk prediction
- Academic probation prediction
- Topic mastery prediction
- Learning recommendation support
- Faculty class forecasting
- Weak-topic detection
- Intervention effectiveness
- Student clustering reference grouping

## Important modelling rule

The `target_*` columns are future outcomes and must not be used as input features. The `cluster_id_reference` column is only a reference grouping for checking an unsupervised clustering result; it must also be excluded from clustering inputs.

Split training and testing by `student_id`, not by random rows, because each student appears in multiple semester and snapshot rows.

## Files

- `master_dataset/part_*.csv.gz` — compressed master data partitions
- `data_dictionary.csv` — column definitions and feature/target roles
- `model_view_definitions.json` — the 15 requested model views and their target columns
- `generation_summary.json` — row count, scale and reproducibility details
- `generate_student_analytics.py` — configurable generator used to create the data

The generator can create a smaller validation sample or a larger run by changing `--rows`.
