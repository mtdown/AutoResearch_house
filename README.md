# Home Credit Autoresearch

This project adapts the autoresearch pattern to Kaggle Home Credit Default Risk.
The fixed benchmark lives in `prepare.py`; the autonomous experiment loop edits
only `train.py`.

The task is binary default-risk prediction. The local metric is validation
ROC-AUC, matching the Kaggle competition objective. Higher `val_auc` is better.

## Data

The default relative data directory is:

```text
input/home-credit-default-risk
```

For this machine, the confirmed local CSV directory is:

```text
F:\job\kaggle\home-credit-default-risk
```

`prepare.py` expects the two main files:

```text
application_train.csv
application_test.csv
```

When present, it also uses the standard Home Credit auxiliary tables:

```text
bureau.csv
bureau_balance.csv
previous_application.csv
POS_CASH_balance.csv
installments_payments.csv
credit_card_balance.csv
```

Auxiliary tables are part of the intended benchmark direction. They are joined
through fixed, target-free applicant-level aggregations, recency aggregations,
and month-window aggregations.

## Setup

Use the installed Conda `py310` environment:

```bash
conda run -n py310 python prepare.py --input-dir F:\job\kaggle\home-credit-default-risk
conda run -n py310 python train.py
```

For a short code-path sanity check:

```bash
conda run -n py310 python train.py --smoke-test
```

The relative-path variant remains available if the Kaggle files are copied into
the project:

```bash
conda run -n py310 python prepare.py --input-dir input/home-credit-default-risk
conda run -n py310 python train.py
```

## File Roles

- `prepare.py` fixes the benchmark: data reading, auxiliary-table aggregation,
  train/validation split, preprocessing, saved arrays, submission format, and
  ROC-AUC metric.
- `train.py` is the research sandbox: LightGBM baseline, feature group
  selection, class imbalance handling, model-specific preprocessing, stacking,
  and blending.
- `program.md` is the autonomous experiment protocol.
- `results.tsv` records experiment outcomes.

## Output

`train.py` prints a final summary like:

```text
---
val_auc:          0.742000
training_seconds: 300.0
total_seconds:    305.0
peak_vram_mb:     0.0
peak_memory_mb:   1200.0
num_steps:        900
phase:            phase1
model_family:     lightgbm
feature_config:   all_prepared_features
feature_groups:   all
exclude_groups:   none
num_features:     2200
best_iteration:   900
submission:       submission.csv
```

The run also writes:

- `submission.csv`
- `val_predictions.csv`
- `feature_importance.csv`
- `lightgbm_model.txt`
- `run_metadata.json`

## Results Log

`results.tsv` uses tab-separated values:

```text
commit	phase	val_auc	memory_gb	status	description
```
