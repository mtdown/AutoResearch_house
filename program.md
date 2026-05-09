# Home Credit Autoresearch Program

This document is the research protocol for the Kaggle Home Credit Default Risk
task. It tells an autonomous agent what to optimize, what it may change, and the
order in which research should proceed.

The task is binary default-risk prediction. The local objective is to maximize
validation ROC-AUC. The Kaggle submission output is the probability of
`TARGET = 1`.

## Fixed Boundary

`prepare.py` is the benchmark harness. It defines:

- CSV loading
- applicant-level joins
- standard auxiliary-table aggregations
- recency and month-window aggregations
- train/validation split
- preprocessing
- saved prepared arrays
- submission writer
- ROC-AUC metric

`prepare.py` is frozen during autoresearch. Do not modify it in the experiment
loop.

`train.py` is the only file to modify during autoresearch. It owns:

- model family
- feature group selection over prepared columns
- model-specific preprocessing
- class imbalance handling
- training strategy
- validation-time model selection
- OOF stacking
- blending and ensembling

`program.md` is the instruction manual. `results.tsv` is the experiment log.

## Data Assumption

The prepared benchmark may use these Home Credit files when present:

- `application_train.csv`
- `application_test.csv`
- `bureau.csv`
- `bureau_balance.csv`
- `previous_application.csv`
- `POS_CASH_balance.csv`
- `installments_payments.csv`
- `credit_card_balance.csv`

Optional files such as `sample_submission.csv` may be used only to confirm
submission format.

On this machine, the confirmed local CSV directory is:

```text
F:\job\kaggle\home-credit-default-risk
```

The default relative directory `input/home-credit-default-risk` is still valid
if the Kaggle files are copied into the project.

## Absolute Rules

During autoresearch:

- Modify only `train.py`.
- Do not modify `prepare.py`.
- Do not change train/validation/test rows.
- Do not change fold assignments if folds are provided.
- Do not change ROC-AUC.
- Do not use validation labels to build features.
- Do not train on validation labels.
- Do not use test labels or leaderboard feedback as modeling signal.
- Do not silently drop failed experiments.
- Do not install new packages inside the experiment loop.

If a dependency is missing for a desired model family, record the blocked idea
and continue with available models.

## Research Strategy

The main line is LightGBM first. Winning Home Credit solutions consistently
relied on strong tree models, broad auxiliary-table aggregations, careful
recency features, OOF predictions, and diverse ensembles. This program follows
that order.

Do not begin with neural networks or large ensembles. First find the best
LightGBM feature/data-processing configuration. Only then explore model
diversity and stacking.

## Phase 0: Setup and Baseline

Goal: prove the loop works and create a reference score.

Required actions:

1. Read `README.md`, `prepare.py`, `train.py`, `program.md`, and prior
   `results.tsv` if present.
2. Confirm prepared data exists.
3. If prepared data is missing, run:

   ```bash
   conda run -n py310 python prepare.py --input-dir F:\job\kaggle\home-credit-default-risk
   ```

4. Run the current `train.py` unchanged:

   ```bash
   conda run -n py310 python train.py > run.log 2>&1
   ```

5. Record the baseline in `results.tsv`.

Exit condition:

- A baseline row exists with `status=keep`.

Do not tune anything before this row is recorded.

## Phase 1: LightGBM Core Baseline

Goal: make LightGBM the primary benchmark model.

Required experiment types:

- Replace or add a LightGBM training path if available.
- Keep the first LightGBM version simple.
- Use validation ROC-AUC for early stopping or model selection.
- Produce validation predictions and test predictions.
- Print `model_family: lightgbm`.

Explore:

- `num_leaves`
- `max_depth`
- `learning_rate`
- `min_data_in_leaf`
- `feature_fraction`
- `bagging_fraction`
- `lambda_l1`
- `lambda_l2`
- `scale_pos_weight` or sample weights
- GBDT vs DART if supported

Decision rules:

- Keep a simple LightGBM model if it beats the baseline.
- If LightGBM is unavailable, record the blocked experiment and use the best
  available tree-like or neural baseline until dependencies are resolved.

Exit condition:

- There is a stable LightGBM or fallback core model with a recorded best score.

## Phase 2: Prepared Feature Group Ablation

Goal: identify which fixed data-processing groups from `prepare.py` actually
help.

Keep model family fixed as LightGBM or the current core model. Change only
feature selection logic inside `train.py`.

Required feature groups to test:

- main application raw features
- main application ratio/domain features
- `bureau` standard aggregations
- `bureau_balance` aggregations
- `previous_application` standard aggregations
- `POS_CASH_balance` standard aggregations
- `installments_payments` standard aggregations
- `credit_card_balance` standard aggregations
- categorical share / count / nunique features
- missing-rate features
- last 1 / 3 / 5 / 10 record features
- last 6 / 12 / 24 month-window features

Experiment pattern:

1. Start from the current best LightGBM configuration.
2. Enable or disable one feature group.
3. Record `val_auc` delta.
4. Keep the group if it improves score or creates useful diversity for later
   ensembling.
5. Discard the group if it hurts score and has no diversity value.

Decision rules:

- Prefer clear one-group ablations over large unclear changes.
- If two groups are strongly related, test them individually first, then as a
  pair.
- If a group produces instability or memory blowup, log it as a failed data
  group experiment.

Exit condition:

- A table of useful, neutral, and harmful feature groups exists in
  `results.tsv` descriptions or a companion note.
- A best LightGBM feature-group configuration is recorded.

## Phase 3: Combine and Prune the Best Data Processing

Goal: turn ablation results into a strong fixed feature selection inside
`train.py`.

Explore:

- all useful feature groups together
- useful groups plus neutral diversity groups
- removing harmful groups
- low-variance feature pruning
- missingness-based pruning
- correlation pruning
- LightGBM importance pruning
- permutation/drop-column checks when affordable

Decision rules:

- Keep the smallest feature set that preserves or improves validation AUC.
- Keep a larger feature set only if it improves AUC meaningfully or helps later
  diversity.
- Do not remove a feature group solely because one noisy run looked worse.
  Confirm with at least one repeat or a nearby configuration if the result is
  surprising.

Exit condition:

- A current best LightGBM data-processing configuration is recorded.
- The winning configuration is explainable in one sentence.

## Phase 4: LightGBM Deep Optimization

Goal: optimize the core LightGBM model after the data-processing configuration
is mostly stable.

Explore:

- smaller learning rate with more trees
- stronger regularization
- larger and smaller leaf counts
- DART vs GBDT
- bagging and feature subsampling
- class weighting and sample weighting
- seed averaging
- calibration of predicted probabilities
- adversarial-validation-inspired sample weighting only if implemented without
  test-label leakage

Decision rules:

- Tune one family of hyperparameters at a time.
- Prefer robust gains over one-off lucky improvements.
- Keep seed ensembles only if they improve AUC enough to justify extra runtime.

Exit condition:

- LightGBM improvements have plateaued across several clear attempts.
- A best LightGBM single-model or small seed-ensemble result is recorded.

## Phase 5: Model Diversity Exploration

Goal: find models that may not beat LightGBM alone but provide different OOF
predictions.

Use the best data-processing configuration from Phase 3 or Phase 4.

Explore, if dependencies are available:

- CatBoost
- XGBoost
- PyTorch MLP
- logistic regression or ridge-style linear baseline
- RandomForest or ExtraTrees
- compact neural network with rank-normalized inputs

For each model family:

1. Train a reasonable baseline.
2. Record validation AUC.
3. Save or expose validation predictions inside `train.py` for blending if the
   model is promising.
4. Compare prediction correlation with the best LightGBM model when possible.

Decision rules:

- A model does not need to beat LightGBM to be useful.
- Keep models with decent AUC and low prediction correlation.
- Discard slow models with weak AUC and high correlation.

Exit condition:

- At least two diverse candidate model families have been evaluated, or all
  available alternatives have been marked as weak/blocked.

## Phase 6: OOF Stacking and Blending

Goal: combine strong and diverse models safely.

Allowed methods:

- simple average
- rank average
- validation-weighted blending
- constrained weight search on validation predictions
- OOF stacking with logistic/linear second-level model
- OOF stacking with a small LightGBM second-level model

Required safety:

- First-level training predictions must be out-of-fold if they are used to
  train a second-level model.
- Validation labels may be used only to score or fit an explicitly declared
  validation blend, never to create new raw features.
- Test predictions must be generated by the same model pipeline used for
  validation predictions.

Decision rules:

- Start with simple averaging before complex stacking.
- Prefer fewer, less-correlated models.
- Keep a stack/blend only if it improves validation AUC and remains easy to
  reproduce.
- If stacking improves only by a tiny amount with high complexity, discard it.

Exit condition:

- A best ensemble result is recorded, or simple LightGBM remains best.

## Phase 7: Stability, Simplification, and Finalization

Goal: make the best result reliable and understandable.

Required checks:

- rerun the current best configuration if runtime allows
- verify feature selection names still match prepared data
- verify final summary prints all required fields
- verify `submission.csv` is generated
- remove dead branches of experimental code from `train.py`
- keep only the simplest version that preserves the best score

Decision rules:

- A simpler equal-score solution beats a complex equal-score solution.
- A tiny unstable gain is not worth keeping.
- Do not finalize a model that cannot be reproduced from `program.md`,
  `train.py`, and `results.tsv`.

## Git Repository Setup

The experiment loop assumes git commits are available. Before recording
experiments by commit hash, establish repository sync:

1. If the project is not already a git repository, initialize it.
2. Set the intended remote:

   ```bash
   git remote add origin https://github.com/mtdown/AutoResearch_house
   ```

3. Commit the current benchmark, baseline, protocol, and tests.
4. Push the initial branch to the remote after credentials and network access
   are available.

Do not begin long autoresearch runs until the repository has a clean initial
commit. If push is blocked by credentials or network access, record that state
before running experiments.

## Experiment Loop

Repeat until interrupted:

1. Inspect current git state and current best result.
2. Identify the current phase.
3. Pick one experiment from that phase.
4. Modify only `train.py`.
5. Commit the change with a descriptive message.
6. Run:

   ```bash
   conda run -n py310 python train.py > run.log 2>&1
   ```

7. Extract:

   ```bash
   grep "^val_auc:\|^peak_vram_mb:\|^model_family:\|^feature_config:" run.log
   ```

8. Append one row to `results.tsv`.
9. If the result improves the current best, keep it.
10. If the result is equal or worse, reset to the previous best unless it is
    intentionally kept as a diversity candidate for later blending.
11. If the run crashes, log `crash`, fix simple implementation errors if
    obvious, otherwise discard the idea.

Never skip logging.

## Results Format

Use tab-separated values:

```text
commit	phase	val_auc	memory_gb	status	description
a1b2c3d	phase0	0.742000	0.5	keep	baseline model on prepared data
b2c3d4e	phase1	0.768500	1.2	keep	lightgbm baseline with class weighting
c3d4e5f	phase2	0.771000	1.4	keep	add previous_application and bureau groups
d4e5f6g	phase3	0.772300	1.2	keep	prune low-importance recency features
e5f6g7h	phase5	0.769000	0.8	keep_diversity	pytorch mlp lower score but low correlation
f6g7h8i	phase6	0.774100	1.6	keep	blend lightgbm seed ensemble with mlp
g7h8i9j	phase6	0.000000	0.0	crash	stacking leak check failed
```

Allowed statuses:

- `keep`
- `keep_diversity`
- `discard`
- `crash`
- `blocked`

## Run Summary Contract

`train.py` must print a final summary containing at least:

```text
---
val_auc:
training_seconds:
total_seconds:
peak_vram_mb:
num_steps:
phase:
model_family:
feature_config:
submission:
```

Optional but useful:

```text
num_features:
num_models:
blend_method:
best_iteration:
```

## Complexity Rule

Prefer simple, stable gains.

Keep a complex change only if it gives meaningful validation improvement or
clear ensemble diversity. A tiny gain from a fragile or leakage-prone trick
should be discarded. A tiny gain from simplification is worth keeping.

## Winner-Inspired Priorities

Use these as guiding principles:

- LightGBM is the core model.
- Auxiliary tables matter; do not rely only on the application table.
- Recency features often matter more than all-history aggregates alone.
- OOF predictions are the safe way to build second-level models.
- Model correlation matters for ensemble selection.
- Data processing should be tested by ablation before complex modeling.
- Neural networks are mainly for diversity or representation learning.
- Stacking and blending come after strong single models, not before.
