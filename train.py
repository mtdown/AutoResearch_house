"""
First-place-inspired Home Credit baseline.

This is intentionally a clean, reproducible simplification of the winning
direction: LightGBM over fixed prepared application + auxiliary-table features,
with feature-group switches, class imbalance handling, early stopping, feature
importance export, validation predictions, and a Kaggle submission.

During autoresearch this is the only file to edit.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from prepare import DEFAULT_ARTIFACT_DIR, TIME_BUDGET, evaluate_auc, load_prepared_data, write_submission


PHASE = "phase1"
MODEL_FAMILY = "lightgbm"
FEATURE_CONFIG = "all_prepared_features"
RANDOM_SEED = 42
NUM_BOOST_ROUND = 20_000
EARLY_STOPPING_ROUNDS = 300
SMOKE_TEST_ROUNDS = 200


FEATURE_GROUP_PREFIXES = {
    "application_raw": (),
    "application_domain": ("APP_",),
    "bureau": ("bureau__",),
    "bureau_balance": ("bureau_balance",),
    "previous_application": ("previous_application__",),
    "pos_cash_balance": ("pos_cash_balance__",),
    "installments_payments": ("installments_payments__",),
    "credit_card_balance": ("credit_card_balance__",),
    "recency": ("__last1__", "__last3__", "__last5__", "__last10__"),
    "month_windows": ("__last6m__", "__last12m__", "__last24m__"),
    "missing_rates": ("__missing_rate",),
    "categorical_counts": ("__nunique", "__mode_freq"),
}

DEFAULT_ENABLED_GROUPS = ("all",)
DEFAULT_DISABLED_GROUPS: tuple[str, ...] = ()


@dataclass(frozen=True)
class LightGbmConfig:
    objective: str = "binary"
    metric: str = "auc"
    boosting_type: str = "gbdt"
    learning_rate: float = 0.03
    num_leaves: int = 64
    max_depth: int = -1
    min_data_in_leaf: int = 120
    feature_fraction: float = 0.75
    bagging_fraction: float = 0.85
    bagging_freq: int = 1
    lambda_l1: float = 0.0
    lambda_l2: float = 2.0
    min_gain_to_split: float = 0.0
    max_bin: int = 255
    verbosity: int = -1
    seed: int = RANDOM_SEED
    feature_fraction_seed: int = RANDOM_SEED
    bagging_seed: int = RANDOM_SEED
    data_random_seed: int = RANDOM_SEED
    num_threads: int = -1

    def to_params(self, scale_pos_weight: float) -> dict:
        params = asdict(self)
        params["scale_pos_weight"] = scale_pos_weight
        return params


def _load_lightgbm():
    try:
        return importlib.import_module("lightgbm")
    except ImportError as exc:
        raise RuntimeError(
            "LightGBM is required for the baseline. Install project dependencies "
            "with `uv sync`, or add `lightgbm` before running autoresearch."
        ) from exc


def _is_application_raw_feature(name: str) -> bool:
    if name.startswith("APP_"):
        return False
    return not any(name.startswith(prefix) for prefix in (
        "bureau__",
        "bureau_balance",
        "previous_application__",
        "pos_cash_balance__",
        "installments_payments__",
        "credit_card_balance__",
    ))


def _matches_group(feature_name: str, group: str) -> bool:
    if group == "all":
        return True
    if group == "application_raw":
        return _is_application_raw_feature(feature_name)
    prefixes = FEATURE_GROUP_PREFIXES.get(group)
    if prefixes is None:
        raise ValueError(f"Unknown feature group: {group}")
    return any(token in feature_name if token.startswith("__") else feature_name.startswith(token) for token in prefixes)


def _normalize_groups(groups: Iterable[str] | str | None, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if groups is None:
        return default
    if isinstance(groups, str):
        raw = groups.split(",")
    else:
        raw = groups
    normalized = tuple(group.strip() for group in raw if group and group.strip())
    return normalized or default


def summarize_feature_groups(feature_names: Iterable[str]) -> dict[str, int]:
    names = list(feature_names)
    summary = {}
    for group in FEATURE_GROUP_PREFIXES:
        summary[group] = sum(1 for name in names if _matches_group(name, group))
    summary["all"] = len(names)
    return summary


def select_feature_indices(
    feature_names: Iterable[str],
    enabled_groups: Iterable[str] = DEFAULT_ENABLED_GROUPS,
    disabled_groups: Iterable[str] = DEFAULT_DISABLED_GROUPS,
) -> np.ndarray:
    groups = tuple(enabled_groups)
    excluded = tuple(disabled_groups)
    selected = [
        idx for idx, name in enumerate(feature_names)
        if any(_matches_group(name, group) for group in groups)
        and not any(_matches_group(name, group) for group in excluded)
    ]
    if not selected:
        raise ValueError(f"No features selected for groups: include={groups}, exclude={excluded}")
    return np.array(selected, dtype=np.int64)


def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    positives = float(np.sum(y_train == 1))
    negatives = float(np.sum(y_train == 0))
    if positives <= 0:
        return 1.0
    return negatives / positives


def _memory_mb_from_tracemalloc() -> float:
    _, peak = tracemalloc.get_traced_memory()
    return peak / 1024 / 1024


def _best_iteration(model, fallback_rounds: int) -> int:
    best = getattr(model, "best_iteration", None)
    if isinstance(best, int) and best > 0:
        return best
    return fallback_rounds


def _prediction_num_iteration(model, fallback_rounds: int) -> int | None:
    best = _best_iteration(model, fallback_rounds)
    return best if best > 0 else None


def _save_feature_importance(model, feature_names: list[str], path: Path) -> None:
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_gain": model.feature_importance(importance_type="gain"),
            "importance_split": model.feature_importance(importance_type="split"),
        }
    ).sort_values(["importance_gain", "importance_split"], ascending=False)
    importance.to_csv(path, index=False)


def _save_predictions(ids, y_true, y_pred, path: Path) -> None:
    frame = pd.DataFrame(
        {
            "SK_ID_CURR": ids,
            "TARGET": y_true,
            "PRED": np.clip(y_pred, 0.0, 1.0),
        }
    )
    frame.to_csv(path, index=False)


def train_once(
    artifact_dir: Path,
    smoke_test: bool = False,
    enabled_groups: Iterable[str] = DEFAULT_ENABLED_GROUPS,
    disabled_groups: Iterable[str] = DEFAULT_DISABLED_GROUPS,
) -> dict:
    t_start = time.time()
    tracemalloc.start()
    data = load_prepared_data(artifact_dir)
    enabled_groups = _normalize_groups(enabled_groups, DEFAULT_ENABLED_GROUPS)
    disabled_groups = _normalize_groups(disabled_groups, DEFAULT_DISABLED_GROUPS)
    selected_idx = select_feature_indices(data.feature_names, enabled_groups, disabled_groups)
    selected_feature_names = [data.feature_names[idx] for idx in selected_idx]
    all_group_summary = summarize_feature_groups(data.feature_names)
    selected_group_summary = summarize_feature_groups(selected_feature_names)

    x_train = np.ascontiguousarray(data.x_train[:, selected_idx], dtype=np.float32)
    x_val = np.ascontiguousarray(data.x_val[:, selected_idx], dtype=np.float32)
    x_test = np.ascontiguousarray(data.x_test[:, selected_idx], dtype=np.float32)

    lgb = _load_lightgbm()
    scale_pos_weight = compute_scale_pos_weight(data.y_train)
    config = LightGbmConfig()
    params = config.to_params(scale_pos_weight=scale_pos_weight)
    rounds = SMOKE_TEST_ROUNDS if smoke_test else NUM_BOOST_ROUND
    callbacks = [
        lgb.early_stopping(EARLY_STOPPING_ROUNDS if not smoke_test else 30, verbose=False),
        lgb.log_evaluation(period=100 if not smoke_test else 20),
    ]

    train_set = lgb.Dataset(x_train, label=data.y_train, feature_name=selected_feature_names, free_raw_data=False)
    val_set = lgb.Dataset(x_val, label=data.y_val, reference=train_set, feature_name=selected_feature_names, free_raw_data=False)

    print(f"phase:           {PHASE}")
    print(f"model_family:    {MODEL_FAMILY}")
    print(f"feature_config:  {FEATURE_CONFIG}")
    print(f"feature_groups:  {','.join(enabled_groups)}")
    print(f"exclude_groups:  {','.join(disabled_groups) if disabled_groups else 'none'}")
    print(f"train_rows:      {len(data.y_train):,}")
    print(f"val_rows:        {len(data.y_val):,}")
    print(f"test_rows:       {len(data.test_ids):,}")
    print(f"num_features:    {len(selected_feature_names):,}")
    print(f"scale_pos_weight:{scale_pos_weight:.6f}")

    t_train = time.time()
    model = lgb.train(
        params,
        train_set,
        num_boost_round=rounds,
        valid_sets=[train_set, val_set],
        valid_names=["train", "valid"],
        callbacks=callbacks,
    )
    training_seconds = time.time() - t_train

    num_iteration = _prediction_num_iteration(model, rounds)
    val_pred = model.predict(x_val, num_iteration=num_iteration)
    test_pred = model.predict(x_test, num_iteration=num_iteration)
    val_auc = evaluate_auc(data.y_val, val_pred)

    submission_path = write_submission(data.test_ids, test_pred, "submission.csv")
    _save_predictions(data.val_ids, data.y_val, val_pred, Path("val_predictions.csv"))
    _save_feature_importance(model, selected_feature_names, Path("feature_importance.csv"))

    model_path = Path("lightgbm_model.txt")
    model.save_model(str(model_path), num_iteration=num_iteration)
    metadata_path = Path("run_metadata.json")
    metadata_path.write_text(
        json.dumps(
            {
                "phase": PHASE,
                "model_family": MODEL_FAMILY,
                "feature_config": FEATURE_CONFIG,
                "feature_groups": list(enabled_groups),
                "exclude_groups": list(disabled_groups),
                "num_features": len(selected_feature_names),
                "all_feature_group_counts": all_group_summary,
                "selected_feature_group_counts": selected_group_summary,
                "best_iteration": _best_iteration(model, rounds),
                "params": params,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    total_seconds = time.time() - t_start
    peak_memory_mb = _memory_mb_from_tracemalloc()
    tracemalloc.stop()

    print("---")
    print(f"val_auc:          {val_auc:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"peak_vram_mb:     0.0")
    print(f"peak_memory_mb:   {peak_memory_mb:.1f}")
    print(f"num_steps:        {_best_iteration(model, rounds)}")
    print(f"phase:            {PHASE}")
    print(f"model_family:     {MODEL_FAMILY}")
    print(f"feature_config:   {FEATURE_CONFIG}")
    print(f"feature_groups:   {','.join(enabled_groups)}")
    print(f"exclude_groups:   {','.join(disabled_groups) if disabled_groups else 'none'}")
    print(f"num_features:     {len(selected_feature_names)}")
    print(f"best_iteration:   {_best_iteration(model, rounds)}")
    print(f"submission:       {submission_path}")
    if smoke_test:
        print("smoke_test:       true")

    return {
        "val_auc": val_auc,
        "training_seconds": training_seconds,
        "total_seconds": total_seconds,
        "peak_vram_mb": 0.0,
        "peak_memory_mb": peak_memory_mb,
        "num_steps": _best_iteration(model, rounds),
        "num_features": len(selected_feature_names),
        "feature_groups": list(enabled_groups),
        "exclude_groups": list(disabled_groups),
        "selected_feature_group_counts": selected_group_summary,
        "best_iteration": _best_iteration(model, rounds),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train first-place-inspired LightGBM baseline.")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--feature-groups",
        default=",".join(DEFAULT_ENABLED_GROUPS),
        help="Comma-separated prepared feature groups to use, or 'all'.",
    )
    parser.add_argument(
        "--exclude-feature-groups",
        default="",
        help="Comma-separated prepared feature groups to remove after inclusion.",
    )
    parser.add_argument(
        "--list-feature-groups",
        action="store_true",
        help="Print known feature groups and exit.",
    )
    args = parser.parse_args()

    if args.list_feature_groups:
        print("Known feature groups:")
        print("  all")
        for group in FEATURE_GROUP_PREFIXES:
            print(f"  {group}")
        return 0

    groups = _normalize_groups(args.feature_groups, DEFAULT_ENABLED_GROUPS)
    excluded = _normalize_groups(args.exclude_feature_groups, DEFAULT_DISABLED_GROUPS)
    train_once(args.artifact_dir, smoke_test=args.smoke_test, enabled_groups=groups, disabled_groups=excluded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
