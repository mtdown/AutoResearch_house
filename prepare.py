"""
Fixed data preparation and metric harness for Home Credit Default Risk.

The autoresearch loop should not edit this file once the task is set up.
It defines the dataset boundary, validation split, preprocessing, and metric.

Expected Kaggle files:
    input/home-credit-default-risk/application_train.csv
    input/home-credit-default-risk/application_test.csv

Optional competition files are used when present:
    bureau.csv
    bureau_balance.csv
    previous_application.csv
    POS_CASH_balance.csv
    installments_payments.csv
    credit_card_balance.csv

Usage:
    python prepare.py --input-dir input/home-credit-default-risk
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TIME_BUDGET = 300
RANDOM_SEED = 42
VAL_FRACTION = 0.2
MAX_CATEGORIES_PER_COLUMN = 50
TARGET_COLUMN = "TARGET"
ID_COLUMN = "SK_ID_CURR"
LAST_N_WINDOWS = (1, 3, 5, 10)
MONTH_WINDOWS = (6, 12, 24)

AUXILIARY_FILES = {
    "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv",
    "previous_application": "previous_application.csv",
    "pos_cash_balance": "POS_CASH_balance.csv",
    "installments_payments": "installments_payments.csv",
    "credit_card_balance": "credit_card_balance.csv",
}

TABLE_ORDER_COLUMNS = {
    "bureau": "DAYS_CREDIT",
    "previous_application": "DAYS_DECISION",
    "pos_cash_balance": "MONTHS_BALANCE",
    "installments_payments": "DAYS_INSTALMENT",
    "credit_card_balance": "MONTHS_BALANCE",
}

TABLE_MONTH_COLUMNS = {
    "pos_cash_balance": "MONTHS_BALANCE",
    "credit_card_balance": "MONTHS_BALANCE",
    "bureau_balance": "MONTHS_BALANCE",
}


def _default_cache_dir() -> Path:
    env_cache = os.environ.get("AUTORESEARCH_CACHE_DIR")
    if env_cache:
        return Path(env_cache).expanduser()
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "autoresearch-home-credit"
    return Path.home() / ".cache" / "autoresearch-home-credit"


DEFAULT_INPUT_DIR = Path("input") / "home-credit-default-risk"
DEFAULT_ARTIFACT_DIR = _default_cache_dir() / "prepared"


@dataclass(frozen=True)
class PreparedData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray
    feature_names: list[str]


def _require_columns(frame: pd.DataFrame, required: tuple[str, ...], path: Path) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{path} is missing required column(s): {joined}")


def _read_home_credit(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    train_path = input_dir / "application_train.csv"
    test_path = input_dir / "application_test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Expected application_train.csv and application_test.csv under "
            f"{input_dir}. Download the Kaggle competition data first."
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    _require_columns(train, (ID_COLUMN, TARGET_COLUMN), train_path)
    _require_columns(test, (ID_COLUMN,), test_path)
    auxiliary = {}
    for table_name, filename in AUXILIARY_FILES.items():
        path = input_dir / filename
        if path.exists():
            frame = pd.read_csv(path)
            auxiliary[table_name] = frame
    return train, test, auxiliary


def _stratified_split_indices(y: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []
    for cls in np.unique(y):
        cls_indices = np.flatnonzero(y == cls)
        rng.shuffle(cls_indices)
        if len(cls_indices) <= 1:
            n_val = 0
        else:
            n_val = max(1, int(round(len(cls_indices) * val_fraction)))
            n_val = min(n_val, len(cls_indices) - 1)
        val_parts.append(cls_indices[:n_val])
        train_parts.append(cls_indices[n_val:])

    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("Validation split produced an empty train or validation set.")
    return train_idx, val_idx


def _column_kinds(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    excluded = {ID_COLUMN, TARGET_COLUMN}
    feature_columns = [column for column in frame.columns if column not in excluded]
    categorical = [
        column for column in feature_columns
        if pd.api.types.is_object_dtype(frame[column])
        or isinstance(frame[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(frame[column])
    ]
    numeric = [column for column in feature_columns if column not in categorical]
    return numeric, categorical


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    return numerator / denominator.replace({0: np.nan})


def _add_application_domain_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Fixed, target-free ratios used by many strong Home Credit solutions."""
    out = frame.copy()
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(out.columns):
        out["APP_CREDIT_TO_INCOME_RATIO"] = _safe_divide(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(out.columns):
        out["APP_ANNUITY_TO_INCOME_RATIO"] = _safe_divide(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
    if {"AMT_ANNUITY", "AMT_CREDIT"}.issubset(out.columns):
        out["APP_ANNUITY_TO_CREDIT_RATIO"] = _safe_divide(out["AMT_ANNUITY"], out["AMT_CREDIT"])
    if {"AMT_GOODS_PRICE", "AMT_CREDIT"}.issubset(out.columns):
        out["APP_GOODS_TO_CREDIT_RATIO"] = _safe_divide(out["AMT_GOODS_PRICE"], out["AMT_CREDIT"])
        out["APP_CREDIT_MINUS_GOODS"] = (
            pd.to_numeric(out["AMT_CREDIT"], errors="coerce")
            - pd.to_numeric(out["AMT_GOODS_PRICE"], errors="coerce")
        )
    if {"DAYS_EMPLOYED", "DAYS_BIRTH"}.issubset(out.columns):
        out["APP_EMPLOYED_TO_BIRTH_RATIO"] = _safe_divide(out["DAYS_EMPLOYED"], out["DAYS_BIRTH"])
    if {"DAYS_REGISTRATION", "DAYS_BIRTH"}.issubset(out.columns):
        out["APP_REGISTRATION_TO_BIRTH_RATIO"] = _safe_divide(out["DAYS_REGISTRATION"], out["DAYS_BIRTH"])
    if {"DAYS_ID_PUBLISH", "DAYS_BIRTH"}.issubset(out.columns):
        out["APP_ID_PUBLISH_TO_BIRTH_RATIO"] = _safe_divide(out["DAYS_ID_PUBLISH"], out["DAYS_BIRTH"])
    if {"CNT_CHILDREN", "CNT_FAM_MEMBERS"}.issubset(out.columns):
        out["APP_CHILDREN_TO_FAMILY_RATIO"] = _safe_divide(out["CNT_CHILDREN"], out["CNT_FAM_MEMBERS"])
    return out


def _numeric_feature_columns(frame: pd.DataFrame, group_key: str) -> list[str]:
    excluded_prefixes = ("SK_ID_",)
    columns = []
    for column in frame.columns:
        if column == group_key or column.startswith(excluded_prefixes):
            continue
        if pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_bool_dtype(frame[column]):
            columns.append(column)
    return columns


def _categorical_feature_columns(frame: pd.DataFrame, group_key: str) -> list[str]:
    columns = []
    for column in frame.columns:
        if column == group_key or column.startswith("SK_ID_"):
            continue
        if (
            pd.api.types.is_object_dtype(frame[column])
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(frame[column])
        ):
            columns.append(column)
    return columns


def _flatten_columns(columns, prefix: str) -> list[str]:
    flattened = []
    for column in columns:
        if isinstance(column, tuple):
            name = "__".join(str(part) for part in column if part)
        else:
            name = str(column)
        flattened.append(f"{prefix}__{name}")
    return flattened


def _aggregate_numeric(frame: pd.DataFrame, group_key: str, prefix: str) -> pd.DataFrame:
    numeric_columns = _numeric_feature_columns(frame, group_key)
    base = frame.groupby(group_key).size().rename(f"{prefix}__row_count").to_frame()
    if not numeric_columns:
        return base

    aggregations = frame.groupby(group_key)[numeric_columns].agg(["mean", "sum", "min", "max", "std"])
    aggregations.columns = _flatten_columns(aggregations.columns, prefix)
    missing = frame[numeric_columns].isna().groupby(frame[group_key]).mean()
    missing.columns = [f"{prefix}__{column}__missing_rate" for column in numeric_columns]
    return base.join(aggregations, how="left").join(missing, how="left")


def _aggregate_categorical(frame: pd.DataFrame, group_key: str, prefix: str) -> pd.DataFrame:
    categorical_columns = _categorical_feature_columns(frame, group_key)
    if not categorical_columns:
        return pd.DataFrame(index=pd.Index([], name=group_key))

    parts = []
    for column in categorical_columns:
        values = frame[column].fillna("__MISSING__").astype(str)
        nunique = values.groupby(frame[group_key]).nunique().rename(f"{prefix}__{column}__nunique")
        mode_freq = values.groupby(frame[group_key]).agg(
            lambda row: row.value_counts(normalize=True, dropna=False).iloc[0]
        ).rename(f"{prefix}__{column}__mode_freq")
        top_values = values.value_counts(dropna=False).head(MAX_CATEGORIES_PER_COLUMN).index
        capped = values.where(values.isin(top_values), "__OTHER__")
        dummies = pd.get_dummies(capped, prefix=f"{prefix}__{column}", dtype=np.float32)
        dummy_means = dummies.groupby(frame[group_key]).mean()
        parts.extend([nunique.to_frame(), mode_freq.to_frame(), dummy_means])
    return pd.concat(parts, axis=1)


def _recent_window_aggregations(
    frame: pd.DataFrame,
    group_key: str,
    table_name: str,
    order_column: str,
) -> pd.DataFrame:
    if order_column not in frame.columns:
        return pd.DataFrame(index=pd.Index([], name=group_key))
    numeric_columns = _numeric_feature_columns(frame, group_key)
    if not numeric_columns:
        return pd.DataFrame(index=pd.Index([], name=group_key))

    ordered = frame.sort_values([group_key, order_column], ascending=[True, False])
    parts = []
    for n_rows in LAST_N_WINDOWS:
        window = ordered.groupby(group_key).head(n_rows)
        prefix = f"{table_name}__last{n_rows}"
        grouped = window.groupby(group_key)[numeric_columns].agg(["mean", "min", "max", "std"])
        grouped.columns = _flatten_columns(grouped.columns, prefix)
        parts.append(grouped)
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=pd.Index([], name=group_key))


def _month_window_aggregations(frame: pd.DataFrame, group_key: str, table_name: str, month_column: str) -> pd.DataFrame:
    if month_column not in frame.columns:
        return pd.DataFrame(index=pd.Index([], name=group_key))
    numeric_columns = _numeric_feature_columns(frame, group_key)
    if not numeric_columns:
        return pd.DataFrame(index=pd.Index([], name=group_key))

    months = pd.to_numeric(frame[month_column], errors="coerce")
    parts = []
    for months_back in MONTH_WINDOWS:
        mask = months >= -months_back
        if not mask.any():
            continue
        prefix = f"{table_name}__last{months_back}m"
        recent = frame.loc[mask]
        grouped = recent.groupby(group_key)[numeric_columns].agg(["mean", "sum", "max"])
        grouped.columns = _flatten_columns(grouped.columns, prefix)
        parts.append(grouped)
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=pd.Index([], name=group_key))


def _bureau_balance_by_curr(auxiliary: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    bureau = auxiliary.get("bureau")
    bureau_balance = auxiliary.get("bureau_balance")
    if bureau is None or bureau_balance is None:
        return None
    if "SK_ID_BUREAU" not in bureau.columns or "SK_ID_BUREAU" not in bureau_balance.columns:
        return None

    bb_numeric = _aggregate_numeric(bureau_balance, "SK_ID_BUREAU", "bureau_balance")
    bb_categorical = _aggregate_categorical(bureau_balance, "SK_ID_BUREAU", "bureau_balance")
    bb_month = _month_window_aggregations(bureau_balance, "SK_ID_BUREAU", "bureau_balance", "MONTHS_BALANCE")
    bb_by_bureau = bb_numeric.join(bb_categorical, how="left").join(bb_month, how="left").reset_index()
    merged = bureau[[ID_COLUMN, "SK_ID_BUREAU"]].merge(bb_by_bureau, on="SK_ID_BUREAU", how="left")
    return _aggregate_numeric(merged, ID_COLUMN, "bureau_balance_by_curr")


def _build_auxiliary_features(auxiliary: dict[str, pd.DataFrame], applicant_ids: pd.Series) -> pd.DataFrame:
    features = pd.DataFrame({ID_COLUMN: applicant_ids}).set_index(ID_COLUMN)
    for table_name, frame in auxiliary.items():
        if table_name == "bureau_balance":
            continue
        if ID_COLUMN not in frame.columns:
            continue

        table_features = _aggregate_numeric(frame, ID_COLUMN, table_name)
        categorical_features = _aggregate_categorical(frame, ID_COLUMN, table_name)
        table_features = table_features.join(categorical_features, how="left")

        order_column = TABLE_ORDER_COLUMNS.get(table_name)
        if order_column:
            recent = _recent_window_aggregations(frame, ID_COLUMN, table_name, order_column)
            table_features = table_features.join(recent, how="left")

        month_column = TABLE_MONTH_COLUMNS.get(table_name)
        if month_column:
            month_features = _month_window_aggregations(frame, ID_COLUMN, table_name, month_column)
            table_features = table_features.join(month_features, how="left")

        features = features.join(table_features, how="left")

    bureau_balance_features = _bureau_balance_by_curr(auxiliary)
    if bureau_balance_features is not None:
        features = features.join(bureau_balance_features, how="left")

    features = features.reset_index()
    return features.replace([np.inf, -np.inf], np.nan)


def _build_feature_frame(train: pd.DataFrame, test: pd.DataFrame, auxiliary: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train_features = _add_application_domain_features(train.drop(columns=[TARGET_COLUMN]))
    test_features = _add_application_domain_features(test.copy())
    all_ids = pd.concat([train_features[ID_COLUMN], test_features[ID_COLUMN]], ignore_index=True)
    aux_features = _build_auxiliary_features(auxiliary, all_ids)
    train_features = train_features.merge(aux_features, on=ID_COLUMN, how="left")
    test_features = test_features.merge(aux_features, on=ID_COLUMN, how="left")
    metadata = {
        "auxiliary_tables_used": sorted(auxiliary.keys()),
        "auxiliary_feature_columns": [column for column in aux_features.columns if column != ID_COLUMN],
    }
    return train_features, test_features, metadata


def _fit_preprocessor(train_features: pd.DataFrame) -> dict:
    numeric_columns, categorical_columns = _column_kinds(train_features)
    numeric_medians = {}
    numeric_means = {}
    numeric_stds = {}
    for column in numeric_columns:
        values = pd.to_numeric(train_features[column], errors="coerce")
        median = float(values.median()) if values.notna().any() else 0.0
        filled = values.fillna(median).astype("float32")
        mean = float(filled.mean())
        std = float(filled.std(ddof=0))
        if not np.isfinite(std) or std < 1e-6:
            std = 1.0
        numeric_medians[column] = median
        numeric_means[column] = mean
        numeric_stds[column] = std

    categories = {}
    for column in categorical_columns:
        values = train_features[column].fillna("__MISSING__").astype(str)
        top_values = values.value_counts(dropna=False).head(MAX_CATEGORIES_PER_COLUMN).index.tolist()
        categories[column] = [str(value) for value in top_values]

    return {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_medians": numeric_medians,
        "numeric_means": numeric_means,
        "numeric_stds": numeric_stds,
        "categories": categories,
    }


def _transform(frame: pd.DataFrame, preprocessor: dict) -> tuple[np.ndarray, list[str]]:
    arrays = []
    feature_names = []

    for column in preprocessor["numeric_columns"]:
        values = pd.to_numeric(frame[column], errors="coerce")
        filled = values.fillna(preprocessor["numeric_medians"][column]).astype("float32")
        scaled = (filled - preprocessor["numeric_means"][column]) / preprocessor["numeric_stds"][column]
        arrays.append(scaled.to_numpy(dtype=np.float32)[:, None])
        feature_names.append(column)

    for column in preprocessor["categorical_columns"]:
        values = frame[column].fillna("__MISSING__").astype(str)
        for category in preprocessor["categories"][column]:
            arrays.append((values == category).to_numpy(dtype=np.float32)[:, None])
            feature_names.append(f"{column}={category}")

    if not arrays:
        raise ValueError("No usable feature columns found.")
    matrix = np.concatenate(arrays, axis=1).astype(np.float32, copy=False)
    return matrix, feature_names


def prepare_data(
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    cache_dir: str | Path = DEFAULT_ARTIFACT_DIR,
    val_fraction: float = VAL_FRACTION,
    seed: int = RANDOM_SEED,
) -> Path:
    input_path = Path(input_dir)
    artifact_dir = Path(cache_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    train, test, auxiliary = _read_home_credit(input_path)
    y = train[TARGET_COLUMN].to_numpy(dtype=np.float32)
    train_idx, val_idx = _stratified_split_indices(y, val_fraction=val_fraction, seed=seed)

    train_features, test_features, feature_build_metadata = _build_feature_frame(train, test, auxiliary)
    preprocessor = _fit_preprocessor(train_features.iloc[train_idx])

    x_all, feature_names = _transform(train_features, preprocessor)
    x_test, test_feature_names = _transform(test_features, preprocessor)
    if feature_names != test_feature_names:
        raise RuntimeError("Train and test feature layouts do not match.")

    np.savez_compressed(
        artifact_dir / "home_credit_prepared.npz",
        x_train=x_all[train_idx],
        y_train=y[train_idx],
        x_val=x_all[val_idx],
        y_val=y[val_idx],
        x_test=x_test,
        train_ids=train[ID_COLUMN].to_numpy()[train_idx],
        val_ids=train[ID_COLUMN].to_numpy()[val_idx],
        test_ids=test[ID_COLUMN].to_numpy(),
        feature_names=np.array(feature_names, dtype=object),
    )

    metadata = {
        "task": "home-credit-default-risk",
        "metric": "val_auc",
        "metric_direction": "maximize",
        "time_budget_seconds": TIME_BUDGET,
        "random_seed": seed,
        "val_fraction": val_fraction,
        "num_train_rows": int(len(train_idx)),
        "num_val_rows": int(len(val_idx)),
        "num_test_rows": int(len(test)),
        "num_features": int(len(feature_names)),
        "benchmark_stage": "stage3_standard_and_time_window_aggregations",
        "feature_builder": feature_build_metadata,
        "preprocessor": preprocessor,
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (artifact_dir / "feature_names.txt").write_text("\n".join(feature_names) + "\n", encoding="utf-8")

    submission_template = pd.DataFrame({ID_COLUMN: test[ID_COLUMN], TARGET_COLUMN: 0.0})
    submission_template.to_csv(artifact_dir / "submission_template.csv", index=False)
    return artifact_dir


def load_prepared_data(artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR) -> PreparedData:
    path = Path(artifact_dir) / "home_credit_prepared.npz"
    if not path.exists():
        raise FileNotFoundError(f"Prepared data not found at {path}. Run prepare.py first.")
    with np.load(path, allow_pickle=True) as data:
        return PreparedData(
            x_train=data["x_train"].astype(np.float32, copy=False),
            y_train=data["y_train"].astype(np.float32, copy=False),
            x_val=data["x_val"].astype(np.float32, copy=False),
            y_val=data["y_val"].astype(np.float32, copy=False),
            x_test=data["x_test"].astype(np.float32, copy=False),
            train_ids=data["train_ids"],
            val_ids=data["val_ids"],
            test_ids=data["test_ids"],
            feature_names=[str(value) for value in data["feature_names"].tolist()],
        )


def evaluate_auc(y_true, y_score) -> float:
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError("y_true and y_score must have the same length.")
    positives = int((y_true == 1).sum())
    negatives = int((y_true == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC requires both positive and negative examples.")

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    start = 0
    while start < len(y_score):
        end = start + 1
        while end < len(y_score) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = 0.5 * (start + 1 + end)
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = ranks[y_true == 1].sum()
    auc = (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    return float(auc)


def write_submission(test_ids, probabilities, path: str | Path) -> Path:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = np.clip(probabilities, 0.0, 1.0)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({ID_COLUMN: test_ids, TARGET_COLUMN: probabilities})
    frame.to_csv(output_path, index=False)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Home Credit Default Risk data.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()

    artifact_dir = prepare_data(input_dir=args.input_dir, cache_dir=args.cache_dir)
    data = load_prepared_data(artifact_dir)
    print(f"Prepared data: {artifact_dir}")
    print(f"Train rows: {len(data.y_train):,}")
    print(f"Val rows:   {len(data.y_val):,}")
    print(f"Test rows:  {len(data.test_ids):,}")
    print(f"Features:   {len(data.feature_names):,}")
    print("Metric:     val_auc (maximize)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
