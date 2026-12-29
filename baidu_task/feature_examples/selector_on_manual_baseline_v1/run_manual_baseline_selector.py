"""Apply the frozen selector to the historical >0.66 Tougu manual baseline.

The historical ``manual_baseline`` model is kept as the no-selector control.
The selected model uses exactly its MEG + Search vectors, split lists,
categorical-column rule, LightGBM parameters, and 100 boosting rounds.  The
selector is fit only on the historical training partition.  Test labels are
not opened until both independent prediction CSVs have been written.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score


TASK_ROOT = Path("/home/qianxiyu/task/feature_examples/feature_examples")
OUTPUT_DIR = Path(__file__).resolve().parent
TRAIN_FEATURE_PATH = (
    TASK_ROOT
    / "output/manual_baseline/20e93be09bde46d285875c7dc3374488/vec_data"
    / "chunk_00000.parquet"
)
TEST_FEATURE_PATH = (
    TASK_ROOT / "output/tougu_raw_data_test_baseline/vec_data/chunk_00000.parquet"
)
HISTORICAL_MODEL_PATH = TASK_ROOT / "output/manual_baseline/models/lightgbm_model.txt"
TRAIN_LABEL_PATH = TASK_ROOT / "tougu_raw_data/label_map.json"
SPLIT_PATH = TASK_ROOT / "tougu_raw_data/split_data.json"
TEST_LABEL_PATH = TASK_ROOT / "tougu_raw_data_test/label_map.json"
TEST_CHECK_LABEL_PATH = TASK_ROOT / "tougu_raw_data_test/label_map_check.json"
SELECTOR_SOURCE_PATH = (
    Path("/home/qianxiyu/task/LoongFlow")
    / ".claude/skills/feature-selector-governance/scripts/selector_engine.py"
)
POLICY_PATH = TASK_ROOT / "feature_selection_policy.json"

ID_COLUMN = "mobile_md5"
TARGET_COLUMN = "target"
WEIGHT_COLUMN = "sample_weight"
NON_FEATURE_COLUMNS = {ID_COLUMN, TARGET_COLUMN, WEIGHT_COLUMN, "label"}
LGB_SPECIAL_CHARS = re.compile(r'["\\,:\[\]{}]')

LGB_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": 0,
    "seed": 42,
}
BLOCK_CAT_NAMES = {
    "map_long_009", "map_long_010", "map_long_011", "map_long_012",
    "map_long_013", "map_long_014", "map_long_015", "map_long_016",
    "map_od_017", "map_od_035", "map_od_053", "map_od_071",
    "map_v1_011", "map_v1_010", "CPL_DVM_PUPR",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sanitize_feature_name(name: str) -> str:
    return LGB_SPECIAL_CHARS.sub("_", name)


def selector_source_hash() -> str:
    return "sha256:" + hashlib.sha256(SELECTOR_SOURCE_PATH.read_bytes()).hexdigest()


def selector_class():
    sys.path.insert(0, str(SELECTOR_SOURCE_PATH.parent))
    from selector_engine import FrozenFeatureSelector, policy_hash

    return FrozenFeatureSelector, policy_hash


def manual_split_ids() -> tuple[list[str], list[str], list[str]]:
    """Load the exact lists Trainer used, including the historical repeats."""
    labels = load_json(TRAIN_LABEL_PATH)
    splits = load_json(SPLIT_PATH)
    return tuple(
        [str(user_id) for user_id in splits.get(name, []) if str(user_id) in labels]
        for name in ("train", "val", "test")
    )


def feature_columns(frame: pl.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in NON_FEATURE_COLUMNS]


def categorical_columns(schema: pl.Schema, columns: list[str]) -> list[str]:
    return [
        column
        for column in columns
        if schema[column] == pl.Int64
        and "search" not in column
        and column not in BLOCK_CAT_NAMES
    ]


def take_rows(
    indexed: pd.DataFrame,
    ids: list[str],
    columns: list[str],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    missing = pd.Index(ids).difference(indexed.index)
    if len(missing):
        raise ValueError(f"Feature table is missing {len(missing)} split IDs")
    rows = indexed.loc[ids]
    if TARGET_COLUMN not in rows:
        raise ValueError(f"Training table lacks {TARGET_COLUMN}")
    weights = (
        rows[WEIGHT_COLUMN].to_numpy()
        if WEIGHT_COLUMN in rows.columns
        else None
    )
    return rows.loc[:, columns].copy(), rows[TARGET_COLUMN].to_numpy(), weights


def sanitized(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = [sanitize_feature_name(str(column)) for column in frame.columns]
    if len(set(renamed)) != len(renamed):
        raise ValueError("LightGBM feature-name sanitization created a collision")
    result = frame.copy()
    result.columns = renamed
    return result


def model_matrix(frame: pd.DataFrame, model: lgb.Booster) -> pd.DataFrame:
    """Use the exact feature names persisted by LightGBM for this column order."""
    result = sanitized(frame)
    model_features = model.feature_name()
    if len(model_features) != result.shape[1]:
        raise ValueError("Model feature count does not match prediction matrix")
    result.columns = model_features
    return result


def fit_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    train_weights: np.ndarray | None,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    val_weights: np.ndarray | None,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    test_weights: np.ndarray | None,
    categorical: list[str],
) -> lgb.Booster:
    train_data = lgb.Dataset(
        X_train,
        label=y_train,
        weight=train_weights,
        categorical_feature=categorical,
    )
    val_data = lgb.Dataset(
        X_val,
        label=y_val,
        weight=val_weights,
        reference=train_data,
        categorical_feature=categorical,
    )
    test_data = lgb.Dataset(
        X_test,
        label=y_test,
        weight=test_weights,
        reference=train_data,
        categorical_feature=categorical,
    )
    return lgb.train(
        LGB_PARAMS,
        train_data,
        num_boost_round=100,
        valid_sets=[val_data, test_data],
        valid_names=["val", "test"],
    )


def test_predictions(
    model: lgb.Booster,
    test_frame: pl.DataFrame,
    raw_feature_columns: list[str],
) -> tuple[list[str], np.ndarray]:
    """Match the historical inference path, including zero for absent fields."""
    missing = [column for column in raw_feature_columns if column not in test_frame.columns]
    if missing:
        test_frame = test_frame.with_columns(
            [pl.lit(0.0).alias(column) for column in missing]
        )
    ids = [str(value) for value in test_frame[ID_COLUMN].to_list()]
    predictions = np.empty(test_frame.height, dtype=np.float64)
    batch_size = 20_000
    for start in range(0, test_frame.height, batch_size):
        batch = test_frame.slice(start, min(batch_size, test_frame.height - start))
        matrix = sanitized(
            pd.DataFrame(
                {
                    column: batch[column].to_numpy()
                    for column in raw_feature_columns
                }
            )
        )
        predictions[start : start + len(matrix)] = model.predict(
            model_matrix(matrix, model)
        )
    return ids, predictions


def score_predictions(prediction_path: Path, label_path: Path) -> dict[str, Any]:
    """Called only after the prediction artifact has been written."""
    labels_raw = load_json(label_path)
    labels = pd.Series(labels_raw, dtype="int8")
    labels.index = labels.index.astype(str)
    predictions = pd.read_csv(prediction_path, dtype={"id": str}).set_index("id")["target"]
    missing = labels.index.difference(predictions.index)
    if len(missing):
        raise ValueError(f"{prediction_path.name} lacks {len(missing)} labeled IDs")
    ordered = predictions.loc[labels.index].to_numpy(dtype=np.float64)
    return {
        "labeled_rows": int(len(labels)),
        "positive_labels": int(labels.sum()),
        "roc_auc": float(roc_auc_score(labels.to_numpy(), ordered)),
        "prediction_std": float(np.std(ordered)),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    policy = load_json(POLICY_PATH)
    FrozenFeatureSelector, policy_hash = selector_class()

    train_pl = pl.read_parquet(TRAIN_FEATURE_PATH)
    schema = train_pl.schema
    raw_features = feature_columns(train_pl)
    if len(raw_features) != 2346:
        raise ValueError(f"Expected 2346 manual-baseline features, got {len(raw_features)}")
    if train_pl[ID_COLUMN].n_unique() != train_pl.height:
        raise ValueError("Training IDs must be unique before split expansion")
    train_pd = train_pl.to_pandas()
    train_pd[ID_COLUMN] = train_pd[ID_COLUMN].astype(str)
    indexed = train_pd.set_index(ID_COLUMN, drop=False)
    train_ids, val_ids, holdout_ids = manual_split_ids()
    X_train, y_train, train_weights = take_rows(indexed, train_ids, raw_features)
    X_val, y_val, val_weights = take_rows(indexed, val_ids, raw_features)
    X_holdout, y_holdout, holdout_weights = take_rows(
        indexed, holdout_ids, raw_features
    )

    # This is the only selector fit.  It sees neither validation nor test rows.
    selector = FrozenFeatureSelector(policy=policy).fit(X_train)
    selected_raw_features = selector.get_support()
    if not selected_raw_features:
        raise RuntimeError("Frozen selector removed every manual-baseline feature")
    X_train_selected = sanitized(selector.transform(X_train))
    X_val_selected = sanitized(selector.transform(X_val))
    X_holdout_selected = sanitized(selector.transform(X_holdout))
    selected_categorical = [
        sanitize_feature_name(column)
        for column in categorical_columns(schema, selected_raw_features)
    ]

    selected_model = fit_model(
        X_train_selected,
        y_train,
        train_weights,
        X_val_selected,
        y_val,
        val_weights,
        X_holdout_selected,
        y_holdout,
        holdout_weights,
        selected_categorical,
    )
    selected_model.save_model(str(OUTPUT_DIR / "lightgbm_selector_model.txt"))
    selected_holdout_auc = float(
        roc_auc_score(y_holdout, selected_model.predict(X_holdout_selected))
    )

    # Historical no-selector model: inference only, never used to tune selector policy.
    historical_model = lgb.Booster(model_file=str(HISTORICAL_MODEL_PATH))
    historical_features = historical_model.feature_name()
    expected_historical_features = [
        sanitize_feature_name(column).replace(" ", "_")
        for column in raw_features
    ]
    if historical_features != expected_historical_features:
        raise ValueError("Historical model feature order does not match manual feature table")
    historical_holdout_auc = float(
        roc_auc_score(
            y_holdout,
            historical_model.predict(model_matrix(X_holdout, historical_model)),
        )
    )

    test_pl = pl.read_parquet(TEST_FEATURE_PATH)
    test_ids, baseline_predictions = test_predictions(
        historical_model, test_pl, raw_features
    )
    selected_ids, selected_predictions = test_predictions(
        selected_model, test_pl, selected_raw_features
    )
    if test_ids != selected_ids:
        raise RuntimeError("Independent prediction ID order differs between models")

    baseline_prediction_path = OUTPUT_DIR / "manual_baseline_no_selector_submission.csv"
    selected_prediction_path = OUTPUT_DIR / "selector_submission.csv"
    pd.DataFrame({"id": test_ids, "target": baseline_predictions}).to_csv(
        baseline_prediction_path, index=False
    )
    pd.DataFrame({"id": test_ids, "target": selected_predictions}).to_csv(
        selected_prediction_path, index=False
    )

    # The two files above exist before either independent label map is read.
    baseline_check_score = score_predictions(baseline_prediction_path, TEST_CHECK_LABEL_PATH)
    selected_check_score = score_predictions(selected_prediction_path, TEST_CHECK_LABEL_PATH)
    baseline_full_score = score_predictions(baseline_prediction_path, TEST_LABEL_PATH)
    selected_full_score = score_predictions(selected_prediction_path, TEST_LABEL_PATH)

    manifest = selector.get_manifest()
    manifest.update(
        {
            "source_hash": selector_source_hash(),
            "policy_hash": policy_hash(policy),
            "input_feature_count": len(raw_features),
            "fit_on": "manual_baseline split_data.json train partition",
            "training_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "holdout_rows": int(len(X_holdout)),
        }
    )
    (OUTPUT_DIR / "feature_selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metrics = {
        "comparison": "historical no-selector manual_baseline vs frozen selector",
        "feature_source": "manual_baseline MEG + Search vectors",
        "model": "LightGBM GBDT, 100 rounds, historical parameters, seed=42",
        "selector_source_hash": selector_source_hash(),
        "selector_policy_hash": policy_hash(policy),
        "input_feature_count": len(raw_features),
        "selected_feature_count": len(selected_raw_features),
        "removed_feature_count": len(raw_features) - len(selected_raw_features),
        "removed_by_reason": manifest["removed_by_reason"],
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "holdout_rows": int(len(X_holdout)),
        "historical_no_selector_holdout_auc": historical_holdout_auc,
        "selector_holdout_auc": selected_holdout_auc,
        "independent_check_label_map": {
            "no_selector": baseline_check_score,
            "selector": selected_check_score,
            "selector_minus_no_selector_auc": (
                selected_check_score["roc_auc"] - baseline_check_score["roc_auc"]
            ),
        },
        "independent_full_label_map": {
            "no_selector": baseline_full_score,
            "selector": selected_full_score,
            "selector_minus_no_selector_auc": (
                selected_full_score["roc_auc"] - baseline_full_score["roc_auc"]
            ),
        },
        "no_selector_prediction_path": str(baseline_prediction_path),
        "selector_prediction_path": str(selected_prediction_path),
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
