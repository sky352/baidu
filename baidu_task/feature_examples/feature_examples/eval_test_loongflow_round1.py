"""Evaluate LoongFlow round 1 on the held-out Tougu test set.

The training data and all model choices come from the saved round-1 candidate.
The independent test label file is opened only after predictions are complete,
solely to calculate the final ROC-AUC.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score


TASK_ROOT = Path("/ssd3/qianxiyu/feature_examples/feature_examples")
TEST_RAW_DIR = TASK_ROOT / "tougu_raw_data_test"
ROUND1_CODE_DIR = Path(
    "/ssd3/qianxiyu/task/LoongFlow/output/"
    "feature_examples_12_deepseekpro_no_stage_limit_v1_20260820/"
    "39663b02-b53e-414d-be8b-959aa037b82f/1/executor/best_code"
)
EVALUATION_DIR = ROUND1_CODE_DIR.parent.parent / "independent_test_round1"
FEATURE_OUTPUT_ROOT = EVALUATION_DIR / "features"
PREDICTION_PATH = EVALUATION_DIR / "submission.csv"
RESULT_PATH = EVALUATION_DIR / "result.json"
TEST_LABEL_PATH = TEST_RAW_DIR / "label_map.json"

NON_FEATURE_COLUMNS = {"mobile_md5", "target", "label", "sample_weight"}


def _list_parquet_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.parquet"))


def _prepare_test_meg_features() -> Path:
    """Build MEG/Search base vectors without supplying test labels."""
    task_dir = FEATURE_OUTPUT_ROOT / "independent_test"
    vec_dir = task_dir / "vec_data"
    done_marker = task_dir / ".done"
    if done_marker.exists() and vec_dir.is_dir():
        return vec_dir

    sys.path.insert(0, str(TASK_ROOT))
    from process_feature import run_cal_features

    FEATURE_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    result_dir = Path(
        run_cal_features(
            {
                "task_id": "independent_test",
                "save_root_dir": str(FEATURE_OUTPUT_ROOT),
                "data_dir": str(TEST_RAW_DIR),
                "id_name": "mobile_md5",
                "default_date": "20260115",
                "feat_setting_file": str(TEST_RAW_DIR / "feat_settings.json"),
                # Do not use a test label file for feature production. The
                # merger derives its population directly from MEG feature IDs.
                "label_path": None,
                "split_path": None,
                "data_type": "meg,search",
                "app_classify_path": str(TASK_ROOT / "app_classify_map.json"),
                "bjh_classify_path": str(TASK_ROOT / "bjh_classify_map.json"),
            }
        )
    )
    if result_dir != vec_dir:
        raise RuntimeError(f"Unexpected vector directory: {result_dir}")
    done_marker.write_text("ok\n", encoding="utf-8")
    return vec_dir


def _add_round1_derived_features(df: pl.DataFrame, load_data) -> pl.DataFrame:
    """Apply exactly the non-base feature transformations from round 1."""
    search_features = load_data._compute_search_features(str(TEST_RAW_DIR))
    merged = df.join(search_features, on=load_data.ID_COL, how="left")
    for column in search_features.columns:
        if column != load_data.ID_COL:
            merged = merged.with_columns(
                pl.col(column).fill_null(0).cast(pl.Float64).alias(column)
            )

    social_level_columns = [
        "social_level/常驻城市线级",
        "social_level/常驻城市线级_weight",
        "social_level/阶层-区分城市线级",
        "social_level/阶层-区分城市线级_weight",
        "social_level/阶层分",
        "social_level/阶层分_weight",
        "social_level/阶层-不区分城市线级",
        "social_level/阶层-不区分城市线级_weight",
    ]
    for column in social_level_columns:
        if column in merged.columns:
            merged = merged.with_columns(
                pl.col(column).is_null().cast(pl.Int64).alias(
                    f"{column}_is_missing"
                )
            )

    if "age_weight" in merged.columns and "gender_weight" in merged.columns:
        merged = merged.with_columns(
            (pl.col("age_weight") * pl.col("gender_weight")).alias(
                "age_gender_interaction"
            )
        )
    if "agepoint_weight" in merged.columns and "age_weight" in merged.columns:
        merged = merged.with_columns(
            (pl.col("agepoint_weight") / (pl.col("age_weight") + 1e-6)).alias(
                "agepoint_ratio"
            )
        )
    return merged


def _load_test_matrix(load_data) -> tuple[pd.DataFrame, list[str]]:
    vec_dir = _prepare_test_meg_features()
    vectors = _list_parquet_files(vec_dir)
    if not vectors:
        raise FileNotFoundError(f"No merged feature parquet files in {vec_dir}")

    base = pl.concat([pl.scan_parquet(path) for path in vectors]).collect()
    # The saved round-1 candidate's Search implementation emits one row per
    # outer Search record. Match load_data's user-level contract by selecting
    # one row for each user from the MEG population after the join. Without
    # this step, repeated Search rows duplicate test users and invalidate AUC.
    base_ids = [str(value) for value in base[load_data.ID_COL].to_list()]
    enriched = _add_round1_derived_features(base, load_data)
    enriched = load_data._take_by_id_order(enriched, base_ids)
    ids = [str(value) for value in enriched[load_data.ID_COL].to_list()]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Independent test IDs are still duplicated")
    feature_columns = [
        column for column in enriched.columns if column not in NON_FEATURE_COLUMNS
    ]
    matrix = load_data._to_pandas_numeric(enriched.select(feature_columns))
    matrix.columns = [load_data._sanitize_feature_name(column) for column in matrix.columns]
    return matrix, ids


def _read_labels_after_prediction() -> dict[str, int]:
    """Read test labels only for the final held-out metric."""
    raw_labels = json.loads(TEST_LABEL_PATH.read_text(encoding="utf-8"))
    labels: dict[str, int] = {}
    for user_id, value in raw_labels.items():
        label = value.get("label") if isinstance(value, dict) else value
        labels[str(user_id)] = int(label)
    return labels


def main() -> None:
    os.environ["TASK_DATA_PATH"] = str(TASK_ROOT)
    os.environ["LOONGFLOW_FEATURE_CACHE_DIR"] = str(
        ROUND1_CODE_DIR.parent.parent / "feature_cache"
    )
    sys.path.insert(0, str(ROUND1_CODE_DIR))
    load_data = importlib.import_module("load_data")
    preprocess = importlib.import_module("preprocess")
    train_and_predict = importlib.import_module("train_and_predict")

    X_train, y_train, _, _ = load_data.load_data(validation_mode=False)
    X_test, test_ids = _load_test_matrix(load_data)

    # This mirrors round 1's workflow full-refit path. `preprocess` also
    # aligns any absent sparse test columns to the training schema.
    X_tr, y_tr, X_val, y_val, X_te = preprocess.preprocess(
        X_train, y_train, X_train, y_train, X_test
    )
    _, predictions = train_and_predict.train_lightgbm(
        X_tr, y_tr, X_val, y_val, X_te
    )

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test_ids, "target": predictions}).to_csv(
        PREDICTION_PATH, index=False
    )

    labels = _read_labels_after_prediction()
    matched = np.asarray([user_id in labels for user_id in test_ids], dtype=bool)
    y_true = np.asarray(
        [labels[user_id] for user_id in test_ids if user_id in labels],
        dtype=np.int8,
    )
    y_pred = np.asarray(predictions)[matched]
    auc = float(roc_auc_score(y_true, y_pred))
    baseline_auc = 0.670621506578904
    result = {
        "candidate": "LoongFlow no-stage-limit round 1",
        "internal_oof_auc": 0.9671045248628248,
        "independent_test_auc": auc,
        "baseline_independent_test_auc": baseline_auc,
        "difference_vs_baseline": auc - baseline_auc,
        "training_rows": int(len(y_train)),
        "training_positive_labels": int(np.asarray(y_train).sum()),
        "model_features": int(X_tr.shape[1]),
        "independent_test_feature_rows": int(len(test_ids)),
        "matched_label_rows": int(matched.sum()),
        "independent_test_positive_labels": int(y_true.sum()),
        "prediction_path": str(PREDICTION_PATH),
    }
    RESULT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
