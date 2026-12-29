"""Evaluate the frozen-selector LightGBM baseline on Tougu independent data.

Feature selection is fit separately on each OOF training fold, then fit once on
all training rows for the independent-test prediction.  Independent labels are
only read after predictions have been written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


TASK_ROOT = Path("/home/qianxiyu/task/feature_examples/feature_examples")
OUTPUT_DIR = Path(__file__).resolve().parent
TRAIN_FEATURE_PATH = (
    TASK_ROOT
    / "update_file/prepared_meg_search_features_v3/train_d9bed8167ab071a3ef17"
    / "features.parquet"
)
INDEPENDENT_FEATURE_PATH = (
    TASK_ROOT
    / "update_file/prepared_independent_meg_search_features_a4c3664df3567e82"
    / "features.parquet"
)
ID_COLUMN = "mobile_md5"

sys.path.insert(0, str(TASK_ROOT / "seed_stages"))
from feature_selection_policy import FROZEN_POLICY, FROZEN_POLICY_HASH  # noqa: E402
from feature_selector import FrozenFeatureSelector, source_hash  # noqa: E402


LGB_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "max_depth": 5,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "seed": 42,
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def training_ids() -> tuple[list[str], np.ndarray]:
    labels = load_json(TASK_ROOT / "tougu_raw_data/label_map.json")
    splits = load_json(TASK_ROOT / "tougu_raw_data/split_data.json")
    public_ids = set(load_json(TASK_ROOT / "public/test_ids.json"))
    ids: list[str] = []
    seen: set[str] = set()
    for split_name in ("train", "val"):
        for user_id in splits.get(split_name, []):
            if user_id in labels and user_id not in public_ids and user_id not in seen:
                seen.add(user_id)
                ids.append(user_id)
    return ids, np.asarray([labels[user_id] for user_id in ids], dtype=np.int8)


def ordered_features(path: Path, ids: list[str]) -> tuple[pd.DataFrame, list[str]]:
    frame = pl.scan_parquet(path).filter(pl.col(ID_COLUMN).is_in(ids)).collect()
    by_id = frame.to_pandas().set_index(ID_COLUMN)
    missing_ids = [user_id for user_id in ids if user_id not in by_id.index]
    if missing_ids:
        raise ValueError(f"{path} is missing {len(missing_ids)} requested feature rows")
    ordered = by_id.loc[ids]
    return ordered.drop(columns=[]), list(ordered.index)


def all_features(path: Path) -> tuple[pd.DataFrame, list[str]]:
    frame = pl.read_parquet(path).to_pandas().set_index(ID_COLUMN)
    return frame, list(frame.index)


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def fit_predict(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    X_predict: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict]:
    selector = FrozenFeatureSelector(policy=FROZEN_POLICY)
    selector.fit(X_train)
    X_train_selected = clean(selector.transform(X_train))
    X_eval_selected = clean(selector.transform(X_eval))
    X_predict_selected = clean(selector.transform(X_predict))
    model = lgb.train(
        LGB_PARAMS,
        lgb.Dataset(X_train_selected, label=y_train),
        num_boost_round=100,
        valid_sets=[lgb.Dataset(X_eval_selected, label=y_eval)],
        valid_names=["validation"],
    )
    return (
        model.predict(X_eval_selected),
        model.predict(X_predict_selected),
        selector.get_manifest(),
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("prepare", "fold", "full", "score", "all"),
        default="all",
    )
    parser.add_argument("--fold", type=int, choices=(0, 1, 2))
    args = parser.parse_args()

    if args.stage == "prepare":
        train_ids, y_train = training_ids()
        X_train, loaded_train_ids = ordered_features(TRAIN_FEATURE_PATH, train_ids)
        if loaded_train_ids != train_ids:
            raise RuntimeError("training feature order does not match label order")
        X_independent, independent_ids = all_features(INDEPENDENT_FEATURE_PATH)
        if list(X_train.columns) != list(X_independent.columns):
            raise ValueError("training and independent feature schemas differ")
        X_train.to_pickle(OUTPUT_DIR / "X_train.pkl")
        X_independent.to_pickle(OUTPUT_DIR / "X_independent.pkl")
        np.save(OUTPUT_DIR / "y_train.npy", y_train)
        (OUTPUT_DIR / "train_ids.json").write_text(json.dumps(train_ids), encoding="utf-8")
        (OUTPUT_DIR / "independent_ids.json").write_text(
            json.dumps(independent_ids), encoding="utf-8"
        )
        print(json.dumps({"status": "prepared", "train_rows": len(X_train), "independent_rows": len(X_independent), "features": len(X_train.columns)}))
        return

    X_train = pd.read_pickle(OUTPUT_DIR / "X_train.pkl")
    X_independent = pd.read_pickle(OUTPUT_DIR / "X_independent.pkl")
    y_train = np.load(OUTPUT_DIR / "y_train.npy")
    train_ids = json.loads((OUTPUT_DIR / "train_ids.json").read_text(encoding="utf-8"))
    independent_ids = json.loads(
        (OUTPUT_DIR / "independent_ids.json").read_text(encoding="utf-8")
    )

    if args.stage == "fold":
        if args.fold is None:
            raise ValueError("--fold is required for the fold stage")
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        folds = list(splitter.split(X_train, y_train))
        train_index, validation_index = folds[args.fold]
        validation_predictions, _, manifest = fit_predict(
            X_train.iloc[train_index],
            y_train[train_index],
            X_train.iloc[validation_index],
            y_train[validation_index],
            X_independent.iloc[:1],
        )
        np.savez_compressed(
            OUTPUT_DIR / f"fold_{args.fold}.npz",
            validation_index=validation_index,
            validation_predictions=validation_predictions,
        )
        (OUTPUT_DIR / f"fold_{args.fold}_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"status": "fold_complete", "fold": args.fold, "selected_features": manifest["selected_feature_count"]}))
        return

    if args.stage == "full":
        _, independent_predictions, full_manifest = fit_predict(
            X_train,
            y_train,
            X_train,
            y_train,
            X_independent,
        )
        np.save(OUTPUT_DIR / "independent_predictions.npy", independent_predictions)
        (OUTPUT_DIR / "full_manifest_raw.json").write_text(
            json.dumps(full_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"status": "full_fit_complete", "selected_features": full_manifest["selected_feature_count"]}))
        return

    if args.stage == "score":
        oof_predictions = np.zeros(len(X_train), dtype=np.float64)
        fold_manifests = []
        for fold in range(3):
            artifact = np.load(OUTPUT_DIR / f"fold_{fold}.npz")
            oof_predictions[artifact["validation_index"]] = artifact["validation_predictions"]
            manifest = load_json(OUTPUT_DIR / f"fold_{fold}_manifest.json")
            fold_manifests.append(
                {
                    "fold": fold,
                    "selected_feature_count": manifest["selected_feature_count"],
                    "removed_feature_count": manifest["removed_feature_count"],
                    "removed_by_reason": manifest["removed_by_reason"],
                }
            )
        independent_predictions = np.load(OUTPUT_DIR / "independent_predictions.npy")
        full_manifest = load_json(OUTPUT_DIR / "full_manifest_raw.json")
        prediction_path = OUTPUT_DIR / "independent_test_predictions.csv"
        pd.DataFrame({"id": independent_ids, "target": independent_predictions}).to_csv(
            prediction_path, index=False
        )
        oof_path = OUTPUT_DIR / "oof_predictions.csv"
        pd.DataFrame({"id": train_ids, "target": oof_predictions}).to_csv(
            oof_path, index=False
        )
        independent_labels = load_json(TASK_ROOT / "tougu_raw_data_test/label_map.json")
        labels = pd.Series(independent_labels, dtype="int8")
        labels.index = labels.index.astype(str)
        prediction_by_id = pd.Series(independent_predictions, index=independent_ids)
        score_predictions = prediction_by_id.loc[labels.index].to_numpy()
        full_manifest.update(
            {
                "source_hash": source_hash(),
                "input_feature_count": len(X_train.columns),
                "policy_hash": FROZEN_POLICY_HASH,
            }
        )
        metrics = {
            "model": "LightGBM GBDT, 100 rounds, seed=42",
            "feature_source": "prepared MEG + Search scalar features",
            "selector_source_hash": source_hash(),
            "selector_policy_hash": FROZEN_POLICY_HASH,
            "train_rows": len(X_train),
            "independent_rows": len(X_independent),
            "independent_labeled_rows": len(labels),
            "input_feature_count": len(X_train.columns),
            "full_fit_selected_feature_count": full_manifest["selected_feature_count"],
            "full_fit_removed_feature_count": full_manifest["removed_feature_count"],
            "full_fit_removed_by_reason": full_manifest["removed_by_reason"],
            "folds": fold_manifests,
            "oof_auc": float(roc_auc_score(y_train, oof_predictions)),
            "independent_roc_auc": float(roc_auc_score(labels.to_numpy(), score_predictions)),
            "independent_prediction_std": float(np.std(score_predictions)),
            "prediction_path": str(prediction_path),
            "oof_path": str(oof_path),
        }
        (OUTPUT_DIR / "feature_selection_manifest.json").write_text(
            json.dumps(full_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (OUTPUT_DIR / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return

    # `all` is retained for direct local use; the bounded stages above are used here.
    train_ids, y_train = training_ids()
    X_train, loaded_train_ids = ordered_features(TRAIN_FEATURE_PATH, train_ids)
    if loaded_train_ids != train_ids:
        raise RuntimeError("training feature order does not match label order")
    X_independent, independent_ids = all_features(INDEPENDENT_FEATURE_PATH)
    if list(X_train.columns) != list(X_independent.columns):
        raise ValueError("training and independent feature schemas differ")

    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof_predictions = np.zeros(len(X_train), dtype=np.float64)
    fold_manifests = []
    for fold, (train_index, validation_index) in enumerate(splitter.split(X_train, y_train)):
        validation_predictions, _, manifest = fit_predict(
            X_train.iloc[train_index],
            y_train[train_index],
            X_train.iloc[validation_index],
            y_train[validation_index],
            X_independent.iloc[:1],
        )
        oof_predictions[validation_index] = validation_predictions
        fold_manifests.append(
            {
                "fold": fold,
                "selected_feature_count": manifest["selected_feature_count"],
                "removed_feature_count": manifest["removed_feature_count"],
                "removed_by_reason": manifest["removed_by_reason"],
            }
        )

    _, independent_predictions, full_manifest = fit_predict(
        X_train,
        y_train,
        X_train,
        y_train,
        X_independent,
    )
    prediction_path = OUTPUT_DIR / "independent_test_predictions.csv"
    pd.DataFrame({"id": independent_ids, "target": independent_predictions}).to_csv(
        prediction_path, index=False
    )
    oof_path = OUTPUT_DIR / "oof_predictions.csv"
    pd.DataFrame({"id": train_ids, "target": oof_predictions}).to_csv(
        oof_path, index=False
    )

    # Independent labels are intentionally accessed only after the prediction artifact exists.
    independent_labels = load_json(TASK_ROOT / "tougu_raw_data_test/label_map.json")
    labels = pd.Series(independent_labels, dtype="int8")
    labels.index = labels.index.astype(str)
    prediction_by_id = pd.Series(independent_predictions, index=independent_ids)
    score_predictions = prediction_by_id.loc[labels.index].to_numpy()

    full_manifest.update(
        {
            "source_hash": source_hash(),
            "input_feature_count": len(X_train.columns),
            "policy_hash": FROZEN_POLICY_HASH,
        }
    )
    metrics = {
        "model": "LightGBM GBDT, 100 rounds, seed=42",
        "feature_source": "prepared MEG + Search scalar features",
        "selector_source_hash": source_hash(),
        "selector_policy_hash": FROZEN_POLICY_HASH,
        "train_rows": len(X_train),
        "independent_rows": len(X_independent),
        "independent_labeled_rows": len(labels),
        "input_feature_count": len(X_train.columns),
        "full_fit_selected_feature_count": full_manifest["selected_feature_count"],
        "full_fit_removed_feature_count": full_manifest["removed_feature_count"],
        "full_fit_removed_by_reason": full_manifest["removed_by_reason"],
        "folds": fold_manifests,
        "oof_auc": float(roc_auc_score(y_train, oof_predictions)),
        "independent_roc_auc": float(roc_auc_score(labels.to_numpy(), score_predictions)),
        "independent_prediction_std": float(np.std(score_predictions)),
        "prediction_path": str(prediction_path),
        "oof_path": str(oof_path),
    }
    (OUTPUT_DIR / "feature_selection_manifest.json").write_text(
        json.dumps(full_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
