# -*- coding: utf-8 -*-
"""LightGBM train_and_predict engine for the Tougu pipeline.

Contract:
    PREDICTION_ENGINES: Dict[str, Callable]
    each engine: train_<name>(X_train, y_train, X_val, y_val, X_test) -> (val_preds, test_preds)
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

SEED = 42
NUM_BOOST_ROUND = 100
BLOCK_CAT_NAMES = {
    "map_long_009", "map_long_010", "map_long_011", "map_long_012",
    "map_long_013", "map_long_014", "map_long_015", "map_long_016",
    "map_od_017", "map_od_035", "map_od_053", "map_od_071",
    "map_v1_011", "map_v1_010", "CPL_DVM_PUPR",
}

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
    "seed": SEED,
}


def _categorical_features(X_train):
    return [
        column
        for column in X_train.columns
        if pd.api.types.is_integer_dtype(X_train[column])
        and "search" not in column
        and column not in BLOCK_CAT_NAMES
    ]


def train_lightgbm(X_train, y_train, X_val, y_val, X_test):
    y_train = np.asarray(y_train)
    y_val = np.asarray(y_val)

    categorical_features = _categorical_features(X_train)
    train_data = lgb.Dataset(
        X_train, label=y_train, categorical_feature=categorical_features
    )
    valid_sets = [train_data]
    valid_names = ["train"]
    if X_val is not None and len(X_val) > 0:
        val_data = lgb.Dataset(
            X_val,
            label=y_val,
            reference=train_data,
            categorical_feature=categorical_features,
        )
        valid_sets.append(val_data)
        valid_names.append("val")

    bst = lgb.train(
        LGB_PARAMS,
        train_data,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=valid_sets,
        valid_names=valid_names,
    )

    val_preds = bst.predict(X_val) if X_val is not None and len(X_val) > 0 else np.array([])
    test_preds = bst.predict(X_test) if X_test is not None and len(X_test) > 0 else np.array([])
    return np.asarray(val_preds), np.asarray(test_preds)


PREDICTION_ENGINES = {
    "lightgbm": train_lightgbm,
}
