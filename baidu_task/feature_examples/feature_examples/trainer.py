"""
Optimized LightGBM training and inference script.
"""
import argparse
import os
import random
import uuid

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from loguru import logger
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
import numpy as np

from utils.load_utils import load_json, save_json

import re
_LGB_SPECIAL_CHARS = re.compile(r'["\\,:\[\]{}]')


def sanitize_feature_name(name):
    """Replace chars that LightGBM rejects in feature names."""
    return _LGB_SPECIAL_CHARS.sub('_', name)


ID_COL = "mobile_md5"
LABEL_COL = "target"
WEIGHT_COL = "sample_weight"
SEED = 42
DEFAULT_BATCH_SIZE = 100_000
DEFAULT_NUM_BOOST_ROUND = 50
DEBUG_OUTPUT_DIR = "output"
# Dumping intermediate train/val/test frames is useful when debugging a single run,
# but wasteful during automated iteration. Callers can flip this on when needed.
DEBUG_DUMP = False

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
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": 0,
    "seed": SEED,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train or run inference for a LightGBM model.")
    parser.add_argument("--train_config_path", type=str, default=None, help="Path to model config")
    parser.add_argument("--label_path", type=str, default=None, help="Path to label config")
    parser.add_argument("--cache_dir", type=str, default="out_data", help="Path to data cache dir")
    parser.add_argument("--feature_name", type=str, default="meg,search,tele_action", help="Training feature names")
    parser.add_argument("--data_ids", type=str, default="meg,search,tele_action", help="Comma-separated data ids")
    parser.add_argument("--output_dir", type=str, default="models", help="Path to output dir")
    parser.add_argument("--mode", type=str, default="train", choices=("train", "infer"), help="Run mode")
    parser.add_argument("--repeat_nums", type=str, default="1", help="Comma-separated train dataset repeat nums")
    parser.add_argument("--model_save_dir", type=str, default="models", help="Path to model dir")
    parser.add_argument("--feature_file", type=str, default=None, help="Feature json file")
    return parser.parse_args()


def setup_seed(seed):
    np.random.seed(seed)
    random.seed(seed)


def setup_logging(log_path="./log/log/train.log"):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.add(log_path, rotation="100 MB", level="INFO")


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def load_feature_names(feature_file):
    if not feature_file:
        return None

    feature_data = load_json(feature_file)
    if not feature_data:
        return None
    if isinstance(feature_data, dict):
        return list(feature_data.keys())
    if isinstance(feature_data, list):
        return feature_data

    raise ValueError("feature_file must contain a json object or list")


def get_metrics(preds, targets, thr=0.5):
    preds = (preds >= thr).astype(np.uint8)
    correct = (preds == targets).astype(np.uint8)
    return correct.sum()


def split_train_test(samples, split_size=(0.8, 0.1, 0.1)):
    samples = list(samples)
    random.shuffle(samples)

    num = len(samples)
    val_num = int(num * split_size[1])
    test_num = int(num * split_size[2])

    val_samples = samples[:val_num]
    test_samples = samples[val_num:val_num + test_num]
    train_samples = samples[val_num + test_num:]
    return train_samples, val_samples, test_samples


def list_parquet_files(vec_dir):
    if isinstance(vec_dir, (list, tuple)):
        file_paths = list(vec_dir)
    else:
        file_paths = [os.path.join(vec_dir, name) for name in os.listdir(vec_dir)]

    return sorted(path for path in file_paths if path.endswith(".parquet"))


def take_by_id_order(df, id_list, id_col=ID_COL):
    if not id_list:
        return df[:0]

    id_to_indices = {id_val: idx for idx, id_val in enumerate(df[id_col].to_list())}
    indices = [id_to_indices[uid] for uid in id_list if uid in id_to_indices]
    logger.info("id_len={}, idx_len={}".format(len(id_list), len(indices)))
    return df[indices]


def preprocess_vecs(vec_dir, label_map, cat_names=None):
    file_paths = list_parquet_files(vec_dir)
    if not file_paths:
        raise FileNotFoundError("No parquet files found in {}".format(vec_dir))

    logger.info(vec_dir)
    logger.info("parquet_file_num={}".format(len(file_paths)))

    lazy_dfs = [pl.scan_parquet(file_path) for file_path in file_paths]
    df = pl.concat(lazy_dfs)
    if cat_names:
        available_cols = set(df.collect_schema().names())
        df = df.select([col for col in cat_names if col in available_cols])

    df = df.collect()
    logger.info(df.shape)
    logger.info(len(label_map))

    if label_map:
        df = take_by_id_order(df, list(label_map.keys()))

    logger.info(df.shape)
    return df


def train_and_evaluate(X, y, categorical_features):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=categorical_features)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data, categorical_feature=categorical_features)

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": 0,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "seed": SEED,
    }

    bst = lgb.train(params, train_data, DEFAULT_NUM_BOOST_ROUND, valid_sets=[test_data])
    y_pred = bst.predict(X_test)

    logger.info("Test Log Loss: {:.4f}".format(log_loss(y_test, y_pred, labels=[0, 1])))
    auc = safe_auc(y_test, y_pred)
    if not np.isnan(auc):
        logger.info("Test AUC: {:.4f}".format(auc))

    return bst


def repeat_by_id(df, id_list):
    result_df = take_by_id_order(df, id_list)
    logger.info(df.shape)
    logger.info(result_df.shape)
    return result_df


def balance_pos_neg(uids, label_map, ratio=0.1):
    pos_uids = [uid for uid in uids if label_map.get(uid, 0) == 1]
    neg_uids = [uid for uid in uids if label_map.get(uid, 0) == 0]

    pos_num, neg_num = len(pos_uids), len(neg_uids)
    logger.info("pos_len={}, neg_len={}".format(pos_num, neg_num))

    repeat_num = 1
    if pos_num and neg_num:
        pos_neg_ratio = pos_num / neg_num
        if pos_neg_ratio > ratio:
            repeat_num = int(max(1, round(pos_neg_ratio / ratio)))
            neg_uids *= repeat_num
        else:
            repeat_num = int(max(1, round(ratio / pos_neg_ratio)))
            pos_uids *= repeat_num

    logger.info("pos_len={}, neg_len={}".format(len(pos_uids), len(neg_uids)))
    logger.info("output_ratio: 1: {}, rn={}".format(len(neg_uids) / (len(pos_uids) + 1e-6), repeat_num))
    return pos_uids + neg_uids


def process_search(df):
    exprs = [
        pl.when(pl.col(col) > 0.0).then(1).otherwise(0).alias(col)
        for col in df.columns
        if "search" in col
    ]
    return df.with_columns(exprs) if exprs else df


def safe_auc(y_true, y_pred):
    if len(set(y_true)) < 2:
        logger.warning("Skip AUC because y_true contains only one class")
        return float("nan")
    return roc_auc_score(y_true, y_pred)


def to_json_score(value):
    return value.item() if hasattr(value, "item") else float(value)


class Trainer:
    def train(self, task_id, data_dir, data_ids, data_repeats, model_save_dir, cat_names=None):
        log_prefix = "[{}]|[TRAIN]|".format(task_id)
        ensure_dir(model_save_dir)
        ensure_dir(DEBUG_OUTPUT_DIR)
        setup_seed(SEED)

        repeat_nums = self._normalize_repeat_nums(data_repeats, len(data_ids))
        label_map = {}
        train_uids, val_uids, test_uids = [], [], []
        dfs = []

        for idx, data_id in enumerate(data_ids):
            repeat_num = repeat_nums[idx]
            logger.info("{} Processing {}, repeat={}".format(log_prefix, data_id, repeat_num))

            cur_label_map = self._load_data_label_map(data_dir, data_id)
            label_map.update(cur_label_map)

            cur_data_dir = os.path.join(data_dir, "vec", data_id)
            selected_cols = self._build_selected_cols(cat_names)
            cur_df = preprocess_vecs(cur_data_dir, cur_label_map, selected_cols)
            dfs.append(cur_df)

            logger.info(cur_df.shape)
            logger.info("{} Read data={}, pos_len={}".format(log_prefix, data_id, list(cur_label_map.values()).count(1)))

            cur_uids = cur_df[ID_COL].to_list()
            c_train_uids, c_val_uids, c_test_uids = self._load_or_split_uids(data_dir, data_id, cur_uids, cur_label_map)

            train_uids.extend(c_train_uids * repeat_num)
            val_uids.extend(c_val_uids * repeat_num)
            test_uids.extend(c_test_uids * repeat_num)

            logger.info(
                "{} data={}, train={}, val={}, test={}".format(
                    log_prefix, data_id, len(c_train_uids), len(c_val_uids), len(c_test_uids)
                )
            )
            logger.info("train_uid_total={}".format(len(train_uids)))

        split_data = {"train": train_uids, "val": val_uids, "test": test_uids}
        save_json(os.path.join(model_save_dir, "split_data.json"), split_data)

        df = self._concat_feature_frames(dfs)
        logger.info("{} Finish read dataset, pos_len={}".format(log_prefix, list(label_map.values()).count(1)))
        logger.info("train_len={}, val_len={}, test_len={}".format(len(train_uids), len(val_uids), len(test_uids)))
        logger.info(df.shape)

        X_train, y_train, train_weights = self._build_labeled_frame(df, train_uids, label_map)
        X_val, y_val, val_weights = self._build_labeled_frame(df, val_uids, label_map)
        X_test, y_test, test_weights = self._build_labeled_frame(df, test_uids, label_map)

        if DEBUG_DUMP:
            X_train.write_parquet(os.path.join(DEBUG_OUTPUT_DIR, "train.parquet"))
            X_val.write_parquet(os.path.join(DEBUG_OUTPUT_DIR, "val.parquet"))
            X_test.write_parquet(os.path.join(DEBUG_OUTPUT_DIR, "test.parquet"))

        X_train = self._drop_non_feature_cols(X_train)
        X_val = self._drop_non_feature_cols(X_val)
        X_test = self._drop_non_feature_cols(X_test)
        logger.info("train_len={}, val_len={}, test_len={}".format(X_train.shape, X_val.shape, X_test.shape))

        feature_names = self._normalize_feature_names(cat_names, X_train)
        if cat_names:
            X_train = X_train.select(feature_names)
            X_val = X_val.select(feature_names)
            X_test = X_test.select(feature_names)

        categorical_features = self._select_categorical_features(df, feature_names)
        logger.info("categorical_feature_num={}".format(len(categorical_features)))

        X_train_pd = self._to_pandas_numeric(X_train)
        X_val_pd = self._to_pandas_numeric(X_val)
        X_test_pd = self._to_pandas_numeric(X_test)
        # After _to_pandas_numeric, column names are sanitized; update lists to match.
        feature_names = [sanitize_feature_name(n) for n in feature_names]
        categorical_features = [sanitize_feature_name(n) for n in categorical_features]
        if DEBUG_DUMP:
            X_train_pd.to_parquet(os.path.join(DEBUG_OUTPUT_DIR, "train_pd.parquet"))
            X_val_pd.to_parquet(os.path.join(DEBUG_OUTPUT_DIR, "val_pd.parquet"))
            X_test_pd.to_parquet(os.path.join(DEBUG_OUTPUT_DIR, "test_pd.parquet"))
            np.save(os.path.join(DEBUG_OUTPUT_DIR, "y_train.npy"), y_train)
            np.save(os.path.join(DEBUG_OUTPUT_DIR, "y_val.npy"), y_val)
            np.save(os.path.join(DEBUG_OUTPUT_DIR, "y_test.npy"), y_test)

        logger.info("{} Begin training...".format(log_prefix))
        train_data = lgb.Dataset(X_train_pd, label=y_train, weight=train_weights, categorical_feature=categorical_features)
        val_data = lgb.Dataset(X_val_pd, label=y_val, weight=val_weights, reference=train_data, categorical_feature=categorical_features)
        test_data = lgb.Dataset(X_test_pd, label=y_test, weight=test_weights, reference=train_data, categorical_feature=categorical_features)

        bst = lgb.train(
            LGB_PARAMS,
            train_data,
            num_boost_round=DEFAULT_NUM_BOOST_ROUND,
            valid_sets=[val_data, test_data],
            valid_names=["val", "test"],
        )
        logger.info("{} Finish training...".format(log_prefix))

        self._save_feature_importance(bst, feature_names, model_save_dir)
        self._evaluate_and_save_model(bst, X_test_pd, y_test, model_save_dir, log_prefix)
        return bst

    def predict_submission(self, vec_dir, test_ids, label_map, model_save_dir,
                            submission_path, cat_names=None, fallback_score=0.5):
        """Predict on `test_ids` and write a two-column (id,target) submission CSV.

        Falls back to `fallback_score` for any test id missing from the feature
        vectors, so the output always has exactly len(test_ids) rows.
        """
        model = self._load_model(model_save_dir, "[{}]".format("SUBMIT"))
        df = preprocess_vecs(vec_dir, {uid: label_map.get(uid, 0) for uid in test_ids})
        feature_names = self._normalize_feature_names(cat_names, df)

        available_ids = df[ID_COL].to_list()
        id_to_row = {uid: idx for idx, uid in enumerate(available_ids)}
        X = self._to_pandas_numeric(df.select(feature_names))
        preds = model.predict(X) if len(X) else np.array([])

        scores = []
        for uid in test_ids:
            row_idx = id_to_row.get(uid)
            scores.append(float(preds[row_idx]) if row_idx is not None else fallback_score)

        submission = pd.DataFrame({"id": test_ids, "target": scores})
        ensure_dir(os.path.dirname(submission_path))
        submission.to_csv(submission_path, index=False)
        logger.info(
            "Wrote submission={}, rows={}, matched={}/{}".format(
                submission_path, len(submission), len(id_to_row), len(test_ids)
            )
        )
        return submission_path

    def infer(self, task_id, data_dir, data_ids, model_save_dir, output_dir, cat_names=None):
        log_prefix = "[{}]|[INFER]|".format(task_id)
        label_map, dfs = self._load_infer_frames(data_dir, data_ids, cat_names)
        df = self._concat_feature_frames(dfs)
        logger.info("{} label_len={}, vec_len={}".format(log_prefix, len(label_map), df.shape))
        self._predict_and_save(df, label_map, model_save_dir, output_dir, cat_names, log_prefix, uid_key="mobile")

    def infer_sep(self, task_id, data_dir, data_ids, model_save_dir, output_dir, cat_names=None):
        log_prefix = "[{}]|[INFER]|".format(task_id)
        label_map, dfs = self._load_infer_frames(data_dir, data_ids, cat_names)
        df = self._concat_feature_frames(dfs)
        logger.info("{} label_len={}, vec_len={}".format(log_prefix, len(label_map), df.shape))
        self._predict_and_save(df, label_map, model_save_dir, output_dir, cat_names, log_prefix, uid_key="mobile")

    def infer_sep2(self, task_id, data_dir, data_ids, model_save_dir, output_dir, cat_names=None):
        log_prefix = "[{}]|[INFER]|".format(task_id)
        ensure_dir(output_dir)

        label_map = {}
        file_paths = []
        test_uids = []
        for data_id in data_ids:
            logger.info("{} Processing {}".format(log_prefix, data_id))
            cur_label_map = self._load_data_label_map(data_dir, data_id, required=False)
            label_map.update(cur_label_map)

            cur_data_dir = os.path.join(data_dir, "vec", data_id)
            file_paths.extend(list_parquet_files(cur_data_dir))
            test_uids.extend(self._load_test_uids(data_dir, data_id))

        test_set = set(test_uids)
        model = self._load_model(model_save_dir, log_prefix)

        logger.info(file_paths)
        y_test, y_pred, sample_uids = [], [], []
        for idx, file_path in enumerate(file_paths):
            logger.info("processing [{}/{}]".format(idx + 1, len(file_paths)))
            df = preprocess_vecs([file_path], label_map)

            cur_sample_uids = df[ID_COL].to_list()
            if test_set:
                cur_sample_uids = [uid for uid in cur_sample_uids if uid in test_set]
                df = repeat_by_id(df, cur_sample_uids)

            if df.is_empty():
                continue

            sample_uids.extend(cur_sample_uids)
            cur_labels = [label_map.get(uid, 0) for uid in df[ID_COL].to_list()]
            cur_feature_names = self._normalize_feature_names(cat_names, df)
            X_test = self._to_pandas_numeric(df.select(cur_feature_names))

            pred = model.predict(X_test, raw_score=False)
            y_pred.extend(pred)
            y_test.extend(cur_labels)

        self._save_predictions(sample_uids, y_pred, output_dir, uid_key="mobile_md5")
        auc = safe_auc(y_test, y_pred)
        if not np.isnan(auc):
            logger.info("{} AUC={}".format(log_prefix, auc))
        logger.info("{} Finish infer".format(log_prefix))

    def _normalize_repeat_nums(self, data_repeats, data_num):
        if not data_repeats:
            data_repeats = [1]
        return data_repeats + [data_repeats[-1]] * (data_num - len(data_repeats))

    def _load_data_label_map(self, data_dir, data_id, required=True):
        label_path = os.path.join(data_dir, data_id, "label_map.json")
        logger.info(label_path)
        if not os.path.exists(label_path):
            if required:
                raise FileNotFoundError(label_path)
            return {}

        return load_json(label_path) or {}

    def _load_or_split_uids(self, data_dir, data_id, cur_uids, cur_label_map):
        split_path = os.path.join(data_dir, data_id, "split_data.json")
        if os.path.exists(split_path):
            logger.info("using pre split ......")
            split_data = load_json(split_path) or {}
            train_uids = [uid for uid in split_data.get("train", []) if uid in cur_label_map]
            val_uids = [uid for uid in split_data.get("val", []) if uid in cur_label_map]
            test_uids = [uid for uid in split_data.get("test", []) if uid in cur_label_map]
            labels = [cur_label_map.get(uid) for uid in train_uids]
            logger.info("pos_len={}, neg_len={}".format(labels.count(1), labels.count(0)))
            return train_uids, val_uids, test_uids

        logger.info("valid_split_file={} not exists".format(split_path))
        return split_train_test(cur_uids, split_size=(0.9, 0.05, 0.05))

    def _load_test_uids(self, data_dir, data_id):
        split_path = os.path.join(data_dir, data_id, "split_data_test.json")
        if not os.path.exists(split_path):
            split_path = os.path.join(data_dir, data_id, "split_data.json")
        if not os.path.exists(split_path):
            return []

        logger.info("using pre split ......")
        split_data = load_json(split_path) or {}
        return split_data.get("test", []) + split_data.get("val", [])

    def _concat_feature_frames(self, dfs):
        if not dfs:
            raise ValueError("No feature dataframe loaded")

        cols = dfs[0].columns
        aligned_dfs = [df.select(cols) for df in dfs]
        return pl.concat(aligned_dfs, how="vertical_relaxed")

    def _build_selected_cols(self, cat_names=None):
        if not cat_names:
            return None
        return [ID_COL] + list(cat_names) + [LABEL_COL, WEIGHT_COL]

    def _build_labeled_frame(self, df, uids, label_map):
        feature_df = repeat_by_id(df, uids)
        if LABEL_COL in feature_df.columns:
            labels = feature_df[LABEL_COL].to_numpy()
        else:
            labels = np.array([label_map[uid] for uid in feature_df[ID_COL].to_list()])

        weights = feature_df[WEIGHT_COL].to_numpy() if WEIGHT_COL in feature_df.columns else None
        return feature_df.with_columns(pl.Series("label", labels)), labels, weights

    def _drop_non_feature_cols(self, df):
        drop_cols = [col for col in ("label", LABEL_COL, WEIGHT_COL, ID_COL) if col in df.columns]
        return df.drop(drop_cols)

    def _feature_columns(self, df):
        non_feature_cols = {"label", LABEL_COL, WEIGHT_COL, ID_COL}
        return [name for name in df.columns if name not in non_feature_cols]

    def _normalize_feature_names(self, cat_names, df):
        if not cat_names:
            return self._feature_columns(df)
        non_feature_cols = {"label", LABEL_COL, WEIGHT_COL, ID_COL}
        return [name for name in cat_names if name not in non_feature_cols]

    def _select_categorical_features(self, source_df, feature_names):
        return [
            name for name in feature_names
            if name in source_df.columns
            and source_df[name].dtype == pl.Int64
            and "search" not in name
            and name not in BLOCK_CAT_NAMES
        ]

    def _to_pandas_numeric(self, df):
        # Build the pandas frame column-wise from numpy to avoid the pyarrow
        # dependency that polars.DataFrame.to_pandas() requires.
        return pd.DataFrame({sanitize_feature_name(name): df[name].to_numpy() for name in df.columns})

    def _save_feature_importance(self, bst, feature_names, model_save_dir):
        split_importance = bst.feature_importance(importance_type="split")
        gain_importance = bst.feature_importance(importance_type="gain")

        split_map = {name: to_json_score(value) for name, value in zip(feature_names, split_importance)}
        gain_map = {name: to_json_score(value) for name, value in zip(feature_names, gain_importance)}

        save_json(os.path.join(model_save_dir, "fi_map.json"), split_map)
        save_json(os.path.join(model_save_dir, "fi_gain_map.json"), gain_map)

    def _evaluate_and_save_model(self, bst, X_test, y_test, model_save_dir, log_prefix):
        y_pred = bst.predict(X_test)
        logger.info("{} Test Log Loss: {:.4f}".format(log_prefix, log_loss(y_test, y_pred, labels=[0, 1])))

        auc = safe_auc(y_test, y_pred)
        if not np.isnan(auc):
            logger.info("{} Test AUC: {:.4f}".format(log_prefix, auc))

        save_path = os.path.join(model_save_dir, "lightgbm_model.txt")
        bst.save_model(save_path)
        logger.info("{} Finish saving model={}".format(log_prefix, save_path))

    def _load_infer_frames(self, data_dir, data_ids, cat_names=None):
        label_map = {}
        dfs = []
        selected_cols = self._build_selected_cols(cat_names)

        for data_id in data_ids:
            cur_label_map = self._load_data_label_map(data_dir, data_id, required=False)
            label_map.update(cur_label_map)

            cur_data_dir = os.path.join(data_dir, "vec", data_id)
            logger.info("process vec")
            dfs.append(preprocess_vecs(cur_data_dir, cur_label_map, selected_cols))

        return label_map, dfs

    def _load_model(self, model_save_dir, log_prefix):
        model_file = os.path.join(model_save_dir, "lightgbm_model.txt")
        model = lgb.Booster(model_file=model_file)
        logger.info("{} load model: {}".format(log_prefix, model_file))
        return model

    def _predict_and_save(self, df, label_map, model_save_dir, output_dir, cat_names, log_prefix, uid_key):
        ensure_dir(output_dir)
        model = self._load_model(model_save_dir, log_prefix)

        sample_uids = df[ID_COL].to_list()
        label_map = {uid: label_map.get(uid, 0) for uid in sample_uids} if label_map else {uid: 0 for uid in sample_uids}
        feature_names = self._normalize_feature_names(cat_names, df)

        y_test, y_pred = [], []
        for batch_idx, chunk in enumerate(df.iter_slices(DEFAULT_BATCH_SIZE)):
            batch_uids = chunk[ID_COL].to_list()
            X_batch = self._to_pandas_numeric(chunk.select(feature_names))
            pred = model.predict(X_batch)
            y_pred.extend(pred)
            y_test.extend([label_map[uid] for uid in batch_uids])
            logger.info("predict batch {}, rows={}".format(batch_idx, chunk.height))

        self._save_predictions(sample_uids, y_pred, output_dir, uid_key=uid_key)
        auc = safe_auc(y_test, y_pred)
        if not np.isnan(auc):
            logger.info("{} AUC={}".format(log_prefix, auc))
        logger.info("{} Finish infer".format(log_prefix))

    def _save_predictions(self, sample_uids, y_pred, output_dir, uid_key):
        pred_data = [
            {uid_key: uid, "score": to_json_score(y_pred[idx])}
            for idx, uid in enumerate(sample_uids)
        ]
        pred_data.sort(key=lambda x: -x["score"])
        save_json(os.path.join(output_dir, "pred.json"), pred_data)


if __name__ == "__main__":
    setup_logging()
    args = vars(parse_args())

    cat_names = load_feature_names(args["feature_file"])
    trainer = Trainer()

    task_id = uuid.uuid4().hex
    data_ids = [data_id for data_id in args["data_ids"].split(",") if data_id]

    if args["mode"] == "train":
        repeats = [int(x) for x in args["repeat_nums"].split(",") if x]
        trainer.train(task_id, args["cache_dir"], data_ids, repeats, args["model_save_dir"], cat_names)
    else:
        trainer.infer_sep2(task_id, args["cache_dir"], data_ids, args["model_save_dir"], args["output_dir"], cat_names)
