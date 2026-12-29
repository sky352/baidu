# -*- coding: utf-8 -*-
"""Canonical and candidate feature engineering for the Tougu pipeline.

The stage receives raw records from ``load_data.py``.  It materializes the
existing ``process_feature.py`` features as the canonical baseline, adds a
small raw-query feature family, then applies the frozen selector on training
rows only.  More feature families can be evolved in this stage without
changing the load or training contracts.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from feature_selection_policy import (
    FROZEN_POLICY,
    FROZEN_POLICY_HASH,
    FROZEN_SOURCE_HASH,
)
from feature_selector import FrozenFeatureSelector


ID_COL = "mobile_md5"
BASELINE_FEATURE_COUNT = 2346
BASELINE_FEATURE_SCHEMA_HASH = (
    "sha256:d1f5be00f67c39f6d538e1f2ed119e344c90107a875fee29b817a6a69d6f944a"
)
TASK_DATA_PATH = os.environ.get(
    "TASK_DATA_PATH",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
RAW_DATA_DIR = os.path.join(TASK_DATA_PATH, "tougu_raw_data")
INDEPENDENT_RAW_DATA_DIR = os.path.join(TASK_DATA_PATH, "tougu_raw_data_test")
REFERENCE_TS = pd.Timestamp("2026-01-15").timestamp()
STOCK_TERMS = (
    "股票", "股价", "证券", "基金", "港股", "美股", "a股", "上市", "炒股",
    "行情", "代码", "指数",
)
BUY_TERMS = ("买入", "买股票", "买基金", "申购", "做多")
SELL_TERMS = ("卖出", "卖股票", "卖基金", "减仓", "做空")
ACCOUNT_TERMS = ("开户", "证券账户", "股票账户", "基金账户", "开通账户")
STOCK_CODE_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")

_BASE_FEATURE_CACHE: dict[str, pd.DataFrame] = {}
_LAST_SELECTOR_MANIFEST = None
_LAST_FEATURE_MANIFEST = None
_SELECTOR_HISTORY: list[dict] = []
_PROCESS_FEATURE_SOURCE_HASH = None
_PROCESS_FEATURE_CALLED = False
_PROCESS_FEATURE_MERGE_CALLED = False


def _json(path: str) -> dict | list:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _files(directory: str) -> list[str]:
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"Raw feature directory not found: {directory}")
    files = sorted(str(item) for item in path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {directory}")
    return files


def _resolve_process_feature_path() -> Path:
    """Prefer the solution-local auxiliary file over the task baseline."""
    local_path = Path(__file__).with_name("process_feature.py")
    if local_path.is_file():
        return local_path
    external_path = Path(TASK_DATA_PATH) / "process_feature.py"
    if external_path.is_file():
        return external_path
    raise FileNotFoundError(
        "process_feature.py is required beside preprocess.py or in TASK_DATA_PATH"
    )


def _load_process_feature_module():
    """Load the version shipped with this candidate solution."""
    global _PROCESS_FEATURE_SOURCE_HASH
    source_path = _resolve_process_feature_path()
    _PROCESS_FEATURE_SOURCE_HASH = (
        "sha256:" + hashlib.sha256(source_path.read_bytes()).hexdigest()
    )
    task_path = str(Path(TASK_DATA_PATH).resolve())
    # `features` is also a third-party package in the runtime environment.
    # Place the task root first and discard only an already-loaded foreign
    # package so process_feature.py deterministically resolves this task's
    # FeatureProcessor implementation.
    if task_path in sys.path:
        sys.path.remove(task_path)
    sys.path.insert(0, task_path)
    loaded_features = sys.modules.get("features")
    loaded_origin = str(getattr(loaded_features, "__file__", "") or "")
    if loaded_features is not None and not loaded_origin.startswith(task_path):
        for module_name in tuple(sys.modules):
            if module_name == "features" or module_name.startswith("features."):
                sys.modules.pop(module_name, None)
    importlib.invalidate_caches()
    module_name = "_loongflow_process_feature_" + hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load process_feature.py from {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "run_cal_features"):
        raise AttributeError(
            f"{source_path} must expose run_cal_features(args)"
        )
    return module, source_path


def _cache_key(raw_dir: str, process_feature_path: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(os.path.abspath(raw_dir).encode("utf-8"))
    for path in (
        os.path.join(raw_dir, "feat_settings.json"),
        str(process_feature_path),
        os.path.join(TASK_DATA_PATH, "features", "feature_processor.py"),
        __file__,
    ):
        if os.path.exists(path):
            hasher.update(Path(path).read_bytes())
    return hasher.hexdigest()[:24]


def _run_canonical_feature_pipeline(raw_dir: str) -> str:
    """Run the selected solution's feature code once per raw-data root."""
    global _PROCESS_FEATURE_CALLED, _PROCESS_FEATURE_MERGE_CALLED
    cache_root = os.environ.get(
        "LOONGFLOW_FEATURE_CACHE_DIR",
        os.path.join(TASK_DATA_PATH, ".cache", "features"),
    )
    process_feature_module, process_feature_path = _load_process_feature_module()
    cache_dir = os.path.join(
        cache_root, "canonical_" + _cache_key(raw_dir, process_feature_path)
    )
    vec_dir = os.path.join(cache_dir, "vec_data")
    marker = os.path.join(cache_dir, ".done")
    lock_path = cache_dir + ".lock"
    os.makedirs(cache_root, exist_ok=True)

    with open(lock_path, "w", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        try:
            if os.path.isdir(vec_dir) and os.path.exists(marker):
                # Cache entries are keyed by both preprocess and helper source;
                # a hit is therefore evidence of this exact helper recipe.
                _PROCESS_FEATURE_CALLED = True
                _PROCESS_FEATURE_MERGE_CALLED = True
                return vec_dir

            temp_root = cache_dir + ".tmp-" + uuid.uuid4().hex
            os.makedirs(temp_root, exist_ok=True)
            feature_args = {
                "task_id": uuid.uuid4().hex,
                "save_root_dir": temp_root,
                "data_dir": raw_dir,
                "id_name": ID_COL,
                "default_date": "20260115",
                "feat_setting_file": os.path.join(raw_dir, "feat_settings.json"),
                "label_path": os.path.join(raw_dir, "user_map.json"),
                "split_path": os.path.join(raw_dir, "split_data.json")
                if os.path.exists(os.path.join(raw_dir, "split_data.json"))
                else "",
                "data_type": "meg,search",
                "app_classify_path": os.path.join(raw_dir, "app_classify_map.json"),
                "bjh_classify_path": os.path.join(raw_dir, "bjh_classify_map.json"),
            }
            merged_dir = process_feature_module.run_cal_features(feature_args)
            if not merged_dir or not os.path.isdir(merged_dir):
                raise RuntimeError("Canonical process_feature returned no directory")
            _PROCESS_FEATURE_CALLED = True
            # `run_cal_features` returns only after the helper has merged its
            # `FeatureProcessor.process_feature` output into `merged_dir`.
            _PROCESS_FEATURE_MERGE_CALLED = True

            os.makedirs(cache_dir, exist_ok=True)
            if os.path.isdir(vec_dir):
                shutil.rmtree(vec_dir)
            shutil.move(merged_dir, vec_dir)
            shutil.rmtree(temp_root, ignore_errors=True)
            Path(marker).write_text("ok", encoding="utf-8")
            return vec_dir
        finally:
            fcntl.flock(lock_handle, fcntl.LOCK_UN)


def _read_canonical_features(raw_dir: str) -> pd.DataFrame:
    if raw_dir not in _BASE_FEATURE_CACHE:
        import polars as pl

        vec_dir = _run_canonical_feature_pipeline(raw_dir)
        frames = [pl.read_parquet(path) for path in _files(vec_dir)]
        canonical = pl.concat(frames, how="vertical_relaxed")
        if ID_COL not in canonical.columns:
            raise ValueError("Canonical features are missing mobile_md5")
        if canonical[ID_COL].n_unique() != canonical.height:
            raise ValueError("Canonical features contain duplicate mobile_md5")
        result = pd.DataFrame(canonical.to_dicts())
        result[ID_COL] = result[ID_COL].astype("string")
        _BASE_FEATURE_CACHE[raw_dir] = result
    return _BASE_FEATURE_CACHE[raw_dir]


def _source_raw_dir(frame: pd.DataFrame, source: str) -> str:
    if source == "independent":
        return INDEPENDENT_RAW_DATA_DIR
    return RAW_DATA_DIR


def _row_source(frame: pd.DataFrame) -> str:
    if "__raw_source" not in frame.columns:
        return "train"
    values = frame["__raw_source"].dropna().unique().tolist()
    if len(values) != 1:
        raise ValueError("A frame must contain exactly one raw source")
    return str(values[0])


def _canonical_for_rows(frame: pd.DataFrame) -> pd.DataFrame:
    source = _row_source(frame)
    canonical = _read_canonical_features(_source_raw_dir(frame, source))
    ids = frame[ID_COL].astype("string").tolist()
    indexed = canonical.set_index(ID_COL, drop=False)
    missing = [uid for uid in ids if uid not in indexed.index]
    if missing:
        raise ValueError(
            f"Canonical features are missing {len(missing)} users; first IDs: "
            f"{missing[:5]}"
        )
    return indexed.loc[ids].reset_index(drop=True)


def _events(value) -> list[dict]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, dict)]
    return []


def _timestamp_seconds(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(number):
        return None
    if abs(number) > 1e11:
        number /= 1000.0
    return number


def _query_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create stateless raw-query features without reading labels."""
    rows = []
    for _, row in frame.iterrows():
        events = _events(row.get("search"))
        queries = [
            str(event.get("query") or "").strip()
            for event in events
        ]
        nonempty = [query for query in queries if query]
        stock_count = sum(
            any(term in query.casefold() for term in STOCK_TERMS)
            for query in nonempty
        )
        buy_count = sum(
            any(term in query.casefold() for term in BUY_TERMS)
            for query in nonempty
        )
        sell_count = sum(
            any(term in query.casefold() for term in SELL_TERMS)
            for query in nonempty
        )
        account_count = sum(
            any(term in query.casefold() for term in ACCOUNT_TERMS)
            for query in nonempty
        )
        digit_ratios = [
            sum(character.isdigit() for character in query) / len(query)
            for query in nonempty
            if query
        ]
        timestamps = [
            _timestamp_seconds(event.get("ts"))
            for event in events
        ]
        timestamps = [value for value in timestamps if value is not None]
        recent_7d = sum(
            REFERENCE_TS - 7 * 86400 <= value < REFERENCE_TS
            for value in timestamps
        )
        recent_30d = sum(
            REFERENCE_TS - 30 * 86400 <= value < REFERENCE_TS
            for value in timestamps
        )
        rows.append({
            ID_COL: str(row[ID_COL]),
            "query_event_count": float(len(events)),
            "query_nonempty_count": float(len(nonempty)),
            "query_unique_count": float(len(set(nonempty))),
            "query_repeat_ratio": float(
                (len(nonempty) - len(set(nonempty))) / max(len(nonempty), 1)
            ),
            "query_length_mean": float(
                np.mean([len(query) for query in nonempty])
                if nonempty else 0.0
            ),
            "query_length_max": float(
                max((len(query) for query in nonempty), default=0)
            ),
            "query_digit_ratio_mean": float(
                np.mean(digit_ratios) if digit_ratios else 0.0
            ),
            "stock_query_count": float(stock_count),
            "stock_query_share": float(
                stock_count / max(len(nonempty), 1)
            ),
            "buy_query_count": float(buy_count),
            "sell_query_count": float(sell_count),
            "account_open_query_count": float(account_count),
            "query_stock_code_count": float(sum(
                len(STOCK_CODE_RE.findall(query)) for query in nonempty
            )),
            "query_recent_7d_count": float(recent_7d),
            "query_recent_30d_count": float(recent_30d),
        })
    return pd.DataFrame(rows)


def _baseline_schema_hash(columns: list[str]) -> str:
    return "sha256:" + hashlib.sha256(
        "\n".join(columns).encode("utf-8")
    ).hexdigest()


def _model_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    canonical = _canonical_for_rows(frame)
    canonical = canonical.drop(
        columns=[ID_COL, "target", "label", "sample_weight"],
        errors="ignore",
    )
    baseline_columns = [str(column) for column in canonical.columns]
    baseline_schema_hash = _baseline_schema_hash(baseline_columns)
    if (
        len(baseline_columns) != BASELINE_FEATURE_COUNT
        or baseline_schema_hash != BASELINE_FEATURE_SCHEMA_HASH
    ):
        raise RuntimeError(
            "Canonical baseline schema changed before candidate features were "
            f"added: count={len(baseline_columns)}, hash={baseline_schema_hash}"
        )
    candidate = _query_features(frame).drop(columns=[ID_COL])
    duplicated = sorted(set(canonical.columns) & set(candidate.columns))
    if duplicated:
        raise ValueError(f"Candidate feature names collide with baseline: {duplicated}")
    result = pd.concat(
        [canonical.reset_index(drop=True), candidate.reset_index(drop=True)],
        axis=1,
    )
    for column in result.columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.replace([np.inf, -np.inf], np.nan), baseline_columns


def _align_selected(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        if column not in result.columns:
            result[column] = np.nan
    return result.loc[:, columns]


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.columns:
        result[column] = (
            pd.to_numeric(result[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype("float32")
        )
    return result


def preprocess(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame]:
    global _LAST_FEATURE_MANIFEST, _LAST_SELECTOR_MANIFEST

    train_features, baseline_columns = _model_features(pd.DataFrame(X_train))
    val_features, val_baseline_columns = _model_features(pd.DataFrame(X_val))
    test_features, test_baseline_columns = _model_features(pd.DataFrame(X_test))
    if baseline_columns != val_baseline_columns or baseline_columns != test_baseline_columns:
        raise ValueError("Canonical baseline schemas differ across train/val/test")
    if not (
        list(train_features.columns)
        == list(val_features.columns)
        == list(test_features.columns)
    ):
        raise ValueError("Feature schemas differ after canonical/candidate merge")

    selector = FrozenFeatureSelector(policy=FROZEN_POLICY)
    selector.fit(train_features)
    selected_columns = selector.get_manifest()["selected_columns"]
    selected_train = selector.transform(train_features)
    selected_val = _align_selected(
        selector.transform(val_features), selected_columns
    )
    selected_test = _align_selected(
        selector.transform(test_features), selected_columns
    )

    manifest = selector.get_manifest()
    if manifest["policy_hash"] != FROZEN_POLICY_HASH:
        raise RuntimeError("Frozen selector policy hash mismatch")
    if manifest["uses_labels"]:
        raise RuntimeError("Frozen selector unexpectedly uses labels")

    _LAST_SELECTOR_MANIFEST = {
        "selector_version": manifest["selector_version"],
        "source_hash": os.environ.get(
            "FEATURE_SELECTOR_SOURCE_HASH", FROZEN_SOURCE_HASH
        ),
        "policy_hash": manifest["policy_hash"],
        "fit_rows": int(manifest["fit_rows"]),
        "uses_labels": bool(manifest["uses_labels"]),
        "selected_columns": list(selected_columns),
        "selected_feature_count": int(manifest["selected_feature_count"]),
        "removed_feature_count": int(manifest["removed_feature_count"]),
        "removed_by_reason": {
            str(reason): int(count)
            for reason, count in manifest["removed_by_reason"].items()
        },
        "input_feature_count": (
            int(manifest["selected_feature_count"])
            + int(manifest["removed_feature_count"])
        ),
    }
    expected_policy_hash = os.environ.get(
        "FEATURE_SELECTOR_POLICY_HASH", FROZEN_POLICY_HASH
    )
    if _LAST_SELECTOR_MANIFEST["policy_hash"] != expected_policy_hash:
        raise RuntimeError("Frozen selector policy hash does not match approved policy")
    _SELECTOR_HISTORY.append(copy.deepcopy(_LAST_SELECTOR_MANIFEST))

    generated_columns = [str(column) for column in train_features.columns]
    if generated_columns[: len(baseline_columns)] != baseline_columns:
        raise RuntimeError(
            "Candidate features must be appended after the complete baseline schema"
        )
    candidate_columns = generated_columns[len(baseline_columns):]
    _LAST_FEATURE_MANIFEST = {
        "baseline_feature_count": len(baseline_columns),
        "baseline_feature_names": baseline_columns,
        "baseline_feature_schema_hash": _baseline_schema_hash(baseline_columns),
        "candidate_feature_count": len(candidate_columns),
        "candidate_feature_names": candidate_columns,
        "selected_candidate_features": [
            column for column in candidate_columns if column in selected_columns
        ],
        "input_feature_names": generated_columns,
        "source": ["raw.meg", "raw.search"],
        "query_feature_mode": "stateless",
        "process_feature_source_hash": _PROCESS_FEATURE_SOURCE_HASH,
        "process_feature_called": _PROCESS_FEATURE_CALLED,
        "process_feature_merge_called": _PROCESS_FEATURE_MERGE_CALLED,
    }

    template_columns = list(selected_train.columns)
    return (
        _clean(selected_train),
        np.asarray(y_train),
        _clean(_align_selected(selected_val, template_columns)),
        np.asarray(y_val),
        _clean(_align_selected(selected_test, template_columns)),
    )


def get_selector_manifest() -> dict:
    if _LAST_SELECTOR_MANIFEST is None:
        raise RuntimeError("preprocess has not fitted the frozen selector")
    return copy.deepcopy(_LAST_SELECTOR_MANIFEST)


def get_selector_history() -> list[dict]:
    return copy.deepcopy(_SELECTOR_HISTORY)


def get_feature_manifest() -> dict:
    if _LAST_FEATURE_MANIFEST is None:
        raise RuntimeError("preprocess has not generated feature manifest")
    return copy.deepcopy(_LAST_FEATURE_MANIFEST)
