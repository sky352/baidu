# -*- coding: utf-8 -*-
"""Load raw Tougu records for the evolving six-stage ML pipeline.

Contract:
    load_data(validation_mode=False) -> (X_train, y_train, X_test, test_ids)

``X_train`` and ``X_test`` intentionally contain raw ``meg``/``search`` fields.
Feature aggregation belongs to ``preprocess.py``; this stage only reads,
standardizes, and aligns raw records.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl


ID_COL = "mobile_md5"
TASK_DATA_PATH = os.environ.get(
    "TASK_DATA_PATH",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
RAW_DATA_DIR = os.path.join(TASK_DATA_PATH, "tougu_raw_data")
INDEPENDENT_RAW_DATA_DIR = os.path.join(TASK_DATA_PATH, "tougu_raw_data_test")
_LAST_LOAD: dict[str, object] = {}


def _load_json(path: str) -> dict | list:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _parquet_files(directory: str) -> list[str]:
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {directory}")
    files = sorted(str(item) for item in path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {directory}")
    return files


def _read_group(raw_dir: str, group: str) -> pl.DataFrame | None:
    group_dir = os.path.join(raw_dir, group)
    if not os.path.isdir(group_dir):
        return None
    frames = [pl.read_parquet(path) for path in _parquet_files(group_dir)]
    frame = pl.concat(frames, how="vertical_relaxed")
    if ID_COL not in frame.columns:
        raise ValueError(f"{group} data is missing {ID_COL}: {group_dir}")
    if group != "search" and frame[ID_COL].n_unique() != frame.height:
        raise ValueError(f"Duplicate {ID_COL} values in {group}: {group_dir}")
    return frame


def _read_raw_records(raw_dir: str, source_name: str) -> pd.DataFrame:
    """Read raw MEG/Search records while retaining nested event columns."""
    meg = _read_group(raw_dir, "meg")
    search = _read_group(raw_dir, "search")
    if meg is None and search is None:
        raise FileNotFoundError(
            f"Expected at least one raw parquet group under {raw_dir}"
        )

    if meg is not None and "date" in meg.columns:
        meg = meg.rename({"date": "meg_date"})
    if search is not None and "date" in search.columns:
        search = search.rename({"date": "search_date"})

    # Search is event data: one user can have several rows (for example,
    # separate observation dates or parquet shards).  Collapse those rows
    # before joining to the one-row-per-user MEG table, while preserving every
    # nested search event for preprocess-time feature engineering.
    if search is not None and search[ID_COL].n_unique() != search.height:
        search_aggs = [
            pl.col("search").flatten().alias("search"),
        ]
        if "search_date" in search.columns:
            search_aggs.insert(
                0,
                pl.col("search_date").min().alias("search_date"),
            )
        search = search.group_by(
            ID_COL,
            maintain_order=True,
        ).agg(search_aggs)

    if meg is None:
        merged = search
    elif search is None:
        merged = meg
    else:
        merged = meg.join(search, on=ID_COL, how="full", coalesce=True)

    if merged is None or ID_COL not in merged.columns:
        raise ValueError(f"Unable to construct raw records from {raw_dir}")
    if merged[ID_COL].n_unique() != merged.height:
        raise ValueError(f"Duplicate {ID_COL} values after raw merge: {raw_dir}")

    records = pd.DataFrame(merged.to_dicts())
    records[ID_COL] = records[ID_COL].astype("string")
    records["__raw_source"] = source_name
    return records


def _take_by_id_order(frame: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    if not ids:
        return frame.iloc[0:0].copy()
    if frame[ID_COL].duplicated().any():
        raise ValueError(f"Duplicate {ID_COL} values in raw frame")
    indexed = frame.set_index(ID_COL, drop=False)
    missing = [uid for uid in ids if uid not in indexed.index]
    if missing:
        raise ValueError(
            f"Raw data is missing {len(missing)} requested users; "
            f"first IDs: {missing[:5]}"
        )
    return indexed.loc[ids].reset_index(drop=True)


def _ordered_training_ids(label_map: dict, split_data: dict, excluded: set) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for split_name in ("train", "val"):
        for uid in split_data.get(split_name, []):
            uid = str(uid)
            if uid in label_map and uid not in excluded and uid not in seen:
                ids.append(uid)
                seen.add(uid)
    if not ids:
        raise ValueError("No labeled training users were found in split_data.json")
    return ids


def _prepare_frames(validation_mode: bool = False):
    label_map = _load_json(os.path.join(RAW_DATA_DIR, "label_map.json"))
    split_data = _load_json(os.path.join(RAW_DATA_DIR, "split_data.json"))
    test_ids = [str(uid) for uid in _load_json(
        os.path.join(TASK_DATA_PATH, "public", "test_ids.json")
    )]

    raw_train = _read_raw_records(RAW_DATA_DIR, "train")
    test_id_set = set(test_ids)
    train_ids = _ordered_training_ids(label_map, split_data, test_id_set)

    if validation_mode:
        train_ids = train_ids[:5000]
        public_ids = test_ids[:500]
    else:
        public_ids = test_ids

    X_train = _take_by_id_order(raw_train, train_ids)
    X_test = _take_by_id_order(raw_train, public_ids)
    y_train = np.asarray([int(label_map[uid]) for uid in train_ids], dtype=np.int64)

    if validation_mode:
        independent_ids: list[str] = []
        independent_raw = raw_train.iloc[0:0].copy()
    else:
        independent_label_path = os.path.join(
            INDEPENDENT_RAW_DATA_DIR, "user_map.json"
        )
        independent_map = _load_json(independent_label_path)
        independent_ids = [str(uid) for uid in independent_map]
        independent_raw_all = _read_raw_records(
            INDEPENDENT_RAW_DATA_DIR, "independent"
        )
        independent_raw = _take_by_id_order(
            independent_raw_all, independent_ids
        )

    _LAST_LOAD.clear()
    _LAST_LOAD.update(
        train_ids=train_ids,
        test_ids=public_ids,
        independent_ids=independent_ids,
        independent_features=independent_raw,
        raw_feature_columns=list(X_train.columns),
    )
    return X_train, y_train, X_test, public_ids


def load_data(validation_mode: bool = False):
    """Return raw train/test records, labels, and public test IDs."""
    return _prepare_frames(validation_mode=validation_mode)
