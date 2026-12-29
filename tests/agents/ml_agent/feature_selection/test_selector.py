from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from agents.ml_agent.feature_selection.policy import (
    load_selector_bundle,
    policy_hash,
)
from agents.ml_agent.feature_selection.selector import FrozenFeatureSelector


SOURCE_HASH = "sha256:" + "a" * 64


def _policy(**overrides):
    policy = {
        "selector_version": "test-v1",
        "general_coverage_threshold": 0.0,
        "search_coverage_threshold": 0.0,
        "minimum_support_count": 2,
        "minimum_support_ratio": 0.0,
        "near_constant_ratio": 0.8,
        "non_finite_ratio_threshold": 0.5,
        "drop_duplicates": True,
        "drop_id_like": True,
        "exception_families": {},
    }
    policy.update(overrides)
    return policy


def test_fit_removes_features_with_exclusive_reason_accounting():
    frame = pd.DataFrame(
        {
            "keep": [1, 2, 3, 4, 5, 6],
            "mobile_md5": [11, 12, 13, 14, 15, 16],
            "missing": [np.nan] * 6,
            "non_finite": [np.inf, -np.inf, np.inf, -np.inf, np.inf, -np.inf],
            "text": ["a", "b", "c", "d", "e", "f"],
            "sparse": [0, 0, 0, 0, 0, 1],
            "mostly_bad": [1, np.nan, np.nan, np.nan, np.nan, np.nan],
            "constant": [7, 7, 7, 7, 7, 7],
            "keep_copy": [1, 2, 3, 4, 5, 6],
        }
    )
    selector = FrozenFeatureSelector(_policy(), source_hash=SOURCE_HASH)

    transformed = selector.fit_transform(frame, dataset_role="fold_train")
    manifest = selector.get_manifest()

    assert list(transformed.columns) == ["keep"]
    assert manifest["uses_labels"] is False
    assert manifest["source_hash"] == SOURCE_HASH
    assert manifest["input_feature_count"] == 9
    assert manifest["selected_feature_count"] == 1
    assert manifest["removed_feature_count"] == 8
    assert manifest["removed_by_reason"] == {
        "forbidden": ["mobile_md5"],
        "all_missing": ["missing"],
        "all_non_finite": ["non_finite"],
        "non_numeric": ["text"],
        "low_coverage": ["sparse"],
        "too_non_finite": ["mostly_bad"],
        "near_constant": ["constant"],
        "duplicate": ["keep_copy"],
    }
    assert manifest["duplicate_of"] == {"keep_copy": "keep"}
    assert manifest["transforms"][0]["dataset_role"] == "fold_train"
    assert sum(
        len(columns) for columns in manifest["removed_by_reason"].values()
    ) == manifest["removed_feature_count"]


def test_low_coverage_exemption_does_not_hide_non_finite_failure():
    frame = pd.DataFrame(
        {
            "keep": [1, 2, 3, 4, 5, 6],
            "search_temporal_age": [1, np.nan, np.nan, np.nan, np.nan, np.nan],
        }
    )
    policy = _policy(
        exception_families={
            "search_temporal": {
                "exempt_low_coverage": True,
                "exempt_near_constant": False,
            }
        }
    )

    manifest = FrozenFeatureSelector(policy).fit(frame).get_manifest()

    assert manifest["removed_by_reason"]["low_coverage"] == []
    assert manifest["removed_by_reason"]["too_non_finite"] == [
        "search_temporal_age"
    ]


def test_transform_rejects_missing_unknown_reordered_and_dtype_drift():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [3.0, 2.0, 1.0]})
    selector = FrozenFeatureSelector(
        _policy(minimum_support_count=0, near_constant_ratio=1.0)
    ).fit(frame)

    with pytest.raises(ValueError, match="missing=.*b"):
        selector.transform(frame[["a"]], dataset_role="validation")
    with pytest.raises(ValueError, match="unknown=.*c"):
        selector.transform(
            frame.assign(c=1),
            dataset_role="validation",
        )
    with pytest.raises(ValueError, match="column order"):
        selector.transform(frame[["b", "a"]], dataset_role="validation")
    with pytest.raises(ValueError, match="dtypes"):
        selector.transform(
            frame.astype({"a": "float64"}),
            dataset_role="validation",
        )


def test_manifest_is_a_deep_copy_and_fit_is_single_use_and_label_free():
    frame = pd.DataFrame({"keep": [1, 2, 3]})
    selector = FrozenFeatureSelector(
        _policy(minimum_support_count=0, near_constant_ratio=1.0)
    ).fit(frame)

    manifest = selector.get_manifest()
    manifest["selected_columns"].clear()
    assert selector.get_manifest()["selected_columns"] == ["keep"]

    with pytest.raises(RuntimeError, match="only be fitted once"):
        selector.fit(frame)
    with pytest.raises(TypeError):
        selector.fit(frame, np.array([0, 1, 0]))


def test_policy_hash_is_stable_across_json_key_order():
    first = {"selector_version": "v1", "nested": {"b": 2, "a": 1}}
    second = {"nested": {"a": 1, "b": 2}, "selector_version": "v1"}

    assert policy_hash(first) == policy_hash(second)


def test_selector_accepts_hash_of_exact_policy_without_materialized_defaults():
    exact_policy = {"selector_version": "minimal-v1", "drop_id_like": False}

    selector = FrozenFeatureSelector(
        exact_policy,
        policy_hash=policy_hash(exact_policy),
    )
    selector.fit(pd.DataFrame({"keep": [1, 2, 3]}))

    assert selector.get_manifest()["policy_hash"] == policy_hash(exact_policy)


def test_selector_bundle_hashes_exact_source_and_renders_policy(tmp_path):
    source_path = tmp_path / "selector.py"
    policy_path = tmp_path / "policy.json"
    source_path.write_text("VALUE = 1\n", encoding="utf-8")
    policy_path.write_text(
        json.dumps(_policy(), ensure_ascii=False),
        encoding="utf-8",
    )

    bundle = load_selector_bundle(source_path, policy_path)

    assert bundle.source == "VALUE = 1\n"
    assert bundle.source_hash.startswith("sha256:")
    assert bundle.policy_hash == policy_hash(_policy())
    assert f"FROZEN_POLICY_HASH = {bundle.policy_hash!r}" in bundle.policy_source
    assert f"FROZEN_SOURCE_HASH = {bundle.source_hash!r}" in bundle.policy_source
