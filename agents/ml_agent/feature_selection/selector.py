"""Deterministic, label-free feature selection fitted on training rows only."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


DEFAULT_POLICY: dict[str, Any] = {
    "selector_version": "v1",
    "general_coverage_threshold": 0.0,
    "search_coverage_threshold": 0.0,
    "minimum_support_count": 0,
    "minimum_support_ratio": 0.0,
    "near_constant_ratio": 1.0,
    "non_finite_ratio_threshold": 1.0,
    "drop_duplicates": True,
    "drop_id_like": True,
    "forbidden_columns": [],
    "exception_families": {},
}

REMOVAL_REASONS = (
    "forbidden",
    "all_missing",
    "all_non_finite",
    "non_numeric",
    "low_coverage",
    "too_non_finite",
    "near_constant",
    "duplicate",
)

_HASH_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
_ID_LIKE_PATTERN = re.compile(
    r"(^id$|^id_|_id$|^target$|^label$|^labels$|^y$|md5|uuid|(^|_)hash($|_))",
    flags=re.IGNORECASE,
)


def _canonical_policy_bytes(policy: dict[str, Any]) -> bytes:
    return json.dumps(
        policy,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def policy_hash(policy: dict[str, Any]) -> str:
    """Return the stable fingerprint of a selector policy."""

    return "sha256:" + hashlib.sha256(_canonical_policy_bytes(policy)).hexdigest()


def _schema_hash(columns: list[str], dtypes: list[str]) -> str:
    payload = json.dumps(
        {"columns": columns, "dtypes": dtypes},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


class FrozenFeatureSelector:
    """Apply immutable, label-free feature pruning with a strict schema contract."""

    def __init__(
        self,
        policy: dict[str, Any] | None = None,
        *,
        source_hash: str = "",
        policy_hash: str = "",
    ) -> None:
        hash_policy = copy.deepcopy(policy) if policy is not None else copy.deepcopy(
            DEFAULT_POLICY
        )
        merged_policy = copy.deepcopy(DEFAULT_POLICY)
        if policy is not None:
            if not isinstance(policy, dict):
                raise TypeError("policy must be a dictionary")
            merged_policy.update(copy.deepcopy(policy))
        self._policy = merged_policy
        self._actual_policy_hash = globals()["policy_hash"](hash_policy)
        if policy_hash and policy_hash != self._actual_policy_hash:
            raise ValueError(
                "Configured policy_hash does not match the canonical policy content"
            )
        if source_hash and not _HASH_PATTERN.fullmatch(source_hash):
            raise ValueError("source_hash must use the sha256:<64 lowercase hex> format")
        self._source_hash = source_hash
        self._fitted = False
        self._input_columns: list[str] = []
        self._input_dtypes: list[str] = []
        self._selected_columns: list[str] = []
        self._manifest: dict[str, Any] = {}

    @staticmethod
    def _validate_frame(X: pd.DataFrame, *, role: str) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"{role} must be a pandas DataFrame")
        if X.empty:
            raise ValueError(f"{role} must contain at least one row and one column")
        if not X.columns.is_unique:
            raise ValueError(f"{role} columns must be unique")
        if any(not isinstance(column, str) for column in X.columns):
            raise TypeError(f"{role} column names must all be strings")

    def _family_rules(self, column: str) -> dict[str, Any]:
        families = self._policy.get("exception_families", {})
        for family, rules in families.items():
            if column == family or column.startswith(family + "_"):
                return rules
        return {}

    def _is_forbidden(self, column: str) -> bool:
        explicit = {
            str(value).casefold()
            for value in self._policy.get("forbidden_columns", [])
        }
        if column.casefold() in explicit:
            return True
        return bool(
            self._policy.get("drop_id_like", True)
            and _ID_LIKE_PATTERN.search(column)
        )

    def _support_threshold(self, column: str, row_count: int) -> int:
        rules = self._family_rules(column)
        if rules.get("exempt_low_coverage", False):
            return 0
        coverage = float(self._policy.get("general_coverage_threshold", 0.0))
        if column.startswith("search_"):
            coverage = float(
                self._policy.get("search_coverage_threshold", coverage)
            )
        return max(
            int(self._policy.get("minimum_support_count", 0)),
            int(math.ceil(float(self._policy.get("minimum_support_ratio", 0.0)) * row_count)),
            int(math.ceil(coverage * row_count)),
        )

    @staticmethod
    def _duplicate_signature(series: pd.Series) -> str:
        row_hashes = pd.util.hash_pandas_object(series, index=False).to_numpy(
            dtype=np.uint64,
            copy=False,
        )
        digest = hashlib.sha256()
        digest.update(str(series.dtype).encode("utf-8"))
        digest.update(row_hashes.tobytes())
        return digest.hexdigest()

    def fit(self, X_train: pd.DataFrame) -> "FrozenFeatureSelector":
        """Fit on fold-training features without accepting labels."""

        if self._fitted:
            raise RuntimeError("FrozenFeatureSelector may only be fitted once")
        self._validate_frame(X_train, role="X_train")

        input_columns = list(X_train.columns)
        input_dtypes = [str(dtype) for dtype in X_train.dtypes]
        removed = {reason: [] for reason in REMOVAL_REASONS}
        duplicate_of: dict[str, str] = {}
        retained: list[str] = []
        duplicate_buckets: dict[str, list[str]] = {}
        row_count = len(X_train)

        for column in input_columns:
            series = X_train[column]
            if self._is_forbidden(column):
                removed["forbidden"].append(column)
                continue
            if series.isna().all():
                removed["all_missing"].append(column)
                continue
            if not is_numeric_dtype(series.dtype):
                removed["non_numeric"].append(column)
                continue

            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            finite_mask = np.isfinite(values)
            finite_count = int(finite_mask.sum())
            if finite_count == 0:
                removed["all_non_finite"].append(column)
                continue

            non_finite_ratio = 1.0 - finite_count / row_count
            family_rules = self._family_rules(column)
            if (
                non_finite_ratio
                > float(self._policy.get("non_finite_ratio_threshold", 1.0))
                and not family_rules.get("exempt_non_finite", False)
            ):
                removed["too_non_finite"].append(column)
                continue

            finite_values = values[finite_mask]
            support_count = int(np.count_nonzero(finite_values))
            if support_count < self._support_threshold(column, row_count):
                removed["low_coverage"].append(column)
                continue

            _, counts = np.unique(finite_values, return_counts=True)
            dominant_ratio = float(counts.max() / finite_count)
            if (
                dominant_ratio
                >= float(self._policy.get("near_constant_ratio", 1.0))
                and not family_rules.get("exempt_near_constant", False)
            ):
                removed["near_constant"].append(column)
                continue

            if self._policy.get("drop_duplicates", True):
                signature = self._duplicate_signature(series)
                duplicate = next(
                    (
                        prior
                        for prior in duplicate_buckets.get(signature, [])
                        if series.equals(X_train[prior])
                    ),
                    None,
                )
                if duplicate is not None:
                    removed["duplicate"].append(column)
                    duplicate_of[column] = duplicate
                    continue
                duplicate_buckets.setdefault(signature, []).append(column)

            retained.append(column)

        if not retained:
            raise ValueError("Feature-selection policy removed every input feature")

        removed_count = sum(len(columns) for columns in removed.values())
        if len(retained) + removed_count != len(input_columns):
            raise RuntimeError("Selector removal accounting is inconsistent")

        self._input_columns = input_columns
        self._input_dtypes = input_dtypes
        self._selected_columns = retained
        self._manifest = {
            "manifest_version": "1.0",
            "selector_version": str(self._policy["selector_version"]),
            "fit_rows": int(row_count),
            "input_feature_count": len(input_columns),
            "selected_feature_count": len(retained),
            "removed_feature_count": removed_count,
            "input_feature_names": input_columns,
            "selected_columns": retained,
            "removed_by_reason": removed,
            "duplicate_of": duplicate_of,
            "source_hash": self._source_hash,
            "policy_hash": self._actual_policy_hash,
            "input_schema_hash": _schema_hash(input_columns, input_dtypes),
            "selected_schema_hash": _schema_hash(
                retained,
                [str(X_train[column].dtype) for column in retained],
            ),
            "uses_labels": False,
            "transforms": [],
        }
        self._fitted = True
        return self

    def transform(
        self,
        X: pd.DataFrame,
        *,
        dataset_role: str,
    ) -> pd.DataFrame:
        """Select fitted columns while rejecting any input-schema drift."""

        if not self._fitted:
            raise RuntimeError("FrozenFeatureSelector must be fitted before transform")
        if not isinstance(dataset_role, str) or not dataset_role.strip():
            raise ValueError("dataset_role must be a non-empty string")
        self._validate_frame(X, role=dataset_role)

        actual_columns = list(X.columns)
        missing = [column for column in self._input_columns if column not in X.columns]
        unknown = [column for column in actual_columns if column not in self._input_columns]
        if missing or unknown:
            raise ValueError(
                f"{dataset_role} schema mismatch: missing={missing}, unknown={unknown}"
            )
        if actual_columns != self._input_columns:
            raise ValueError(f"{dataset_role} column order differs from fitted schema")

        actual_dtypes = [str(dtype) for dtype in X.dtypes]
        actual_schema_hash = _schema_hash(actual_columns, actual_dtypes)
        if actual_schema_hash != self._manifest["input_schema_hash"]:
            raise ValueError(f"{dataset_role} dtypes differ from fitted schema")

        transformed = X.loc[:, self._selected_columns].copy()
        self._manifest["transforms"].append(
            {
                "dataset_role": dataset_role,
                "row_count": int(len(X)),
                "input_schema_hash": actual_schema_hash,
                "selected_schema_hash": self._manifest["selected_schema_hash"],
            }
        )
        return transformed

    def fit_transform(
        self,
        X_train: pd.DataFrame,
        *,
        dataset_role: str = "train",
    ) -> pd.DataFrame:
        """Fit on and transform the same training feature matrix."""

        return self.fit(X_train).transform(X_train, dataset_role=dataset_role)

    def get_manifest(self) -> dict[str, Any]:
        """Return a defensive copy of the complete selector audit record."""

        if not self._fitted:
            raise RuntimeError("FrozenFeatureSelector has not been fitted")
        return copy.deepcopy(self._manifest)
