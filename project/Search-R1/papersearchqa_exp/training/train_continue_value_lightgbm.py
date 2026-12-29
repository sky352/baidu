#!/usr/bin/env python
"""Train LightGBM models for continue-value prediction.

This script fits two small tabular models on counterfactual supervision:
1. A binary classifier for continue/stop decisions
2. A regressor for the scalar continue_value target

The evaluation uses grouped CV on trajectory_id to reduce leakage.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

try:
    import lightgbm as lgb
except ModuleNotFoundError as exc:  # pragma: no cover - handled at runtime
    raise SystemExit(
        "lightgbm is not installed in the current environment. "
        "Install it first, then rerun this script."
    ) from exc


DEFAULT_FEATURES = [
    "delta_conf",
    "info_gain",
    "repeat_similarity",
    "query_novelty",
    "entity_cov_before",
    "entity_cov_after",
    "evidence_type_cov_before",
    "evidence_type_cov_after",
    "is_repeat_search",
    "is_last_search",
    "num_prev_queries",
    "num_question_entities",
    "num_searches_in_traj",
    "current_num_docs",
    "current_evidence_token_count",
    "previous_evidence_token_count",
    "search_order",
    "search_cost",
]

VALID_LABEL_TIERS = {"gold", "silver", "bronze", "noisy"}


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def filter_rows_by_tier(rows: list[dict[str, Any]], include_tiers: list[str] | None) -> list[dict[str, Any]]:
    if not include_tiers:
        return rows
    include = set(include_tiers)
    invalid = sorted(include - VALID_LABEL_TIERS)
    if invalid:
        raise ValueError(f"Unknown label tiers: {invalid}")
    return [row for row in rows if row.get("label_tier", "noisy") in include]


def build_sample_weights(
    frame: pd.DataFrame,
    weight_col: str | None,
    min_weight: float,
    weight_power: float,
    tier_weights: dict[str, float] | None = None,
) -> np.ndarray | None:
    if tier_weights is not None:
        if "label_tier" not in frame.columns:
            raise ValueError("label_tier column not found for tier-based weights.")
        weights = np.asarray(
            [
                max(float(tier_weights.get(str(tier), min_weight)), min_weight)
                for tier in frame["label_tier"].fillna("noisy").tolist()
            ],
            dtype=np.float64,
        )
        return weights

    if not weight_col:
        return None
    if weight_col not in frame.columns:
        raise ValueError(f"Weight column not found: {weight_col}")

    raw = pd.to_numeric(frame[weight_col], errors="coerce").fillna(min_weight).to_numpy(dtype=np.float64)
    weights = np.maximum(raw, min_weight)
    if weight_power != 1.0:
        weights = np.power(weights, weight_power)
    return weights


def parse_tier_weights(raw: str) -> dict[str, float] | None:
    raw = (raw or "").strip()
    if not raw:
        return None

    weights: dict[str, float] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid tier weight item: {item}")
        key, value = item.split(":", 1)
        key = key.strip()
        if key not in VALID_LABEL_TIERS:
            raise ValueError(f"Unknown tier in tier weights: {key}")
        weights[key] = float(value.strip())
    return weights


def rankdata(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx == 0.0 or deny == 0.0:
        return float("nan")
    return num / (denx * deny)


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    return pearson(rankdata(xs), rankdata(ys))


def sign(v: float, eps: float = 1e-9) -> int:
    if v > eps:
        return 1
    if v < -eps:
        return -1
    return 0


def build_frame(rows: list[dict[str, Any]], feature_names: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    missing = [feat for feat in feature_names if feat not in frame.columns]
    if missing:
        raise ValueError(f"Missing features in input data: {missing}")

    for feat in feature_names:
        frame[feat] = pd.to_numeric(frame[feat], errors="coerce")

    bool_features = ["is_repeat_search", "is_last_search"]
    for feat in bool_features:
        if feat in frame.columns:
            frame[feat] = frame[feat].astype(float)

    frame["entity_missing"] = 1.0 - frame["entity_cov_before"].fillna(1.0)
    frame["target_cls"] = (frame["counterfactual_label"] == "continue").astype(int)
    frame["target_reg"] = pd.to_numeric(frame["continue_value"], errors="coerce")
    frame["trajectory_id"] = pd.to_numeric(frame["trajectory_id"], errors="coerce")
    return frame


def classifier_pipeline(random_state: int) -> Pipeline:
    imputer = SimpleImputer(strategy="median")
    imputer.set_output(transform="pandas")
    return Pipeline(
        steps=[
            ("imputer", imputer),
            (
                "model",
                lgb.LGBMClassifier(
                    objective="binary",
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=20,
                    subsample=0.9,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=random_state,
                    class_weight="balanced",
                    verbosity=-1,
                ),
            ),
        ]
    )


def regressor_pipeline(random_state: int) -> Pipeline:
    imputer = SimpleImputer(strategy="median")
    imputer.set_output(transform="pandas")
    return Pipeline(
        steps=[
            ("imputer", imputer),
            (
                "model",
                lgb.LGBMRegressor(
                    objective="regression",
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=20,
                    subsample=0.9,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=random_state,
                    verbosity=-1,
                ),
            ),
        ]
    )


def cross_validate_classifier(
    frame: pd.DataFrame,
    feature_names: list[str],
    n_splits: int,
    random_state: int,
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    X = frame[feature_names]
    y = frame["target_cls"].to_numpy()
    groups = frame["trajectory_id"].to_numpy()

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_metrics = []
    oof_proba = np.zeros(len(frame), dtype=np.float64)
    oof_pred = np.zeros(len(frame), dtype=np.int64)

    for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups), start=1):
        model = classifier_pipeline(random_state + fold_idx)
        fit_kwargs = {}
        if sample_weights is not None:
            fit_kwargs["model__sample_weight"] = sample_weights[train_idx]
        model.fit(X.iloc[train_idx], y[train_idx], **fit_kwargs)

        valid_proba = model.predict_proba(X.iloc[valid_idx])[:, 1]
        valid_pred = (valid_proba >= 0.5).astype(int)
        valid_true = y[valid_idx]

        oof_proba[valid_idx] = valid_proba
        oof_pred[valid_idx] = valid_pred
        fold_metrics.append(
            {
                "fold": fold_idx,
                "n_valid": int(len(valid_idx)),
                "continue_rate": float(valid_true.mean()),
                "roc_auc": float(roc_auc_score(valid_true, valid_proba)),
                "pr_auc": float(average_precision_score(valid_true, valid_proba)),
                "f1": float(f1_score(valid_true, valid_pred, zero_division=0)),
                "precision": float(precision_score(valid_true, valid_pred, zero_division=0)),
                "recall": float(recall_score(valid_true, valid_pred, zero_division=0)),
                "accuracy": float(accuracy_score(valid_true, valid_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(valid_true, valid_pred)),
            }
        )

    summary = {
        "n": int(len(frame)),
        "n_splits": n_splits,
        "positive_rate": float(y.mean()),
        "feature_names": feature_names,
        "folds": fold_metrics,
        "oof": {
            "roc_auc": float(roc_auc_score(y, oof_proba)),
            "pr_auc": float(average_precision_score(y, oof_proba)),
            "f1": float(f1_score(y, oof_pred, zero_division=0)),
            "precision": float(precision_score(y, oof_pred, zero_division=0)),
            "recall": float(recall_score(y, oof_pred, zero_division=0)),
            "accuracy": float(accuracy_score(y, oof_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, oof_pred)),
        },
    }
    return summary


def cross_validate_regressor(
    frame: pd.DataFrame,
    feature_names: list[str],
    n_splits: int,
    random_state: int,
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    X = frame[feature_names]
    y = frame["target_reg"].to_numpy(dtype=np.float64)
    groups = frame["trajectory_id"].to_numpy()

    splitter = GroupKFold(n_splits=n_splits)
    fold_metrics = []
    oof_pred = np.zeros(len(frame), dtype=np.float64)

    for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups), start=1):
        model = regressor_pipeline(random_state + fold_idx)
        fit_kwargs = {}
        if sample_weights is not None:
            fit_kwargs["model__sample_weight"] = sample_weights[train_idx]
        model.fit(X.iloc[train_idx], y[train_idx], **fit_kwargs)

        pred = model.predict(X.iloc[valid_idx])
        true = y[valid_idx]
        oof_pred[valid_idx] = pred
        fold_metrics.append(
            {
                "fold": fold_idx,
                "n_valid": int(len(valid_idx)),
                "r2": float(r2_score(true, pred)),
                "rmse": float(np.sqrt(mean_squared_error(true, pred))),
                "pearson": float(pearson(pred.tolist(), true.tolist())),
                "spearman": float(spearman(pred.tolist(), true.tolist())),
                "sign_agreement": float(sum(int(sign(a) == sign(b)) for a, b in zip(pred, true)) / len(true)),
            }
        )

    summary = {
        "n": int(len(frame)),
        "n_splits": n_splits,
        "feature_names": feature_names,
        "folds": fold_metrics,
        "oof": {
            "r2": float(r2_score(y, oof_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, oof_pred))),
            "pearson": float(pearson(oof_pred.tolist(), y.tolist())),
            "spearman": float(spearman(oof_pred.tolist(), y.tolist())),
            "sign_agreement": float(sum(int(sign(a) == sign(b)) for a, b in zip(oof_pred, y)) / len(y)),
        },
    }
    return summary


def write_markdown(
    path: Path,
    cls_summary: dict[str, Any],
    reg_summary: dict[str, Any],
    include_tiers: list[str] | None,
    sample_weight_col: str | None,
    tier_weights: dict[str, float] | None,
    sample_weight_stats: dict[str, float] | None,
) -> None:
    report = f"""# LightGBM Continue-Value Results

## Setup

- Included tiers: {include_tiers if include_tiers else "all"}
- Sample weight column: {sample_weight_col or "none"}
- Tier weights: {tier_weights if tier_weights else "none"}
- Sample weight stats: {sample_weight_stats if sample_weight_stats else "none"}

## Classifier

- Samples: {cls_summary['n']}
- Folds: {cls_summary['n_splits']}
- Positive rate: {cls_summary['positive_rate']:.4f}
- OOF ROC-AUC: {cls_summary['oof']['roc_auc']:.4f}
- OOF PR-AUC: {cls_summary['oof']['pr_auc']:.4f}
- OOF F1: {cls_summary['oof']['f1']:.4f}
- OOF Precision: {cls_summary['oof']['precision']:.4f}
- OOF Recall: {cls_summary['oof']['recall']:.4f}
- OOF Accuracy: {cls_summary['oof']['accuracy']:.4f}
- OOF Balanced Accuracy: {cls_summary['oof']['balanced_accuracy']:.4f}

## Regressor

- OOF R^2: {reg_summary['oof']['r2']:.4f}
- OOF RMSE: {reg_summary['oof']['rmse']:.4f}
- OOF Pearson: {reg_summary['oof']['pearson']:.4f}
- OOF Spearman: {reg_summary['oof']['spearman']:.4f}
- OOF Sign Agreement: {reg_summary['oof']['sign_agreement']:.4f}

## Features

- {", ".join(cls_summary['feature_names'])}
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM models on continue-value data")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--features", nargs="*", default=DEFAULT_FEATURES)
    parser.add_argument(
        "--include_tiers",
        nargs="*",
        default=None,
        help="Optional label tiers to keep, e.g. gold silver bronze",
    )
    parser.add_argument(
        "--sample_weight_col",
        type=str,
        default="",
        help="Optional numeric column used as sample_weight during training.",
    )
    parser.add_argument("--min_weight", type=float, default=0.1)
    parser.add_argument("--weight_power", type=float, default=1.0)
    parser.add_argument(
        "--tier_weights",
        type=str,
        default="",
        help="Optional tier weight map, e.g. gold:1.0,silver:0.7,bronze:0.4,noisy:0.1",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir) if args.output_dir else input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(input_path)
    rows = filter_rows_by_tier(rows, args.include_tiers)
    if not rows:
        raise ValueError("No rows left after tier filtering.")
    frame = build_frame(rows, args.features)
    tier_weights = parse_tier_weights(args.tier_weights)
    sample_weights = build_sample_weights(
        frame,
        args.sample_weight_col or None,
        args.min_weight,
        args.weight_power,
        tier_weights=tier_weights,
    )

    cls_summary = cross_validate_classifier(
        frame,
        args.features,
        args.n_splits,
        args.seed,
        sample_weights=sample_weights,
    )
    reg_summary = cross_validate_regressor(
        frame,
        args.features,
        args.n_splits,
        args.seed,
        sample_weights=sample_weights,
    )

    summary = {
        "input": str(input_path),
        "include_tiers": args.include_tiers,
        "sample_weight_col": args.sample_weight_col or None,
        "min_weight": args.min_weight,
        "weight_power": args.weight_power,
        "tier_weights": tier_weights,
        "sample_weight_stats": None if sample_weights is None else {
            "min": float(sample_weights.min()),
            "max": float(sample_weights.max()),
            "mean": float(sample_weights.mean()),
        },
        "classifier": cls_summary,
        "regressor": reg_summary,
    }

    (output_dir / "lightgbm_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(
        output_dir / "lightgbm_report.md",
        cls_summary,
        reg_summary,
        args.include_tiers,
        args.sample_weight_col or None,
        tier_weights,
        summary["sample_weight_stats"],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved LightGBM results to {output_dir}")


if __name__ == "__main__":
    main()
