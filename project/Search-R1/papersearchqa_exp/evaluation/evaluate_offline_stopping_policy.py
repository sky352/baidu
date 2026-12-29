#!/usr/bin/env python
"""Offline replay evaluation for stopping-policy models.

The replay only uses trajectories whose search nodes are fully covered by
counterfactual labels, so we can simulate "stop before this search" using the
stored stop_majority_answer and avoid extra online generation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd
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

from papersearchqa_exp.data.build_continue_value_dataset import (
    current_evidence_text,
    load_trajectories,
)
from papersearchqa_exp.utils.metrics_utils import em_check, f1_score as qa_f1
from papersearchqa_exp.training.train_continue_value_lightgbm import (
    DEFAULT_FEATURES,
    build_frame,
    build_sample_weights,
    classifier_pipeline,
    filter_rows_by_tier,
    load_rows,
    parse_tier_weights,
    regressor_pipeline,
)


def run_grouped_oof_classifier(
    frame: pd.DataFrame,
    feature_names: list[str],
    n_splits: int,
    random_state: int,
    sample_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    X = frame[feature_names]
    y = frame["target_cls"].to_numpy()
    groups = frame["trajectory_id"].to_numpy()

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_proba = np.zeros(len(frame), dtype=np.float64)
    oof_pred = np.zeros(len(frame), dtype=np.int64)

    for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups), start=1):
        model = classifier_pipeline(random_state + fold_idx)
        fit_kwargs = {}
        if sample_weights is not None:
            fit_kwargs["model__sample_weight"] = sample_weights[train_idx]
        model.fit(X.iloc[train_idx], y[train_idx], **fit_kwargs)

        valid_proba = model.predict_proba(X.iloc[valid_idx])[:, 1]
        oof_proba[valid_idx] = valid_proba
        oof_pred[valid_idx] = (valid_proba >= 0.5).astype(int)

    return oof_proba, oof_pred


def run_grouped_oof_regressor(
    frame: pd.DataFrame,
    feature_names: list[str],
    n_splits: int,
    random_state: int,
    sample_weights: np.ndarray | None,
) -> np.ndarray:
    X = frame[feature_names]
    y = frame["target_reg"].to_numpy(dtype=np.float64)
    groups = frame["trajectory_id"].to_numpy()

    splitter = GroupKFold(n_splits=n_splits)
    oof_pred = np.zeros(len(frame), dtype=np.float64)
    for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups), start=1):
        model = regressor_pipeline(random_state + fold_idx)
        fit_kwargs = {}
        if sample_weights is not None:
            fit_kwargs["model__sample_weight"] = sample_weights[train_idx]
        model.fit(X.iloc[train_idx], y[train_idx], **fit_kwargs)
        oof_pred[valid_idx] = model.predict(X.iloc[valid_idx])
    return oof_pred


def compute_baseline_cost(steps: list[dict[str, Any]]) -> float:
    return sum(compute_step_cost(step) for step in steps if step.get("action") == "search")


def compute_step_cost(step: dict[str, Any], w_search: float = 0.1, w_docs: float = 0.05, w_tokens: float = 0.001) -> float:
    num_docs = len(step.get("retrieved_docs") or [])
    text_len = len((step.get("generated_text") or "").split())
    evidence_len = len((current_evidence_text(step) or "").split())
    return w_search + w_docs * num_docs + w_tokens * (text_len + evidence_len)


def build_counterfactual_index(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    index = {}
    for row in rows:
        index[(int(row["trajectory_id"]), int(row["step_idx"]))] = row
    return index


def trajectory_search_steps(traj: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    return [(idx, step) for idx, step in enumerate(traj["steps"]) if step.get("action") == "search"]


def evaluate_replay(
    trajectories: list[dict[str, Any]],
    counterfactual_index: dict[tuple[int, int], dict[str, Any]],
    prediction_index: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    covered = []
    skipped = 0

    node_over = 0
    node_under = 0
    node_total = 0

    for traj_idx, traj in enumerate(trajectories):
        search_steps = trajectory_search_steps(traj)
        if not search_steps:
            continue
        if not all((traj_idx, step_idx) in counterfactual_index for step_idx, _ in search_steps):
            skipped += 1
            continue

        baseline_answer = traj.get("final_answer", "")
        baseline_em = int(bool(em_check(baseline_answer, traj["golden_answers"]))) if baseline_answer else 0
        baseline_f1 = float(qa_f1(baseline_answer, traj["golden_answers"])) if baseline_answer else 0.0
        baseline_searches = len(search_steps)
        baseline_docs = sum(len(step.get("retrieved_docs") or []) for _, step in search_steps)
        baseline_cost = compute_baseline_cost(traj["steps"])

        final_answer = baseline_answer
        replay_searches = baseline_searches
        replay_docs = baseline_docs
        replay_cost = baseline_cost
        stop_step_idx = None

        for search_order, (step_idx, step) in enumerate(search_steps):
            row = counterfactual_index[(traj_idx, step_idx)]
            pred = prediction_index[(traj_idx, step_idx)]
            pred_continue = int(pred["pred_continue"])
            label_continue = int(row["counterfactual_label"] == "continue")
            node_total += 1
            if pred_continue == 1 and label_continue == 0:
                node_over += 1
            if pred_continue == 0 and label_continue == 1:
                node_under += 1

            if pred_continue == 0:
                stop_step_idx = step_idx
                final_answer = row.get("stop_majority_answer", "") or ""
                replay_searches = search_order
                replay_docs = sum(len(prev_step.get("retrieved_docs") or []) for prev_idx, prev_step in search_steps[:search_order])
                replay_cost = sum(compute_step_cost(prev_step) for _, prev_step in search_steps[:search_order])
                break

        replay_em = int(bool(em_check(final_answer, traj["golden_answers"]))) if final_answer else 0
        replay_f1 = float(qa_f1(final_answer, traj["golden_answers"])) if final_answer else 0.0

        covered.append(
            {
                "trajectory_id": traj_idx,
                "question": traj["question"],
                "golden_answers": traj["golden_answers"],
                "baseline_answer": baseline_answer,
                "baseline_em": baseline_em,
                "baseline_f1": baseline_f1,
                "baseline_searches": baseline_searches,
                "baseline_docs": baseline_docs,
                "baseline_cost": baseline_cost,
                "replay_answer": final_answer,
                "replay_em": replay_em,
                "replay_f1": replay_f1,
                "replay_searches": replay_searches,
                "replay_docs": replay_docs,
                "replay_cost": replay_cost,
                "stopped_early": stop_step_idx is not None,
                "stop_step_idx": stop_step_idx,
            }
        )

    if not covered:
        raise ValueError("No fully covered trajectories available for replay evaluation.")

    summary = {
        "num_covered_trajectories": len(covered),
        "num_skipped_trajectories": skipped,
        "baseline": {
            "em": mean(row["baseline_em"] for row in covered),
            "f1": mean(row["baseline_f1"] for row in covered),
            "avg_searches": mean(row["baseline_searches"] for row in covered),
            "avg_docs": mean(row["baseline_docs"] for row in covered),
            "avg_cost": mean(row["baseline_cost"] for row in covered),
        },
        "replay": {
            "em": mean(row["replay_em"] for row in covered),
            "f1": mean(row["replay_f1"] for row in covered),
            "avg_searches": mean(row["replay_searches"] for row in covered),
            "avg_docs": mean(row["replay_docs"] for row in covered),
            "avg_cost": mean(row["replay_cost"] for row in covered),
            "early_stop_rate": mean(1.0 if row["stopped_early"] else 0.0 for row in covered),
        },
        "behavior": {
            "over_search_rate": node_over / max(node_total, 1),
            "under_search_rate": node_under / max(node_total, 1),
            "evaluated_nodes": node_total,
        },
        "deltas": {
            "em": mean(row["replay_em"] - row["baseline_em"] for row in covered),
            "f1": mean(row["replay_f1"] - row["baseline_f1"] for row in covered),
            "avg_searches": mean(row["replay_searches"] - row["baseline_searches"] for row in covered),
            "avg_docs": mean(row["replay_docs"] - row["baseline_docs"] for row in covered),
            "avg_cost": mean(row["replay_cost"] - row["baseline_cost"] for row in covered),
        },
    }
    return summary, covered


def write_report(path: Path, summary: dict[str, Any]) -> None:
    report = f"""# Offline Stopping Replay

## Coverage

- Covered trajectories: {summary['num_covered_trajectories']}
- Skipped trajectories: {summary['num_skipped_trajectories']}
- Evaluated nodes: {summary['behavior']['evaluated_nodes']}

## Model

- Mode: {summary['model']['mode']}
- Threshold: {summary['model']['threshold']:.4f}
- Weight source: {summary['model']['weight_source']}

## Baseline

- EM: {summary['baseline']['em']:.4f}
- F1: {summary['baseline']['f1']:.4f}
- Avg searches: {summary['baseline']['avg_searches']:.4f}
- Avg docs: {summary['baseline']['avg_docs']:.4f}
- Avg cost: {summary['baseline']['avg_cost']:.4f}

## Replay

- EM: {summary['replay']['em']:.4f}
- F1: {summary['replay']['f1']:.4f}
- Avg searches: {summary['replay']['avg_searches']:.4f}
- Avg docs: {summary['replay']['avg_docs']:.4f}
- Avg cost: {summary['replay']['avg_cost']:.4f}
- Early stop rate: {summary['replay']['early_stop_rate']:.4f}

## Behavior

- Over-search rate: {summary['behavior']['over_search_rate']:.4f}
- Under-search rate: {summary['behavior']['under_search_rate']:.4f}

## Deltas (Replay - Baseline)

- EM: {summary['deltas']['em']:.4f}
- F1: {summary['deltas']['f1']:.4f}
- Avg searches: {summary['deltas']['avg_searches']:.4f}
- Avg docs: {summary['deltas']['avg_docs']:.4f}
- Avg cost: {summary['deltas']['avg_cost']:.4f}
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline replay evaluation for stopping policies")
    parser.add_argument("--counterfactual", type=str, required=True)
    parser.add_argument("--trajectories", type=str, default="/ssd3/qianxiyu/data/papersearchqa/trajectories/baseline3_train_trajectories.jsonl")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", type=str, choices=["classifier", "regressor"], default="classifier")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--features", nargs="*", default=DEFAULT_FEATURES)
    parser.add_argument("--include_tiers", nargs="*", default=None)
    parser.add_argument("--sample_weight_col", type=str, default="")
    parser.add_argument("--min_weight", type=float, default=0.1)
    parser.add_argument("--weight_power", type=float, default=1.0)
    parser.add_argument("--tier_weights", type=str, default="")
    args = parser.parse_args()

    cf_path = Path(args.counterfactual)
    output_dir = Path(args.output_dir) if args.output_dir else cf_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(cf_path)
    rows = filter_rows_by_tier(rows, args.include_tiers)
    frame = build_frame(rows, args.features)
    tier_weights = parse_tier_weights(args.tier_weights)
    sample_weights = build_sample_weights(
        frame,
        args.sample_weight_col or None,
        args.min_weight,
        args.weight_power,
        tier_weights=tier_weights,
    )
    if args.mode == "classifier":
        oof_score, oof_pred = run_grouped_oof_classifier(
            frame,
            args.features,
            args.n_splits,
            args.seed,
            sample_weights=sample_weights,
        )
    else:
        oof_score = run_grouped_oof_regressor(
            frame,
            args.features,
            args.n_splits,
            args.seed,
            sample_weights=sample_weights,
        )
        oof_pred = (oof_score >= args.threshold).astype(int)

    pred_rows = []
    for row, score, pred in zip(rows, oof_score, oof_pred):
        out = dict(row)
        if args.mode == "classifier":
            out["pred_continue_proba"] = float(score)
        else:
            out["pred_continue_value"] = float(score)
        out["pred_continue"] = int(pred)
        pred_rows.append(out)

    counterfactual_index = build_counterfactual_index(pred_rows)
    prediction_index = build_counterfactual_index(pred_rows)
    trajectories = load_trajectories(args.trajectories, -1)
    summary, replay_rows = evaluate_replay(trajectories, counterfactual_index, prediction_index)
    summary["model"] = {
        "mode": args.mode,
        "threshold": args.threshold,
        "weight_source": args.sample_weight_col or ("tier_weights" if tier_weights else "none"),
    }
    if args.mode == "classifier":
        y = frame["target_cls"].to_numpy()
        summary["prediction_metrics"] = {
            "roc_auc": float(roc_auc_score(y, oof_score)),
            "pr_auc": float(average_precision_score(y, oof_score)),
            "f1": float(f1_score(y, oof_pred, zero_division=0)),
            "precision": float(precision_score(y, oof_pred, zero_division=0)),
            "recall": float(recall_score(y, oof_pred, zero_division=0)),
            "accuracy": float(accuracy_score(y, oof_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, oof_pred)),
        }
    else:
        y = frame["target_reg"].to_numpy(dtype=np.float64)
        summary["prediction_metrics"] = {
            "r2": float(r2_score(y, oof_score)),
            "rmse": float(np.sqrt(mean_squared_error(y, oof_score))),
        }

    (output_dir / "offline_replay_predictions.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in pred_rows) + "\n",
        encoding="utf-8",
    )
    (output_dir / "offline_replay_trajectories.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in replay_rows) + "\n",
        encoding="utf-8",
    )
    (output_dir / "offline_replay_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(output_dir / "offline_replay_report.md", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved offline replay outputs to {output_dir}")


if __name__ == "__main__":
    main()
