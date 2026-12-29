#!/usr/bin/env python
"""Evaluate a trained value-aware model and run offline stopping replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from papersearchqa_exp.data.build_continue_value_dataset import current_evidence_text, load_trajectories
from papersearchqa_exp.utils.metrics_utils import em_check, f1_score as qa_f1
from papersearchqa_exp.models.value_aware_model import (
    ValueAwareDataset,
    ValueAwareModel,
    regression_summary,
)


def compute_step_cost(step: dict, w_search: float = 0.1, w_docs: float = 0.05, w_tokens: float = 0.001) -> float:
    num_docs = len(step.get("retrieved_docs") or [])
    text_len = len((step.get("generated_text") or "").split())
    evidence_len = len((current_evidence_text(step) or "").split())
    return w_search + w_docs * num_docs + w_tokens * (text_len + evidence_len)


def compute_baseline_cost(steps: list[dict]) -> float:
    return sum(compute_step_cost(step) for step in steps if step.get("action") == "search")


def build_counterfactual_index(rows: list[dict]) -> dict[tuple[int, int], dict]:
    return {(int(row["trajectory_id"]), int(row["step_idx"])): row for row in rows}


def trajectory_search_steps(traj: dict) -> list[tuple[int, dict]]:
    return [(idx, step) for idx, step in enumerate(traj["steps"]) if step.get("action") == "search"]


def evaluate_replay(
    trajectories: list[dict],
    counterfactual_index: dict[tuple[int, int], dict],
    prediction_index: dict[tuple[int, int], dict],
) -> tuple[dict, list[dict]]:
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
                replay_docs = sum(len(prev_step.get("retrieved_docs") or []) for _, prev_step in search_steps[:search_order])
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


def load_rows(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_cf_lookup(rows: list[dict]) -> dict[tuple[int, int], dict]:
    return {(int(row["trajectory_id"]), int(row["step_idx"])): row for row in rows}


def infer_rows(
    model: ValueAwareModel,
    tokenizer_path: str,
    data_path: str,
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> list[dict]:
    dataset = ValueAwareDataset(data_path, tokenizer=None, max_length=max_length)  # type: ignore[arg-type]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tensor_dataset = ValueAwareDataset(data_path, tokenizer=tokenizer, max_length=max_length)
    loader = DataLoader(tensor_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    rows = dataset.rows
    preds = []
    model.eval()
    cursor = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            value_pred, cls_logit, quality_pred = model(input_ids, attention_mask)
            cls_prob = torch.sigmoid(cls_logit).cpu().tolist()
            value_pred = value_pred.cpu().tolist()
            quality_pred = quality_pred.cpu().tolist()
            bs = len(value_pred)
            for i in range(bs):
                row = dict(rows[cursor + i])
                row["pred_value"] = float(value_pred[i])
                row["pred_cls_prob"] = float(cls_prob[i])
                row["pred_quality"] = float(quality_pred[i])
                preds.append(row)
            cursor += bs
    return preds


def attach_counterfactual_fields(pred_rows: list[dict], cf_lookup: dict[tuple[int, int], dict]) -> list[dict]:
    merged = []
    for row in pred_rows:
        key = (int(row["trajectory_id"]), int(row["step_idx"]))
        if key not in cf_lookup:
            continue
        base = dict(cf_lookup[key])
        base.update(row)
        merged.append(base)
    return merged


def prediction_summary(rows: list[dict]) -> dict:
    return {
        "value": regression_summary(
            [float(r["pred_value"]) for r in rows],
            [float(r["target_value"]) for r in rows],
        ),
        "quality": regression_summary(
            [float(r["pred_quality"]) for r in rows],
            [float(r.get("target_quality", 0.0)) for r in rows],
        ),
    }


def threshold_sweep(rows: list[dict], trajectories: list[dict], start: float, stop: float, step: float) -> list[dict]:
    thresholds = []
    cur = start
    while cur <= stop + 1e-8:
        thresholds.append(round(cur, 4))
        cur += step

    results = []
    for threshold in thresholds:
        pred_rows = []
        for row in rows:
            item = dict(row)
            item["pred_continue"] = 1 if float(item["pred_value"]) >= threshold else 0
            pred_rows.append(item)
        idx = build_counterfactual_index(pred_rows)
        summary, _ = evaluate_replay(trajectories, idx, idx)
        results.append(
            {
                "threshold": threshold,
                "em": summary["replay"]["em"],
                "f1": summary["replay"]["f1"],
                "avg_cost": summary["replay"]["avg_cost"],
                "avg_searches": summary["replay"]["avg_searches"],
                "over_search_rate": summary["behavior"]["over_search_rate"],
                "under_search_rate": summary["behavior"]["under_search_rate"],
                "delta_em": summary["deltas"]["em"],
                "delta_f1": summary["deltas"]["f1"],
                "delta_cost": summary["deltas"]["avg_cost"],
                "covered": summary["num_covered_trajectories"],
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained value-aware model")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--counterfactual_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument(
        "--trajectories",
        type=str,
        default="/ssd3/qianxiyu/data/papersearchqa/trajectories/baseline3_train_trajectories.jsonl",
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--threshold_start", type=float, default=-0.30)
    parser.add_argument("--threshold_stop", type=float, default=0.60)
    parser.add_argument("--threshold_step", type=float, default=0.05)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ValueAwareModel(
        args.base_model_path,
        dropout=0.1,
        gradient_checkpointing=False,
        use_lora=args.use_lora,
    ).to(device)
    state_dict = torch.load(args.model_path, map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print({"missing_keys": missing})
    if unexpected:
        print({"unexpected_keys": unexpected})

    raw_val_rows = infer_rows(model, args.base_model_path, args.val_path, device, args.batch_size, args.max_length)
    raw_test_rows = infer_rows(model, args.base_model_path, args.test_path, device, args.batch_size, args.max_length)
    cf_lookup = build_cf_lookup(load_rows(args.counterfactual_path))
    val_rows = attach_counterfactual_fields(raw_val_rows, cf_lookup)
    test_rows = attach_counterfactual_fields(raw_test_rows, cf_lookup)

    trajectories = load_trajectories(args.trajectories, -1)
    val_sweep = threshold_sweep(
        val_rows,
        trajectories,
        args.threshold_start,
        args.threshold_stop,
        args.threshold_step,
    )
    best = max(val_sweep, key=lambda x: x["f1"])

    test_eval_rows = []
    for row in test_rows:
        item = dict(row)
        item["pred_continue"] = 1 if float(item["pred_value"]) >= best["threshold"] else 0
        test_eval_rows.append(item)
    idx = build_counterfactual_index(test_eval_rows)
    test_replay, replay_rows = evaluate_replay(trajectories, idx, idx)

    summary = {
        "val_prediction": prediction_summary(val_rows),
        "test_prediction": prediction_summary(test_rows),
        "best_threshold_on_val": best,
        "test_replay": test_replay,
    }

    (output_dir / "val_predictions.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in val_rows) + "\n",
        encoding="utf-8",
    )
    (output_dir / "test_predictions.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in test_rows) + "\n",
        encoding="utf-8",
    )
    (output_dir / "val_threshold_sweep.json").write_text(
        json.dumps(val_sweep, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "test_replay_trajectories.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in replay_rows) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
