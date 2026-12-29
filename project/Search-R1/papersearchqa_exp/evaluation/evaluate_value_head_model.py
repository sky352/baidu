#!/usr/bin/env python
"""Evaluate a trained Value Head model on val/test and run replay thresholding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from torch.utils.data import DataLoader

from papersearchqa_exp.data.build_continue_value_dataset import load_trajectories
from papersearchqa_exp.evaluation.evaluate_offline_stopping_policy import build_counterfactual_index, evaluate_replay
from papersearchqa_exp.training.train_value_head_supervised import ValueDataset, ValueHeadModel, pearson


def load_rows(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_cf_lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    return {(int(row["trajectory_id"]), int(row["step_idx"])): row for row in rows}


def infer_rows(
    model: ValueHeadModel,
    tokenizer_path: str,
    data_path: str,
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> list[dict[str, Any]]:
    dataset = ValueDataset(data_path, tokenizer=None, max_length=max_length)  # type: ignore[arg-type]
    # Rebuild tokenizer-backed dataset only for tensors
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tensor_dataset = ValueDataset(data_path, tokenizer=tokenizer, max_length=max_length)
    loader = DataLoader(tensor_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    rows = dataset.rows
    preds = []
    model.eval()
    cursor = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            value_pred, cls_logit = model(input_ids, attention_mask)
            cls_prob = torch.sigmoid(cls_logit).cpu().tolist()
            value_pred = value_pred.cpu().tolist()
            bs = len(value_pred)
            for i in range(bs):
                row = dict(rows[cursor + i])
                row["pred_value"] = float(value_pred[i])
                row["pred_cls_prob"] = float(cls_prob[i])
                preds.append(row)
            cursor += bs
    return preds


def attach_counterfactual_fields(
    pred_rows: list[dict[str, Any]],
    cf_lookup: dict[tuple[int, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = []
    for row in pred_rows:
        key = (int(row["trajectory_id"]), int(row["step_idx"]))
        if key not in cf_lookup:
            continue
        base = dict(cf_lookup[key])
        base.update(row)
        merged.append(base)
    return merged


def summarize_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    targets = [float(r["target_value"]) for r in rows]
    preds = [float(r["pred_value"]) for r in rows]
    rmse = (sum((p - y) ** 2 for p, y in zip(preds, targets)) / max(len(preds), 1)) ** 0.5
    return {
        "n": len(rows),
        "rmse": rmse,
        "pearson": pearson(preds, targets),
        "pred_mean": mean(preds) if preds else 0.0,
        "target_mean": mean(targets) if targets else 0.0,
    }


def threshold_sweep(
    rows: list[dict[str, Any]],
    trajectories: list[dict[str, Any]],
    start: float,
    stop: float,
    step: float,
) -> list[dict[str, Any]]:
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
    parser = argparse.ArgumentParser(description="Evaluate Value Head model and run replay thresholding")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--counterfactual_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--trajectories", type=str, default="/ssd3/qianxiyu/data/papersearchqa/trajectories/baseline3_train_trajectories.jsonl")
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

    model = ValueHeadModel(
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

    val_summary = summarize_predictions(val_rows)
    test_summary = summarize_predictions(test_rows)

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
        "val_prediction": val_summary,
        "test_prediction": test_summary,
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
    (output_dir / "val_threshold_sweep.json").write_text(json.dumps(val_sweep, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "test_replay_trajectories.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in replay_rows) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
