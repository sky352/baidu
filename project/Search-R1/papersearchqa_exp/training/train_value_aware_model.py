#!/usr/bin/env python
"""Train a shared Value/Classification/Quality model for PaperSearchQA."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from papersearchqa_exp.models.value_aware_model import (
    ValueAwareDataset,
    ValueAwareModel,
    regression_summary,
)


def binary_cls_metrics(targets: list[int], preds: list[int]) -> dict[str, float]:
    tp = sum(1 for y, p in zip(targets, preds) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(targets, preds) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(targets, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(targets, preds) if y == 1 and p == 0)
    total = max(len(targets), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "accuracy": (tp + tn) / total,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


def build_dataloaders(args, tokenizer):
    if args.train_path:
        train_ds = ValueAwareDataset(args.train_path, tokenizer, max_length=args.max_length)
        val_ds = ValueAwareDataset(args.val_path, tokenizer, max_length=args.max_length) if args.val_path else None
        test_ds = ValueAwareDataset(args.test_path, tokenizer, max_length=args.max_length) if args.test_path else None
    else:
        dataset = ValueAwareDataset(args.data_path, tokenizer, max_length=args.max_length)
        val_size = min(int(len(dataset) * 0.1), 500)
        train_size = len(dataset) - val_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])
        test_ds = None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2) if val_ds else None
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2) if test_ds else None
    return train_loader, val_loader, test_loader


def infer_cls_pos_weight(train_loader) -> float:
    pos = 0
    total = 0
    dataset = train_loader.dataset
    base_dataset = dataset.dataset if hasattr(dataset, "dataset") else dataset
    indices = dataset.indices if hasattr(dataset, "indices") else None
    rows = base_dataset.rows if hasattr(base_dataset, "rows") else None
    if rows is None:
        return 1.0

    iterable = rows if indices is None else (rows[i] for i in indices)
    for row in iterable:
        pos += int(row["target_label"])
        total += 1
    neg = total - pos
    return max(neg / max(pos, 1), 1.0)


def compute_loss(
    value_pred,
    cls_logit,
    quality_pred,
    batch,
    alpha_cls: float = 0.5,
    alpha_quality: float = 1.0,
    cls_pos_weight: float = 1.0,
):
    weight = batch["sample_weight"]
    target_value = batch["target_value"]
    target_label = batch["target_label"]
    target_quality = batch["target_quality"]

    value_loss = nn.functional.huber_loss(value_pred, target_value, reduction="none")
    quality_loss = nn.functional.huber_loss(quality_pred, target_quality, reduction="none")
    pos_weight = torch.tensor(cls_pos_weight, device=cls_logit.device, dtype=cls_logit.dtype)
    cls_loss = nn.functional.binary_cross_entropy_with_logits(
        cls_logit,
        target_label,
        reduction="none",
        pos_weight=pos_weight,
    )

    weighted = (value_loss + alpha_quality * quality_loss) * weight
    total_loss = weighted.mean() + alpha_cls * cls_loss.mean()
    return (
        total_loss,
        value_loss.mean().item(),
        cls_loss.mean().item(),
        quality_loss.mean().item(),
    )


def evaluate(model, loader, device, alpha_cls: float = 0.5, alpha_quality: float = 1.0, cls_pos_weight: float = 1.0):
    model.eval()
    total_loss = 0.0
    total_value_loss = 0.0
    total_cls_loss = 0.0
    total_quality_loss = 0.0
    total_batches = 0
    value_preds = []
    value_targets = []
    quality_preds = []
    quality_targets = []
    cls_probs = []
    cls_targets = []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            value_pred, cls_logit, quality_pred = model(batch["input_ids"], batch["attention_mask"])
            loss, value_loss, cls_loss, quality_loss = compute_loss(
                value_pred,
                cls_logit,
                quality_pred,
                batch,
                alpha_cls=alpha_cls,
                alpha_quality=alpha_quality,
                cls_pos_weight=cls_pos_weight,
            )
            total_loss += loss.item()
            total_value_loss += value_loss
            total_cls_loss += cls_loss
            total_quality_loss += quality_loss
            total_batches += 1
            value_preds.extend(value_pred.detach().cpu().tolist())
            value_targets.extend(batch["target_value"].detach().cpu().tolist())
            quality_preds.extend(quality_pred.detach().cpu().tolist())
            quality_targets.extend(batch["target_quality"].detach().cpu().tolist())
            cls_probs.extend(torch.sigmoid(cls_logit).detach().cpu().tolist())
            cls_targets.extend(batch["target_label"].detach().cpu().int().tolist())

    model.train()
    cls_pred = [1 if p >= 0.5 else 0 for p in cls_probs]
    return {
        "loss": total_loss / max(total_batches, 1),
        "value_loss": total_value_loss / max(total_batches, 1),
        "cls_loss": total_cls_loss / max(total_batches, 1),
        "quality_loss": total_quality_loss / max(total_batches, 1),
        "value_metrics": regression_summary(value_preds, value_targets),
        "quality_metrics": regression_summary(quality_preds, quality_targets),
        "cls_metrics": binary_cls_metrics(cls_targets, cls_pred),
    }


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_loader, val_loader, test_loader = build_dataloaders(args, tokenizer)
    cls_pos_weight = args.cls_pos_weight if args.cls_pos_weight > 0 else infer_cls_pos_weight(train_loader)
    print({"cls_pos_weight": cls_pos_weight})

    model = ValueAwareModel(
        args.model_path,
        dropout=args.dropout,
        gradient_checkpointing=args.gradient_checkpointing,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(total_steps * args.warmup_ratio),
        total_steps,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    best_val = float("inf")
    logs = []

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        running_value = 0.0
        running_cls = 0.0
        running_quality = 0.0
        steps = 0
        epoch_start = time.time()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            value_pred, cls_logit, quality_pred = model(batch["input_ids"], batch["attention_mask"])
            loss, value_loss, cls_loss, quality_loss = compute_loss(
                value_pred,
                cls_logit,
                quality_pred,
                batch,
                alpha_cls=args.alpha_cls,
                alpha_quality=args.alpha_quality,
                cls_pos_weight=cls_pos_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running_loss += loss.item()
            running_value += value_loss
            running_cls += cls_loss
            running_quality += quality_loss
            steps += 1

            if args.log_every > 0 and steps % args.log_every == 0:
                elapsed = time.time() - epoch_start
                seen = steps * args.batch_size
                print(
                    {
                        "epoch": epoch + 1,
                        "step": steps,
                        "train_loss_so_far": running_loss / steps,
                        "train_value_loss_so_far": running_value / steps,
                        "train_cls_loss_so_far": running_cls / steps,
                        "train_quality_loss_so_far": running_quality / steps,
                        "elapsed_sec": elapsed,
                        "samples_per_sec": seen / max(elapsed, 1e-6),
                    }
                )

        val_metrics = (
            evaluate(
                model,
                val_loader,
                device,
                alpha_cls=args.alpha_cls,
                alpha_quality=args.alpha_quality,
                cls_pos_weight=cls_pos_weight,
            )
            if val_loader
            else None
        )
        epoch_time = time.time() - epoch_start
        train_samples = len(train_loader.dataset)
        log = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(steps, 1),
            "train_value_loss": running_value / max(steps, 1),
            "train_cls_loss": running_cls / max(steps, 1),
            "train_quality_loss": running_quality / max(steps, 1),
            "epoch_time_sec": epoch_time,
            "train_samples_per_sec": train_samples / max(epoch_time, 1e-6),
            "val": val_metrics,
        }
        logs.append(log)
        print(log)

        current_val = val_metrics["loss"] if val_metrics else log["train_loss"]
        if current_val < best_val:
            best_val = current_val
            save_dir = Path(args.output_dir) / "best_model"
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_dir / "model.pt")
            tokenizer.save_pretrained(save_dir)

    with open(Path(args.output_dir) / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)

    if test_loader:
        best_model = ValueAwareModel(
            args.model_path,
            dropout=args.dropout,
            gradient_checkpointing=False,
            use_lora=args.use_lora,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        ).to(device)
        best_model.load_state_dict(torch.load(Path(args.output_dir) / "best_model" / "model.pt", map_location=device))
        test_metrics = evaluate(
            best_model,
            test_loader,
            device,
            alpha_cls=args.alpha_cls,
            alpha_quality=args.alpha_quality,
            cls_pos_weight=cls_pos_weight,
        )
        with open(Path(args.output_dir) / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(test_metrics, f, ensure_ascii=False, indent=2)
        print({"test": test_metrics})


def main():
    parser = argparse.ArgumentParser(description="Train a shared Value-aware model")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, default="")
    parser.add_argument("--train_path", type=str, default="")
    parser.add_argument("--val_path", type=str, default="")
    parser.add_argument("--test_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--alpha_cls", type=float, default=0.5)
    parser.add_argument("--alpha_quality", type=float, default=1.0)
    parser.add_argument("--cls_pos_weight", type=float, default=-1.0)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    args = parser.parse_args()
    if not args.train_path and not args.data_path:
        raise ValueError("Provide either --data_path or --train_path/--val_path/--test_path.")
    train(args)


if __name__ == "__main__":
    main()
