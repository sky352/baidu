"""
PRM Training Script.

Trains a Process Reward Model on annotated search step data.
Supports iterative self-training: after initial training, the PRM can
evaluate new trajectories, and high-confidence predictions are added
to the training set for the next round.

Usage:
    python -m search_r1.prm.train \
        --model_path /home/qianxiyu/models/Qwen2.5-7B-Instruct \
        --data_path data/prm_training/prm_train.jsonl \
        --output_dir checkpoints/prm_v1 \
        --epochs 3 \
        --batch_size 8 \
        --learning_rate 2e-5

Iterative self-training:
    python -m search_r1.prm.train \
        --model_path checkpoints/prm_v1 \
        --data_path data/prm_training/prm_train_round2.jsonl \
        --output_dir checkpoints/prm_v2 \
        --epochs 2
"""

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from search_r1.prm.model import ProcessRewardModel
from search_r1.prm.dataset import PRMDataset


def evaluate(model, dataloader, device):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0
    total_correct = 0
    total_samples = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            scores = batch["scores"].to(device)

            outputs = model(input_ids, attention_mask, labels=labels, scores=scores)
            total_loss += outputs["loss"].item() * input_ids.size(0)

            preds = outputs["class_logits"].argmax(dim=-1)
            total_correct += (preds == labels).sum().item()
            total_samples += input_ids.size(0)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    accuracy = total_correct / max(total_samples, 1)
    avg_loss = total_loss / max(total_samples, 1)

    # Per-class accuracy
    from collections import Counter
    idx_to_label = {0: "helpful", 1: "redundant", 2: "harmful"}
    per_class = {}
    for cls_idx in range(3):
        mask = [i for i, l in enumerate(all_labels) if l == cls_idx]
        if mask:
            cls_correct = sum(1 for i in mask if all_preds[i] == cls_idx)
            per_class[idx_to_label[cls_idx]] = cls_correct / len(mask)
        else:
            per_class[idx_to_label[cls_idx]] = 0.0

    model.train()
    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "per_class_accuracy": per_class,
    }


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading PRM from {args.model_path}...")
    model = ProcessRewardModel(
        model_path=args.model_path,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout,
    )
    model = model.to(device)

    # Load dataset
    dataset = PRMDataset(args.data_path, tokenizer, max_length=args.max_length)

    # Split into train/val
    val_size = min(int(len(dataset) * 0.1), 500)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    # Optimizer
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n], "lr": args.learning_rate},
        {"params": [p for n, p in model.named_parameters() if "backbone" in n], "lr": args.learning_rate * 0.1},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    os.makedirs(args.output_dir, exist_ok=True)
    best_accuracy = 0.0
    training_log = []

    print(f"\nTraining PRM:")
    print(f"  Train samples: {train_size}")
    print(f"  Val samples: {val_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Total steps: {total_steps}")

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        epoch_steps = 0
        start_time = time.time()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            scores = batch["scores"].to(device)

            outputs = model(input_ids, attention_mask, labels=labels, scores=scores)
            loss = outputs["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            epoch_steps += 1

            if (step + 1) % args.log_every == 0:
                avg_loss = epoch_loss / epoch_steps
                elapsed = time.time() - start_time
                print(
                    f"  Epoch {epoch+1}/{args.epochs} | Step {step+1}/{len(train_loader)} | "
                    f"Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.2e} | "
                    f"Time: {elapsed:.0f}s"
                )

        # Validate
        val_metrics = evaluate(model, val_loader, device)
        epoch_time = time.time() - start_time

        log_entry = {
            "epoch": epoch + 1,
            "train_loss": epoch_loss / epoch_steps,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_per_class": val_metrics["per_class_accuracy"],
            "epoch_time": epoch_time,
        }
        training_log.append(log_entry)

        print(
            f"\n  Epoch {epoch+1} Summary: "
            f"train_loss={log_entry['train_loss']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.1%} | "
            f"per_class={val_metrics['per_class_accuracy']} | "
            f"time={epoch_time:.0f}s\n"
        )

        # Save best model
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            save_path = os.path.join(args.output_dir, "best_model")
            os.makedirs(save_path, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(save_path, "model.pt"))
            tokenizer.save_pretrained(save_path)
            print(f"  Saved best model (acc={best_accuracy:.1%}) to {save_path}")

    # Save final model
    final_path = os.path.join(args.output_dir, "final_model")
    os.makedirs(final_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(final_path, "model.pt"))
    tokenizer.save_pretrained(final_path)

    # Save training log
    with open(os.path.join(args.output_dir, "training_log.json"), "w") as f:
        json.dump(training_log, f, indent=2)

    print(f"\nTraining complete. Best val accuracy: {best_accuracy:.1%}")
    print(f"Models saved to {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train Process Reward Model")
    parser.add_argument("--model_path", type=str, default="/home/qianxiyu/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--data_path", type=str, required=True, help="PRM training data JSONL")
    parser.add_argument("--output_dir", type=str, default="checkpoints/prm_v1")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze backbone weights")
    parser.add_argument("--log_every", type=int, default=50)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
