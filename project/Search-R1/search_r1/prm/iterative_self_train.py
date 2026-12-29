"""
Iterative self-training pipeline for PRM.

After initial PRM training, use the PRM to evaluate new trajectories,
select high-confidence predictions, add them to training data, and
retrain.

Usage:
    python -m search_r1.prm.iterative_self_train \
        --initial_prm checkpoints/prm_v1/best_model \
        --backbone_path /home/qianxiyu/models/Qwen2.5-7B-Instruct \
        --unlabeled_trajectories data/trajectories_unlabeled.jsonl \
        --val_data data/prm_training/prm_val.jsonl \
        --output_dir checkpoints/prm_iterative \
        --rounds 3 \
        --confidence_threshold 0.8
"""

import argparse
import json
import os
import shutil

import torch
from transformers import AutoTokenizer

from search_r1.prm.model import ProcessRewardModel
from search_r1.prm.dataset import PRMDataset, format_prm_input, LABEL_MAP


IDX_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}


def prm_annotate_trajectories(
    model: ProcessRewardModel,
    tokenizer,
    trajectories_path: str,
    confidence_threshold: float,
    max_length: int = 2048,
    device: str = "cuda",
) -> list[dict]:
    """Use PRM to annotate unlabeled trajectories and filter by confidence."""
    new_samples = []

    with open(trajectories_path) as f:
        trajectories = [json.loads(line) for line in f if line.strip()]

    model.eval()
    with torch.no_grad():
        for traj in trajectories:
            question = traj.get("question", "")
            steps = traj.get("steps", [])

            for i, step in enumerate(steps):
                if step.get("action") != "search" and step.get("type") != "search":
                    continue

                prefix = steps[: i + 1]
                text = format_prm_input(question, [
                    {"type": s.get("type", s.get("action", "unknown")),
                     "content": s.get("content", s.get("generated_text", "")),
                     "search_query": s.get("search_query", ""),
                     "search_results": s.get("search_results", s.get("search_results_formatted", ""))}
                    for s in prefix
                ])

                encoding = tokenizer(
                    text, truncation=True, max_length=max_length,
                    return_tensors="pt"
                ).to(device)

                result = model.predict(encoding["input_ids"], encoding["attention_mask"])
                probs = result["class_probs"][0]
                max_prob = probs.max().item()
                pred_class = result["pred_class"][0].item()
                pred_score = result["pred_score"][0].item()

                if max_prob >= confidence_threshold:
                    new_samples.append({
                        "question": question,
                        "trajectory_prefix": [
                            {"type": s.get("type", s.get("action", "unknown")),
                             "content": s.get("content", s.get("generated_text", ""))[:1000]}
                            for s in prefix
                        ],
                        "step_idx": i,
                        "search_query": step.get("search_query", step.get("content", "")),
                        "label": IDX_TO_LABEL[pred_class],
                        "score": float(pred_score),
                        "confidence": float(max_prob),
                        "source": "self_training",
                    })

    return new_samples


def merge_datasets(original_path: str, new_samples: list[dict], output_path: str):
    """Merge original training data with new self-training samples."""
    samples = []
    with open(original_path) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    samples.extend(new_samples)

    with open(output_path, "w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    return len(samples)


def main():
    parser = argparse.ArgumentParser(description="Iterative PRM self-training")
    parser.add_argument("--initial_prm", type=str, required=True, help="Path to initial PRM checkpoint")
    parser.add_argument("--backbone_path", type=str, default="/home/qianxiyu/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--initial_train_data", type=str, required=True, help="Initial PRM training data")
    parser.add_argument("--unlabeled_trajectories", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints/prm_iterative")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--confidence_threshold", type=float, default=0.8)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--epochs_per_round", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.backbone_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    current_prm_path = args.initial_prm
    current_train_data = args.initial_train_data
    log = []

    for round_idx in range(args.rounds):
        print(f"\n{'='*60}")
        print(f"ITERATIVE SELF-TRAINING: Round {round_idx + 1}/{args.rounds}")
        print(f"{'='*60}")

        # Load current PRM
        print(f"Loading PRM from {current_prm_path}...")
        model = ProcessRewardModel(model_path=args.backbone_path)
        state_dict = torch.load(os.path.join(current_prm_path, "model.pt"), map_location="cpu")
        model.load_state_dict(state_dict)
        model = model.to(device)

        # Annotate unlabeled data
        print(f"Annotating unlabeled trajectories (conf >= {args.confidence_threshold})...")
        new_samples = prm_annotate_trajectories(
            model, tokenizer, args.unlabeled_trajectories,
            confidence_threshold=args.confidence_threshold,
            max_length=args.max_length,
            device=str(device),
        )
        print(f"Generated {len(new_samples)} new training samples")

        if len(new_samples) == 0:
            print("No new samples above threshold. Stopping.")
            break

        from collections import Counter
        label_dist = Counter(s["label"] for s in new_samples)
        print(f"New sample distribution: {dict(label_dist)}")

        # Merge datasets
        round_data_path = os.path.join(args.output_dir, f"train_round{round_idx + 1}.jsonl")
        total = merge_datasets(current_train_data, new_samples, round_data_path)
        print(f"Merged dataset: {total} total samples")

        # Retrain
        round_output = os.path.join(args.output_dir, f"round{round_idx + 1}")
        from search_r1.prm.train import train as train_prm

        class TrainArgs:
            model_path = args.backbone_path
            data_path = round_data_path
            output_dir = round_output
            max_length = args.max_length
            epochs = args.epochs_per_round
            batch_size = args.batch_size
            learning_rate = args.learning_rate
            weight_decay = 0.01
            warmup_ratio = 0.1
            dropout = 0.1
            freeze_backbone = False
            log_every = 50

        train_prm(TrainArgs())

        # Update paths for next round
        current_prm_path = os.path.join(round_output, "best_model")
        current_train_data = round_data_path

        round_log = {
            "round": round_idx + 1,
            "new_samples": len(new_samples),
            "total_samples": total,
            "new_label_distribution": dict(label_dist),
        }
        log.append(round_log)
        print(f"Round {round_idx + 1} complete.")

    # Save iteration log
    with open(os.path.join(args.output_dir, "iteration_log.json"), "w") as f:
        json.dump(log, f, indent=2)

    print(f"\nIterative self-training complete. Log saved to {args.output_dir}/iteration_log.json")


if __name__ == "__main__":
    main()
