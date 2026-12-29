"""
Dataset for PRM training.

Loads annotated search step data (from self-eval or counterfactual annotation)
and formats it as input for the ProcessRewardModel.
"""

import json
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


LABEL_MAP = {"helpful": 0, "redundant": 1, "harmful": 2}


def format_prm_input(question: str, trajectory_prefix: list[dict]) -> str:
    """Format a trajectory prefix into a single text string for PRM input.

    Uses the same tag format as Search-R1 trajectories:
    <question>...</question> <step>...</step> ...
    """
    parts = [f"<question>{question}</question>"]

    for step in trajectory_prefix:
        step_type = step.get("type", "unknown")
        content = step.get("content", "")
        if step_type == "think":
            parts.append(f"<think>{content}</think>")
        elif step_type == "search":
            query = step.get("search_query", content)
            results = step.get("search_results", "")
            if isinstance(results, list):
                results = "\n".join(results[:5])
            parts.append(f"<search>{query}</search>")
            parts.append(f"<information>{results}</information>")

    return "\n".join(parts)


class PRMDataset(Dataset):
    """Dataset for Process Reward Model training."""

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        with open(data_path) as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))

        print(f"Loaded {len(self.samples)} PRM training samples from {data_path}")

        # Print label distribution
        from collections import Counter
        label_dist = Counter(s["label"] for s in self.samples)
        print(f"Label distribution: {dict(label_dist)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        text = format_prm_input(
            question=sample["question"],
            trajectory_prefix=sample.get("trajectory_prefix", []),
        )

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        label = LABEL_MAP.get(sample["label"], 1)  # default to redundant
        score = sample.get("score", 0.0)

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
            "scores": torch.tensor(score, dtype=torch.float32),
        }
