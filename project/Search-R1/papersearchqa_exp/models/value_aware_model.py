#!/usr/bin/env python
"""Shared dataset/model code for PaperSearchQA value-aware experiments."""

from __future__ import annotations

import json
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoModel
from peft import LoraConfig, TaskType, get_peft_model


def disable_broken_awq_dispatch() -> None:
    """Work around environments where peft sees awq installed but unusable."""
    try:
        import peft.import_utils as peft_import_utils

        peft_import_utils.is_auto_awq_available = lambda: False
        import peft.tuners.lora.awq as peft_awq

        peft_awq.is_auto_awq_available = lambda: False
    except Exception:
        pass


class ValueAwareDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int = 2048):
        self.rows = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        enc = self.tokenizer(
            row["input_text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "target_value": torch.tensor(float(row["target_value"]), dtype=torch.float32),
            "target_label": torch.tensor(int(row["target_label"]), dtype=torch.float32),
            "target_quality": torch.tensor(float(row.get("target_quality", 0.0)), dtype=torch.float32),
            "sample_weight": torch.tensor(float(row.get("sample_weight", 1.0)), dtype=torch.float32),
        }


class ValueAwareModel(nn.Module):
    def __init__(
        self,
        model_path: str,
        dropout: float = 0.1,
        gradient_checkpointing: bool = True,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
    ):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
        )
        if hasattr(self.backbone.config, "use_cache"):
            self.backbone.config.use_cache = False
        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()
        if use_lora:
            disable_broken_awq_dispatch()
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, lora_config)
            self.backbone.print_trainable_parameters()
        hidden_size = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.value_head = nn.Linear(hidden_size, 1)
        self.cls_head = nn.Linear(hidden_size, 1)
        self.quality_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        pooled = hidden[batch_idx, seq_lengths]
        pooled = self.dropout(pooled.float())
        value = self.value_head(pooled).squeeze(-1)
        logit = self.cls_head(pooled).squeeze(-1)
        quality = self.quality_head(pooled).squeeze(-1)
        return value, logit, quality


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = sum((x - mx) ** 2 for x in xs) ** 0.5
    den_y = sum((y - my) ** 2 for y in ys) ** 0.5
    if den_x == 0 or den_y == 0:
        return float("nan")
    return num / (den_x * den_y)


def rmse(xs: list[float], ys: list[float]) -> float:
    if not xs:
        return float("nan")
    return (sum((x - y) ** 2 for x, y in zip(xs, ys)) / len(xs)) ** 0.5


def regression_summary(preds: list[float], targets: list[float]) -> dict[str, Any]:
    mae = sum(abs(x - y) for x, y in zip(preds, targets)) / max(len(preds), 1)
    return {
        "n": len(preds),
        "rmse": rmse(preds, targets),
        "mae": mae,
        "pearson": pearson(preds, targets),
        "pred_mean": sum(preds) / max(len(preds), 1),
        "target_mean": sum(targets) / max(len(targets), 1),
    }
