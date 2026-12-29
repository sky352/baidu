#!/usr/bin/env python
"""Minimal supervised training skeleton for Value Head / Value-aware PRM."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import functools
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

import torch
import torch.distributed as dist
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from torch.distributed.fsdp import (
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler, random_split
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.trainer_pt_utils import get_module_class_from_name


def disable_broken_awq_dispatch() -> None:
    """Work around environments where peft sees awq installed but unusable."""
    try:
        import peft.import_utils as peft_import_utils

        peft_import_utils.is_auto_awq_available = lambda: False
        import peft.tuners.lora.awq as peft_awq

        peft_awq.is_auto_awq_available = lambda: False
    except Exception:
        pass


def is_dist_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_initialized() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def log_info(payload: dict[str, Any]) -> None:
    if is_main_process():
        print(payload)


def maybe_barrier() -> None:
    if is_dist_initialized():
        dist.barrier()


def setup_runtime(args) -> tuple[torch.device, bool]:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    launch_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if launch_world_size > 1 and not args.use_fsdp:
        raise ValueError("Distributed launch detected. Use --use_fsdp with torchrun.")

    if not args.use_fsdp:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu"), False

    missing = [key for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK") if key not in os.environ]
    if missing:
        raise ValueError(
            "--use_fsdp requires torchrun/torch.distributed env vars. "
            f"Missing: {missing}"
        )
    if not torch.cuda.is_available():
        raise ValueError("FSDP training requires CUDA.")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(minutes=args.dist_timeout_minutes),
    )
    return torch.device("cuda", local_rank), True


def cleanup_runtime() -> None:
    if is_dist_initialized():
        dist.destroy_process_group()


class DistributedEvalSampler(Sampler[int]):
    """Shard eval data across ranks without padding duplicates."""

    def __init__(self, dataset: Dataset[Any], num_replicas: int, rank: int):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        indices = range(len(self.dataset))
        return iter(indices[self.rank :: self.num_replicas])

    def __len__(self) -> int:
        total = len(self.dataset)
        if total <= self.rank:
            return 0
        return (total - self.rank + self.num_replicas - 1) // self.num_replicas


class TrajectoryBatchSampler(BatchSampler):
    """Yield batches that keep all samples from the same trajectory together."""

    def __init__(
        self,
        dataset,
        trajectories_per_batch: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int = 42,
        num_replicas: int = 1,
        rank: int = 0,
    ):
        if trajectories_per_batch < 1:
            raise ValueError("trajectories_per_batch must be >= 1")
        self.dataset = dataset
        self.trajectories_per_batch = trajectories_per_batch
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0

        base_dataset = dataset.dataset if hasattr(dataset, "dataset") else dataset
        base_indices = dataset.indices if hasattr(dataset, "indices") else list(range(len(base_dataset)))
        self.trajectory_to_indices: dict[int, list[int]] = {}
        self.local_rows: dict[int, dict[str, Any]] = {}
        for local_idx, base_idx in enumerate(base_indices):
            row = base_dataset.rows[base_idx]
            self.local_rows[local_idx] = row
            traj_id = int(row["trajectory_id"])
            self.trajectory_to_indices.setdefault(traj_id, []).append(local_idx)

        for traj_id, local_indices in self.trajectory_to_indices.items():
            local_indices.sort(key=lambda idx: int(self.local_rows[idx]["step_idx"]))
        self.trajectory_ids = list(self.trajectory_to_indices)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _local_trajectory_ids(self) -> list[int]:
        traj_ids = list(self.trajectory_ids)
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(len(traj_ids), generator=generator).tolist()
            traj_ids = [traj_ids[i] for i in order]
        return traj_ids[self.rank :: self.num_replicas]

    def __iter__(self):
        local_traj_ids = self._local_trajectory_ids()
        batch: list[int] = []
        traj_count = 0
        for traj_id in local_traj_ids:
            batch.extend(self.trajectory_to_indices[traj_id])
            traj_count += 1
            if traj_count == self.trajectories_per_batch:
                yield batch
                batch = []
                traj_count = 0
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        local_count = len(self.trajectory_ids[self.rank :: self.num_replicas])
        if self.drop_last:
            return local_count // self.trajectories_per_batch
        return math.ceil(local_count / self.trajectories_per_batch)


class ValueDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int = 2048):
        self.rows = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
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
            "sample_weight": torch.tensor(float(row.get("sample_weight", 1.0)), dtype=torch.float32),
            "trajectory_id": torch.tensor(int(row["trajectory_id"]), dtype=torch.long),
            "step_idx": torch.tensor(int(row["step_idx"]), dtype=torch.long),
        }


class ValueHeadModel(nn.Module):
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
        backbone_dtype = next(self.backbone.parameters()).dtype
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
            self.backbone = self.backbone.to(dtype=backbone_dtype)
            self.backbone.print_trainable_parameters()
        hidden_size = self.backbone.config.hidden_size
        head_dtype = next(self.backbone.parameters()).dtype
        self.dropout = nn.Dropout(dropout)
        self.value_head = nn.Linear(hidden_size, 1, dtype=head_dtype)
        self.cls_head = nn.Linear(hidden_size, 1, dtype=head_dtype)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        pooled = hidden[batch_idx, seq_lengths]
        pooled = self.dropout(pooled.to(dtype=self.value_head.weight.dtype))
        value = self.value_head(pooled).squeeze(-1)
        logit = self.cls_head(pooled).squeeze(-1)
        return value, logit


def compute_loss(
    value_pred,
    cls_logit,
    batch,
    alpha_cls: float = 0.5,
    cls_pos_weight: float = 1.0,
    regression_weight: float = 1.0,
    pairwise_weight: float = 0.0,
    ranking_margin: float = 0.0,
):
    weight = batch["sample_weight"]
    target_value = batch["target_value"]
    target_label = batch["target_label"]
    value_pred = value_pred.float()
    cls_logit = cls_logit.float()

    value_loss = nn.functional.huber_loss(value_pred, target_value, reduction="none")
    pos_weight = torch.tensor(cls_pos_weight, device=cls_logit.device, dtype=cls_logit.dtype)
    cls_loss = nn.functional.binary_cross_entropy_with_logits(
        cls_logit,
        target_label,
        reduction="none",
        pos_weight=pos_weight,
    )
    weighted_value_loss = (value_loss * weight).sum() / weight.sum().clamp_min(1e-8)
    weighted_cls_loss = (cls_loss * weight).sum() / weight.sum().clamp_min(1e-8)
    pairwise_loss, pair_count = compute_pairwise_ranking_loss(
        value_pred,
        batch,
        ranking_margin=ranking_margin,
    )
    total_loss = regression_weight * weighted_value_loss + alpha_cls * weighted_cls_loss + pairwise_weight * pairwise_loss
    stats = {
        "value_loss": value_loss.mean().item(),
        "cls_loss": cls_loss.mean().item(),
        "pairwise_loss": pairwise_loss.item(),
        "pair_count": pair_count,
        "weighted_value_loss": weighted_value_loss.item(),
        "weighted_cls_loss": weighted_cls_loss.item(),
    }
    return total_loss, stats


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


def get_local_fsdp_wrap_policy(module, config=None, is_lora: bool = False):
    if config is None:
        config = {}

    if config.get("disable", False):
        return None

    default_transformer_cls_names_to_wrap = getattr(module, "_no_split_modules", None)
    fsdp_transformer_layer_cls_to_wrap = config.get(
        "transformer_layer_cls_to_wrap",
        default_transformer_cls_names_to_wrap,
    )
    min_num_params = config.get("min_num_params", 0)
    policies = []

    from torch.distributed.fsdp.wrap import (
        _or_policy,
        lambda_auto_wrap_policy,
        transformer_auto_wrap_policy,
    )

    if is_lora:

        def lambda_policy_fn(leaf_module):
            if (
                len(list(leaf_module.named_children())) == 0
                and getattr(leaf_module, "weight", None) is not None
                and leaf_module.weight.requires_grad
            ):
                return True
            return False

        policies.append(functools.partial(lambda_auto_wrap_policy, lambda_fn=lambda_policy_fn))

    if min_num_params > 0:
        policies.append(functools.partial(size_based_auto_wrap_policy, min_num_params=min_num_params))
    elif fsdp_transformer_layer_cls_to_wrap is not None:
        transformer_cls_to_wrap = set()
        for layer_class in fsdp_transformer_layer_cls_to_wrap:
            transformer_cls = get_module_class_from_name(module, layer_class)
            if transformer_cls is None:
                raise ValueError(f"Could not find transformer layer class to wrap: {layer_class}")
            transformer_cls_to_wrap.add(transformer_cls)
        policies.append(
            functools.partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls=transformer_cls_to_wrap,
            )
        )

    if not policies:
        return None
    return functools.partial(_or_policy, policies=policies)


def build_datasets(args, tokenizer):
    if args.train_path:
        train_ds = ValueDataset(args.train_path, tokenizer, max_length=args.max_length)
        val_ds = ValueDataset(args.val_path, tokenizer, max_length=args.max_length) if args.val_path else None
        test_ds = ValueDataset(args.test_path, tokenizer, max_length=args.max_length) if args.test_path else None
    else:
        dataset = ValueDataset(args.data_path, tokenizer, max_length=args.max_length)
        val_size = min(int(len(dataset) * 0.1), 500)
        train_size = len(dataset) - val_size
        generator = torch.Generator().manual_seed(args.seed)
        train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)
        test_ds = None
    return train_ds, val_ds, test_ds


def build_loader(
    dataset,
    batch_size: int | None,
    shuffle: bool,
    sampler,
    batch_sampler,
    num_workers: int,
):
    if dataset is None:
        return None
    kwargs = {
        "dataset": dataset,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": False,
    }
    if batch_sampler is not None:
        kwargs["batch_sampler"] = batch_sampler
    else:
        kwargs["batch_size"] = batch_size
        kwargs["shuffle"] = shuffle if sampler is None else False
        kwargs["sampler"] = sampler
    return DataLoader(**kwargs)


def should_use_trajectory_batching(args) -> bool:
    return args.group_by_trajectory or args.pairwise_weight > 0.0


def build_dataloaders(args, tokenizer, distributed: bool = False):
    train_ds, val_ds, test_ds = build_datasets(args, tokenizer)
    world_size = get_world_size()
    rank = get_rank()
    use_trajectory_batching = should_use_trajectory_batching(args)

    if use_trajectory_batching:
        train_sampler = TrajectoryBatchSampler(
            train_ds,
            trajectories_per_batch=args.trajectory_batch_size,
            shuffle=True,
            drop_last=False,
            seed=args.seed,
            num_replicas=world_size if distributed else 1,
            rank=rank if distributed else 0,
        )
        val_sampler = (
            TrajectoryBatchSampler(
                val_ds,
                trajectories_per_batch=args.eval_trajectory_batch_size,
                shuffle=False,
                drop_last=False,
                seed=args.seed,
                num_replicas=world_size if distributed else 1,
                rank=rank if distributed else 0,
            )
            if val_ds is not None
            else None
        )
        test_sampler = (
            TrajectoryBatchSampler(
                test_ds,
                trajectories_per_batch=args.eval_trajectory_batch_size,
                shuffle=False,
                drop_last=False,
                seed=args.seed,
                num_replicas=world_size if distributed else 1,
                rank=rank if distributed else 0,
            )
            if test_ds is not None
            else None
        )
        train_loader = build_loader(
            train_ds,
            batch_size=None,
            shuffle=False,
            sampler=None,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
        )
        val_loader = build_loader(
            val_ds,
            batch_size=None,
            shuffle=False,
            sampler=None,
            batch_sampler=val_sampler,
            num_workers=args.num_workers,
        )
        test_loader = build_loader(
            test_ds,
            batch_size=None,
            shuffle=False,
            sampler=None,
            batch_sampler=test_sampler,
            num_workers=args.num_workers,
        )
    else:
        train_sampler = (
            DistributedSampler(
                train_ds,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                drop_last=False,
                seed=args.seed,
            )
            if distributed
            else None
        )
        val_sampler = (
            DistributedEvalSampler(val_ds, num_replicas=world_size, rank=rank)
            if distributed and val_ds is not None
            else None
        )
        test_sampler = (
            DistributedEvalSampler(test_ds, num_replicas=world_size, rank=rank)
            if distributed and test_ds is not None
            else None
        )

        train_loader = build_loader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            sampler=train_sampler,
            batch_sampler=None,
            num_workers=args.num_workers,
        )
        val_loader = build_loader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            batch_sampler=None,
            num_workers=args.num_workers,
        )
        test_loader = build_loader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=test_sampler,
            batch_sampler=None,
            num_workers=args.num_workers,
        )
    return train_loader, val_loader, test_loader, train_sampler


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


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def compute_pairwise_ranking_loss(
    value_pred: torch.Tensor,
    batch: dict[str, torch.Tensor],
    ranking_margin: float = 0.0,
) -> tuple[torch.Tensor, int]:
    preds = value_pred.float()
    targets = batch["target_value"].float()
    weights = batch["sample_weight"].float()
    trajectory_ids = batch["trajectory_id"]
    step_idx = batch["step_idx"]

    total_loss = preds.new_zeros(())
    total_weight = preds.new_zeros(())
    total_pairs = 0
    for traj_id in torch.unique(trajectory_ids):
        traj_mask = trajectory_ids == traj_id
        traj_indices = torch.nonzero(traj_mask, as_tuple=False).squeeze(-1)
        if traj_indices.numel() < 2:
            continue
        traj_indices = traj_indices[torch.argsort(step_idx[traj_indices])]
        traj_preds = preds[traj_indices]
        traj_targets = targets[traj_indices]
        traj_weights = weights[traj_indices]
        row_idx, col_idx = torch.triu_indices(
            traj_preds.numel(),
            traj_preds.numel(),
            offset=1,
            device=traj_preds.device,
        )
        target_diff = traj_targets[row_idx] - traj_targets[col_idx]
        comparable_mask = target_diff.abs() > 1e-8
        if not comparable_mask.any():
            continue
        row_idx = row_idx[comparable_mask]
        col_idx = col_idx[comparable_mask]
        target_diff = target_diff[comparable_mask]
        sign = torch.sign(target_diff)
        pred_diff = traj_preds[row_idx] - traj_preds[col_idx]
        pair_loss = nn.functional.softplus(ranking_margin - sign * pred_diff)
        pair_weight = torch.sqrt((traj_weights[row_idx] * traj_weights[col_idx]).clamp_min(0.0))
        pair_weight = pair_weight * target_diff.abs()
        positive_weight = pair_weight > 0
        if not positive_weight.any():
            continue
        pair_loss = pair_loss[positive_weight]
        pair_weight = pair_weight[positive_weight]
        total_loss += (pair_loss * pair_weight).sum()
        total_weight += pair_weight.sum()
        total_pairs += int(positive_weight.sum().item())

    if total_pairs == 0 or total_weight.item() <= 0:
        return preds.new_zeros(()), 0
    return total_loss / total_weight.clamp_min(1e-8), total_pairs


def compute_pairwise_accuracy(
    preds: list[float],
    targets: list[float],
    trajectory_ids: list[int],
    step_indices: list[int],
    sample_weights: list[float],
    adjacent_only: bool = False,
) -> tuple[float, int]:
    rows_by_traj: dict[int, list[tuple[int, float, float, float]]] = {}
    for pred, target, traj_id, step_idx, weight in zip(preds, targets, trajectory_ids, step_indices, sample_weights):
        rows_by_traj.setdefault(int(traj_id), []).append((int(step_idx), float(pred), float(target), float(weight)))

    score_sum = 0.0
    weight_sum = 0.0
    pair_count = 0
    for rows in rows_by_traj.values():
        rows.sort(key=lambda x: x[0])
        if len(rows) < 2:
            continue
        if adjacent_only:
            pairs = [(rows[i], rows[i + 1]) for i in range(len(rows) - 1)]
        else:
            pairs = []
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    pairs.append((rows[i], rows[j]))
        for left, right in pairs:
            _, pred_left, target_left, weight_left = left
            _, pred_right, target_right, weight_right = right
            target_diff = target_left - target_right
            if abs(target_diff) <= 1e-8:
                continue
            pair_weight = math.sqrt(max(weight_left, 0.0) * max(weight_right, 0.0)) * abs(target_diff)
            if pair_weight <= 0:
                continue
            pred_diff = pred_left - pred_right
            if abs(pred_diff) <= 1e-8:
                pair_score = 0.5
            else:
                pair_score = 1.0 if pred_diff * target_diff > 0 else 0.0
            score_sum += pair_score * pair_weight
            weight_sum += pair_weight
            pair_count += 1

    if pair_count == 0 or weight_sum <= 0:
        return float("nan"), 0
    return score_sum / weight_sum, pair_count


def evaluate(
    model,
    loader,
    device,
    alpha_cls: float = 0.5,
    cls_pos_weight: float = 1.0,
    regression_weight: float = 1.0,
    pairwise_weight: float = 0.0,
    ranking_margin: float = 0.0,
    distributed: bool = False,
):
    if loader is None:
        return None

    model.eval()
    total_loss = 0.0
    total_value_loss = 0.0
    total_cls_loss = 0.0
    total_pairwise_loss = 0.0
    total_pair_count = 0
    total_batches = 0
    all_value_preds = []
    all_value_targets = []
    all_cls_probs = []
    all_cls_targets = []
    all_trajectory_ids = []
    all_step_indices = []
    all_sample_weights = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            value_pred, cls_logit = model(batch["input_ids"], batch["attention_mask"])
            loss, stats = compute_loss(
                value_pred,
                cls_logit,
                batch,
                alpha_cls=alpha_cls,
                cls_pos_weight=cls_pos_weight,
                regression_weight=regression_weight,
                pairwise_weight=pairwise_weight,
                ranking_margin=ranking_margin,
            )
            total_loss += loss.item()
            total_value_loss += stats["value_loss"]
            total_cls_loss += stats["cls_loss"]
            total_pairwise_loss += stats["pairwise_loss"]
            total_pair_count += stats["pair_count"]
            total_batches += 1
            all_value_preds.extend(value_pred.detach().cpu().tolist())
            all_value_targets.extend(batch["target_value"].detach().cpu().tolist())
            all_cls_probs.extend(torch.sigmoid(cls_logit).detach().cpu().tolist())
            all_cls_targets.extend(batch["target_label"].detach().cpu().int().tolist())
            all_trajectory_ids.extend(batch["trajectory_id"].detach().cpu().tolist())
            all_step_indices.extend(batch["step_idx"].detach().cpu().tolist())
            all_sample_weights.extend(batch["sample_weight"].detach().cpu().tolist())

    if distributed:
        gathered: list[dict[str, Any] | None] = [None for _ in range(get_world_size())]
        dist.all_gather_object(
            gathered,
            {
                "total_loss": total_loss,
                "total_value_loss": total_value_loss,
                "total_cls_loss": total_cls_loss,
                "total_pairwise_loss": total_pairwise_loss,
                "total_pair_count": total_pair_count,
                "total_batches": total_batches,
                "value_preds": all_value_preds,
                "value_targets": all_value_targets,
                "cls_probs": all_cls_probs,
                "cls_targets": all_cls_targets,
                "trajectory_ids": all_trajectory_ids,
                "step_indices": all_step_indices,
                "sample_weights": all_sample_weights,
            },
        )
        total_loss = 0.0
        total_value_loss = 0.0
        total_cls_loss = 0.0
        total_pairwise_loss = 0.0
        total_pair_count = 0
        total_batches = 0
        all_value_preds = []
        all_value_targets = []
        all_cls_probs = []
        all_cls_targets = []
        all_trajectory_ids = []
        all_step_indices = []
        all_sample_weights = []
        for payload in gathered:
            if payload is None:
                continue
            total_loss += float(payload["total_loss"])
            total_value_loss += float(payload["total_value_loss"])
            total_cls_loss += float(payload["total_cls_loss"])
            total_pairwise_loss += float(payload["total_pairwise_loss"])
            total_pair_count += int(payload["total_pair_count"])
            total_batches += int(payload["total_batches"])
            all_value_preds.extend(payload["value_preds"])
            all_value_targets.extend(payload["value_targets"])
            all_cls_probs.extend(payload["cls_probs"])
            all_cls_targets.extend(payload["cls_targets"])
            all_trajectory_ids.extend(payload["trajectory_ids"])
            all_step_indices.extend(payload["step_indices"])
            all_sample_weights.extend(payload["sample_weights"])

    model.train()
    cls_pred = [1 if p >= 0.5 else 0 for p in all_cls_probs]
    rmse = (
        sum((p - y) ** 2 for p, y in zip(all_value_preds, all_value_targets)) / max(len(all_value_preds), 1)
    ) ** 0.5
    cls_metrics = binary_cls_metrics(all_cls_targets, cls_pred)
    pairwise_acc, pairwise_pairs = compute_pairwise_accuracy(
        all_value_preds,
        all_value_targets,
        all_trajectory_ids,
        all_step_indices,
        all_sample_weights,
        adjacent_only=False,
    )
    adjacent_pairwise_acc, adjacent_pairs = compute_pairwise_accuracy(
        all_value_preds,
        all_value_targets,
        all_trajectory_ids,
        all_step_indices,
        all_sample_weights,
        adjacent_only=True,
    )
    return {
        "loss": total_loss / max(total_batches, 1),
        "value_loss": total_value_loss / max(total_batches, 1),
        "cls_loss": total_cls_loss / max(total_batches, 1),
        "pairwise_loss": total_pairwise_loss / max(total_batches, 1),
        "pair_count": total_pair_count,
        "rmse": rmse,
        "pearson": pearson(all_value_preds, all_value_targets),
        "pairwise_accuracy": pairwise_acc,
        "pairwise_pairs": pairwise_pairs,
        "adjacent_pairwise_accuracy": adjacent_pairwise_acc,
        "adjacent_pairwise_pairs": adjacent_pairs,
        "accuracy": cls_metrics["accuracy"],
        "f1": cls_metrics["f1"],
        "precision": cls_metrics["precision"],
        "recall": cls_metrics["recall"],
    }


def build_fsdp_wrap_policy(model: ValueHeadModel, args):
    if args.fsdp_transformer_layer_cls_to_wrap:
        layer_classes = [item.strip() for item in args.fsdp_transformer_layer_cls_to_wrap.split(",") if item.strip()]
    else:
        layer_classes = list(getattr(model.backbone, "_no_split_modules", []) or [])

    if layer_classes:
        config = {"transformer_layer_cls_to_wrap": layer_classes}
    else:
        min_num_params = args.fsdp_min_num_params if args.fsdp_min_num_params > 0 else 10_000_000
        config = {"min_num_params": min_num_params}

    return get_local_fsdp_wrap_policy(model, config=config, is_lora=args.use_lora)


def maybe_filter_lora_checkpoint(state_dict: dict[str, torch.Tensor], use_lora: bool) -> dict[str, torch.Tensor]:
    if not use_lora:
        return state_dict

    filtered = {}
    for key, value in state_dict.items():
        if (
            ".lora_A." in key
            or ".lora_B." in key
            or "lora_embedding_A" in key
            or "lora_embedding_B" in key
            or "modules_to_save" in key
            or key.startswith("value_head.")
            or key.startswith("cls_head.")
        ):
            filtered[key] = value

    if not filtered:
        raise ValueError("LoRA checkpoint filtering produced an empty state_dict.")
    return filtered


def save_checkpoint(model, raw_model, tokenizer, save_dir: Path, use_lora: bool):
    save_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model, FSDP):
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
            state_dict = model.state_dict()
        if is_main_process():
            state_dict = maybe_filter_lora_checkpoint(state_dict, use_lora=use_lora)
            torch.save(state_dict, save_dir / "model.pt")
            tokenizer.save_pretrained(save_dir)
            (save_dir / "checkpoint_info.json").write_text(
                json.dumps(
                    {
                        "use_lora": use_lora,
                        "checkpoint_type": "lora_adapter_and_heads" if use_lora else "full_state_dict",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
    else:
        if is_main_process():
            state_dict = maybe_filter_lora_checkpoint(raw_model.state_dict(), use_lora=use_lora)
            torch.save(state_dict, save_dir / "model.pt")
            tokenizer.save_pretrained(save_dir)
            (save_dir / "checkpoint_info.json").write_text(
                json.dumps(
                    {
                        "use_lora": use_lora,
                        "checkpoint_type": "lora_adapter_and_heads" if use_lora else "full_state_dict",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
    maybe_barrier()


def train(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device, distributed = setup_runtime(args)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        train_loader, val_loader, test_loader, train_sampler = build_dataloaders(
            args,
            tokenizer,
            distributed=distributed,
        )
        cls_pos_weight = args.cls_pos_weight if args.cls_pos_weight > 0 else infer_cls_pos_weight(train_loader)
        log_info(
            {
                "rank": get_rank(),
                "world_size": get_world_size(),
                "distributed": distributed,
                "device": str(device),
                "batch_size_per_rank": args.batch_size,
                "trajectory_batching": should_use_trajectory_batching(args),
                "trajectory_batch_size_per_rank": args.trajectory_batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "effective_batch_size": args.batch_size * args.grad_accum_steps * get_world_size(),
                "cls_pos_weight": cls_pos_weight,
                "regression_weight": args.regression_weight,
                "pairwise_weight": args.pairwise_weight,
                "ranking_margin": args.ranking_margin,
            }
        )

        model = ValueHeadModel(
            args.model_path,
            dropout=args.dropout,
            gradient_checkpointing=args.gradient_checkpointing,
            use_lora=args.use_lora,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
        if args.init_model_path:
            state_dict = torch.load(args.init_model_path, map_location="cpu")
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing:
                log_info({"init_missing_keys": missing})
            if unexpected:
                log_info({"init_unexpected_keys": unexpected})

        raw_model = model
        if distributed:
            wrap_policy = build_fsdp_wrap_policy(model, args)
            log_info(
                {
                    "fsdp": True,
                    "fsdp_cpu_offload": args.fsdp_cpu_offload,
                    "fsdp_transformer_layer_cls_to_wrap": args.fsdp_transformer_layer_cls_to_wrap or getattr(model.backbone, "_no_split_modules", None),
                    "fsdp_min_num_params": args.fsdp_min_num_params,
                }
            )
            mixed_precision = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
            )
            cpu_offload = CPUOffload(offload_params=True) if args.fsdp_cpu_offload else None
            model = FSDP(
                module=model,
                auto_wrap_policy=wrap_policy,
                sharding_strategy=ShardingStrategy.FULL_SHARD,
                mixed_precision=mixed_precision,
                device_id=torch.cuda.current_device(),
                sync_module_states=True,
                cpu_offload=cpu_offload,
                use_orig_params=False,
            )
        else:
            model = model.to(device)
            if args.use_data_parallel and torch.cuda.is_available():
                num_gpus = torch.cuda.device_count()
                if num_gpus > 1:
                    log_info({"data_parallel_gpus": num_gpus})
                    model = nn.DataParallel(model)
                else:
                    log_info({"data_parallel_gpus": 1, "warning": "use_data_parallel set but only one visible GPU."})

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        update_steps_per_epoch = max(math.ceil(len(train_loader) / max(args.grad_accum_steps, 1)), 1)
        total_steps = update_steps_per_epoch * args.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            int(total_steps * args.warmup_ratio),
            total_steps,
        )

        os.makedirs(args.output_dir, exist_ok=True)
        best_val = float("inf")
        logs = []

        for epoch in range(args.epochs):
            log_info({"phase": "epoch_start", "epoch": epoch + 1})
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            running_value = 0.0
            running_cls = 0.0
            running_pairwise = 0.0
            running_pair_count = 0
            steps = 0
            optimizer_steps = 0
            seen_samples = 0
            epoch_start = time.time()

            for step, batch in enumerate(train_loader, start=1):
                batch = move_batch_to_device(batch, device)
                seen_samples += batch["input_ids"].size(0) * get_world_size()
                should_step = step % args.grad_accum_steps == 0 or step == len(train_loader)
                sync_context = (
                    model.no_sync()
                    if distributed and args.grad_accum_steps > 1 and not should_step
                    else nullcontext()
                )

                with sync_context:
                    value_pred, cls_logit = model(batch["input_ids"], batch["attention_mask"])
                    loss, stats = compute_loss(
                        value_pred,
                        cls_logit,
                        batch,
                        alpha_cls=args.alpha_cls,
                        cls_pos_weight=cls_pos_weight,
                        regression_weight=args.regression_weight,
                        pairwise_weight=args.pairwise_weight,
                        ranking_margin=args.ranking_margin,
                    )
                    (loss / args.grad_accum_steps).backward()

                running_loss += loss.item()
                running_value += stats["value_loss"]
                running_cls += stats["cls_loss"]
                running_pairwise += stats["pairwise_loss"]
                running_pair_count += stats["pair_count"]
                steps += 1

                if should_step:
                    if isinstance(model, FSDP):
                        grad_norm = model.clip_grad_norm_(1.0)
                    else:
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1

                    if args.log_every > 0 and optimizer_steps % args.log_every == 0:
                        elapsed = time.time() - epoch_start
                        grad_norm_value = grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
                        log_info(
                            {
                                "epoch": epoch + 1,
                                "optimizer_step": optimizer_steps,
                                "train_loss_so_far": running_loss / max(steps, 1),
                                "train_value_loss_so_far": running_value / max(steps, 1),
                                "train_cls_loss_so_far": running_cls / max(steps, 1),
                                "train_pairwise_loss_so_far": running_pairwise / max(steps, 1),
                                "train_pair_count_so_far": running_pair_count,
                                "elapsed_sec": elapsed,
                                "samples_per_sec": seen_samples / max(elapsed, 1e-6),
                                "grad_norm": grad_norm_value,
                            }
                        )

            log_info({"phase": "validation_start", "epoch": epoch + 1})
            val_metrics = (
                evaluate(
                    model,
                    val_loader,
                    device,
                    alpha_cls=args.alpha_cls,
                    cls_pos_weight=cls_pos_weight,
                    regression_weight=args.regression_weight,
                    pairwise_weight=args.pairwise_weight,
                    ranking_margin=args.ranking_margin,
                    distributed=distributed,
                )
                if val_loader
                else None
            )
            log_info({"phase": "validation_done", "epoch": epoch + 1})
            epoch_time = time.time() - epoch_start
            train_samples = len(train_loader.dataset)
            log = {
                "epoch": epoch + 1,
                "train_loss": running_loss / max(steps, 1),
                "train_value_loss": running_value / max(steps, 1),
                "train_cls_loss": running_cls / max(steps, 1),
                "train_pairwise_loss": running_pairwise / max(steps, 1),
                "train_pair_count": running_pair_count,
                "epoch_time_sec": epoch_time,
                "train_samples_per_sec": train_samples / max(epoch_time, 1e-6),
                "optimizer_steps": optimizer_steps,
                "val": val_metrics,
            }
            logs.append(log)
            log_info(log)

            current_val = val_metrics["loss"] if val_metrics else log["train_loss"]
            if current_val < best_val:
                best_val = current_val
                save_checkpoint(model, raw_model, tokenizer, Path(args.output_dir) / "best_model", use_lora=args.use_lora)

        if is_main_process():
            with open(Path(args.output_dir) / "training_log.json", "w", encoding="utf-8") as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)

        maybe_barrier()

        if test_loader and is_main_process():
            eval_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            best_model = ValueHeadModel(
                args.model_path,
                dropout=args.dropout,
                gradient_checkpointing=False,
                use_lora=args.use_lora,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
            ).to(eval_device)
            state_dict = torch.load(Path(args.output_dir) / "best_model" / "model.pt", map_location="cpu")
            missing, unexpected = best_model.load_state_dict(state_dict, strict=False)
            if missing:
                log_info({"test_load_missing_keys": missing})
            if unexpected:
                log_info({"test_load_unexpected_keys": unexpected})
            full_test_loader = build_loader(
                test_loader.dataset,
                batch_size=args.batch_size,
                shuffle=False,
                sampler=None,
                num_workers=args.num_workers,
            )
            test_metrics = evaluate(
                best_model,
                full_test_loader,
                eval_device,
                alpha_cls=args.alpha_cls,
                cls_pos_weight=cls_pos_weight,
                regression_weight=args.regression_weight,
                pairwise_weight=args.pairwise_weight,
                ranking_margin=args.ranking_margin,
                distributed=False,
            )
            with open(Path(args.output_dir) / "test_metrics.json", "w", encoding="utf-8") as f:
                json.dump(test_metrics, f, ensure_ascii=False, indent=2)
            print({"test": test_metrics})
    finally:
        cleanup_runtime()


def main():
    parser = argparse.ArgumentParser(description="Train a supervised Value Head model")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--init_model_path", type=str, default="")
    parser.add_argument("--data_path", type=str, default="")
    parser.add_argument("--train_path", type=str, default="")
    parser.add_argument("--val_path", type=str, default="")
    parser.add_argument("--test_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--group_by_trajectory", action="store_true")
    parser.add_argument("--trajectory_batch_size", type=int, default=1)
    parser.add_argument("--eval_trajectory_batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--regression_weight", type=float, default=1.0)
    parser.add_argument("--pairwise_weight", type=float, default=0.0)
    parser.add_argument("--ranking_margin", type=float, default=0.0)
    parser.add_argument("--alpha_cls", type=float, default=0.5)
    parser.add_argument("--cls_pos_weight", type=float, default=-1.0)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dist_timeout_minutes", type=int, default=30)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--use_data_parallel", action="store_true")
    parser.add_argument("--use_fsdp", action="store_true")
    parser.add_argument("--fsdp_cpu_offload", action="store_true")
    parser.add_argument("--fsdp_min_num_params", type=int, default=0)
    parser.add_argument("--fsdp_transformer_layer_cls_to_wrap", type=str, default="")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    args = parser.parse_args()
    if not args.train_path and not args.data_path:
        raise ValueError("Provide either --data_path or --train_path/--val_path/--test_path.")
    if args.grad_accum_steps < 1:
        raise ValueError("--grad_accum_steps must be >= 1.")
    if args.trajectory_batch_size < 1 or args.eval_trajectory_batch_size < 1:
        raise ValueError("trajectory batch sizes must be >= 1.")
    train(args)


if __name__ == "__main__":
    main()
