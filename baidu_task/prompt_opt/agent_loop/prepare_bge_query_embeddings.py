#!/usr/bin/env python
"""Cache local BGE embeddings for labelled prompt-search queries."""

import argparse
from pathlib import Path
import sys
from typing import List

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

PROMPT_OPT_DIR = Path(__file__).resolve().parents[1]
if str(PROMPT_OPT_DIR) not in sys.path:
    sys.path.insert(0, str(PROMPT_OPT_DIR))

from agent_loop.autonomous_diagnostic import embedding_key
from prompt_optimizer import OptimizationConfig, PromptOptimizer
from task_config import load_prompt_task


def encode(model, tokenizer, texts: List[str], batch_size: int, device: str) -> np.ndarray:
    values = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start:start + batch_size], padding=True, truncation=True,
                max_length=512, return_tensors="pt"
            ).to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled, dim=1)
            values.append(pooled.float().cpu().numpy())
    return np.concatenate(values, axis=0) if values else np.empty((0, 0), dtype="float32")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    task = load_prompt_task(args.task_config)
    optimizer = PromptOptimizer(
        llm=None, task=task,
        config=OptimizationConfig(rounds=1, batch_size=1, valid_ratio=0.0, out_dir="."),
        faq_retriever=None,
    )
    unique = {}
    for path in args.input:
        for row in optimizer.load_data(path):
            unique.setdefault(embedding_key(row), row["query"])
    keys, texts = list(unique), list(unique.values())
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModel.from_pretrained(args.model_path, local_files_only=True).to(args.device)
    vectors = encode(model, tokenizer, texts, args.batch_size, args.device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, keys=np.asarray(keys), vectors=vectors.astype("float32"))
    print("cached %d embeddings (%d dims) at %s" % (len(keys), vectors.shape[1], out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
