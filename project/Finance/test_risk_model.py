#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Qwen3 LoRA 微调：中医养生三分类
- 输入数据：JSON list
- 只使用字段：query, 人工确认
- 切分比例：train=0.8, test=0.2
- 任务形式：CausalLM 指令微调
- 训练后输出：
    1) LoRA 权重目录
    2) tokenizer
    3) label mapping
    4) test 预测结果 JSONL
    5) test 指标 metrics.json
"""

import os
import json
import math
import random
import inspect
from dataclasses import dataclass
from typing import Dict, List, Any

import torch
from torch.utils.data import Dataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    set_seed,
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


# =========================
# 配置区
# =========================
DATA_PATH = "/ssd3/qianxiyu/task/yangsheng_task/mtk_yangsheng_intention_dataset.json"
BASE_MODEL_PATH = "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507"   # 改成你的基础模型路径
OUTPUT_DIR = "./qwen3_yangsheng_lora_final"

MAX_LENGTH = 256
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

# 训练超参
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4
PER_DEVICE_TRAIN_BATCH_SIZE = 2
PER_DEVICE_EVAL_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 10
EVAL_STEPS = 100
SAVE_STEPS = 100
SAVE_TOTAL_LIMIT = 2

# LoRA 超参
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# 如果显存紧张可打开
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
USE_FP16 = torch.cuda.is_available() and (not USE_BF16)


# =========================
# 标签定义
# =========================
LABELS = ["养生", "泛健康非养生", "非养生"]
LABEL2ID = {x: i for i, x in enumerate(LABELS)}
ID2LABEL = {i: x for x, i in LABEL2ID.items()}


# =========================
# Prompt 模板
# =========================
SYSTEM_PROMPT = """你是一个中医养生意图分类器。
请根据用户输入的 query，将其分类为以下三个标签之一：
1. 养生
2. 泛健康非养生
3. 非养生

你必须只输出一个标签，不要输出解释，不要输出其他内容。"""


def build_prompt(query: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{query}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def build_full_text(query: str, label: str) -> str:
    return build_prompt(query) + label + "<|im_end|>"


# =========================
# 数据处理
# =========================
def load_raw_data(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("输入文件必须是 JSON list")

    cleaned = []
    for item in data:
        if not isinstance(item, dict):
            continue

        query = str(item.get("query", "")).strip()
        label = str(item.get("人工确认", "")).strip()

        if not query or not label:
            continue
        if label not in LABEL2ID:
            continue

        cleaned.append({
            "query": query,
            "label_text": label,
            "label_id": LABEL2ID[label],
        })

    if not cleaned:
        raise ValueError("清洗后没有可用数据，请检查 query / 人工确认 字段")

    return cleaned


def save_json(obj: Any, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


@dataclass
class SampleForEval:
    query: str
    label_text: str
    label_id: int


class SupervisedDataset(Dataset):
    def __init__(self, data: List[Dict[str, Any]], tokenizer, max_length: int = 256):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        query = item["query"]
        label_text = item["label_text"]

        prompt_text = build_prompt(query)
        full_text = build_full_text(query, label_text)

        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )["input_ids"]

        full_ids = self.tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )["input_ids"]

        input_ids = full_ids
        attention_mask = [1] * len(input_ids)

        labels = full_ids.copy()
        prompt_len = min(len(prompt_ids), len(labels))
        for i in range(prompt_len):
            labels[i] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# =========================
# 模型加载
# =========================
def find_lora_target_modules(model) -> List[str]:
    candidates = set()
    for name, module in model.named_modules():
        module_name = name.split(".")[-1]
        if any(
            key in module_name.lower()
            for key in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        ):
            candidates.add(module_name)

    if not candidates:
        # 兜底
        candidates = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

    return sorted(list(candidates))


def load_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_path: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if USE_BF16 else (torch.float16 if USE_FP16 else torch.float32),
        device_map="auto",
    )

    model.config.use_cache = False

    target_modules = find_lora_target_modules(model)
    print(f"LoRA target modules: {target_modules}")

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=target_modules,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# =========================
# TrainingArguments 兼容
# =========================
def build_training_args(output_dir: str):
    sig = inspect.signature(TrainingArguments.__init__)
    params = sig.parameters

    common_args = dict(
        output_dir=output_dir,
        overwrite_output_dir=True,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
    )

    if "bf16" in params:
        common_args["bf16"] = USE_BF16
    if "fp16" in params:
        common_args["fp16"] = USE_FP16
    if "save_strategy" in params:
        common_args["save_strategy"] = "steps"

    # 兼容老/新 transformers
    if "eval_strategy" in params:
        common_args["eval_strategy"] = "steps"
        common_args["eval_steps"] = EVAL_STEPS
    elif "evaluation_strategy" in params:
        common_args["evaluation_strategy"] = "steps"
        common_args["eval_steps"] = EVAL_STEPS

    return TrainingArguments(**common_args)


# =========================
# 预测与评估
# =========================
def extract_label_from_text(text: str) -> str:
    text = text.strip()
    for label in LABELS:
        if label in text:
            return label
    return "解析失败"


@torch.no_grad()
def predict_one(model, tokenizer, query: str, max_new_tokens: int = 8) -> str:
    prompt = build_prompt(query)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    pred_label = extract_label_from_text(text)
    return pred_label


def evaluate_model(model, tokenizer, test_data: List[Dict[str, Any]], save_path: str):
    y_true = []
    y_pred = []
    rows = []

    for item in test_data:
        query = item["query"]
        true_label = item["label_text"]
        pred_label = predict_one(model, tokenizer, query)

        y_true.append(true_label)
        y_pred.append(pred_label)

        rows.append({
            "query": query,
            "true_label": true_label,
            "pred_label": pred_label,
            "correct": pred_label == true_label,
        })

    with open(save_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    valid_mask = [p in LABEL2ID for p in y_pred]
    y_true_valid = [t for t, m in zip(y_true, valid_mask) if m]
    y_pred_valid = [p for p, m in zip(y_pred, valid_mask) if m]

    metrics = {}

    if len(y_true_valid) > 0:
        acc = accuracy_score(y_true_valid, y_pred_valid)
        p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true_valid, y_pred_valid, average="macro", zero_division=0
        )
        p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
            y_true_valid, y_pred_valid, average="micro", zero_division=0
        )
        p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true_valid, y_pred_valid, average="weighted", zero_division=0
        )

        metrics = {
            "num_test_samples": len(test_data),
            "num_valid_predictions": len(y_true_valid),
            "num_parse_failed": len(test_data) - len(y_true_valid),
            "accuracy": acc,
            "macro_precision": p_macro,
            "macro_recall": r_macro,
            "macro_f1": f1_macro,
            "micro_precision": p_micro,
            "micro_recall": r_micro,
            "micro_f1": f1_micro,
            "weighted_precision": p_weighted,
            "weighted_recall": r_weighted,
            "weighted_f1": f1_weighted,
            "classification_report": classification_report(
                y_true_valid, y_pred_valid, labels=LABELS, zero_division=0, output_dict=False
            ),
            "confusion_matrix": confusion_matrix(
                y_true_valid, y_pred_valid, labels=LABELS
            ).tolist(),
            "labels_order": LABELS,
        }
    else:
        metrics = {
            "num_test_samples": len(test_data),
            "num_valid_predictions": 0,
            "num_parse_failed": len(test_data),
            "error": "全部预测解析失败",
        }

    return metrics


# =========================
# 主流程
# =========================
def main():
    set_seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("1) 读取数据...")
    data = load_raw_data(DATA_PATH)
    print(f"总样本数: {len(data)}")

    # 分层切分，保持标签比例
    train_data, test_data = train_test_split(
        data,
        test_size=1 - TRAIN_RATIO,
        random_state=RANDOM_SEED,
        shuffle=True,
        stratify=[x["label_text"] for x in data],
    )
    print(f"训练集: {len(train_data)}")
    print(f"测试集: {len(test_data)}")

    save_json({
        "train_size": len(train_data),
        "test_size": len(test_data),
        "train_ratio": TRAIN_RATIO,
        "labels": LABELS,
        "label2id": LABEL2ID,
        "id2label": ID2LABEL,
    }, os.path.join(OUTPUT_DIR, "data_split_and_labels.json"))

    print("2) 加载 tokenizer...")
    tokenizer = load_tokenizer(BASE_MODEL_PATH)

    print("3) 构造 dataset...")
    train_dataset = SupervisedDataset(train_data, tokenizer, MAX_LENGTH)
    eval_dataset = SupervisedDataset(test_data, tokenizer, MAX_LENGTH)

    print("4) 加载模型并挂 LoRA...")
    model = load_model(BASE_MODEL_PATH)

    print("5) 构造训练参数...")
    training_args = build_training_args(OUTPUT_DIR)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    print("6) 开始训练...")
    trainer.train()

    print("7) 保存模型...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("8) 在测试集上做最终评估...")
    model.eval()
    metrics = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        test_data=test_data,
        save_path=os.path.join(OUTPUT_DIR, "test_predictions.jsonl"),
    )

    save_json(metrics, os.path.join(OUTPUT_DIR, "test_metrics.json"))

    print("\n========== 最终测试结果 ==========")
    for k, v in metrics.items():
        if k in ("classification_report", "confusion_matrix", "labels_order"):
            continue
        print(f"{k}: {v}")

    if "classification_report" in metrics:
        print("\nclassification_report:")
        print(metrics["classification_report"])

    if "confusion_matrix" in metrics:
        print("\nconfusion_matrix:")
        print("labels_order:", metrics["labels_order"])
        for row in metrics["confusion_matrix"]:
            print(row)

    print(f"\n训练完成，输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()