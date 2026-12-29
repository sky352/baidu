#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import os
import random
import warnings
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)

warnings.filterwarnings("ignore")


# =========================
# 基础配置
# =========================
MODEL_PATH = "/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507"
DATA_PATH = "/ssd3/qianxiyu/task/yangsheng_task/mtk_yangsheng_intention_dataset.json"   # 改成你的实际路径
OUTPUT_DIR = "./qwen3_yangsheng_lora"

MAX_LENGTH = 256
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")


# =========================
# 随机种子
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# 读取并清洗数据
# =========================
def load_and_preprocess_data(json_path: str) -> pd.DataFrame:
    """
    从 JSON 中提取 query + 人工确认
    """
    print("正在加载数据...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data:
        if not isinstance(item, dict):
            continue

        query = str(item.get("query", "")).strip()
        label = str(item.get("人工确认", "")).strip()

        if not query or not label:
            continue

        # 可选：统一标签名，避免脏标签
        if label in {"养生", "泛健康非养生", "非养生"}:
            rows.append({
                "query": query,
                "label": label,
            })

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["query", "label"]).reset_index(drop=True)

    print(f"有效样本数: {len(df)}")
    print("标签分布:")
    print(df["label"].value_counts())

    return df


# =========================
# Prompt 模板（Qwen3 ChatML 格式）
# =========================
SYSTEM_PROMPT = (
    "你是一个中医养生意图分类器。"
    "请根据用户 query，将其分类为以下三个标签之一：养生、泛健康非养生、非养生。"
    "只输出标签本身，不要解释，不要输出多余内容。"
)

# few-shot 示例，固定在每条样本里
FEW_SHOT_EXAMPLES = [
    ("四物汤的功效", "养生"),
    ("治疗疤痕的中药配方", "泛健康非养生"),
    ("华东理工在哪个城市", "非养生"),
]


def build_messages(query: str, label: str) -> List[Dict]:
    """构造 Qwen3 ChatML 消息列表，包含 few-shot 示例"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex_q, ex_a in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": ex_q})
        messages.append({"role": "assistant", "content": ex_a})
    messages.append({"role": "user", "content": query})
    messages.append({"role": "assistant", "content": label})
    return messages


# =========================
# 数据集准备
# =========================
def prepare_dataset(
    df: pd.DataFrame,
    tokenizer,
    max_length: int = 256,
) -> Tuple[Dataset, Dataset]:
    print("正在准备数据集...")

    all_queries = df["query"].tolist()
    all_labels = df["label"].tolist()

    train_queries, eval_queries, train_labels, eval_labels = train_test_split(
        all_queries,
        all_labels,
        test_size=1 - TRAIN_RATIO,
        random_state=RANDOM_SEED,
        stratify=all_labels,
    )

    print(f"训练集大小: {len(train_queries)}")
    print(f"验证集大小: {len(eval_queries)}")

    train_dataset = Dataset.from_dict({"query": train_queries, "label": train_labels})
    eval_dataset = Dataset.from_dict({"query": eval_queries, "label": eval_labels})

    # Qwen3 assistant 起始标记
    ASSISTANT_START = "<|im_start|>assistant\n"

    def tokenize_function(examples):
        all_input_ids = []
        all_attention_mask = []
        all_label_ids = []

        for query, label in zip(examples["query"], examples["label"]):
            messages = build_messages(query, label)

            # 完整对话（含最后 label）
            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            # 不含最后 label 的前缀（到 assistant 起始）
            messages_prefix = messages[:-1]  # 去掉最后 assistant 消息
            prefix_text = tokenizer.apply_chat_template(
                messages_prefix,
                tokenize=False,
                add_generation_prompt=True,  # 加上 <|im_start|>assistant\n
            )

            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
            prefix_len = len(prefix_ids)

            # 截断到 max_length
            if len(full_ids) > max_length:
                full_ids = full_ids[:max_length]

            label_ids = [-100] * len(full_ids)
            # 只训练 prefix_len 之后的 token（即标签 token）
            for i in range(prefix_len, len(full_ids)):
                label_ids[i] = full_ids[i]

            # padding
            pad_len = max_length - len(full_ids)
            attention_mask = [1] * len(full_ids) + [0] * pad_len
            full_ids = full_ids + [tokenizer.pad_token_id] * pad_len
            label_ids = label_ids + [-100] * pad_len

            all_input_ids.append(full_ids)
            all_attention_mask.append(attention_mask)
            all_label_ids.append(label_ids)

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_label_ids,
        }

    train_tokenized = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=train_dataset.column_names,
    )

    eval_tokenized = eval_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=eval_dataset.column_names,
    )

    return train_tokenized, eval_tokenized


# =========================
# 自定义 collator
# =========================
class SupervisedDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        batch = {}
        batch["input_ids"] = torch.tensor([f["input_ids"] for f in features], dtype=torch.long)
        batch["attention_mask"] = torch.tensor([f["attention_mask"] for f in features], dtype=torch.long)
        batch["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        return batch


# =========================
# 创建模型和 tokenizer
# =========================
def create_model_and_tokenizer():
    print("正在加载模型和分词器...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 这里先给你 LoRA 版本，最稳
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


# =========================
# 训练
# =========================
def train_model(model, tokenizer, train_dataset, eval_dataset):
    print("开始训练模型...")

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-4,           # LoRA 通常用更大 lr，1e-4~2e-4
        warmup_steps=20,
        logging_steps=10,
        save_steps=50,                # 700条*0.8/16*3≈105步，50步评一次
        eval_steps=50,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=torch.cuda.is_available(),
        fp16=False,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        report_to="none",
    )

    data_collator = SupervisedDataCollator(tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"训练完成，LoRA 已保存到: {OUTPUT_DIR}")


# =========================
# 主函数
# =========================
def main():
    set_seed(RANDOM_SEED)

    df = load_and_preprocess_data(DATA_PATH)
    model, tokenizer = create_model_and_tokenizer()
    train_dataset, eval_dataset = prepare_dataset(df, tokenizer, MAX_LENGTH)
    train_model(model, tokenizer, train_dataset, eval_dataset)


if __name__ == "__main__":
    main()