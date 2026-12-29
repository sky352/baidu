import os
import random
import torch

from datasets import load_dataset
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig


# =========================
# 配置区
# =========================
model_name = "/ssd3/qianxiyu/models/Qwen3-8B"
save_dir = "/ssd3/qianxiyu/models/qwen3-8b-gptq-int8"

# 中文校准集（推荐）
calib_dataset_name = "llamafactory/alpaca_gpt4_zh"
calib_split = "train"

# 校准样本数（建议 256~1024；8B INT8 建议 >=512）
num_calib_samples = 512

# token 长度设置：建议 512~1024，越接近真实推理越好
max_length = 1024

# 过滤：尽量避免太短的样本（全短句会影响校准）
min_chars = 80

seed = 42


# =========================
# GPTQ INT8 配置
# =========================
quantize_config = BaseQuantizeConfig(
    bits=8,
    group_size=128,
    damp_percent=0.01,
    desc_act=False
)


# =========================
# 工具函数：把不同 schema 的样本拼成一段“可喂给模型”的文本
# =========================
def build_prompt(example: dict) -> str:
    """
    兼容常见的 alpaca / instruction 数据格式：
    - instruction / input / output
    - prompt / completion
    - question / answer
    - text
    """
    # 1) 最常见：alpaca 三段式
    if "instruction" in example and "output" in example:
        ins = (example.get("instruction") or "").strip()
        inp = (example.get("input") or "").strip()
        out = (example.get("output") or "").strip()

        if inp:
            return f"### 指令：\n{ins}\n\n### 输入：\n{inp}\n\n### 回复：\n{out}"
        else:
            return f"### 指令：\n{ins}\n\n### 回复：\n{out}"

    # 2) prompt/completion
    if "prompt" in example and "completion" in example:
        p = (example.get("prompt") or "").strip()
        c = (example.get("completion") or "").strip()
        return f"{p}\n{c}".strip()

    # 3) question/answer
    if "question" in example and "answer" in example:
        q = (example.get("question") or "").strip()
        a = (example.get("answer") or "").strip()
        return f"问题：{q}\n答案：{a}".strip()

    # 4) 纯文本字段
    if "text" in example:
        return (example.get("text") or "").strip()

    # 5) 兜底：把所有字符串字段拼一下
    parts = []
    for k, v in example.items():
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
    return "\n".join(parts).strip()


def sample_texts(dataset, n: int) -> list[str]:
    """
    随机抽样 n 条，并做最简单的长度过滤，保证校准更稳定。
    """
    idxs = list(range(len(dataset)))
    random.shuffle(idxs)

    texts = []
    for i in idxs:
        t = build_prompt(dataset[i])
        if not t:
            continue
        if len(t) < min_chars:
            continue
        texts.append(t)
        if len(texts) >= n:
            break

    if len(texts) < n:
        print(f"[WARN] 过滤后只拿到 {len(texts)} 条（目标 {n} 条）。你可以调低 min_chars 或换数据集。")
    return texts


def main():
    random.seed(seed)
    torch.manual_seed(seed)

    os.makedirs(save_dir, exist_ok=True)

    # 1) 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # 2) 加载校准数据集（HF Datasets）
    ds = load_dataset(calib_dataset_name, split=calib_split)
    texts = sample_texts(ds, num_calib_samples)

    print(f"[INFO] 校准文本条数: {len(texts)}")
    print("[INFO] 样例预览:\n", texts[0][:300], "...\n")

    # 3) Tokenize 成 GPTQ 需要的 examples 格式
    tokenized_examples = [
        tokenizer(
            t,
            return_tensors="pt",
            truncation=True,
            max_length=max_length
        )
        for t in texts
    ]

    # 4) 加载模型（用于量化）
    model = AutoGPTQForCausalLM.from_pretrained(
        model_name,
        quantize_config=quantize_config,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    # 5) 执行 GPTQ 量化
    model.quantize(examples=tokenized_examples)

    # 6) 保存量化模型 + tokenizer
    model.save_quantized(save_dir)
    tokenizer.save_pretrained(save_dir)

    print("[OK] Qwen3-8B GPTQ INT8 量化完成，已保存到:", save_dir)


if __name__ == "__main__":
    main()
