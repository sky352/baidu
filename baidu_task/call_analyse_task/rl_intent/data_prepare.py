"""
数据准备：将通话记录转换为 GRPO 训练格式
sop_node 映射：
  A -> 感兴趣=是, 愿意加微信=是
  B -> 感兴趣=是, 愿意加微信=否
  C/拒绝/投诉/非目标人群/无网络 -> 感兴趣=否, 愿意加微信=否
"""
import os
import json
import random
from pathlib import Path

DATA_PATH = os.environ.get("RAW_DATA_PATH", "/home/qianxiyu/task/call_analyse_task/ys_dialog_filter_assist_0227_pos.json")
OUTPUT_DIR = os.environ.get("PROJECT_DIR", "/home/qianxiyu/task/call_analyse_task/rl_intent")

SYSTEM_PROMPT = """你是专业的电话营销质检分析师。根据通话记录，判断用户意图。

请严格按以下JSON格式输出，不要输出任何其他内容：
{"感兴趣": "是/否", "愿意加微信": "是/否", "理由": "简短说明"}

判断标准：
- 感兴趣=是：用户主动询问产品信息、表达积极意向、配合操作、持续对话超2分钟未明确拒绝
- 感兴趣=否：明确拒绝、无有效回应、中途挂断
- 愿意加微信=是：用户明确同意添加微信
- 愿意加微信=否：未提及、明确拒绝、无相关回应"""


def sop_to_label(sop_node: str) -> dict:
    sop = str(sop_node).strip()
    if sop == "A":
        return {"感兴趣": "是", "愿意加微信": "是"}
    elif sop == "B":
        return {"感兴趣": "是", "愿意加微信": "否"}
    else:  # C, 拒绝, 投诉, 非目标人群, 无网络
        return {"感兴趣": "否", "愿意加微信": "否"}


def build_dataset(data: list) -> list:
    dataset = []
    for item in data:
        context = item.get("context", "").strip()
        if not context:
            continue
        label = sop_to_label(item.get("sop_node", "C"))
        dataset.append({
            "session_id": item["session_id"],
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"通话记录：\n{context}"},
            ],
            "label": label,
            "sop_node": item.get("sop_node", ""),
        })
    return dataset


def oversample_minority(dataset: list) -> list:
    """对少数类（正样本）做过采样，缓解类别不均衡"""
    oversampled = []
    for item in dataset:
        label = item["label"]
        sop = item.get("sop_node", "")
        if sop == "A":
            # 感兴趣+愿意加微信：最少的类，过采样 3 倍
            oversampled.extend([item] * 3)
        elif sop == "B":
            # 感兴趣+不加微信：过采样 2 倍
            oversampled.extend([item] * 2)
        else:
            oversampled.append(item)
    return oversampled


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    dataset = build_dataset(raw)
    print(f"总样本数: {len(dataset)}")

    # 按 sop_node 分层划分 train/val (8:2)
    random.seed(42)
    random.shuffle(dataset)
    split = int(len(dataset) * 0.8)
    train_data = dataset[:split]
    val_data = dataset[split:]

    # 对训练集做过采样
    train_data_original_size = len(train_data)
    train_data = oversample_minority(train_data)
    random.shuffle(train_data)

    print(f"训练集: {train_data_original_size} -> 过采样后 {len(train_data)}, 验证集: {len(val_data)}")

    out = Path(OUTPUT_DIR)
    with open(out / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    with open(out / "val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    # 打印标签分布
    from collections import Counter
    train_labels = Counter(d["sop_node"] for d in train_data)
    print("训练集 sop_node 分布:", dict(train_labels))


if __name__ == "__main__":
    main()
