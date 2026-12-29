import json
import random
from collections import Counter

def load_json_or_jsonl(path):
    # 自动兼容 JSON list 和 JSONL
    with open(path, "r", encoding="utf-8") as f:
        s = f.read().strip()
    if not s:
        return []
    if s[0] == "[":
        return json.loads(s)
    # JSONL
    rows = []
    for line in s.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows

def parse_label(item, key="是否有意图"):
    pred = item.get("prediction") or {}
    v = pred.get(key)
    if v is not None:
        return str(v).strip()

    raw = pred.get("raw_output")
    if raw:
        try:
            obj = json.loads(str(raw))
            v2 = obj.get(key)
            return str(v2).strip() if v2 is not None else None
        except Exception:
            return None
    return None

def convert_to_jsonl(input_path, train_out="train.jsonl", dev_out="dev.jsonl",
                     use_query_type=True, dev_ratio=0.1, seed=42):
    random.seed(seed)
    data = load_json_or_jsonl(input_path)

    label_map = {"否": 0, "是": 1}
    skipped = Counter()
    samples = []

    for item in data:
        query = (item.get("query") or "").strip()
        if not query:
            skipped["empty_query"] += 1
            continue

        label_str = parse_label(item, key="是否有意图")
        if not label_str:
            skipped["missing_label"] += 1
            continue

        if label_str not in label_map:
            skipped[f"unknown_label:{label_str}"] += 1
            continue

        label = label_map[label_str]

        if use_query_type:
            qt = (item.get("query_type") or "").strip()
            text = f"[{qt}] {query}" if qt else query
        else:
            text = query

        samples.append({"text": text, "label": label})

    random.shuffle(samples)
    n_dev = max(1, int(len(samples) * dev_ratio)) if len(samples) > 1 else 0
    dev_samples = samples[:n_dev]
    train_samples = samples[n_dev:]

    def dump_jsonl(path, rows):
        with open(path, "w", encoding="utf-8") as w:
            for r in rows:
                w.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump_jsonl(train_out, train_samples)
    dump_jsonl(dev_out, dev_samples)

    print(f"Total: {len(samples)}, Train: {len(train_samples)}, Dev: {len(dev_samples)}")
    print("Label dist:", Counter([x["label"] for x in samples]))
    print("Skipped:", dict(skipped))

    # 额外打印前 3 条样本，确保真的写对了
    print("Sample preview:", samples[:3])

convert_to_jsonl("/home/qianxiyu/video_take/output_select_detail.json", use_query_type=True)
