#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
from collections import Counter, defaultdict

files = [
    ("0522", "/ssd3/qianxiyu/task/decorate/output_sample_0522_500_xlsx.json"),
    ("0515", "/ssd3/qianxiyu/task/decorate/output_sample_0515_500_xlsx.json"),
]

for name, path in files:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    counter = Counter(x.get("装修阶段", "") for x in data)
    print("=" * 80)
    print(name, path, "total", len(data))
    for label, count in counter.most_common():
        print(f"{label}: {count}")
    grouped = defaultdict(list)
    for item in data:
        grouped[item.get("装修阶段", "")].append(item)
    for label in counter:
        print("\n--", label, "examples --")
        for item in grouped[label][:8]:
            print(f"{item.get('query')} => {item.get('判断理由')}")
