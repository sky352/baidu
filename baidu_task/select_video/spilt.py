def split_by_ratio(records, ratio=1/3):
    n = len(records)
    cut = int(n * ratio)

    # 防止极端情况
    if cut <= 0:
        cut = 1
    if cut >= n:
        cut = n - 1

    part1 = records[:cut]
    part2 = records[cut:]
    return part1, part2

import json
input_path = "app_select_detail_3.json"

with open(input_path, "r", encoding="utf-8") as f:
    records = json.load(f)

if not isinstance(records, list):
    raise ValueError("JSON 顶层必须是 list")
records_1_3, records_2_3 = split_by_ratio(records)
print("总数:", len(records))
print("1/3:", len(records_1_3))
print("2/3:", len(records_2_3))
with open("app_select_detail_3_part1.json", "w", encoding="utf-8") as f:
    json.dump(records_1_3, f, ensure_ascii=False, indent=2)

with open("app_select_detail_3_part2.json", "w", encoding="utf-8") as f:
    json.dump(records_2_3, f, ensure_ascii=False, indent=2)
