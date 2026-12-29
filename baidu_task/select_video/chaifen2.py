import json

input_path = "output_zhiyun-1217v1-select_detail.json"     # 原始 JSON
output_path = "output_zhiyun-1217v1-select_detail1.json"   # 清洗后的 JSON（可和 input 一样）

with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# data 应该是 list
for item in data:
    pred = item.get("prediction")
    if isinstance(pred, dict):
        pred.pop("判断理由", None)  # 安全删除，不存在也不会报错

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"已删除 `判断理由` 字段，输出到：{output_path}")
