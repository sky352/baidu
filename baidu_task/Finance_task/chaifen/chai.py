import json

with open("tougu_query_1216.json", "r", encoding="utf-8") as f:
    data = json.load(f)

mid = len(data) // 3000

with open("part1.json", "w", encoding="utf-8") as f:
    json.dump(data[:mid], f, ensure_ascii=False, indent=2)
