#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json

files = [
    ("0522", "/ssd3/qianxiyu/task/decorate/output_sample_0522_500_xlsx.json"),
    ("0515", "/ssd3/qianxiyu/task/decorate/output_sample_0515_500_xlsx.json"),
]

strong_terms = [
    "装修", "家装", "装潢", "整装", "全包", "半包", "硬装", "软装",
    "装修公司", "装修设计", "室内设计", "效果图", "量房", "报价", "预算",
    "旧房翻新", "老房翻新", "毛坯", "验房", "收房", "交房",
]

material_terms = [
    "板材", "水泥", "瓷砖", "地板", "木门", "门窗", "吊顶", "乳胶漆", "腻子",
    "防水", "美缝", "结构胶", "玻璃", "灯", "开关", "插座", "电线", "管材",
    "浴室柜", "洗手台", "马桶", "卫浴", "橱柜", "衣柜", "窗帘", "沙发", "家具",
]

for name, path in files:
    data = json.load(open(path, encoding="utf-8"))
    non = [x for x in data if x.get("装修阶段") == "非装修类别"]
    strong = [x for x in non if any(t in x.get("query", "") for t in strong_terms)]
    material = [x for x in non if any(t in x.get("query", "") for t in material_terms)]
    print("=" * 80)
    print(name, "非装修类别", len(non), "强装修词疑似", len(strong), "材料施工词疑似", len(material))
    print("\n-- 强装修词疑似 --")
    for x in strong[:60]:
        print(f"{x.get('query')} => {x.get('判断理由')}")
    print("\n-- 材料施工词疑似 --")
    for x in material[:60]:
        print(f"{x.get('query')} => {x.get('判断理由')}")
