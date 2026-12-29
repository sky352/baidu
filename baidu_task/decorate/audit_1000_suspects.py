#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
from collections import Counter, defaultdict

files = [
    ("0522", "/ssd3/qianxiyu/task/decorate/output_sample_0522_1000_xlsx.json"),
    ("0515", "/ssd3/qianxiyu/task/decorate/output_sample_0515_1000_xlsx.json"),
]

pre_explicit = ["收房", "验房", "交房", "交付", "拿钥匙", "装修钥匙", "正式钥匙", "入住前"]
pre_risky = ["看房", "房屋质量", "房屋鉴定", "房屋安全", "第三方检测", "地基", "外墙渗水", "漏水", "甲醛", "通风", "水压", "规范", "施工规范", "消防通道", "混凝土", "加装电梯", "装修时间", "民用水电", "睡觉装修工人"]

decision_explicit = ["装修公司", "装饰公司", "家装公司", "整装", "装修哪家", "装修找哪家", "哪家装修", "装潢口碑", "装饰口碑", "装修公司排名", "装修公司推荐", "装修公司咨询", "公司地址", "公司电话"]
decision_risky = ["看房", "留电话", "暖气片后悔", "浙江亚厦装饰股份有限公司"]

startup_risky_single = ["甲醛", "除甲醛", "水泥地", "刷地坪漆", "铺地砖", "卫生间尺寸", "卫生间回填", "闭水试验", "瓦工", "房间门尺寸", "洗手盆高度", "入户门鞋柜", "拆房子", "装修钻墙", "装修完", "装修时间", "工作日装修"]
startup_whitelist = ["装修流程", "装修的步骤", "装修步骤", "毛坯房装修流程", "全包价格", "装修全包", "旧房装修", "旧房翻新", "老房翻新", "装修预算", "装修大概多少钱", "全屋", "极简装修", "武汉装修", "濮阳装修", "别墅装修", "装修咨询", "装修方案", "整体装修"]

mid_wrong_nonhome = ["光纤施工", "脚手架", "外墙", "玻璃幕墙", "庭院", "公路工程"]
repair_wrong_nonhome = ["大棚", "抗震支架", "地下车库", "外墙清洗"]

def contains(query, terms):
    return any(t in query for t in terms)

def suspicious(item):
    q = item.get("query", "")
    label = item.get("装修阶段", "")
    if label == "装修前置期用户":
        if not contains(q, pre_explicit):
            return "前置期缺少明确收房/验房/交付动作"
    if label == "装修决策期用户":
        if contains(q, decision_risky) and not contains(q, decision_explicit):
            return "决策期疑似房产看房/非服务方选择"
        if "装饰股份有限公司" in q and not contains(q, ["装修", "家装", "整装", "口碑", "排名", "哪家"]):
            return "决策期仅公司名，意图不明确"
    if label == "装修启动期用户":
        if contains(q, startup_risky_single) and not contains(q, startup_whitelist):
            return "启动期疑似单项施工/材料/甲醛问题"
    if label == "装修中后期用户":
        if contains(q, mid_wrong_nonhome):
            return "中后期疑似非家庭装修/工装/专业施工"
    if label == "维修/局部改造用户":
        if contains(q, repair_wrong_nonhome):
            return "维修局改疑似非家庭场景"
    return ""

for name, path in files:
    data = json.load(open(path, encoding="utf-8"))
    suspects = []
    by_reason = Counter()
    by_label = Counter()
    for item in data:
        reason = suspicious(item)
        if reason:
            suspects.append((item, reason))
            by_reason[reason] += 1
            by_label[item.get("装修阶段", "")] += 1
    print("=" * 80)
    print(name, "total", len(data), "疑似误判", len(suspects), f"比例 {len(suspects)/len(data)*100:.2f}%")
    print("按标签:", dict(by_label))
    print("按原因:")
    for reason, count in by_reason.most_common():
        print(f"  {reason}: {count}")
    print("\n样例:")
    for item, reason in suspects[:80]:
        print(f"[{item.get('装修阶段')}] {item.get('query')} => {reason} | {item.get('判断理由')}")
