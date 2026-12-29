#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
百家号分类结果统计脚本

用法：
    python bjh_statistics.py --input bjh_result.json
"""

import json
import argparse
from typing import List, Dict, Any
from collections import defaultdict


TARGET_INDUSTRIES = [
    "股票",
    "K12教育",
    "汽车",
    "保险",
    "养生",
    "视频剪辑课程",
    "成人教育"
]


def load_results(file_path: str) -> List[Dict[str, Any]]:
    """加载分类结果文件"""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_statistics(all_results: List[Dict[str, Any]]):
    """打印详细统计信息"""
    print("\n========== 分类统计 ==========")
    
    # 初始化计数器
    industry_counts = {ind: 0 for ind in TARGET_INDUSTRIES}
    confidence_counts = {ind: {"高": 0, "中": 0, "低": 0} for ind in TARGET_INDUSTRIES}
    industry_judge_method = {ind: {"直接判别": 0, "大模型判断": 0} for ind in TARGET_INDUSTRIES}
    # 新增：大模型判别且置信度为"高"的统计
    llm_high_confidence = {ind: 0 for ind in TARGET_INDUSTRIES}
    
    matched_count = 0
    direct_judge_count = 0
    llm_judge_count = 0

    for r in all_results:
        industries = r.get("matched_industries", [])
        if industries:
            matched_count += 1

            # 判断是否为直接判别
            is_direct_judge = False
            for item in industries:
                if isinstance(item, dict):
                    reason = item.get("reason", "")
                    if "domain_hard_map 直判" in reason or "领域标签明确命中目标行业" in reason:
                        is_direct_judge = True
                        break

            if is_direct_judge:
                direct_judge_count += 1
            else:
                llm_judge_count += 1

            # 统计各行业
            for item in industries:
                if isinstance(item, dict):
                    ind = item.get("industry", "")
                    conf = item.get("confidence", "中")
                    reason = item.get("reason", "")

                    if conf not in ["高", "中", "低"]:
                        conf = "中"
                    
                    if ind in industry_counts:
                        industry_counts[ind] += 1
                        confidence_counts[ind][conf] += 1

                        # 判断判别方式
                        is_direct = "domain_hard_map 直判" in reason or "领域标签明确命中目标行业" in reason
                        if is_direct:
                            industry_judge_method[ind]["直接判别"] += 1
                        else:
                            industry_judge_method[ind]["大模型判断"] += 1
                            # 新增：统计大模型判别且置信度为"高"的数量
                            if conf == "高":
                                llm_high_confidence[ind] += 1

    total = len(all_results)
    unmatched = total - matched_count
    
    print(f"总记录数: {total}")
    print(f"匹配到目标行业的记录: {matched_count}")

    print(f"\n判别方式统计:")
    print(f"  直接判别（domain_hard_map）: {direct_judge_count} ({direct_judge_count/total*100:.2f}%)")
    print(f"  大模型判断（LLM）: {llm_judge_count} ({llm_judge_count/total*100:.2f}%)")
    print(f"  未匹配: {unmatched} ({unmatched/total*100:.2f}%)")

    print("\n各行业分布（含置信度与判别方式）:")
    for ind, count in sorted(industry_counts.items(), key=lambda x: -x[1]):
        conf = confidence_counts[ind]
        judge_method = industry_judge_method[ind]
        llm_high = llm_high_confidence[ind]
        print(f"  {ind}: {count} (高:{conf['高']}, 中:{conf['中']}, 低:{conf['低']}) | "
              f"直接判别:{judge_method['直接判别']}, 大模型:{judge_method['大模型判断']} (大模型高置信:{llm_high})")

    # 新增：单独列出大模型高置信度统计
    print("\n大模型判别且置信度为「高」的统计:")
    total_llm_high = sum(llm_high_confidence.values())
    print(f"  总计: {total_llm_high}")
    for ind, count in sorted(llm_high_confidence.items(), key=lambda x: -x[1]):
        if count > 0:
            print(f"    {ind}: {count}")


def main():
    parser = argparse.ArgumentParser(description="百家号分类结果统计脚本")
    parser.add_argument("--input", type=str, default="bjh_result.json", help="输入文件（分类结果）")
    args = parser.parse_args()

    print(f"加载数据: {args.input}")
    results = load_results(args.input)
    print(f"共 {len(results)} 条记录")

    print_statistics(results)


if __name__ == "__main__":
    main()