"""
深度研究 Skill
结合网络搜索 + 知识库检索进行综合研究
"""
import sys
import json
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from knowledge.milvus_kb import MarketingKnowledgeBase


def deep_research(query: str, max_results: int = 8) -> dict:
    """
    执行深度研究（知识库检索为主）

    Args:
        query: 研究问题（如"用户增长最佳实践"、"XGBoost调参技巧"、"归因模型对比"）
        max_results: 最大返回结果数

    Returns:
        综合研究结果：多来源信息汇总、关键发现、建议
    """
    try:
        kb = MarketingKnowledgeBase()

        # 从所有类型中搜索
        all_results = []
        for filter_type in [None, "historical_case", "analysis_template", "metric_definition"]:
            results = kb.search(query=query, top_k=3, filter_type=filter_type)
            for r in results:
                r["source"] = r["metadata"].get("type", "knowledge")
                all_results.append(r)

        # 去重（按内容相似度简化：去重 content 前100字符）
        seen = set()
        unique_results = []
        for r in all_results:
            key = r["content"][:100]
            if key not in seen:
                seen.add(key)
                unique_results.append(r)

        unique_results = unique_results[:max_results]

        if not unique_results:
            return {
                "success": True,
                "query": query,
                "results": [],
                "message": f"未找到与'{query}'相关的研究资料"
            }

        # 汇总发现
        findings = []
        for r in unique_results:
            findings.append({
                "content": r["content"][:400],
                "score": round(r["score"], 4),
                "source_type": r.get("source", ""),
                "name": r["metadata"].get("name", "")
            })

        return {
            "success": True,
            "query": query,
            "result_count": len(findings),
            "findings": findings,
            "summary": _generate_research_summary(query, findings)
        }

    except Exception as e:
        return {"success": False, "error": str(e), "query": query}


def _generate_research_summary(query, findings):
    """生成研究摘要"""
    if not findings:
        return ""

    types_found = set(f["source_type"] for f in findings)
    summary_parts = [f"基于 {len(findings)} 条相关资料的研究结果"]
    if types_found:
        summary_parts.append(f"来源类型: {', '.join(types_found)}")

    top_score = max(f["score"] for f in findings) if findings else 0
    if top_score > 0.8:
        summary_parts.append("存在高度相关的参考资料")
    elif top_score > 0.5:
        summary_parts.append("存在中等相关度的参考资料")

    return "; ".join(summary_parts)
