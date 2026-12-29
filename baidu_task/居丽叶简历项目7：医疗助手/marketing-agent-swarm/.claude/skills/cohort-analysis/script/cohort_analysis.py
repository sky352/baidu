"""
分群分析 Skill (RFM / 行为分群)
"""
import sys
import json
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from analysis.cohort import CohortAnalyzer


def cohort_analysis(
    data: str,
    method: str = "rfm",
    user_column: str = "user_id",
    recency_col: str = "recency_days",
    frequency_col: str = "frequency",
    monetary_col: str = "monetary"
) -> dict:
    """
    执行用户分群分析

    Args:
        data: JSON 格式的用户数据字符串，每条包含 R/F/M 字段
        method: 分群方法（rfm / behavior / lifecycle）
        user_column: 用户ID字段名
        recency_col: 最近购买距今天数字段
        frequency_col: 购买频率字段
        monetary_col: 消费金额字段

    Returns:
        分群结果：各群体人数、占比、特征、运营建议
    """
    try:
        data_list = json.loads(data) if isinstance(data, str) else data

        if not data_list:
            return {"success": False, "error": "数据为空，请先通过 sql_query 获取用户数据"}

        analyzer = CohortAnalyzer()

        if method == "rfm":
            result = analyzer.rfm_segmentation(
                data=data_list,
                user_column=user_column,
                recency_col=recency_col,
                frequency_col=frequency_col,
                monetary_col=monetary_col
            )
        else:
            result = {
                "success": False,
                "error": f"暂不支持 '{method}' 分群方法，当前支持: rfm"
            }

        return result

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"JSON 解析失败: {e}"}
    except Exception as e:
        return {"success": False, "error": str(e)}
