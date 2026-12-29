"""
留存分析 Skill
"""
import sys
import json
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from analysis.retention import RetentionAnalyzer


def retention_analysis(
    data: str,
    cohort_column: str = "cohort_date",
    user_column: str = "user_id",
    periods: str = "[1, 7, 14, 30]"
) -> dict:
    """
    执行留存分析

    Args:
        data: JSON 格式的留存数据字符串，包含入群日期和各日活跃标记
        cohort_column: 入群日期字段名（默认 cohort_date）
        user_column: 用户ID字段名（默认 user_id）
        periods: JSON 格式的留存天数列表，如 '[1, 7, 14, 30]'

    Returns:
        留存分析结果：各 Cohort 的留存率、平均留存、趋势
    """
    try:
        data_list = json.loads(data) if isinstance(data, str) else data
        periods_list = json.loads(periods) if isinstance(periods, str) else periods

        if not data_list:
            return {"success": False, "error": "数据为空，请先通过 sql_query 获取留存数据"}

        analyzer = RetentionAnalyzer()
        result = analyzer.analyze(
            data=data_list,
            cohort_column=cohort_column,
            user_column=user_column,
            periods=periods_list
        )

        return result

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"JSON 解析失败: {e}"}
    except Exception as e:
        return {"success": False, "error": str(e)}
