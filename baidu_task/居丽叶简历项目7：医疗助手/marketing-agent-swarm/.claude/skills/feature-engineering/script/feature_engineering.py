"""
特征工程 Skill
"""
import sys
import json
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from modeling.feature_engineering import FeatureEngineer


def feature_engineering(
    data: str,
    target_column: str = "",
    operations: str = "[]"
) -> dict:
    """
    执行特征工程

    Args:
        data: JSON 格式的原始数据字符串
        target_column: 目标变量列名（特征工程时不处理此列）
        operations: JSON 格式的操作列表，如 '[{"type":"fill_missing","strategy":"median"}]'

    Returns:
        特征工程结果：原始/衍生特征数、操作记录、样本数据
    """
    try:
        data_list = json.loads(data) if isinstance(data, str) else data
        ops_list = json.loads(operations) if isinstance(operations, str) else (operations or [])

        if not data_list:
            return {"success": False, "error": "数据为空"}

        engineer = FeatureEngineer()
        result = engineer.transform(
            data=data_list,
            operations=ops_list if ops_list else None,
            target_column=target_column if target_column else None
        )

        return result

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"JSON 解析失败: {e}"}
    except Exception as e:
        return {"success": False, "error": str(e)}
