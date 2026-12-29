"""
模型评估 Skill
"""
import sys
import json
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from modeling.evaluator import ModelEvaluator


def evaluate_model(model_result: str) -> dict:
    """
    评估模型效果，生成完整报告

    Args:
        model_result: JSON 格式的 train_model 输出结果字符串

    Returns:
        完整评估报告：综合评分、各维度指标、上线建议
    """
    try:
        result_data = json.loads(model_result) if isinstance(model_result, str) else model_result

        if not result_data or not result_data.get("success"):
            return {
                "success": False,
                "error": "模型训练未成功，无法评估。请先执行 train_model"
            }

        evaluator = ModelEvaluator()
        report = evaluator.evaluate(model_result=result_data)

        return report

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"JSON 解析失败: {e}"}
    except Exception as e:
        return {"success": False, "error": str(e)}
