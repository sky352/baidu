"""
模型训练 Skill
"""
import sys
import json
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from modeling.trainer import ModelTrainer


def train_model(
    data: str,
    target_column: str,
    feature_columns: str = "[]",
    algorithm: str = "xgboost",
    test_ratio: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5
) -> dict:
    """
    训练机器学习模型

    Args:
        data: JSON 格式的训练数据字符串，包含特征和目标变量
        target_column: 目标变量列名（如 is_converted, label）
        feature_columns: JSON 格式的特征列名列表（可选，自动推断）
        algorithm: 算法 (xgboost / logistic_regression)
        test_ratio: 测试集比例 (0-1)
        random_state: 随机种子
        cv_folds: 交叉验证折数

    Returns:
        训练结果：AUC/KS/准确率/精确率/召回率/F1/CV分数/特征重要性
    """
    try:
        data_list = json.loads(data) if isinstance(data, str) else data
        feat_cols = json.loads(feature_columns) if isinstance(feature_columns, str) else (feature_columns or None)

        if not data_list:
            return {"success": False, "error": "数据为空"}

        trainer = ModelTrainer()
        result = trainer.train(
            data=data_list,
            target_column=target_column,
            feature_columns=feat_cols,
            algorithm=algorithm,
            test_ratio=test_ratio,
            random_state=random_state,
            cv_folds=cv_folds
        )

        return result

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"JSON 解析失败: {e}"}
    except Exception as e:
        return {"success": False, "error": str(e)}
