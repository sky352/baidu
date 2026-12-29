"""
预测解释器
"""
import numpy as np
from typing import Dict, Any, List
from loguru import logger


class PredictionExplainer:
    """预测解释器（简化版 SHAP）"""

    def explain(
        self,
        prediction_data: Dict[str, Any],
        feature_importance: List[Dict[str, Any]] = None,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        解释单个预测结果

        Args:
            prediction_data: 包含特征值和预测结果的字典
            feature_importance: 特征重要性列表（来自模型训练）
            top_k: 返回 Top-K 影响因素

        Returns:
            预测解释结果
        """
        prediction = prediction_data.get("prediction")
        probability = prediction_data.get("probability")
        features = {k: v for k, v in prediction_data.items()
                    if k not in ["prediction", "probability", "target"]}

        if not features:
            return {"success": False, "error": "没有可解释的特征"}

        # 基于特征重要性的简化解释
        explanations = []
        if feature_importance:
            # 匹配有值的重要特征
            for fi in feature_importance[:top_k * 2]:
                fname = fi["feature"]
                fimp = fi["importance"]
                if fname in features and features[fname] is not None:
                    val = features[fname]
                    direction = "正向" if (isinstance(val, (int, float)) and val > 0) or True else "负向"
                    explanations.append({
                        "feature": fname,
                        "value": val,
                        "importance": fimp,
                        "direction": direction,
                        "explanation": self._generate_explanation(fname, val, direction)
                    })
                    if len(explanations) >= top_k:
                        break

        # 如果没有特征重要性，用简单的规则生成解释
        if not explanations:
            for fname, val in list(features.items())[:top_k]:
                explanations.append({
                    "feature": fname,
                    "value": val,
                    "importance": round(1.0 / len(features), 3),
                    "direction": "正向",
                    "explanation": f"该特征值为 {val}，对预测结果有影响"
                })

        return {
            "success": True,
            "prediction": prediction,
            "probability": probability,
            "top_factors": explanations[:top_k],
            "summary": self._build_summary(prediction, probability, explanations[:top_k])
        }

    def _generate_explanation(self, feature: str, value: Any, direction: str) -> str:
        """生成单条解释文本"""
        feature_map = {
            "recency_days": f"最近购买距今{value}天，{'越近越可能复购' if isinstance(value, (int,float)) and value < 30 else '间隔较长，需关注'}",
            "frequency": f"购买频率为{value}次，{'高频用户，价值高' if isinstance(value,(int,float)) and value > 5 else '低频用户，有提升空间'}",
            "monetary": f"消费金额{value}，{'高价值用户' if isinstance(value,(int,float)) and value > 500 else '普通消费水平'}",
            "visit_count": f"访问次数{value}，{'活跃度高' if isinstance(value,(int,float)) and value > 10 else '活跃度一般'}",
        }

        if feature.lower() in [k.lower() for k in feature_map.keys()]:
            key = next(k for k in feature_map if k.lower() == feature.lower())
            return feature_map[key]

        return f"{feature}={value}，对预测产生{direction}影响"

    def _build_summary(self, prediction, probability, factors):
        """构建总结"""
        pred_text = f"预测结果：{prediction}"
        prob_text = f"置信度：{probability}" if probability else ""

        factor_texts = []
        for f in factors:
            factor_texts.append(f"- {f['feature']}({f['value']}): {f['explanation']}")

        return f"{pred_text}\n{prob_text}\n\n关键影响因素:\n" + "\n".join(factor_texts)
