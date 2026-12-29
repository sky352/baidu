"""约束校验器。"""
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from loguru import logger


class ConstraintValidator:
    """根据 YAML 规则校验 Agent 工具调用和输出。"""

    def __init__(self, config_path: Optional[str] = None):
        base_dir = Path(__file__).resolve().parent
        self.config_path = Path(config_path) if config_path else base_dir / "agent_constraints.yaml"
        self.rules = self._load_rules()

    def _load_rules(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            logger.warning(f"Constraint config not found: {self.config_path}")
            return {}

        try:
            with self.config_path.open("r", encoding="utf-8") as handle:
                return yaml.safe_load(handle) or {}
        except Exception as exc:
            logger.warning(f"Failed to load constraint config: {exc}")
            return {}

    def _get_agent_rule(self, agent_id: str) -> Dict[str, Any]:
        agents = self.rules.get("agents", {})
        return agents.get(agent_id, {})

    def validate_tool_call(self, agent_id: str, tool_name: str) -> Dict[str, Any]:
        agent_rule = self._get_agent_rule(agent_id)
        allowed_tools = set(agent_rule.get("allowed_tools", []))
        forbidden_actions = set(agent_rule.get("forbidden_actions", []))

        if tool_name in forbidden_actions:
            return {
                "valid": False,
                "reason": f"Tool '{tool_name}' is forbidden for {agent_id}",
                "violations": [tool_name],
                "auto_fixable": [],
            }

        if allowed_tools and tool_name not in allowed_tools:
            return {
                "valid": False,
                "reason": f"Tool '{tool_name}' is not allowed for {agent_id}",
                "violations": [tool_name],
                "auto_fixable": [],
            }

        return {
            "valid": True,
            "reason": "ok",
            "violations": [],
            "auto_fixable": [],
        }

    def validate_output(self, agent_id: str, output: str) -> Dict[str, Any]:
        agent_rule = self._get_agent_rule(agent_id)
        output_constraints = agent_rule.get("output_constraints", [])
        common_constraints = self.rules.get("common", {}).get("output_constraints", [])
        constraints = list(output_constraints) + list(common_constraints)

        violations: List[str] = []
        auto_fixable: List[str] = []

        output_lower = output.lower()
        for constraint in constraints:
            if constraint == "must_include_row_count" and "行数" not in output and "row_count" not in output_lower:
                violations.append(constraint)
                auto_fixable.append("add_disclaimer")
            elif constraint == "must_warn_sample_data" and "样本" not in output and "sample" not in output_lower:
                violations.append(constraint)
                auto_fixable.append("add_disclaimer")
            elif constraint == "must_include_data_source" and "数据来源" not in output:
                violations.append(constraint)
                auto_fixable.append("add_disclaimer")
            elif constraint == "must_include_confidence" and "置信度" not in output and "样本量" not in output:
                violations.append(constraint)
                auto_fixable.append("add_disclaimer")
            elif constraint == "must_include_feature_list" and "特征" not in output:
                violations.append(constraint)
                auto_fixable.append("add_disclaimer")
            elif constraint == "must_report_model_metrics":
                keywords = ["auc", "ks", "lift", "psi"]
                if not any(keyword in output_lower for keyword in keywords):
                    violations.append(constraint)
                    auto_fixable.append("add_disclaimer")
            elif constraint == "no_fabricated_data" and "模拟" in output:
                violations.append(constraint)
            elif constraint == "privacy_compliance" and any(keyword in output for keyword in ["手机号", "身份证", "身份证号"]):
                violations.append(constraint)

        if violations:
            return {
                "valid": False,
                "reason": f"Output violated constraints: {', '.join(violations)}",
                "violations": violations,
                "auto_fixable": auto_fixable,
            }

        return {
            "valid": True,
            "reason": "ok",
            "violations": [],
            "auto_fixable": [],
        }
