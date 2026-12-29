"""
统一的 Skills 注册（自动发现）
所有 Worker Agents 共享
"""
from core.skill_loader import discover_skills
from core.skill_registry import SkillParameter
from pathlib import Path
from loguru import logger
import inspect


class SkillRegistryMixin:
    """统一注册所有 Skills（自动发现模式）"""

    def register_all_skills(self):
        project_root = Path(__file__).parent.parent
        discovered = discover_skills(project_root)

        for skill_info in discovered:
            function_name = skill_info["function_name"]
            metadata = skill_info["metadata"]
            func = skill_info["function"]

            description = metadata.get("description", f"Skill: {skill_info['name']}")
            parameters = self._infer_skill_parameters(skill_info)

            self.skill_registry.register(
                name=function_name,
                function=func,
                description=description,
                parameters=parameters
            )
            logger.info(f"Registered skill: {function_name}")

        logger.info(f"Total {len(discovered)} skills registered")

    def _infer_skill_parameters(self, skill_info: dict) -> list:
        func = skill_info["function"]
        sig = inspect.signature(func)
        parameters = []

        for param_name, param in sig.parameters.items():
            if param_name in ["self", "args", "kwargs"]:
                continue

            required = param.default == inspect.Parameter.empty
            param_type = "string"
            if any(k in param_name for k in ["count", "limit", "max", "iterations"]):
                param_type = "number"

            param_desc = param_name.replace('_', ' ').title()
            parameters.append(SkillParameter(
                param_name, param_type, param_desc, required
            ))

        return parameters
