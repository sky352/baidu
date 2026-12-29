"""
Skill 注册系统
直接将 Skill 函数转换为 OpenAI function calling 格式
"""
from typing import Dict, Any, List, Callable, Optional
from dataclasses import dataclass
import inspect
import asyncio
from loguru import logger


@dataclass
class SkillParameter:
    """Skill 参数定义"""
    name: str
    type: str
    description: str
    required: bool = False
    enum: Optional[List[str]] = None


class SkillRegistry:
    """Skill 注册表 - 存储 Skill 函数并提供执行和格式转换能力"""

    def __init__(self):
        self.skills: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        name: str,
        function: Callable,
        description: str,
        parameters: List[SkillParameter]
    ):
        self.skills[name] = {
            'function': function,
            'description': description,
            'parameters': parameters,
            'is_async': inspect.iscoroutinefunction(function)
        }
        logger.debug(f"Registered skill: {name}")

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        return self.skills.get(name)

    def get_all(self) -> Dict[str, Dict[str, Any]]:
        return self.skills

    async def execute(self, name: str, **kwargs) -> Dict[str, Any]:
        skill = self.skills.get(name)
        if not skill:
            return {"success": False, "error": f"Skill not found: {name}"}

        try:
            if skill['is_async']:
                result = await skill['function'](**kwargs)
            else:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None, lambda: skill['function'](**kwargs)
                )
            return result
        except Exception as e:
            logger.error(f"Skill execution failed: {name} - {str(e)}")
            return {"success": False, "error": str(e), "skill": name}

    def to_openai_format(self) -> List[Dict[str, Any]]:
        tools = []
        for name, skill in self.skills.items():
            properties = {}
            required = []
            for param in skill['parameters']:
                prop = {'type': param.type, 'description': param.description}
                if param.enum:
                    prop['enum'] = param.enum
                properties[param.name] = prop
                if param.required:
                    required.append(param.name)

            tools.append({
                'type': 'function',
                'function': {
                    'name': name,
                    'description': skill['description'],
                    'parameters': {
                        'type': 'object',
                        'properties': properties,
                        'required': required
                    }
                }
            })
        return tools
