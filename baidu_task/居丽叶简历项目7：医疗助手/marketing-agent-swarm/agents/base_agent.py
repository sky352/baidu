"""
Agent 基类
支持 LLM 驱动的 Skill 调用 + Swarm 协作
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from loguru import logger

from core import LLMClient, AgentLoop
from core.skill_registry import SkillRegistry


class BaseAgent(ABC):
    """Agent 基类 - 子类需实现 get_system_prompt() 和 register_tools()"""

    def __init__(
        self,
        agent_id: str,
        config: Dict[str, Any],
        llm_client: Optional[LLMClient] = None
    ):
        self.agent_id = agent_id
        self.config = config
        self.llm_client = llm_client or LLMClient(model_type=config.get('model', 'openai_compatible'))
        self.loop = AgentLoop(max_iterations=config.get('max_iterations', 10))
        self.skill_registry = SkillRegistry()
        self.register_tools()

        self.capabilities: List[str] = []
        self.shared_context: Optional[Any] = None
        self.identity_manager: Optional[Any] = None

        logger.info(
            f"Initialized {self.__class__.__name__} (id={agent_id}) "
            f"with {len(self.skill_registry.get_all())} skills"
        )

    @abstractmethod
    def get_system_prompt(self) -> str:
        pass

    @abstractmethod
    def register_tools(self):
        pass

    def get_tools_for_llm(self) -> List[Dict[str, Any]]:
        return self.skill_registry.to_openai_format()

    async def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        return await self.skill_registry.execute(tool_name, **arguments)

    def format_user_input(self, input_data: Dict[str, Any]) -> str:
        if 'question' in input_data:
            return input_data['question']
        elif 'query' in input_data:
            return input_data['query']
        else:
            return str(input_data)

    async def post_process_result(
        self,
        result: Dict[str, Any],
        final_response: str
    ) -> Dict[str, Any]:
        return result

    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        return await self.run_loop(input_data)

    async def run_loop(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        session_id = input_data.get('session_id')
        return await self.loop.run(self, input_data, session_id=session_id)

    # ===== Swarm 协作能力 =====

    def set_capabilities(self, capabilities: List[str]):
        self.capabilities = capabilities

    def get_capabilities(self) -> List[str]:
        return self.capabilities

    def attach_shared_context(self, shared_context: Any):
        self.shared_context = shared_context

    def attach_identity_manager(self, identity_manager: Any):
        self.identity_manager = identity_manager

    async def process_subtask(self, subtask: Any) -> Dict[str, Any]:
        input_data = {
            'question': subtask.description,
            'subtask_id': subtask.id,
            'subtask_type': subtask.type
        }
        return await self.run_loop(input_data)
