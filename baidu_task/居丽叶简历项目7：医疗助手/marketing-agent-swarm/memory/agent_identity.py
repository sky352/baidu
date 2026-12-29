"""
Agent 身份管理
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional
import json
from loguru import logger


@dataclass
class AgentIdentity:
    agent_id: str
    name: str
    role: str
    capabilities: list
    system_prompt_summary: str = ""


class AgentIdentityManager:
    """Agent 身份管理器"""

    def __init__(self, identity_dir: Optional[str] = None):
        self.identity_dir = Path(identity_dir) if identity_dir else Path(__file__).parent / "agents"
        self.identities: Dict[str, AgentIdentity] = {}

    def get_identity(self, agent_id: str) -> Optional[AgentIdentity]:
        if agent_id in self.identities:
            return self.identities[agent_id]

        identity_file = self.identity_dir / agent_id / "IDENTITY.md"
        if identity_file.exists():
            try:
                with open(identity_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                identity = self._parse_identity(content, agent_id)
                self.identities[agent_id] = identity
                return identity
            except Exception as e:
                logger.warning(f"Failed to load identity for {agent_id}: {e}")
        return None

    def _parse_identity(self, content: str, agent_id: str) -> AgentIdentity:
        # 简单解析 IDENTITY.md
        lines = content.split('\n')
        name = agent_id
        role = ""
        capabilities = []
        for line in lines:
            if line.startswith("# "):
                name = line[2:].strip()
            elif line.startswith("**角色**"):
                role = line.split("：")[-1].strip() if "：" in line else ""
            elif line.startswith("- ") and "能力" not in line:
                capabilities.append(line[2:].strip())

        return AgentIdentity(
            agent_id=agent_id,
            name=name,
            role=role,
            capabilities=capabilities,
            system_prompt_summary=content[:500]
        )
