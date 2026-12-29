"""
事件定义
"""
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict
from datetime import datetime


class EventType(Enum):
    SWARM_STARTED = "swarm_started"
    SWARM_COMPLETED = "swarm_completed"
    SUBTASK_CREATED = "subtask_created"
    SUBTASK_CLAIMED = "subtask_claimed"
    SUBTASK_COMPLETED = "subtask_completed"
    AGENT_CONTRIBUTION = "agent_contribution"


@dataclass
class Event:
    type: EventType
    source_agent: str
    data: Dict[str, Any]
    timestamp: datetime = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
