"""
共享上下文（SharedContext）
类似蚁群的"信息素"机制，Agent 之间通过 SharedContext 间接通信
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, List, Optional
from datetime import datetime
from loguru import logger


class TaskStatus(Enum):
    PENDING = "pending"
    CLAIMED = "claimed"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SubTask:
    id: str
    type: str
    description: str
    assigned_agent: str
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Any] = None
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None

    def claim(self):
        self.status = TaskStatus.CLAIMED

    def start(self):
        self.status = TaskStatus.IN_PROGRESS

    def complete(self, result: Any):
        self.result = result
        self.status = TaskStatus.COMPLETED
        self.completed_at = datetime.now()

    def fail(self, error: str):
        self.result = {"error": error}
        self.status = TaskStatus.FAILED


@dataclass
class AgentContribution:
    agent_id: str
    subtask_id: str
    result: Any
    timestamp: datetime = field(default_factory=datetime.now)


class SharedContext:
    """共享上下文 - Swarm 协作的核心通信机制"""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.task_decomposition: Dict[str, SubTask] = {}
        self.agent_contributions: Dict[str, AgentContribution] = {}
        self.events: List[Event] = []
        self.global_context: Dict[str, Any] = {}
        self.created_at = datetime.now()

    # ===== 子任务管理 =====

    def add_subtask(self, subtask: SubTask):
        self.task_decomposition[subtask.id] = subtask
        self.publish_event(Event(
            type=EventType.SUBTASK_CREATED,
            source_agent="lead_agent",
            data={"subtask_id": subtask.id, "type": subtask.type}
        ))

    def get_subtask(self, subtask_id: str) -> Optional[SubTask]:
        return self.task_decomposition.get(subtask_id)

    def get_all_completed_subtasks(self) -> List[SubTask]:
        return [st for st in self.task_decomposition.values() if st.status == TaskStatus.COMPLETED]

    def get_subtasks_for_agent(self, agent_id: str) -> List[SubTask]:
        return [st for st in self.task_decomposition.values() if st.assigned_agent == agent_id and st.status in (TaskStatus.PENDING, TaskStatus.CLAIMED)]

    def start_subtask(self, subtask_id: str):
        subtask = self.task_decomposition.get(subtask_id)
        if subtask:
            subtask.start()

    def complete_subtask(self, subtask_id: str, agent_id: str, result: Any):
        subtask = self.task_decomposition.get(subtask_id)
        if subtask:
            subtask.complete(result)

            contribution = AgentContribution(
                agent_id=agent_id,
                subtask_id=subtask_id,
                result=result
            )
            self.agent_contributions[f"{agent_id}_{subtask_id}"] = contribution

            self.publish_event(Event(
                type=EventType.SUBTASK_COMPLETED,
                source_agent=agent_id,
                data={"subtask_id": subtask_id, "type": subtask.type}
            ))

    def is_all_subtasks_completed(self) -> bool:
        if not self.task_decomposition:
            return False
        return all(st.status == TaskStatus.COMPLETED for st in self.task_decomposition.values())

    # ===== 贡献管理 =====

    def get_contributions(self) -> List[AgentContribution]:
        return list(self.agent_contributions.values())

    # ===== 事件系统 =====

    def publish_event(self, event: Event):
        self.events.append(event)
        logger.debug(f"[Event] {event.type.value} from {event.source_agent}")

    # ===== 全局上下文 =====

    def set_global(self, key: str, value: Any):
        self.global_context[key] = value

    def get_global(self, key: str, default: Any = None) -> Any:
        return self.global_context.get(key, default)

    # ===== 摘要 =====

    def get_summary(self) -> Dict[str, Any]:
        completed = len(self.get_all_completed_subtasks())
        total = len(self.task_decomposition)
        status_counts = {}
        for st in self.task_decomposition.values():
            s = st.status.value
            status_counts[s] = status_counts.get(s, 0) + 1

        return {
            "session_id": self.session_id,
            "total_subtasks": total,
            "completed_subtasks": completed,
            "agents_involved": list(set(c.agent_id for c in self.agent_contributions.values())),
            "status_distribution": status_counts,
            "events_count": len(self.events),
        }
