"""
状态管理器
"""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, Any, List, Optional


class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TaskState:
    task_id: str
    agent_id: str
    input_data: Dict[str, Any]
    max_iterations: int = 10
    status: TaskStatus = TaskStatus.PENDING
    iteration: int = 0
    intermediate_results: List[Dict] = field(default_factory=list)
    final_result: Optional[Dict] = None

    def should_continue(self) -> bool:
        return self.status == TaskStatus.IN_PROGRESS and self.iteration < self.max_iterations

    def is_completed(self) -> bool:
        return self.status == TaskStatus.COMPLETED

    def add_intermediate_result(self, result: Dict):
        self.intermediate_results.append(result)

    def mark_completed(self, result: Dict):
        self.status = TaskStatus.COMPLETED
        self.final_result = result

    def mark_failed(self, error: str):
        self.status = TaskStatus.FAILED
        self.final_result = {"error": error}


class StateManager:
    """任务状态管理器"""

    def create_state(
        self,
        task_id: str,
        agent_id: str,
        input_data: Dict[str, Any],
        max_iterations: int = 10
    ) -> TaskState:
        return TaskState(
            task_id=task_id,
            agent_id=agent_id,
            input_data=input_data,
            max_iterations=max_iterations
        )
