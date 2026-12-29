"""
会话总结管理
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any, List, Optional


@dataclass
class SessionSummary:
    """会话总结"""
    session_id: str
    question: str
    answer: str
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    agent_contributions: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "question": self.question,
            "answer": self.answer[:500] if self.answer else "",
            "duration": self.duration_seconds,
            "agents": list(self.agent_contributions.keys()),
            **self.metadata
        }


class SessionSummaryManager:
    """会话总结管理器"""

    def __init__(self):
        self.summaries: Dict[str, SessionSummary] = {}

    def save_summary(self, summary: SessionSummary):
        self.summaries[summary.session_id] = summary

    def get_summary(self, session_id: str) -> Optional[SessionSummary]:
        return self.summaries.get(session_id)

    def list_summaries(self, limit: int = 20) -> List[SessionSummary]:
        return list(self.summaries.values())[-limit:]

    @staticmethod
    def from_shared_context(
        session_id: str,
        question: str,
        shared_context,
        final_answer: str,
        start_time: datetime,
        end_time: datetime
    ) -> SessionSummary:
        contributions = {}
        if hasattr(shared_context, 'agent_contributions'):
            for agent_id, contrib in shared_context.agent_contributions.items():
                contributions[agent_id] = str(contrib)[:500]

        return SessionSummary(
            session_id=session_id,
            question=question,
            answer=final_answer,
            start_time=start_time,
            end_time=end_time,
            agent_contributions=contributions,
            metadata={
                "subtasks_completed": len(shared_context.get_all_completed_subtasks()),
                "total_subtasks": len(shared_context.task_decomposition),
            } if hasattr(shared_context, 'task_decomposition') else {}
        )
