"""
短期记忆：会话级对话历史管理

功能：
- 管理会话级的对话历史（messages）
- 支持两种存储后端：内存（默认）和 Redis（可选）
- 自动过期机制
- 熵管理：自动去重和压缩
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
import json
from loguru import logger

try:
    from .entropy_manager import MemoryEntropyManager
    ENTROPY_ENABLED = True
except ImportError:
    logger.warning("EntropyManager not found, running without entropy management")
    ENTROPY_ENABLED = False


@dataclass
class ConversationHistory:
    session_id: str
    messages: List[Dict[str, str]] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_updated: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_message(self, role: str, content: str):
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        self.last_updated = datetime.now()

    def get_recent_messages(self, limit: int = 50) -> List[Dict[str, str]]:
        return self.messages[-limit:]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "messages": self.messages,
            "created_at": self.created_at.isoformat(),
            "last_updated": self.last_updated.isoformat(),
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationHistory":
        return cls(
            session_id=data["session_id"],
            messages=data["messages"],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_updated=datetime.fromisoformat(data["last_updated"]),
            metadata=data.get("metadata", {})
        )


class ShortTermMemory:
    """短期记忆管理器 - 单例模式"""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        storage_type: str = "memory",
        redis_config: Optional[Dict[str, Any]] = None
    ):
        if hasattr(self, '_initialized'):
            return

        self.storage_type = storage_type
        self.sessions: Dict[str, ConversationHistory] = {}
        self.redis_client = None
        self._initialized = True

        self.entropy_manager = MemoryEntropyManager() if ENTROPY_ENABLED else None

        if storage_type == "redis":
            try:
                import redis
                config = redis_config or {}
                self.redis_client = redis.Redis(
                    host=config.get("host", "localhost"),
                    port=config.get("port", 6379),
                    db=config.get("db", 0),
                    password=config.get("password"),
                    decode_responses=True
                )
                self.redis_client.ping()
                logger.info("ShortTermMemory initialized with Redis")
            except Exception as e:
                logger.error(f"Failed to connect to Redis: {e}. Falling back to memory.")
                self.storage_type = "memory"
        else:
            logger.info("ShortTermMemory initialized with in-memory storage")

    def create_session(self, session_id: str, metadata: Optional[Dict[str, Any]] = None) -> ConversationHistory:
        history = ConversationHistory(session_id=session_id, metadata=metadata or {})
        if self.storage_type == "memory":
            self.sessions[session_id] = history
        elif self.storage_type == "redis" and self.redis_client:
            self._save_to_redis(history)
        return history

    def add_message(self, session_id: str, role: str, content: str):
        history = self.get_session(session_id)
        if history is None:
            history = self.create_session(session_id)
        history.add_message(role, content)
        if self.storage_type == "redis" and self.redis_client:
            self._save_to_redis(history)

    def get_session(self, session_id: str) -> Optional[ConversationHistory]:
        if self.storage_type == "memory":
            return self.sessions.get(session_id)
        elif self.storage_type == "redis" and self.redis_client:
            return self._load_from_redis(session_id)
        return None

    def get_recent_messages(self, session_id: str, limit: int = 50) -> List[Dict[str, str]]:
        history = self.get_session(session_id)
        if history:
            messages = history.get_recent_messages(limit)
            if self.entropy_manager and len(messages) > 0:
                if len(messages) >= 10:
                    entropy_info = self.entropy_manager.estimate_entropy(messages)
                    if entropy_info["entropy_level"] == "high":
                        logger.warning(f"Session {session_id} high entropy (dup rate: {entropy_info['duplicate_rate']:.1%})")
                messages = self.entropy_manager.auto_clean(
                    messages, enable_deduplication=True, enable_compression=True, max_messages=limit
                )
            return messages
        return []

    def get_history(self, session_id: str, limit: int = 10) -> List[Dict[str, str]]:
        messages = self.get_recent_messages(session_id, limit * 2)
        openai_messages = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in messages if msg["role"] in ["user", "assistant"]
        ]
        return openai_messages

    def clear_session(self, session_id: str):
        if self.storage_type == "memory":
            self.sessions.pop(session_id, None)
        elif self.storage_type == "redis" and self.redis_client:
            key = f"session:{session_id}"
            self.redis_client.delete(key)

    def _save_to_redis(self, history: ConversationHistory):
        if not self.redis_client:
            return
        try:
            key = f"session:{history.session_id}"
            value = json.dumps(history.to_dict())
            self.redis_client.setex(key, 3600, value)
        except Exception as e:
            logger.error(f"Failed to save to Redis: {e}")

    def _load_from_redis(self, session_id: str) -> Optional[ConversationHistory]:
        if not self.redis_client:
            return None
        try:
            key = f"session:{session_id}"
            value = self.redis_client.get(key)
            if value:
                data = json.loads(value)
                return ConversationHistory.from_dict(data)
        except Exception as e:
            logger.error(f"Failed to load from Redis: {e}")
        return None
