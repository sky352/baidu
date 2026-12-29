"""
长期记忆：基于 Mem0 的跨会话记忆管理

功能：
- 使用 Mem0 API 存储分析会话总结
- 向量相似度搜索历史案例
"""
from typing import Dict, List, Any, Optional
from datetime import datetime
from loguru import logger
import os
import sys

try:
    from .entropy_manager import MemoryEntropyManager
    ENTROPY_ENABLED = True
except ImportError:
    ENTROPY_ENABLED = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
try:
    from config import MEM0_CONFIG
except ImportError:
    MEM0_CONFIG = None

try:
    from mem0 import MemoryClient
    MEM0_AVAILABLE = True
except ImportError:
    MEM0_AVAILABLE = False
    logger.warning("mem0ai not installed. Long-term memory disabled.")


class LongTermMemory:
    """长期记忆管理器（基于 Mem0）"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if not MEM0_AVAILABLE:
            self.enabled = False
            return

        self.enabled = True
        self.entropy_manager = MemoryEntropyManager() if ENTROPY_ENABLED else None

        try:
            mem0_api_key = None
            if config and "api_key" in config:
                mem0_api_key = config["api_key"]
            elif MEM0_CONFIG and "api_key" in MEM0_CONFIG:
                mem0_api_key = MEM0_CONFIG["api_key"]
            else:
                mem0_api_key = os.getenv("MEM0_API_KEY")

            if not mem0_api_key:
                raise ValueError("MEM0_API_KEY not found")

            self.mem0 = MemoryClient(api_key=mem0_api_key)
            logger.info("LongTermMemory initialized with Mem0")

        except Exception as e:
            logger.warning(f"Failed to initialize Mem0: {e}")
            self.enabled = False

    def add_session_summary(
        self,
        session_id: str,
        question: str,
        answer: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        if not self.enabled:
            return None

        try:
            memory_text = f"问题：{question}\\n回答：{answer[:500]}..."
            result = self.mem0.add(
                messages=[{"role": "user", "content": memory_text}],
                user_id="marketing_user",
                metadata={
                    "type": "session_summary",
                    "session_id": session_id,
                    "timestamp": datetime.now().isoformat(),
                    **(metadata or {})
                }
            )
            if isinstance(result, dict):
                memory_id = result.get("id", result.get("results", [{}])[0].get("id"))
            else:
                memory_id = str(result)
            logger.info(f"Added session summary to Mem0: {memory_id}")
            return memory_id
        except Exception as e:
            logger.error(f"Failed to add session summary: {e}")
            return None

    def search_similar_sessions(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []

        try:
            results = self.mem0.search(query=query, user_id="marketing_user", limit=limit * 2)

            formatted_results = []
            if isinstance(results, dict):
                results_list = results.get("results", [])
            elif isinstance(results, list):
                results_list = results
            else:
                results_list = []

            for result in results_list:
                formatted_results.append({
                    "memory_id": result.get("id", "unknown"),
                    "content": result.get("memory", result.get("text", "")),
                    "score": result.get("score", 0.0),
                    "metadata": result.get("metadata", {}),
                })

            if self.entropy_manager and len(formatted_results) > 0:
                formatted_results = self.entropy_manager.deduplicate_sessions(formatted_results)

            return formatted_results[:limit]

        except Exception as e:
            logger.error(f"Failed to search similar sessions: {e}")
            return []
