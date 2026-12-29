"""
熵管理器（Harness Engineering）
用于记忆系统的自动去重和压缩
"""
import hashlib
from typing import Dict, Any, List
from loguru import logger


class MemoryEntropyManager:
    """记忆熵管理器"""

    def estimate_entropy(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not messages:
            return {"entropy_level": "low", "total_messages": 0, "duplicate_rate": 0.0}

        total = len(messages)
        contents = [m.get("content", "") for m in messages]
        hashes = [hashlib.md5(c.encode()).hexdigest() for c in contents]
        unique_hashes = set(hashes)

        duplicate_rate = 1 - (len(unique_hashes) / max(total, 1))

        if duplicate_rate > 0.3:
            level = "high"
        elif duplicate_rate > 0.1:
            level = "medium"
        else:
            level = "low"

        return {
            "entropy_level": level,
            "total_messages": total,
            "unique_messages": len(unique_hashes),
            "duplicate_count": total - len(unique_hashes),
            "duplicate_rate": duplicate_rate,
        }

    def auto_clean(
        self,
        messages: List[Dict[str, Any]],
        enable_deduplication: bool = True,
        enable_compression: bool = True,
        max_messages: int = 50
    ) -> List[Dict[str, Any]]:
        cleaned = list(messages)

        if enable_deduplication:
            seen_hashes = set()
            deduped = []
            for msg in cleaned:
                content_hash = hashlib.md5(msg.get("content", "").encode()).hexdigest()
                if content_hash not in seen_hashes:
                    seen_hashes.add(content_hash)
                    deduped.append(msg)
            cleaned = deduped

        if enable_compression and len(cleaned) > max_messages:
            # 保留最近的消息，早期消息压缩为摘要
            recent = cleaned[-(max_messages // 2):]
            early = cleaned[:-(max_messages // 2)]

            if early:
                summary_msg = {
                    "role": "system",
                    "content": f"[历史对话摘要: 共{len(early)}条消息已压缩，包含{len(set(m['role'] for m in early))}轮对话]"
                }
                cleaned = [summary_msg] + recent

        return cleaned[:max_messages]

    def deduplicate_sessions(self, sessions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen_contents = set()
        deduped = []
        for session in sessions:
            content_key = session.get("content", "")[:100]
            content_hash = hashlib.md5(content_key.encode()).hexdigest()
            if content_hash not in seen_contents:
                seen_contents.add(content_hash)
                deduped.append(session)
        return deduped
