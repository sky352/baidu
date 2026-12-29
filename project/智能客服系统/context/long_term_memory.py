"""
长期记忆 (Long-term Memory)
持久化存储用户信息，支持跨会话访问
"""
from typing import Dict, Any, List, Optional
import json
import os
import re
from datetime import datetime
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class LongTermMemory:
    """
    长期记忆：持久化用户信息
    - 用户偏好（产品偏好、服务偏好等）
    - 互动历史记录（投诉、订单、反馈等）
    - 统计信息
    """

    def __init__(self, user_id: str, storage_path: str = "data/memory"):
        """
        初始化长期记忆

        Args:
            user_id: 用户ID
            storage_path: 存储路径
        """
        self.user_id = user_id
        self.storage_path = storage_path
        self.db_path = os.path.join(storage_path, f"{user_id}.json")

        # 确保存储目录存在
        Path(storage_path).mkdir(parents=True, exist_ok=True)

        # 加载或初始化数据
        self.data = self._load()
        logger.info(f"Long-term memory initialized for user: {user_id}")

    def _load(self) -> Dict[str, Any]:
        """从文件加载数据"""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    logger.debug(f"Loaded long-term memory from {self.db_path}")

                    # 数据迁移：兼容旧格式
                    data = self._migrate_data(data)
                    return data
            except Exception as e:
                logger.error(f"Failed to load long-term memory: {e}")
                return self._init_data()
        else:
            logger.info("No existing long-term memory, creating new")
            return self._init_data()

    def _migrate_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        迁移旧数据格式到新格式

        Args:
            data: 原始数据

        Returns:
            迁移后的数据
        """
        # 1. 确保必需字段存在
        if "chat_history" not in data:
            data["chat_history"] = []
        if "interaction_history" not in data:
            data["interaction_history"] = []
        if "statistics" not in data:
            data["statistics"] = {}
        if "total_messages" not in data.get("statistics", {}):
            data["statistics"]["total_messages"] = 0
        if "preferences" not in data:
            data["preferences"] = []
        if "member_level" not in data:
            data["member_level"] = "normal"

        # 2. 迁移旧格式：字典 → 列表
        if isinstance(data.get("preferences"), dict):
            old_prefs = data["preferences"]
            new_prefs = []
            for pref_type, pref_value in old_prefs.items():
                if pref_value is not None:
                    new_prefs.append({"type": pref_type, "value": pref_value})
            data["preferences"] = new_prefs
            logger.info(f"Migrated: Converted preferences from dict to list ({len(new_prefs)} items)")

        # 3. 修复嵌套 bug（旧代码产生的错误数据）
        if isinstance(data.get("preferences"), list):
            fixed_prefs = []
            for pref in data["preferences"]:
                if isinstance(pref, dict):
                    if pref.get("type") == "preferences" and isinstance(pref.get("value"), list):
                        for nested_pref in pref["value"]:
                            if isinstance(nested_pref, dict) and "type" in nested_pref:
                                fixed_prefs.append({"type": nested_pref["type"], "value": nested_pref["value"]})
                        logger.info("Migrated: Fixed nested preferences bug")
                    else:
                        fixed_prefs.append(pref)

            if fixed_prefs != data["preferences"]:
                data["preferences"] = fixed_prefs

        # 保存迁移后的数据
        self.data = data
        self._save()

        return data

    def _init_data(self) -> Dict[str, Any]:
        """初始化数据结构"""
        return {
            "user_id": self.user_id,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "member_level": "normal",  # normal / silver / gold / diamond
            "preferences": [],  # 偏好列表: [{"type": "product_preference", "value": "电子产品"}, ...]
            "chat_history": [],  # 所有聊天记录（跨会话）
            "interaction_history": [],  # 所有互动记录（投诉/订单/反馈）
            "statistics": {
                "total_interactions": 0,
                "total_messages": 0,
                "frequent_categories": {}
            }
        }

    def _save(self):
        """保存数据到文件"""
        try:
            self.data["updated_at"] = datetime.now().isoformat()
            with open(self.db_path, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            logger.debug(f"Saved long-term memory to {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to save long-term memory: {e}")

    def save_preference(self, pref_type: str, value: Any):
        """
        保存用户偏好（列表格式）

        Args:
            pref_type: 偏好类型
            value: 偏好值
        """
        # 查找是否已存在该类型的偏好
        preferences = self.data["preferences"]
        found = False

        for pref in preferences:
            if pref.get("type") == pref_type:
                pref["value"] = value
                found = True
                break

        # 如果不存在，添加新的偏好
        if not found:
            preferences.append({"type": pref_type, "value": value})

        self._save()
        logger.info(f"Saved preference: {pref_type} = {value}")

    def get_preference(self, pref_type: str = None) -> Any:
        """
        获取用户偏好

        Args:
            pref_type: 偏好类型，None返回字典格式的全部偏好

        Returns:
            偏好值或偏好字典
        """
        preferences = self.data["preferences"]

        if pref_type is None:
            # 返回字典格式，方便调用方使用
            result = {}
            for pref in preferences:
                result[pref.get("type")] = pref.get("value")
            return result
        else:
            # 查找特定类型的偏好
            for pref in preferences:
                if pref.get("type") == pref_type:
                    return pref.get("value")
            return None

    def add_chat_message(self, role: str, content: str, session_id: str = None):
        """
        添加聊天消息到长期记忆

        Args:
            role: 角色 (user/assistant)
            content: 消息内容
            session_id: 会话ID（可选）
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id
        }

        self.data["chat_history"].append(message)
        self.data["statistics"]["total_messages"] += 1
        self._save()
        logger.debug(f"Added chat message to long-term memory: {role}")

    def get_chat_history(self, limit: int = None, session_id: str = None) -> List[Dict[str, Any]]:
        """
        获取聊天历史

        Args:
            limit: 返回数量限制
            session_id: 会话ID（只返回特定会话的消息）

        Returns:
            消息列表
        """
        messages = self.data["chat_history"]

        if session_id:
            messages = [m for m in messages if m.get("session_id") == session_id]

        if limit:
            return messages[-limit:]
        return messages

    def save_interaction(self, interaction_info: Dict[str, Any]):
        """
        保存互动记录（投诉/订单/反馈等）

        Args:
            interaction_info: 互动信息
        """
        interaction_record = {
            "interaction_id": f"int_{len(self.data['interaction_history']) + 1}",
            "timestamp": datetime.now().isoformat(),
            **interaction_info
        }

        self.data["interaction_history"].append(interaction_record)

        # 更新统计信息
        self.data["statistics"]["total_interactions"] += 1

        # 更新常见类别统计
        category = interaction_info.get("category")
        if category:
            freq = self.data["statistics"]["frequent_categories"]
            freq[category] = freq.get(category, 0) + 1

        self._save()
        logger.info(f"Saved interaction: {interaction_record['interaction_id']}")

    def get_interaction_history(self, limit: int = 10, category: str = None) -> List[Dict[str, Any]]:
        """
        获取互动历史

        Args:
            limit: 返回数量限制
            category: 按类别过滤（如 complaint, order, feedback）

        Returns:
            互动记录列表
        """
        history = self.data["interaction_history"]

        if category:
            history = [h for h in history if h.get("category") == category]

        return history[-limit:] if limit else history

    def search_relevant_memories(
        self,
        query: str,
        limit: int = 5,
        exclude_session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        检索与当前 query 最相关的跨会话记忆。

        返回统一格式，供 service 层直接拼装上下文。
        """
        normalized_query = str(query or "").strip()
        if not normalized_query:
            return []

        candidates: List[Dict[str, Any]] = []

        for msg in self.data.get("chat_history", []):
            if exclude_session_id and msg.get("session_id") == exclude_session_id:
                continue

            content = str(msg.get("content", "")).strip()
            score = self._score_search_text(normalized_query, content)
            if score <= 0:
                continue

            candidates.append({
                "memory_type": "chat",
                "score": round(score, 4),
                "timestamp": msg.get("timestamp", ""),
                "role": msg.get("role", ""),
                "session_id": msg.get("session_id", ""),
                "content": content[:240],
            })

        for record in self.data.get("interaction_history", []):
            searchable_text = self._interaction_to_search_text(record)
            score = self._score_search_text(normalized_query, searchable_text)
            if score <= 0:
                continue

            candidates.append({
                "memory_type": "interaction",
                "score": round(score, 4),
                "timestamp": record.get("timestamp", ""),
                "category": record.get("category", ""),
                "summary": str(record.get("summary", "")).strip()[:240],
                "content": searchable_text[:240],
            })

        candidates.sort(
            key=lambda item: (
                item.get("score", 0.0),
                item.get("timestamp", ""),
            ),
            reverse=True,
        )
        return candidates[:limit]

    def get_frequent_categories(self, top_n: int = 5) -> List[tuple]:
        """
        获取常见互动类别

        Args:
            top_n: 返回前N个

        Returns:
            [(category, count), ...]
        """
        freq = self.data["statistics"]["frequent_categories"]
        sorted_cat = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return sorted_cat[:top_n]

    @staticmethod
    def _tokenize_for_search(text: str) -> List[str]:
        text = re.sub(r"[^\w\u4e00-\u9fff]+", " ", str(text or "").lower())
        tokens: List[str] = []
        for segment in text.split():
            if segment.isascii() and segment.isalnum():
                tokens.append(segment)
                continue

            chars = [char for char in segment if char.strip()]
            tokens.extend(chars)
            for i in range(len(chars) - 1):
                tokens.append(chars[i] + chars[i + 1])
        return tokens

    def _score_search_text(self, query: str, text: str) -> float:
        query_text = str(query or "").strip()
        candidate_text = str(text or "").strip()
        if not query_text or not candidate_text:
            return 0.0

        query_tokens = self._tokenize_for_search(query_text)
        text_tokens = self._tokenize_for_search(candidate_text)
        if not query_tokens or not text_tokens:
            return 0.0

        query_vocab = set(query_tokens)
        text_vocab = set(text_tokens)
        overlap = query_vocab & text_vocab
        if not overlap and query_text not in candidate_text:
            return 0.0

        score = len(overlap) / max(len(query_vocab), 1)
        if query_text in candidate_text:
            score += 0.8

        for token in overlap:
            if len(token) >= 2:
                score += 0.08

        return score

    @staticmethod
    def _interaction_to_search_text(record: Dict[str, Any]) -> str:
        fields = [
            record.get("category", ""),
            record.get("summary", ""),
            record.get("paper_id", ""),
            record.get("title", ""),
            record.get("authors", ""),
            record.get("venue", ""),
            record.get("task_id", ""),
            record.get("citation_format", ""),
            record.get("order_id", ""),
            record.get("order_status", ""),
            record.get("complaint_type", ""),
            record.get("feedback_type", ""),
            record.get("product_name", ""),
            record.get("solution", ""),
        ]
        return " ".join(str(field).strip() for field in fields if field)

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return self.data["statistics"].copy()

    def clear_history(self):
        """清空历史记录（保留偏好）"""
        self.data["chat_history"] = []
        self.data["interaction_history"] = []
        self.data["statistics"]["total_interactions"] = 0
        self.data["statistics"]["total_messages"] = 0
        self.data["statistics"]["frequent_categories"] = {}
        self._save()
        logger.info("Cleared all history (chat + interactions)")

    def delete_all(self):
        """删除所有数据（包括文件）"""
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
            logger.warning(f"Deleted long-term memory file: {self.db_path}")

    # ===== 会员等级 =====

    def get_member_level(self) -> str:
        """获取会员等级"""
        return self.data.get("member_level", "normal")

    def set_member_level(self, level: str):
        """设置会员等级"""
        valid_levels = ["normal", "silver", "gold", "diamond"]
        if level not in valid_levels:
            logger.warning(f"Invalid member level: {level}")
            return
        self.data["member_level"] = level
        self._save()
        logger.info(f"Set member level to: {level}")

    def get_tier_benefits(self) -> Dict[str, Any]:
        """获取当前会员等级的权益"""
        try:
            from config import TIER_CONFIG
            level = self.get_member_level()
            return TIER_CONFIG.get(level, TIER_CONFIG["normal"])
        except ImportError:
            return {"priority_boost": 0, "free_return": False, "dedicated_service": False, "display": "👤 普通会员"}
