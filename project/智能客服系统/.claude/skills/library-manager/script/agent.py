import json
import os
import sys
from typing import Dict, Optional, Union

from agentscope.agent import AgentBase
from agentscope.message import Msg

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))


class LibraryManagerAgent(AgentBase):
    """Handles saving and listing papers in the user's library."""

    def __init__(self, name: str = "LibraryManagerAgent", model=None, memory_manager=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        self.memory_manager = memory_manager
        self._paper_db = None

    def _get_paper_db(self):
        if self._paper_db is None:
            from config import PAPER_CONFIG
            from models.paper_db import PaperDB

            self._paper_db = PaperDB(PAPER_CONFIG["paper_db_path"])
            self._paper_db.seed_demo_data()
        return self._paper_db

    @staticmethod
    def _parse_payload(content) -> Dict:
        if isinstance(content, str):
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return {"context": {"rewritten_query": content}}
        return content or {}

    def _detect_action(self, query: str) -> str:
        text = str(query or "")
        if any(token in text for token in ("我的文库", "收藏夹", "阅读清单", "已保存", "已收藏")):
            return "list"
        if any(token in text for token in ("加入文库", "保存", "收藏", "加入收藏")):
            return "save"
        if any(token in text for token in ("记个笔记", "写笔记")):
            return "note"
        return "list"

    def _pick_paper(self, payload: Dict, paper_db) -> Optional[Dict]:
        context = payload.get("context", {})
        entities = context.get("key_entities", {})
        previous = payload.get("previous_results", {})

        paper_id = str(entities.get("paper_id", "")).strip()
        if paper_id:
            paper = paper_db.get_paper(paper_id)
            if paper:
                return paper

        title = str(entities.get("paper_title", "") or entities.get("title", "")).strip()
        if title:
            paper = paper_db.get_by_exact_title(title) or paper_db.find_by_title(title)
            if paper:
                return paper

        papers = previous.get("paper_search", {}).get("papers", [])
        if papers:
            return papers[0]
        return None

    async def reply(self, x: Optional[Union[Msg, list]] = None) -> Msg:
        if isinstance(x, list):
            content = x[-1].content if x else "{}"
        elif isinstance(x, Msg):
            content = x.content
        else:
            content = "{}"

        payload = self._parse_payload(content)
        context = payload.get("context", {})
        query = str(context.get("rewritten_query", "")).strip()
        user_id = self.memory_manager.user_id if self.memory_manager else "default_user"
        paper_db = self._get_paper_db()

        action = self._detect_action(query)
        if action == "list":
            library_items = paper_db.get_library(user_id, limit=20)
            if not library_items:
                answer = "你的文库目前还是空的。可以先检索论文，再说“把这篇加入文库”。"
            else:
                lines = [f"你的文库里有 {len(library_items)} 篇论文："]
                for idx, paper in enumerate(library_items[:10], 1):
                    lines.append(f"{idx}. {paper['title']} ({paper.get('year', '未知')})")
                answer = "\n".join(lines)
            result = {
                "status": "success",
                "action": action,
                "answer": answer,
                "library_items": library_items,
                "summary": "查看文库",
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        paper = self._pick_paper(payload, paper_db)
        if not paper:
            result = {
                "status": "no_paper",
                "action": action,
                "answer": "没有找到要保存的论文。先明确论文标题，或者先做一次检索。",
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        if action == "note":
            note = f"关注论文 {paper['title']}，后续可补充方法和实验细节。"
            paper_db.add_note(user_id, paper["paper_id"], note, note_type="reading_note")
            answer = f"已经为《{paper['title']}》记了一条阅读笔记。"
        else:
            paper_db.add_to_library(user_id, paper["paper_id"])
            answer = f"已经把《{paper['title']}》加入你的文库。"

        result = {
            "status": "success",
            "action": action,
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "answer": answer,
            "saved_papers": [paper],
            "summary": answer,
        }
        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
