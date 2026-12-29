import json
import os
import sys
from typing import Dict, List, Optional, Union

from agentscope.agent import AgentBase
from agentscope.message import Msg

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))


class PaperQAAgent(AgentBase):
    """Answers detailed questions about a paper using local PDF snippets when available."""

    def __init__(self, name: str = "PaperQAAgent", model=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        self._paper_db = None
        self._extract_pdf_text = None
        self._extract_focus_excerpt = None
        self._retrieve_relevant_chunks = None

    def _get_paper_db(self):
        if self._paper_db is None:
            from config import PAPER_CONFIG
            from models.paper_db import PaperDB
            from utils.pdf_text import extract_focus_excerpt, extract_pdf_text, retrieve_relevant_chunks

            self._paper_db = PaperDB(PAPER_CONFIG["paper_db_path"])
            self._paper_db.seed_demo_data()
            self._extract_pdf_text = extract_pdf_text
            self._extract_focus_excerpt = extract_focus_excerpt
            self._retrieve_relevant_chunks = retrieve_relevant_chunks
        return self._paper_db

    @staticmethod
    def _parse_payload(content) -> Dict:
        if isinstance(content, str):
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return {"context": {"rewritten_query": content}}
        return content or {}

    @staticmethod
    def _extract_question(payload: Dict) -> str:
        context = payload.get("context", {})
        query = str(context.get("rewritten_query", "")).strip()
        if query:
            return query

        for msg in reversed(context.get("recent_dialogue", [])):
            if msg.get("role") == "user":
                content = str(msg.get("content", "")).strip()
                if content:
                    return content
        return ""

    def _pick_recent_paper(self, recent_dialogue: List[Dict], paper_db) -> Optional[Dict]:
        if not recent_dialogue:
            return None

        recent_papers = paper_db.list_recent_papers(limit=120)
        for msg in reversed(recent_dialogue):
            if msg.get("role") != "assistant":
                continue
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            for paper in recent_papers:
                title = str(paper.get("title", "")).strip()
                if title and title in content:
                    return paper
        return None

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

        search_data = previous.get("paper_search", {})
        papers = search_data.get("papers", [])
        if papers:
            return papers[0]

        for prev_name in ("paper_summary", "paper_download", "citation_export", "paper_qa"):
            prev_data = previous.get(prev_name, {})
            prev_paper_id = str(prev_data.get("paper_id", "")).strip()
            if prev_paper_id:
                paper = paper_db.get_paper(prev_paper_id)
                if paper:
                    return paper

        recent_paper = self._pick_recent_paper(context.get("recent_dialogue", []), paper_db)
        if recent_paper:
            return recent_paper

        query = self._extract_question(payload)
        hits = paper_db.search_papers(query, limit=1)
        return hits[0] if hits else None

    async def _llm_answer(self, question: str, paper: Dict, snippets: List[Dict], basis: str) -> str:
        if not self.model or not snippets:
            return ""

        prompt_lines = [
            "请基于给定论文片段回答问题，不能脱离片段编造。",
            "如果片段不足以完全回答，要明确说明当前证据不足。",
            f"论文标题: {paper.get('title', '')}",
            f"问题: {question}",
            f"回答依据: {basis}",
        ]
        for idx, item in enumerate(snippets, 1):
            prompt_lines.append(f"片段{idx}: {item.get('text', '')}")

        try:
            response = await self.model([{"role": "user", "content": "\n".join(prompt_lines)}])
        except Exception:
            return ""

        if hasattr(response, "content") and isinstance(response.content, str):
            return response.content.strip()
        if hasattr(response, "text") and isinstance(response.text, str):
            return response.text.strip()
        return str(response).strip()

    @staticmethod
    def _fallback_answer(question: str, paper: Dict, snippets: List[Dict], basis: str) -> str:
        if snippets:
            lines = [f"根据《{paper['title']}》当前可用的{basis}内容，与你问题最相关的是："]
            for idx, item in enumerate(snippets[:3], 1):
                lines.append(f"{idx}. {item.get('text', '')[:220]}")
            lines.append("当前回答基于片段检索结果，建议继续查看方法和实验部分确认细节。")
            return "\n".join(lines)

        abstract = str(paper.get("abstract", "")).strip()
        if abstract:
            return (
                f"我暂时没有从《{paper['title']}》的本地 PDF 中检索到足够证据，"
                f"先基于元数据回答：{abstract[:260]}"
            )

        return f"目前还没有足够内容回答你关于《{paper['title']}》的问题，建议先下载 PDF 后再问。"

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
        if isinstance(x, list):
            content = x[-1].content if x else "{}"
        elif isinstance(x, Msg):
            content = x.content
        else:
            content = "{}"

        payload = self._parse_payload(content)
        paper_db = self._get_paper_db()
        paper = self._pick_paper(payload, paper_db)
        question = self._extract_question(payload)
        if not paper:
            result = {
                "status": "no_paper",
                "answer": "没有定位到你问的是哪篇论文。先给我论文标题，或者先检索出候选论文。",
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        pdf_path = str(paper.get("pdf_path", "") or "").strip()
        pdf_text = self._extract_pdf_text(pdf_path, from_page=1, to_page=6, max_chars=22000) if pdf_path else ""
        if pdf_text:
            focus_text = self._extract_focus_excerpt(pdf_text, max_chars=8000)
            snippets = self._retrieve_relevant_chunks(question, focus_text, top_k=3)
            if not snippets:
                snippets = self._retrieve_relevant_chunks("", focus_text, top_k=2)
            basis = "本地 PDF 片段"
        else:
            abstract = str(paper.get("abstract", "")).strip()
            snippets = self._retrieve_relevant_chunks(question, abstract, top_k=2) if abstract else []
            if not snippets and abstract:
                snippets = self._retrieve_relevant_chunks("", abstract, top_k=2)
            basis = "论文摘要"

        llm_answer = await self._llm_answer(question, paper, snippets, basis)
        answer = llm_answer or self._fallback_answer(question, paper, snippets, basis)

        result = {
            "status": "success" if snippets or paper.get("abstract") else "no_evidence",
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "question": question,
            "answer": answer,
            "qa_basis": "pdf_retrieval" if pdf_text else "metadata",
            "pdf_path": pdf_path,
            "relevant_snippets": snippets,
            "summary": f"论文问答: {paper['title']}",
        }
        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
