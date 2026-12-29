import json
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple, Union

import requests
from agentscope.agent import AgentBase
from agentscope.message import Msg

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

logger = logging.getLogger(__name__)


class PaperSearchAgent(AgentBase):
    """Searches the local catalog and enriches it from external paper sources."""

    def __init__(self, name: str = "PaperSearchAgent", model=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        self._paper_db = None
        self._session = None
        self._implementation_index = None

    def _get_paper_db(self):
        if self._paper_db is None:
            from config import PAPER_CONFIG
            from models.paper_db import PaperDB

            self._paper_db = PaperDB(PAPER_CONFIG["paper_db_path"])
            self._paper_db.seed_demo_data()
        return self._paper_db

    def _get_implementation_index(self):
        if self._implementation_index is None:
            from config import IMPLEMENTATION_CONFIG
            from utils.implementation_index import load_implementation_index

            self._implementation_index = load_implementation_index(
                enabled=IMPLEMENTATION_CONFIG.get("enabled", True),
                repo_root=IMPLEMENTATION_CONFIG.get("repo_root", ""),
            )
        return self._implementation_index

    def _get_session(self):
        if self._session is None:
            from config import SOURCE_CONFIG

            self._session = requests.Session()
            self._session.headers.update({"User-Agent": SOURCE_CONFIG.get("user_agent", "SmartPaperAssistant/0.1")})
        return self._session

    @staticmethod
    def _extract_query(payload: Dict) -> str:
        context = payload.get("context", {})
        query = str(context.get("rewritten_query", "")).strip()
        if query:
            return query

        recent_dialogue = context.get("recent_dialogue", [])
        for msg in reversed(recent_dialogue):
            if msg.get("role") == "user":
                content = str(msg.get("content", "")).strip()
                if content:
                    return content
        return ""

    @staticmethod
    def _format_answer(query: str, papers: List[Dict], external_errors: List[str]) -> str:
        if not papers:
            suffix = f"\n外部检索暂时失败: {'; '.join(external_errors)}" if external_errors else ""
            return f"没有找到和“{query}”相关的论文结果。{suffix}"

        lines = [f"共找到 {len(papers)} 篇相关论文，优先建议先看前 3 篇："]
        for idx, paper in enumerate(papers[:5], 1):
            authors = ", ".join(paper.get("authors", [])[:3])
            metadata = paper.get("metadata_json", {}) or {}
            source = paper.get("result_source") or metadata.get("source") or "local"
            pdf_hint = "，PDF可用" if paper.get("best_pdf_url") or paper.get("pdf_available") else ""
            impl_hint = ""
            if metadata.get("has_implementation"):
                impl_hint = "，有本地实现"
                if metadata.get("has_zh_implementation_docs"):
                    impl_hint += "/中文讲解"
            lines.append(
                f"{idx}. {paper['title']} ({paper.get('year', '未知')}, {paper.get('venue', '未知来源')}, {source}{pdf_hint}{impl_hint})"
            )
            if authors:
                lines.append(f"   作者: {authors}")
            lines.append(f"   摘要要点: {paper.get('abstract', '')[:120]}")
        if external_errors:
            lines.append(f"外部源部分失败: {'; '.join(external_errors)}")
        return "\n".join(lines)

    def _annotate_implementation_refs(self, papers: List[Dict]) -> List[Dict]:
        implementation_index = self._get_implementation_index()
        if not implementation_index:
            return papers

        paper_db = self._get_paper_db()
        enriched: List[Dict] = []
        for paper in papers:
            item = implementation_index.enrich_paper(paper)
            if item.get("metadata_json") != (paper.get("metadata_json") or {}) and item.get("paper_id"):
                paper_db.update_paper_metadata(item["paper_id"], metadata_json=item["metadata_json"])
            enriched.append(item)
        return enriched

    def _search_external(self, query: str, limit: int) -> Tuple[List[Dict], List[str]]:
        from config import SOURCE_CONFIG
        from engine.source_adapters import arxiv_adapter
        from engine.source_adapters.openalex_adapter import OpenAlexAdapter

        if not SOURCE_CONFIG.get("external_search_enabled", True):
            return [], []

        session = self._get_session()
        paper_db = self._get_paper_db()
        external_papers: List[Dict] = []
        errors: List[str] = []

        try:
            openalex = OpenAlexAdapter(
                session=session,
                email=SOURCE_CONFIG.get("contact_email", ""),
                api_key=SOURCE_CONFIG.get("openalex_api_key", ""),
            )
            external_papers.extend(openalex.search_works(query, limit=limit))
        except Exception as exc:
            logger.warning("OpenAlex search failed: %s", exc)
            errors.append(f"OpenAlex: {exc}")

        try:
            external_papers.extend(arxiv_adapter.search_papers(query, limit=limit, session=session))
        except Exception as exc:
            logger.warning("arXiv search failed: %s", exc)
            errors.append(f"arXiv: {exc}")

        saved: List[Dict] = []
        for paper in external_papers:
            try:
                item = paper_db.upsert_paper(paper)
                item["result_source"] = (paper.get("metadata_json") or {}).get("source", "external")
                saved.append(item)
            except Exception as exc:
                logger.warning("Failed to save external paper '%s': %s", paper.get("title", ""), exc)
        return saved, errors

    @staticmethod
    def _merge_results(primary: List[Dict], secondary: List[Dict], limit: int) -> List[Dict]:
        seen = set()
        merged: List[Dict] = []
        for paper in primary + secondary:
            key = paper.get("paper_id") or paper.get("doi") or paper.get("arxiv_id") or paper.get("title")
            if not key or key in seen:
                continue
            seen.add(key)
            merged.append(paper)
            if len(merged) >= limit:
                break
        return merged

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
        payload: Dict = {}
        if isinstance(x, list):
            content = x[-1].content if x else "{}"
        elif isinstance(x, Msg):
            content = x.content
        else:
            content = "{}"

        if isinstance(content, str):
            try:
                payload = json.loads(content)
            except json.JSONDecodeError:
                payload = {"context": {"rewritten_query": content}}
        elif isinstance(content, dict):
            payload = content

        query = self._extract_query(payload)
        paper_db = self._get_paper_db()
        limit = 8
        local_papers = paper_db.search_papers(query, limit=limit) if query else paper_db.list_recent_papers(limit=limit)
        for paper in local_papers:
            paper["result_source"] = "local"
        local_papers = self._annotate_implementation_refs(local_papers)

        external_papers: List[Dict] = []
        external_errors: List[str] = []
        if query:
            external_papers, external_errors = self._search_external(query, limit=5)
            external_papers = self._annotate_implementation_refs(external_papers)

        papers = self._merge_results(local_papers, external_papers, limit=limit)

        result = {
            "status": "success" if papers else "no_results",
            "query": query,
            "answer": self._format_answer(query or "最新论文", papers, external_errors),
            "papers": papers,
            "total_hits": len(papers),
            "external_hits": len(external_papers),
            "external_errors": external_errors,
            "summary": f"论文检索: {query or '最新论文'}",
            "selected_paper_id": papers[0]["paper_id"] if papers else "",
        }
        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
