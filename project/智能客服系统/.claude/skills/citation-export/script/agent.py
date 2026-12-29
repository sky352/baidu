import json
import os
import re
import sys
from typing import Dict, Optional, Union

from agentscope.agent import AgentBase
from agentscope.message import Msg

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))


class CitationExportAgent(AgentBase):
    """Exports basic citation formats for a paper."""

    def __init__(self, name: str = "CitationExportAgent", model=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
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

    @staticmethod
    def _bibtex_key(paper: Dict) -> str:
        first_author = paper.get("authors", ["paper"])[0].split()[-1].lower()
        title_token = re.sub(r"[^a-z0-9]+", "", paper["title"].split()[0].lower())
        return f"{first_author}{paper.get('year', 'paper')}{title_token}"

    def _format_citations(self, paper: Dict) -> Dict[str, str]:
        authors = paper.get("authors", [])
        author_line = ", ".join(authors)
        year = paper.get("year", "n.d.")
        title = paper["title"]
        venue = paper.get("venue", "Unknown Venue")
        source_url = paper.get("source_url", "")

        bibtex = (
            f"@article{{{self._bibtex_key(paper)},\n"
            f"  title={{ {title} }},\n"
            f"  author={{ {author_line} }},\n"
            f"  journal={{ {venue} }},\n"
            f"  year={{ {year} }},\n"
            f"  url={{ {source_url} }}\n"
            f"}}"
        )
        apa = f"{author_line} ({year}). {title}. {venue}."
        gbt = f"{author_line}. {title}[J]. {venue}, {year}."
        return {"bibtex": bibtex, "apa": apa, "gbt7714": gbt}

    async def reply(self, x: Optional[Union[Msg, list]] = None) -> Msg:
        if isinstance(x, list):
            content = x[-1].content if x else "{}"
        elif isinstance(x, Msg):
            content = x.content
        else:
            content = "{}"

        payload = self._parse_payload(content)
        paper_db = self._get_paper_db()
        paper = self._pick_paper(payload, paper_db)
        if not paper:
            result = {
                "status": "no_paper",
                "answer": "没有定位到要导出的论文，请先明确论文标题或先执行检索。",
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        citations = self._format_citations(paper)
        answer = (
            f"已为《{paper['title']}》生成引用。\n\n"
            f"APA:\n{citations['apa']}\n\n"
            f"GB/T 7714:\n{citations['gbt7714']}\n\n"
            f"BibTeX:\n{citations['bibtex']}"
        )
        result = {
            "status": "success",
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "citations": citations,
            "answer": answer,
            "summary": f"引用导出: {paper['title']}",
        }
        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
