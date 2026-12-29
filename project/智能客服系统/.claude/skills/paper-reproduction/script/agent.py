import json
import os
import sys
from typing import Any, Dict, List, Optional, Union

from agentscope.agent import AgentBase
from agentscope.message import Msg

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))


class PaperReproductionAgent(AgentBase):
    """Builds reproduction guidance for a paper using the annotated implementation repo."""

    def __init__(self, name: str = "PaperReproductionAgent", model=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        self._paper_db = None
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

    @staticmethod
    def _parse_payload(content) -> Dict:
        if isinstance(content, str):
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return {"context": {"rewritten_query": content}}
        return content or {}

    @staticmethod
    def _extract_query(payload: Dict) -> str:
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

        for prev_name in ("paper_summary", "paper_download", "citation_export", "paper_qa", "paper_implementation", "paper_reproduction"):
            prev_data = previous.get(prev_name, {})
            prev_paper_id = str(prev_data.get("paper_id", "")).strip()
            if prev_paper_id:
                paper = paper_db.get_paper(prev_paper_id)
                if paper:
                    return paper

        recent_paper = self._pick_recent_paper(context.get("recent_dialogue", []), paper_db)
        if recent_paper:
            return recent_paper

        query = self._extract_query(payload)
        hits = paper_db.search_papers(query, limit=1)
        return hits[0] if hits else None

    @staticmethod
    def _format_reproduction_guide(title: str, hints: Dict[str, List[str]], snippets: List[Dict]) -> str:
        if not hints and not snippets:
            return f"《{title}》目前没有提取到可用的复现信息。"

        lines = [f"《{title}》的复现线索如下："]

        if hints.get("run_commands"):
            lines.append("1. 建议先从下面的运行入口开始：")
            for cmd in hints.get("run_commands", [])[:2]:
                lines.append(f"   - `{cmd}`")

        if hints.get("entry_modules"):
            lines.append("2. 对应的 Python 模块入口：")
            for item in hints.get("entry_modules", [])[:2]:
                lines.append(f"   - {item}")

        if hints.get("notebooks"):
            lines.append("3. 可参考 Notebook：")
            for item in hints.get("notebooks", [])[:2]:
                lines.append(f"   - {item}")

        if hints.get("config_classes"):
            lines.append("4. 重点配置类：")
            for item in hints.get("config_classes", [])[:3]:
                lines.append(f"   - {item}")

        if hints.get("external_dependencies"):
            lines.append("5. 可能依赖：")
            for item in hints.get("external_dependencies", [])[:5]:
                lines.append(f"   - {item}")

        if hints.get("dataset_hints"):
            lines.append("6. 数据集线索：")
            for item in hints.get("dataset_hints", [])[:4]:
                lines.append(f"   - {item}")

        if hints.get("experiment_docs") or hints.get("experiment_code"):
            lines.append("7. 实验入口文件：")
            for item in hints.get("experiment_docs", [])[:1]:
                lines.append(f"   - 文档: {item}")
            for item in hints.get("experiment_code", [])[:1]:
                lines.append(f"   - 代码: {item}")

        if snippets:
            lines.append("8. 相关实现片段：")
            for idx, item in enumerate(snippets[:3], 1):
                lines.append(f"   - 片段{idx} [{item.get('label', item.get('source_kind', 'source'))}] score={item.get('score', 0.0):.2f}")
                lines.append(f"     {str(item.get('text', '')).strip()[:200].replace(chr(10), ' ')}")

        lines.append("9. 推荐做法：先看实验文档和中文讲解，再按运行命令检查依赖和数据集。")
        return "\n".join(lines)

    @staticmethod
    def _format_alignment_guide(alignment: Dict[str, Any]) -> str:
        if not alignment:
            return ""
        lines = ["", "建议阅读顺序："]
        for item in alignment.get("reading_order", [])[:5]:
            lines.append(f"- {item.get('step', '步骤')}: {item.get('path', '')}")
            if item.get("why"):
                lines.append(f"  说明: {item['why']}")
        if alignment.get("core_symbols"):
            lines.append(f"- 核心实现符号: {', '.join(alignment.get('core_symbols', [])[:6])}")
        if alignment.get("experiment_symbols"):
            lines.append(f"- 训练入口符号: {', '.join(alignment.get('experiment_symbols', [])[:6])}")
        return "\n".join(lines)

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
        if not paper:
            result = {
                "status": "no_paper",
                "answer": "没有定位到你想复现的是哪篇论文。先给我论文标题，或者先检索出候选论文。",
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        implementation_index = self._get_implementation_index()
        if not implementation_index:
            result = {
                "status": "no_repo",
                "paper_id": paper["paper_id"],
                "title": paper["title"],
                "answer": "本地 annotated implementation 仓库当前不可用，暂时无法生成复现指南。",
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        resolved_arxiv_id = implementation_index.resolve_arxiv_id(paper)
        refs = implementation_index.get_metadata_patch(resolved_arxiv_id)
        query = self._extract_query(payload)
        snippets = implementation_index.get_implementation_snippets(resolved_arxiv_id, query, top_k=5)
        reproduction_hints = implementation_index.get_reproduction_hints(resolved_arxiv_id)
        alignment_guide = implementation_index.get_alignment_guide(resolved_arxiv_id, query)

        status = "success" if (refs.get("implementation_index", {}).get("entries") or reproduction_hints.get("run_commands")) else "no_reproduction_info"
        answer = self._format_reproduction_guide(paper["title"], reproduction_hints, snippets)
        alignment_block = self._format_alignment_guide(alignment_guide)
        if alignment_block:
            answer = f"{answer}\n{alignment_block}"
        result = {
            "status": status,
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "arxiv_id": resolved_arxiv_id,
            "implementation_refs": refs.get("implementation_index", {}).get("entries", []),
            "reproduction_hints": reproduction_hints,
            "implementation_snippets": snippets,
            "implementation_alignment": alignment_guide,
            "answer": answer,
            "summary": f"论文复现: {paper['title']}",
        }
        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
