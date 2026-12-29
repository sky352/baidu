import json
import os
import sys
from typing import Any, Dict, List, Optional, Union

from agentscope.agent import AgentBase
from agentscope.message import Msg

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))


class PaperImplementationAgent(AgentBase):
    """Finds local annotated implementations and docs for a paper."""

    def __init__(self, name: str = "PaperImplementationAgent", model=None, **kwargs):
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

        for prev_name in ("paper_summary", "paper_download", "citation_export", "paper_qa", "paper_implementation"):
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

    def _format_answer(self, paper: Dict, refs: Dict) -> str:
        entries = refs.get("implementation_index", {}).get("entries", [])
        if not entries:
            return f"《{paper['title']}》目前没有匹配到本地 annotated implementation。"

        lines = [f"《{paper['title']}》在本地实现库里找到了 {len(entries)} 个相关实现："]
        for idx, entry in enumerate(entries, 1):
            lines.append(f"{idx}. 文档: {entry.get('doc_local_path', '') or entry.get('doc_rel_path', '')}")
            if entry.get("code_local_path"):
                lines.append(f"   代码: {entry['code_local_path']}")
            if entry.get("zh_doc_local_path"):
                lines.append(f"   中文文档: {entry['zh_doc_local_path']}")

        paper_pdf_path = refs.get("implementation_index", {}).get("paper_pdf_path", "")
        if paper_pdf_path:
            lines.append(f"本地实现库里还带了原论文 PDF: {paper_pdf_path}")

        return "\n".join(lines)

    @staticmethod
    def _format_snippet_block(snippets: List[Dict]) -> str:
        if not snippets:
            return ""
        lines = ["", "关键实现片段："]
        for idx, item in enumerate(snippets, 1):
            label = item.get("label", item.get("source_kind", "source"))
            path = item.get("path", "")
            score = item.get("score", 0.0)
            text = str(item.get("text", "")).strip()
            preview = text[:220].replace("\n", " ")
            lines.append(f"{idx}. [{label}] score={score:.2f}")
            if path:
                lines.append(f"   路径: {path}")
            if preview:
                lines.append(f"   摘录: {preview}")
        return "\n".join(lines)

    @staticmethod
    def _format_reproduction_block(hints: Dict[str, List[str]]) -> str:
        if not hints:
            return ""
        lines = ["", "复现线索："]

        for key, label in [
            ("run_commands", "建议运行命令"),
            ("entry_modules", "Python 模块入口"),
            ("notebooks", "Notebook"),
            ("config_classes", "配置类"),
            ("experiment_names", "实验名"),
            ("external_dependencies", "可能依赖"),
            ("dataset_hints", "数据集线索"),
            ("experiment_docs", "实验文档"),
            ("experiment_code", "实验脚本"),
            ("config_docs", "配置文档"),
            ("config_code", "配置脚本"),
            ("readme_docs", "补充说明文档"),
            ("readme_code", "补充说明源码"),
        ]:
            values = hints.get(key, [])
            if not values:
                continue
            preview = values[:2]
            if len(preview) == 1:
                lines.append(f"- {label}: {preview[0]}")
            else:
                lines.append(f"- {label}: {preview[0]}")
                lines.append(f"  备选: {preview[1]}")

        if len(lines) == 1:
            return ""
        return "\n".join(lines)

    @staticmethod
    def _format_alignment_block(alignment: Dict[str, Any]) -> str:
        if not alignment:
            return ""
        lines = ["", "方法-代码-实验对齐："]
        for item in alignment.get("reading_order", [])[:5]:
            lines.append(f"- {item.get('step', '步骤')}: {item.get('path', '')}")
            if item.get("why"):
                lines.append(f"  说明: {item['why']}")

        core_symbols = alignment.get("core_symbols", [])
        if core_symbols:
            lines.append(f"- 核心实现符号: {', '.join(core_symbols[:6])}")

        experiment_symbols = alignment.get("experiment_symbols", [])
        if experiment_symbols:
            lines.append(f"- 训练入口符号: {', '.join(experiment_symbols[:6])}")

        component_map = alignment.get("component_map", [])
        if component_map:
            lines.append("- 重点对应片段:")
            for item in component_map[:3]:
                lines.append(f"  * {item.get('component', 'component')} -> {item.get('path', '')}")
                evidence = str(item.get("evidence", "")).strip()
                if evidence:
                    lines.append(f"    {evidence[:180]}")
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
                "answer": "没有定位到你想看实现的是哪篇论文。先给我论文标题，或者先检索出候选论文。",
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        implementation_index = self._get_implementation_index()
        resolved_arxiv_id = implementation_index.resolve_arxiv_id(paper) if implementation_index else ""
        refs = implementation_index.get_metadata_patch(resolved_arxiv_id) if implementation_index else {}
        if refs:
            metadata = dict(paper.get("metadata_json", {}))
            merged = dict(metadata)
            merged.update(refs)
            updates = {}
            if merged != metadata:
                updates["metadata_json"] = merged
            if resolved_arxiv_id and not paper.get("arxiv_id"):
                updates["arxiv_id"] = resolved_arxiv_id
                paper["arxiv_id"] = resolved_arxiv_id
            if updates:
                paper_db.update_paper_metadata(paper["paper_id"], **updates)
                paper["metadata_json"] = merged

        query = self._extract_query(payload)
        snippets = implementation_index.get_implementation_snippets(resolved_arxiv_id, query, top_k=5) if implementation_index else []
        reproduction_hints = implementation_index.get_reproduction_hints(resolved_arxiv_id) if implementation_index else {}
        alignment_guide = implementation_index.get_alignment_guide(resolved_arxiv_id, query) if implementation_index else {}

        answer = self._format_answer(paper, refs)
        snippet_block = self._format_snippet_block(snippets)
        if snippet_block:
            answer = f"{answer}\n{snippet_block}"
        alignment_block = self._format_alignment_block(alignment_guide)
        if alignment_block:
            answer = f"{answer}\n{alignment_block}"
        reproduction_block = self._format_reproduction_block(reproduction_hints)
        if reproduction_block:
            answer = f"{answer}\n{reproduction_block}"

        result = {
            "status": "success" if refs.get("implementation_index", {}).get("entries") else "no_implementation",
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "arxiv_id": resolved_arxiv_id or paper.get("arxiv_id", ""),
            "implementation_refs": refs.get("implementation_index", {}).get("entries", []),
            "implementation_repo_root": refs.get("implementation_index", {}).get("repo_root", ""),
            "implementation_pdf_path": refs.get("implementation_index", {}).get("paper_pdf_path", ""),
            "has_zh_implementation_docs": bool(refs.get("has_zh_implementation_docs")),
            "implementation_snippets": snippets,
            "implementation_alignment": alignment_guide,
            "reproduction_hints": reproduction_hints,
            "answer": answer,
            "summary": f"论文实现: {paper['title']}",
        }
        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
