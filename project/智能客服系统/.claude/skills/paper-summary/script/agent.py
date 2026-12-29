import json
import os
import re
import sys
from typing import Dict, List, Optional, Union

from agentscope.agent import AgentBase
from agentscope.message import Msg

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))


class PaperSummaryAgent(AgentBase):
    """Summarizes a paper using local PDF text when available."""

    def __init__(self, name: str = "PaperSummaryAgent", model=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        self._paper_db = None

    def _get_paper_db(self):
        if self._paper_db is None:
            from config import PAPER_CONFIG
            from models.paper_db import PaperDB
            from utils.pdf_text import build_summary_context_from_pages, extract_pdf_pages

            self._paper_db = PaperDB(PAPER_CONFIG["paper_db_path"])
            self._paper_db.seed_demo_data()
            self._extract_pdf_pages = extract_pdf_pages
            self._build_summary_context_from_pages = build_summary_context_from_pages
        return self._paper_db

    @staticmethod
    def _pick_paper(payload: Dict, paper_db) -> Optional[Dict]:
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

        query = str(context.get("rewritten_query", "")).strip()
        hits = paper_db.search_papers(query, limit=1)
        return hits[0] if hits else None

    async def _llm_summary(self, paper: Dict, summary_context: Dict[str, str]) -> str:
        if not self.model:
            return ""

        context_text = summary_context.get("context_text", "")
        prompt_parts = [
            "请用中文总结这篇论文，输出尽量紧凑。",
            "要求包含：1. 核心问题 2. 方法亮点 3. 关键实验或结论 4. 适用场景。",
            f"标题: {paper['title']}",
            f"作者: {', '.join(paper.get('authors', []))}",
            f"年份/来源: {paper.get('year', '')} / {paper.get('venue', '')}",
        ]
        if context_text:
            prompt_parts.append("下面是按章节提取的论文正文，请优先基于它总结：")
            prompt_parts.append(context_text)
        else:
            prompt_parts.append(f"论文摘要: {paper.get('abstract', '')}")
        prompt = "\n".join(prompt_parts)
        try:
            response = await self.model([{"role": "user", "content": prompt}])
        except Exception:
            return ""

        if hasattr(response, "content") and isinstance(response.content, str):
            return response.content.strip()
        if hasattr(response, "text") and isinstance(response.text, str):
            return response.text.strip()
        return str(response).strip()

    @staticmethod
    def _select_sentence(*texts: str, cues: Optional[List[str]] = None) -> str:
        cue_list = [cue.lower() for cue in (cues or [])]
        for text in texts:
            if not text:
                continue
            normalized_text = re.sub(r"\s+", " ", text).strip()
            sentences = re.split(r"(?<=[。！？.!?])\s+|\n+", normalized_text)
            if cue_list:
                for sentence in sentences:
                    lower = sentence.lower()
                    if any(cue in lower for cue in cue_list):
                        return sentence.strip()[:260]
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) >= 20:
                    return sentence[:260]
        return ""

    @classmethod
    def _fallback_summary(cls, paper: Dict, summary_context: Dict[str, str]) -> Dict:
        abstract = paper.get("abstract", "")
        abstract_text = summary_context.get("abstract_text", "")
        intro_text = summary_context.get("introduction_text", "")
        method_text = summary_context.get("method_text", "")
        results_text = summary_context.get("results_text", "")
        conclusion_text = summary_context.get("conclusion_text", "")
        source_hint = "本地 PDF 分章节内容" if summary_context.get("context_text") else "论文元数据"

        problem = cls._select_sentence(
            abstract_text,
            intro_text,
            abstract,
            cues=["we address", "we study", "we present", "problem", "task", "show that", "propose", "focus"],
        ) or (re.sub(r"\s+", " ", abstract).strip()[:220] if abstract else "需要进一步阅读全文确认")

        method = cls._select_sentence(
            abstract_text,
            method_text,
            intro_text,
            cues=[
                "we propose",
                "we introduce",
                "our model",
                "transformer",
                "patch",
                "patches",
                "retrieval",
                "attention",
                "diffusion",
                "denoising",
                "variational bound",
            ],
        ) or f"方法关键词: {', '.join(paper.get('keywords', [])[:4]) or '未标注'}"

        results = cls._select_sentence(
            results_text,
            abstract_text,
            conclusion_text,
            cues=["accuracy", "fid", "score", "results", "obtain", "attain", "state-of-the-art", "show"],
        ) or "当前摘要未稳定抽取到实验结论，建议继续查看实验章节。"

        use_cases = cls._select_sentence(
            abstract_text,
            conclusion_text,
            intro_text,
            cues=["image classification", "machine translation", "language model", "generation", "recognition"],
        ) or f"适用主题: {', '.join(paper.get('keywords', [])[:4]) or '通用研究'}"

        keyword_terms = cls._build_keyword_terms(paper, abstract_text, method_text)

        structured = {
            "problem": problem,
            "method": method,
            "results": results,
            "use_cases": use_cases,
            "keywords": keyword_terms,
        }
        points = [
            f"核心问题: {problem}",
            f"方法亮点: {method}",
            f"关键结果: {results}",
            f"适用场景: {use_cases}",
            f"关键词与术语: {keyword_terms}",
        ]
        answer = "\n".join(
            [
                f"{paper['title']} 的核心内容可以概括为：",
                f"1. {points[0]}",
                f"2. {points[1]}",
                f"3. {points[2]}",
                f"4. {points[3]}",
                f"5. {points[4]}",
                f"6. 当前总结主要依据{source_hint}。",
            ]
        )
        return {"answer": answer, "summary_points": points, "structured_summary": structured}

    @staticmethod
    def _build_keyword_terms(paper: Dict, abstract_text: str, method_text: str) -> str:
        keywords = [str(item).strip() for item in paper.get("keywords", [])[:6] if str(item).strip()]
        text = f"{abstract_text}\n{method_text}".lower()
        extra_terms: List[str] = []

        if "vit" in " ".join(keywords).lower() and "patch" in text:
            extra_terms.append("image patches")
        if "ddpm" in " ".join(keywords).lower() or "diffusion" in " ".join(keywords).lower():
            extra_terms.append("noise prediction")
        if "bert" in " ".join(keywords).lower():
            extra_terms.append("masked language modeling")
        if "rag" in " ".join(keywords).lower():
            extra_terms.append("retrieval-augmented generation")

        merged: List[str] = []
        for item in keywords + extra_terms:
            if item and item not in merged:
                merged.append(item)
        return ", ".join(merged[:6]) or "未标注"

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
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
        else:
            payload = content or {}

        paper_db = self._get_paper_db()
        paper = self._pick_paper(payload, paper_db)
        if not paper:
            result = {
                "status": "no_paper",
                "answer": "没有找到可用于总结的论文，请先明确论文标题或先执行检索。",
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        pdf_path = str(paper.get("pdf_path", "") or "").strip()
        pages = self._extract_pdf_pages(pdf_path, from_page=1, to_page=8) if pdf_path else []
        summary_context = self._build_summary_context_from_pages(pages)
        llm_answer = await self._llm_summary(paper, summary_context=summary_context)
        fallback = self._fallback_summary(paper, summary_context=summary_context)
        answer = llm_answer or fallback["answer"]

        result = {
            "status": "success",
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "answer": answer,
            "summary_points": fallback["summary_points"],
            "structured_summary": fallback["structured_summary"],
            "summary_basis": "pdf_excerpt" if summary_context.get("context_text") else "metadata",
            "pdf_path": pdf_path,
            "section_names_used": summary_context.get("section_names_used", []),
            "pdf_excerpt_preview": summary_context.get("context_text", "")[:1600],
            "summary": f"论文摘要: {paper['title']}",
        }
        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
