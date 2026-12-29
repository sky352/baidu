import json
import os
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import requests
from agentscope.agent import AgentBase
from agentscope.message import Msg

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))


class PaperDownloadAgent(AgentBase):
    """Resolves open-access PDF candidates and tracks download tasks."""

    def __init__(self, name: str = "PaperDownloadAgent", model=None, memory_manager=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        self.memory_manager = memory_manager
        self._paper_db = None
        self._task_db = None
        self._session = None

    def _get_paper_db(self):
        if self._paper_db is None:
            from config import PAPER_CONFIG
            from models.paper_db import PaperDB

            self._paper_db = PaperDB(PAPER_CONFIG["paper_db_path"])
            self._paper_db.seed_demo_data()
        return self._paper_db

    def _get_task_db(self):
        if self._task_db is None:
            from config import DOWNLOAD_CONFIG
            from models.download_task_db import DownloadTaskDB

            self._task_db = DownloadTaskDB(DOWNLOAD_CONFIG["download_task_db_path"])
        return self._task_db

    def _get_session(self):
        if self._session is None:
            from config import SOURCE_CONFIG

            self._session = requests.Session()
            self._session.headers.update({"User-Agent": SOURCE_CONFIG.get("user_agent", "SmartPaperAssistant/0.1")})
        return self._session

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

        papers = previous.get("paper_search", {}).get("papers", [])
        if papers:
            return papers[0]

        title = str(entities.get("paper_title", "") or entities.get("title", "")).strip()
        if title:
            return paper_db.get_by_exact_title(title) or paper_db.find_by_title(title)
        return None

    def _build_candidates(self, paper: Dict) -> List:
        from config import SOURCE_CONFIG
        from engine.source_adapters import arxiv_adapter
        from engine.source_adapters.openalex_adapter import OpenAlexAdapter
        from engine.source_adapters.unpaywall_adapter import UnpaywallAdapter

        session = self._get_session()
        candidates = []

        if paper.get("best_pdf_url"):
            from engine.source_adapters.common import DownloadCandidate

            candidates.append(
                DownloadCandidate(
                    source_name=paper.get("pdf_source") or "paper_db",
                    url=paper["best_pdf_url"],
                    landing_page_url=paper.get("source_url", ""),
                    is_direct_pdf=True,
                    is_oa=True,
                    license=paper.get("access_license", ""),
                    confidence=0.98,
                    metadata={"paper_id": paper.get("paper_id", "")},
                )
            )

        candidates.extend(arxiv_adapter.build_candidates(paper))

        try:
            openalex = OpenAlexAdapter(
                session=session,
                email=SOURCE_CONFIG.get("contact_email", ""),
                api_key=SOURCE_CONFIG.get("openalex_api_key", ""),
            )
            candidates.extend(openalex.build_candidates(paper))
        except Exception:
            pass

        try:
            contact_email = SOURCE_CONFIG.get("contact_email", "")
            if contact_email:
                candidates.extend(UnpaywallAdapter(session=session, email=contact_email).build_candidates(paper))
        except Exception:
            pass

        deduped = {}
        for candidate in candidates:
            if not candidate.url:
                continue
            previous = deduped.get(candidate.url)
            if previous is None or candidate.confidence > previous.confidence:
                deduped[candidate.url] = candidate
        return sorted(deduped.values(), key=lambda item: item.confidence, reverse=True)

    def _download_candidate(self, paper: Dict, candidate, target_path: str) -> Tuple[bool, Dict]:
        from config import DOWNLOAD_CONFIG

        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".part")
        max_bytes = int(DOWNLOAD_CONFIG.get("max_pdf_bytes", 50 * 1024 * 1024))
        sha = hashlib.sha256()
        size = 0

        try:
            response = self._get_session().get(
                candidate.url,
                stream=True,
                timeout=(
                    DOWNLOAD_CONFIG.get("connect_timeout_sec", 10),
                    DOWNLOAD_CONFIG.get("read_timeout_sec", 60),
                ),
                allow_redirects=True,
            )
            content_type = str(response.headers.get("content-type", "")).lower()
            if response.status_code >= 400:
                return False, {
                    "failure_reason": f"HTTP {response.status_code}",
                    "http_status": response.status_code,
                    "content_type": content_type,
                }

            looks_like_pdf = "pdf" in content_type or candidate.url.lower().split("?")[0].endswith(".pdf")
            if not looks_like_pdf:
                return False, {
                    "failure_reason": f"候选链接不是 PDF: {content_type or 'unknown content-type'}",
                    "http_status": response.status_code,
                    "content_type": content_type,
                }

            with open(tmp_path, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 128):
                    if not chunk:
                        continue
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(f"PDF 超过大小限制 {max_bytes} bytes")
                    sha.update(chunk)
                    handle.write(chunk)

            tmp_path.replace(target)
            return True, {
                "target_path": str(target),
                "http_status": response.status_code,
                "content_type": content_type,
                "file_size": size,
                "sha256": sha.hexdigest(),
            }
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            return False, {"failure_reason": str(exc)}

    async def reply(self, x: Optional[Union[Msg, list]] = None) -> Msg:
        from config import DOWNLOAD_CONFIG

        if isinstance(x, list):
            content = x[-1].content if x else "{}"
        elif isinstance(x, Msg):
            content = x.content
        else:
            content = "{}"

        payload = self._parse_payload(content)
        paper_db = self._get_paper_db()
        task_db = self._get_task_db()
        paper = self._pick_paper(payload, paper_db)
        if not paper:
            result = {
                "status": "no_paper",
                "answer": "没有找到要下载的论文，请先明确论文标题或先执行检索。",
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        user_id = self.memory_manager.user_id if self.memory_manager else "default_user"
        candidates = self._build_candidates(paper)
        target_path = paper.get("pdf_path", "") or os.path.join(DOWNLOAD_CONFIG["download_dir"], f"{paper['paper_id']}.pdf")
        best_candidate = candidates[0] if candidates else None

        task = task_db.create_task(
            user_id=user_id,
            paper_id=paper["paper_id"],
            source_url=best_candidate.url if best_candidate else paper.get("source_url", ""),
            target_path=target_path,
            status="resolving" if best_candidate else "manual_review",
            source_name=best_candidate.source_name if best_candidate else "",
            metadata_json={
                "candidates": [candidate.to_dict() for candidate in candidates[:5]],
            },
        )

        download_info = {}
        status = "manual_review"
        failure_reason = "没有找到开放 PDF 候选"
        if best_candidate:
            task_db.update_task(
                task["task_id"],
                status="downloading",
                source_name=best_candidate.source_name,
                resolved_url=best_candidate.url,
                metadata_patch={"candidate": best_candidate.to_dict()},
            )
            ok, download_info = self._download_candidate(paper, best_candidate, target_path)
            if ok:
                status = "completed"
                failure_reason = ""
                paper_db.update_download_info(
                    paper["paper_id"],
                    best_pdf_url=best_candidate.url,
                    pdf_path=download_info["target_path"],
                    pdf_source=best_candidate.source_name,
                    access_license=best_candidate.license,
                    pdf_sha256=download_info["sha256"],
                    pdf_available=True,
                    download_status="completed",
                    metadata_patch={"download_candidate": best_candidate.to_dict()},
                )
            else:
                status = "failed"
                failure_reason = download_info.get("failure_reason", "下载失败")
                paper_db.update_download_info(
                    paper["paper_id"],
                    best_pdf_url=best_candidate.url,
                    pdf_source=best_candidate.source_name,
                    access_license=best_candidate.license,
                    pdf_available=False,
                    download_status=status,
                    metadata_patch={"download_candidate": best_candidate.to_dict()},
                )
        else:
            paper_db.update_download_info(
                paper["paper_id"],
                pdf_available=False,
                download_status=status,
            )

        task_db.update_task(
            task["task_id"],
            status=status,
            failure_reason=failure_reason,
            target_path=download_info.get("target_path", target_path),
            source_name=best_candidate.source_name if best_candidate else "",
            resolved_url=best_candidate.url if best_candidate else "",
            http_status=download_info.get("http_status"),
            content_type=download_info.get("content_type", ""),
            file_size=download_info.get("file_size"),
            sha256=download_info.get("sha256", ""),
            metadata_patch={"download_info": download_info},
        )
        task = task_db.get_task(task["task_id"]) or task

        if status == "completed":
            answer = f"已经下载《{paper['title']}》到 {task['target_path']}，任务号 {task['task_id']}。"
        elif best_candidate:
            answer = (
                f"已经为《{paper['title']}》创建下载任务 {task['task_id']}，但自动下载失败：{failure_reason}。"
                f" 已记录候选链接: {best_candidate.url}"
            )
        else:
            answer = f"没有找到《{paper['title']}》的开放 PDF 下载源，已创建人工复核任务 {task['task_id']}。"

        result = {
            "status": "success" if status == "completed" else status,
            "task_id": task["task_id"],
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "download_task": task,
            "candidates": [candidate.to_dict() for candidate in candidates[:5]],
            "answer": answer,
            "summary": f"下载任务: {paper['title']}",
        }
        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")
