import json
import os
import re
from html import unescape
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from utils.pdf_text import retrieve_relevant_chunks


class ImplementationIndex:
    """Maps arXiv ids to local annotated implementation docs and code."""

    ARXIV_ID_PATTERN = re.compile(
        r"(?P<id>(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?)",
        re.IGNORECASE,
    )

    def __init__(self, repo_root: str):
        self.repo_root = Path(str(repo_root or "")).expanduser().resolve()
        self.docs_root = self.repo_root / "docs"
        self.code_root = self.repo_root / "labml_nn"
        self._papers_map = self._load_papers_map()
        self._source_cache: Dict[str, List[Dict[str, Any]]] = {}

    def available(self) -> bool:
        return bool(self._papers_map) and self.repo_root.exists()

    def _load_papers_map(self) -> Dict[str, List[str]]:
        papers_json = self.docs_root / "papers.json"
        if not papers_json.exists():
            return {}
        try:
            data = json.loads(papers_json.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}
        output: Dict[str, List[str]] = {}
        for arxiv_id, urls in data.items():
            if not isinstance(urls, list):
                continue
            clean_urls = [str(url).strip() for url in urls if str(url).strip()]
            if clean_urls:
                output[str(arxiv_id).strip()] = clean_urls
        return output

    def get_metadata_patch(self, arxiv_id: str) -> Dict[str, Any]:
        clean_id = str(arxiv_id or "").strip()
        urls = self._papers_map.get(clean_id, [])
        if not urls:
            return {}

        entries: List[Dict[str, Any]] = []
        has_zh_docs = False
        for url in urls:
            rel_path = self._url_to_rel_path(url)
            if not rel_path:
                continue
            doc_local_path = self.docs_root / rel_path
            code_local_path = self._doc_rel_to_code_path(rel_path)
            zh_doc_path = self.docs_root / "zh" / rel_path
            companion_paths = self._build_companion_paths(doc_local_path, code_local_path)

            entry = {
                "doc_url": url,
                "doc_rel_path": rel_path,
                "doc_local_path": str(doc_local_path) if doc_local_path.exists() else "",
                "code_local_path": str(code_local_path) if code_local_path and code_local_path.exists() else "",
                "zh_doc_local_path": str(zh_doc_path) if zh_doc_path.exists() else "",
                "experiment_doc_local_path": companion_paths.get("experiment_doc_local_path", ""),
                "experiment_code_local_path": companion_paths.get("experiment_code_local_path", ""),
                "experiment_notebook_local_path": companion_paths.get("experiment_notebook_local_path", ""),
                "configs_doc_local_path": companion_paths.get("configs_doc_local_path", ""),
                "configs_code_local_path": companion_paths.get("configs_code_local_path", ""),
                "readme_doc_local_path": companion_paths.get("readme_doc_local_path", ""),
                "readme_code_local_path": companion_paths.get("readme_code_local_path", ""),
            }
            if entry["zh_doc_local_path"]:
                has_zh_docs = True
            entries.append(entry)

        paper_pdf_path = self._find_paper_pdf(clean_id)
        if not entries and not paper_pdf_path:
            return {}

        return {
            "has_implementation": bool(entries),
            "implementation_count": len(entries),
            "has_zh_implementation_docs": has_zh_docs,
            "implementation_index": {
                "repo_name": self.repo_root.name,
                "repo_root": str(self.repo_root),
                "paper_pdf_path": paper_pdf_path,
                "entries": entries,
            },
        }

    def enrich_paper(self, paper: Dict[str, Any]) -> Dict[str, Any]:
        metadata = dict((paper.get("metadata_json") or {}) if isinstance(paper, dict) else {})
        resolved_arxiv_id = self.resolve_arxiv_id(paper) if isinstance(paper, dict) else ""
        patch = self.get_metadata_patch(resolved_arxiv_id)
        if not patch:
            return paper

        enriched = dict(paper)
        metadata.update(patch)
        enriched["metadata_json"] = metadata
        if resolved_arxiv_id and not enriched.get("arxiv_id"):
            enriched["arxiv_id"] = resolved_arxiv_id
        enriched["has_implementation"] = bool(metadata.get("has_implementation"))
        enriched["implementation_count"] = int(metadata.get("implementation_count", 0) or 0)
        enriched["has_zh_implementation_docs"] = bool(metadata.get("has_zh_implementation_docs"))
        return enriched

    def sync_paper_db(self, paper_db, limit: int = 5000) -> int:
        """Persist implementation metadata into PaperDB metadata_json for matching papers."""
        updated = 0
        for paper in paper_db.list_recent_papers(limit=limit):
            resolved_arxiv_id = self.resolve_arxiv_id(paper)
            patch = self.get_metadata_patch(resolved_arxiv_id)
            if not patch:
                continue
            metadata = dict(paper.get("metadata_json", {}))
            merged = dict(metadata)
            merged.update(patch)
            updates: Dict[str, Any] = {}
            if merged != metadata:
                updates["metadata_json"] = merged
            if resolved_arxiv_id and not paper.get("arxiv_id"):
                updates["arxiv_id"] = resolved_arxiv_id
            if updates:
                paper_db.update_paper_metadata(paper["paper_id"], **updates)
                updated += 1
        return updated

    def resolve_arxiv_id(self, paper: Dict[str, Any]) -> str:
        explicit = str((paper or {}).get("arxiv_id", "") or "").strip()
        if explicit:
            return explicit

        metadata = (paper or {}).get("metadata_json", {}) or {}
        for key in ("source_url", "best_pdf_url", "pdf_path"):
            value = str((paper or {}).get(key, "") or "").strip()
            match = self.ARXIV_ID_PATTERN.search(value)
            if match:
                return match.group("id")

        if isinstance(metadata, dict):
            for key in ("source_url", "best_pdf_url"):
                value = str(metadata.get(key, "") or "").strip()
                match = self.ARXIV_ID_PATTERN.search(value)
                if match:
                    return match.group("id")
        return ""

    @staticmethod
    def _url_to_rel_path(url: str) -> str:
        value = str(url or "").strip()
        if not value:
            return ""
        marker = "https://nn.labml.ai/"
        if value.startswith(marker):
            return value[len(marker):]
        return value.lstrip("/")

    def _doc_rel_to_code_path(self, rel_path: str) -> Optional[Path]:
        rel = str(rel_path or "").strip()
        if not rel.endswith(".html"):
            return None
        if rel.endswith("/index.html"):
            code_rel = rel[:-len("/index.html")] + "/__init__.py"
        else:
            code_rel = rel[:-len(".html")] + ".py"
        return self.code_root / code_rel

    def _find_paper_pdf(self, arxiv_id: str) -> str:
        papers_dir = self.repo_root / "papers"
        if not papers_dir.exists():
            return ""
        direct = papers_dir / f"{arxiv_id}.pdf"
        if direct.exists():
            return str(direct)
        return ""

    def get_implementation_snippets(
        self,
        arxiv_id: str,
        query: str,
        *,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        clean_id = str(arxiv_id or "").strip()
        if not clean_id:
            return []

        sources = self._load_sources_for_arxiv(clean_id)
        if not sources:
            return []

        query_text = str(query or "").strip()
        query_lower = query_text.lower()
        snippets: List[Dict[str, Any]] = []
        for source in sources:
            text = source.get("text", "")
            if not text:
                continue
            retrieved = retrieve_relevant_chunks(
                query_text,
                text,
                top_k=2,
                chunk_size=900 if source["source_kind"] != "code" else 700,
                overlap=120,
            )
            if not retrieved and not query_text:
                retrieved = [{"chunk_index": 0, "score": 0.0, "text": text[:900]}]

            for item in retrieved:
                score = float(item.get("score", 0.0))
                score += self._source_bonus(source, query_lower)
                snippets.append(
                    {
                        "source_kind": source["source_kind"],
                        "path": source["path"],
                        "label": source["label"],
                        "score": round(score, 2),
                        "text": str(item.get("text", "")).strip(),
                    }
                )

        snippets.sort(key=lambda x: (x["score"], x["label"]), reverse=True)
        deduped: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for item in snippets:
            key = f"{item['path']}::{item['text'][:120]}"
            if key in seen or not item["text"]:
                continue
            seen.add(key)
            deduped.append(item)
            if len(deduped) >= top_k:
                break
        return deduped

    def get_reproduction_hints(self, arxiv_id: str) -> Dict[str, List[str]]:
        clean_id = str(arxiv_id or "").strip()
        refs = self.get_metadata_patch(clean_id)
        entries = refs.get("implementation_index", {}).get("entries", [])
        output = {
            "experiment_docs": [],
            "experiment_code": [],
            "config_docs": [],
            "config_code": [],
            "readme_docs": [],
            "readme_code": [],
            "notebooks": [],
            "run_commands": [],
            "entry_modules": [],
            "config_classes": [],
            "experiment_names": [],
            "external_dependencies": [],
            "dataset_hints": [],
        }
        seen: Set[str] = set()
        command_seen: Set[str] = set()
        module_seen: Set[str] = set()
        config_seen: Set[str] = set()
        exp_name_seen: Set[str] = set()
        dep_seen: Set[str] = set()
        dataset_seen: Set[str] = set()
        for entry in entries:
            mapping = {
                "experiment_docs": "experiment_doc_local_path",
                "experiment_code": "experiment_code_local_path",
                "config_docs": "configs_doc_local_path",
                "config_code": "configs_code_local_path",
                "readme_docs": "readme_doc_local_path",
                "readme_code": "readme_code_local_path",
                "notebooks": "experiment_notebook_local_path",
            }
            for output_key, field_name in mapping.items():
                value = str(entry.get(field_name, "")).strip()
                if value and value not in seen:
                    seen.add(value)
                    output[output_key].append(value)

            experiment_code = str(entry.get("experiment_code_local_path", "")).strip()
            if experiment_code:
                module_name = self._path_to_python_module(Path(experiment_code))
                if module_name and module_name not in module_seen:
                    module_seen.add(module_name)
                    output["entry_modules"].append(module_name)
                if module_name:
                    command = f"python -m {module_name}"
                    if command not in command_seen:
                        command_seen.add(command)
                        output["run_commands"].append(command)

                metadata = self._extract_execution_metadata(Path(experiment_code))
                for config_name in metadata.get("config_classes", []):
                    if config_name not in config_seen:
                        config_seen.add(config_name)
                        output["config_classes"].append(config_name)
                for exp_name in metadata.get("experiment_names", []):
                    if exp_name not in exp_name_seen:
                        exp_name_seen.add(exp_name)
                        output["experiment_names"].append(exp_name)
                for dep in metadata.get("external_dependencies", []):
                    if dep not in dep_seen:
                        dep_seen.add(dep)
                        output["external_dependencies"].append(dep)
                for dataset_name in metadata.get("dataset_hints", []):
                    if dataset_name not in dataset_seen:
                        dataset_seen.add(dataset_name)
                        output["dataset_hints"].append(dataset_name)
        return output

    def get_alignment_guide(self, arxiv_id: str, query: str = "") -> Dict[str, Any]:
        clean_id = str(arxiv_id or "").strip()
        refs = self.get_metadata_patch(clean_id)
        entries = refs.get("implementation_index", {}).get("entries", [])
        if not entries:
            return {}

        primary_entry = entries[0]
        snippets = self.get_implementation_snippets(clean_id, query, top_k=4)

        theory_doc = str(primary_entry.get("zh_doc_local_path") or primary_entry.get("doc_local_path") or "").strip()
        annotated_doc = str(primary_entry.get("doc_local_path") or "").strip()
        code_entry = str(primary_entry.get("code_local_path") or "").strip()
        experiment_entry = str(primary_entry.get("experiment_code_local_path") or "").strip()
        config_entry = str(primary_entry.get("configs_code_local_path") or "").strip()
        notebook_entry = str(primary_entry.get("experiment_notebook_local_path") or "").strip()

        reading_order: List[Dict[str, str]] = []
        if theory_doc:
            reading_order.append({
                "step": "先读讲解文档",
                "path": theory_doc,
                "why": "先快速理解论文方法和术语。",
            })
        if code_entry:
            reading_order.append({
                "step": "再看核心实现代码",
                "path": code_entry,
                "why": "对照论文方法看具体模块实现。",
            })
        if experiment_entry:
            reading_order.append({
                "step": "最后看训练入口",
                "path": experiment_entry,
                "why": "确认复现脚本、训练流程和超参数入口。",
            })
        if config_entry:
            reading_order.append({
                "step": "补看配置脚本",
                "path": config_entry,
                "why": "定位模型配置、训练参数和可调项。",
            })
        if notebook_entry:
            reading_order.append({
                "step": "参考 Notebook",
                "path": notebook_entry,
                "why": "适合快速试跑和理解最小复现路径。",
            })

        component_map: List[Dict[str, Any]] = []
        labels = {
            "zh_doc": "中文方法讲解",
            "doc": "注释文档",
            "code": "核心实现代码",
            "experiment_doc": "实验文档",
            "experiment_code": "训练入口",
            "config_doc": "配置文档",
            "config_code": "配置脚本",
            "readme_doc": "补充说明",
            "readme_code": "补充源码",
        }
        for item in snippets:
            component_map.append(
                {
                    "component": labels.get(item.get("source_kind", ""), item.get("label", "source")),
                    "path": item.get("path", ""),
                    "evidence": str(item.get("text", "")).strip()[:220],
                    "score": float(item.get("score", 0.0)),
                }
            )

        core_symbols = self._extract_code_symbols(Path(code_entry)) if code_entry else []
        experiment_symbols = self._extract_code_symbols(Path(experiment_entry)) if experiment_entry else []

        return {
            "theory_doc": theory_doc,
            "annotated_doc": annotated_doc,
            "code_entry": code_entry,
            "experiment_entry": experiment_entry,
            "config_entry": config_entry,
            "notebook_entry": notebook_entry,
            "reading_order": reading_order,
            "component_map": component_map,
            "core_symbols": core_symbols,
            "experiment_symbols": experiment_symbols,
        }

    def _build_companion_paths(self, doc_local_path: Path, code_local_path: Optional[Path]) -> Dict[str, str]:
        result = {
            "experiment_doc_local_path": "",
            "experiment_code_local_path": "",
            "experiment_notebook_local_path": "",
            "configs_doc_local_path": "",
            "configs_code_local_path": "",
            "readme_doc_local_path": "",
            "readme_code_local_path": "",
        }

        if doc_local_path and doc_local_path.exists():
            for filename, key in (
                ("experiment.html", "experiment_doc_local_path"),
                ("configs.html", "configs_doc_local_path"),
                ("readme.html", "readme_doc_local_path"),
            ):
                candidate = doc_local_path.parent / filename
                if candidate.exists():
                    result[key] = str(candidate)

        if code_local_path and code_local_path.exists():
            for filename, key in (
                ("experiment.py", "experiment_code_local_path"),
                ("experiment.ipynb", "experiment_notebook_local_path"),
                ("configs.py", "configs_code_local_path"),
                ("readme.md", "readme_code_local_path"),
            ):
                candidate = code_local_path.parent / filename
                if candidate.exists():
                    result[key] = str(candidate)

        return result

    def _load_sources_for_arxiv(self, arxiv_id: str) -> List[Dict[str, Any]]:
        if arxiv_id in self._source_cache:
            return self._source_cache[arxiv_id]

        refs = self.get_metadata_patch(arxiv_id)
        entries = refs.get("implementation_index", {}).get("entries", [])
        sources: List[Dict[str, Any]] = []
        seen_paths: Set[str] = set()

        for entry in entries:
            fields = [
                ("doc", "Annotated Doc", entry.get("doc_local_path", "")),
                ("zh_doc", "Chinese Doc", entry.get("zh_doc_local_path", "")),
                ("code", "Code", entry.get("code_local_path", "")),
                ("experiment_doc", "Experiment Doc", entry.get("experiment_doc_local_path", "")),
                ("experiment_code", "Experiment Code", entry.get("experiment_code_local_path", "")),
                ("config_doc", "Config Doc", entry.get("configs_doc_local_path", "")),
                ("config_code", "Config Code", entry.get("configs_code_local_path", "")),
                ("readme_doc", "Readme Doc", entry.get("readme_doc_local_path", "")),
                ("readme_code", "Readme Code", entry.get("readme_code_local_path", "")),
            ]
            for source_kind, label, raw_path in fields:
                path = str(raw_path or "").strip()
                if not path or path in seen_paths:
                    continue
                seen_paths.add(path)
                text = self._read_source_text(Path(path), source_kind)
                if not text:
                    continue
                sources.append(
                    {
                        "source_kind": source_kind,
                        "label": label,
                        "path": path,
                        "text": text,
                    }
                )

        self._source_cache[arxiv_id] = sources
        return sources

    def _read_source_text(self, path: Path, source_kind: str) -> str:
        if not path.exists() or not path.is_file():
            return ""
        try:
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return ""

        if path.suffix.lower() == ".html":
            text = self._html_to_text(raw_text)
        else:
            text = self._normalize_text(raw_text)

        if source_kind in {"code", "experiment_code", "config_code"}:
            text = self._condense_code_text(text)
        return text[:24000].strip()

    @staticmethod
    def _html_to_text(html_text: str) -> str:
        text = re.sub(r"(?is)<script.*?>.*?</script>", " ", html_text or "")
        text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
        text = re.sub(r"(?i)<br\s*/?>", "\n", text)
        text = re.sub(r"(?i)</p>|</div>|</section>|</li>|</h\d>", "\n", text)
        text = re.sub(r"(?is)<[^>]+>", " ", text)
        text = unescape(text)
        return ImplementationIndex._normalize_text(text)

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = re.sub(r"\r", "\n", text or "")
        text = re.sub(r"\t", " ", text)
        text = re.sub(r"[ ]{2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _condense_code_text(text: str) -> str:
        lines = [line.rstrip() for line in text.splitlines()]
        useful: List[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(("import ", "from ", "class ", "def ", "@", "#")):
                useful.append(stripped)
                continue
            if any(token in stripped for token in ("return ", "self.", "torch.", "nn.", "labml", "optimizer", "dataset", "experiment")):
                useful.append(stripped)
        if useful:
            return "\n".join(useful)
        return text

    @staticmethod
    def _extract_code_symbols(path: Path) -> List[str]:
        if not path.exists() or path.suffix.lower() != ".py":
            return []
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return []
        symbols: List[str] = []
        for match in re.findall(r"^\s*(?:class|def)\s+([A-Za-z_][A-Za-z0-9_]*)", text, flags=re.MULTILINE):
            if match not in symbols:
                symbols.append(match)
            if len(symbols) >= 8:
                break
        return symbols

    @staticmethod
    def _source_bonus(source: Dict[str, Any], query_lower: str) -> float:
        bonus = 0.0
        source_kind = source.get("source_kind", "")
        if "中文" in query_lower or "zh" in query_lower:
            if source_kind == "zh_doc":
                bonus += 1.2
        if any(token in query_lower for token in ("复现", "运行", "训练", "配置", "参数", "experiment", "config")):
            if source_kind in {"experiment_doc", "experiment_code", "config_doc", "config_code", "readme_doc", "readme_code"}:
                bonus += 1.0
        if any(token in query_lower for token in ("实现", "源码", "代码", "repo", "code")):
            if source_kind in {"code", "experiment_code", "config_code"}:
                bonus += 0.8
        if any(token in query_lower for token in ("方法", "原理", "做什么", "讲解")):
            if source_kind in {"doc", "zh_doc", "readme_doc"}:
                bonus += 0.6
        return bonus

    def _path_to_python_module(self, path: Path) -> str:
        try:
            rel = path.resolve().relative_to(self.repo_root.resolve())
        except Exception:
            return ""
        if rel.suffix != ".py":
            return ""
        parts = list(rel.with_suffix("").parts)
        return ".".join(parts)

    def _extract_execution_metadata(self, path: Path) -> Dict[str, List[str]]:
        if not path.exists():
            return {
                "config_classes": [],
                "experiment_names": [],
                "external_dependencies": [],
                "dataset_hints": [],
            }
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return {
                "config_classes": [],
                "experiment_names": [],
                "external_dependencies": [],
                "dataset_hints": [],
            }

        config_classes = []
        experiment_names = []
        external_dependencies = []
        dataset_hints = []

        for class_name, base_name in re.findall(r"class\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", text):
            base_lower = str(base_name).lower()
            class_lower = str(class_name).lower()
            if (
                "config" in class_lower
                or "baseconfigs" in base_lower
                or "configs" in base_lower
            ) and class_name not in config_classes:
                config_classes.append(class_name)

        for match in re.findall(r"experiment\.create\(\s*name\s*=\s*['\"]([^'\"]+)['\"]", text):
            if match not in experiment_names:
                experiment_names.append(match)
        for match in re.findall(r"experiment\.create\(\s*name\s*=\s*['\"]([^'\"]+)['\"].*?comment\s*=\s*['\"]([^'\"]+)['\"]", text):
            label = " / ".join(part for part in match if part)
            if label and label not in experiment_names:
                experiment_names.append(label)

        dependency_matches = set()
        for match in re.findall(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_\.]*)", text, flags=re.MULTILINE):
            dependency_matches.add(match.split(".")[0])
        for match in re.findall(r"^\s*from\s+([A-Za-z_][A-Za-z0-9_\.]*)\s+import", text, flags=re.MULTILINE):
            dependency_matches.add(match.split(".")[0])
        skip = {
            "labml_nn", "labml", "labml_helpers", "typing", "pathlib", "collections", "math",
            "json", "os", "re", "sys", "time", "random", "itertools", "functools", "dataclasses",
            "typing_extensions", "__future__", "pathlib", "inspect",
        }
        for dep in sorted(dependency_matches):
            if dep and dep not in skip:
                external_dependencies.append(dep)

        dataset_patterns = [
            ("tiny_shakespeare", "tiny_shakespeare"),
            ("cifar10", "cifar10"),
            ("mnist", "mnist"),
            ("imagenet", "imagenet"),
            ("shakespeare", "shakespeare"),
        ]
        lower_text = text.lower()
        for token, label in dataset_patterns:
            if token in lower_text and label not in dataset_hints:
                dataset_hints.append(label)

        return {
            "config_classes": config_classes[:6],
            "experiment_names": experiment_names[:6],
            "external_dependencies": external_dependencies[:10],
            "dataset_hints": dataset_hints[:6],
        }


def load_implementation_index(enabled: bool, repo_root: str) -> Optional[ImplementationIndex]:
    if not enabled:
        return None
    index = ImplementationIndex(repo_root=repo_root)
    return index if index.available() else None
