import re
import xml.etree.ElementTree as ET
from typing import Dict, List

import requests

from .common import DownloadCandidate

ARXIV_ID_PATTERN = re.compile(
    r"(?P<id>(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?)",
    re.IGNORECASE,
)

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def extract_arxiv_id(paper: Dict) -> str:
    explicit = str(paper.get("arxiv_id", "")).strip()
    if explicit:
        return explicit

    for key in ("source_url", "best_pdf_url"):
        value = str(paper.get(key, "")).strip()
        if not value:
            continue
        match = ARXIV_ID_PATTERN.search(value)
        if match:
            return match.group("id")
    return ""


def build_candidates(paper: Dict) -> List[DownloadCandidate]:
    arxiv_id = extract_arxiv_id(paper)
    if not arxiv_id:
        return []

    landing_page = f"https://arxiv.org/abs/{arxiv_id}"
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    return [
        DownloadCandidate(
            source_name="arxiv",
            url=pdf_url,
            landing_page_url=landing_page,
            is_direct_pdf=True,
            is_oa=True,
            version="submittedVersion",
            confidence=1.0,
            metadata={"arxiv_id": arxiv_id},
        )
    ]


def search_papers(
    query: str,
    limit: int = 5,
    session: requests.Session = None,
    timeout: tuple = (10, 30),
) -> List[Dict]:
    """Search arXiv and normalize entries to PaperDB-compatible dictionaries."""
    normalized_query = str(query or "").strip()
    if not normalized_query:
        return []

    http = session or requests.Session()
    response = http.get(
        "https://export.arxiv.org/api/query",
        params={
            "search_query": f"all:{normalized_query}",
            "start": 0,
            "max_results": max(1, min(int(limit), 20)),
            "sortBy": "relevance",
            "sortOrder": "descending",
        },
        timeout=timeout,
    )
    response.raise_for_status()

    root = ET.fromstring(response.text)
    papers: List[Dict] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        id_url = _text(entry, "atom:id")
        title = _clean_text(_text(entry, "atom:title"))
        abstract = _clean_text(_text(entry, "atom:summary"))
        published = _text(entry, "atom:published")
        arxiv_id = id_url.rstrip("/").split("/")[-1] if id_url else ""
        authors = [
            _clean_text(author.findtext("atom:name", default="", namespaces=ATOM_NS))
            for author in entry.findall("atom:author", ATOM_NS)
        ]
        keywords = [
            str(category.attrib.get("term", "")).strip()
            for category in entry.findall("atom:category", ATOM_NS)
            if category.attrib.get("term")
        ]
        pdf_url = ""
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", "")
                break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        papers.append(
            {
                "title": title,
                "authors": [author for author in authors if author],
                "venue": "arXiv",
                "year": int(published[:4]) if published[:4].isdigit() else None,
                "abstract": abstract,
                "keywords": keywords,
                "source_url": id_url or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else ""),
                "arxiv_id": arxiv_id,
                "best_pdf_url": pdf_url,
                "pdf_source": "arxiv" if pdf_url else "",
                "metadata_json": {"source": "arxiv"},
            }
        )
    return papers


def _text(entry: ET.Element, path: str) -> str:
    return str(entry.findtext(path, default="", namespaces=ATOM_NS) or "").strip()


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
