import os
import re
import subprocess
from typing import Dict, List

SECTION_ALIASES = {
    "abstract": {"abstract"},
    "introduction": {"introduction", "intro"},
    "method": {
        "method",
        "methods",
        "approach",
        "model",
        "models",
        "architecture",
        "visiontransformer",
        "proposedmethod",
        "methodology",
    },
    "results": {
        "experiment",
        "experiments",
        "result",
        "results",
        "evaluation",
        "evaluations",
        "empiricalresults",
    },
    "conclusion": {"conclusion", "conclusions", "discussion"},
}


def extract_pdf_text(
    pdf_path: str,
    *,
    from_page: int = 1,
    to_page: int = 4,
    max_chars: int = 12000,
    timeout_sec: int = 20,
) -> str:
    path = str(pdf_path or "").strip()
    if not path or not os.path.exists(path):
        return ""

    try:
        result = subprocess.run(
            ["pdftotext", "-f", str(from_page), "-l", str(to_page), path, "-"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except Exception:
        return ""

    if result.returncode != 0:
        return ""

    text = re.sub(r"\s+\n", "\n", result.stdout or "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text[:max_chars]


def extract_pdf_pages(
    pdf_path: str,
    *,
    from_page: int = 1,
    to_page: int = 8,
    timeout_sec: int = 20,
) -> List[str]:
    path = str(pdf_path or "").strip()
    if not path or not os.path.exists(path):
        return []

    try:
        result = subprocess.run(
            ["pdftotext", "-f", str(from_page), "-l", str(to_page), path, "-"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except Exception:
        return []

    if result.returncode != 0:
        return []

    raw_text = result.stdout or ""
    raw_pages = raw_text.split("\f")
    pages: List[str] = []
    for page in raw_pages:
        cleaned = _clean_page_text(page)
        if cleaned:
            pages.append(cleaned)
    return pages


def extract_focus_excerpt(pdf_text: str, max_chars: int = 4000) -> str:
    if not pdf_text:
        return ""

    lower_text = pdf_text.lower()
    abstract_idx = lower_text.find("abstract")
    intro_idx = lower_text.find("introduction")
    start = 0
    if abstract_idx >= 0:
        start = abstract_idx
    elif intro_idx >= 0:
        start = max(0, intro_idx - 400)

    excerpt = pdf_text[start:start + max_chars].strip()
    return excerpt or pdf_text[:max_chars]


def extract_section_texts(pages: List[str]) -> Dict[str, str]:
    if not pages:
        return {}

    lines: List[str] = []
    for page in pages:
        lines.extend(page.splitlines())

    normalized_lines = [line.rstrip() for line in lines]
    heading_positions: List[Dict[str, int]] = []
    for idx, line in enumerate(normalized_lines):
        section_name = _match_section_heading(line)
        if section_name:
            heading_positions.append({"section": section_name, "line_idx": idx})

    section_texts: Dict[str, str] = {}
    for pos_idx, item in enumerate(heading_positions):
        start = item["line_idx"] + 1
        end = heading_positions[pos_idx + 1]["line_idx"] if pos_idx + 1 < len(heading_positions) else len(normalized_lines)
        chunk = "\n".join(line for line in normalized_lines[start:end] if line.strip()).strip()
        if not chunk:
            continue
        section = item["section"]
        existing = section_texts.get(section, "")
        section_texts[section] = f"{existing}\n{chunk}".strip() if existing else chunk

    return section_texts


def build_summary_context_from_pages(
    pages: List[str],
    *,
    max_chars: int = 8000,
) -> Dict[str, str]:
    sections = extract_section_texts(pages)

    ordered_parts: List[str] = []
    section_names_used: List[str] = []
    for name in ("abstract", "introduction", "method", "results", "conclusion"):
        text = sections.get(name, "").strip()
        if not text:
            continue
        ordered_parts.append(f"[{name.upper()}]\n{text}")
        section_names_used.append(name)

    if not ordered_parts:
        merged = "\n\n".join(pages)
        excerpt = extract_focus_excerpt(merged, max_chars=min(max_chars, 4000))
        return {
            "context_text": excerpt,
            "section_names_used": [],
            "abstract_text": "",
            "introduction_text": "",
            "method_text": "",
            "results_text": "",
            "conclusion_text": "",
        }

    context_text = "\n\n".join(ordered_parts)[:max_chars].strip()
    return {
        "context_text": context_text,
        "section_names_used": section_names_used,
        "abstract_text": sections.get("abstract", "").strip(),
        "introduction_text": sections.get("introduction", "").strip(),
        "method_text": sections.get("method", "").strip(),
        "results_text": sections.get("results", "").strip(),
        "conclusion_text": sections.get("conclusion", "").strip(),
    }


def chunk_text(text: str, *, chunk_size: int = 1200, overlap: int = 180) -> List[str]:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: List[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(normalized):
        chunk = normalized[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def retrieve_relevant_chunks(
    question: str,
    text: str,
    *,
    top_k: int = 3,
    chunk_size: int = 1200,
    overlap: int = 180,
) -> List[Dict]:
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return []

    query = str(question or "").strip().lower()
    if not query:
        return [{"chunk_index": idx, "score": 0.0, "text": chunk} for idx, chunk in enumerate(chunks[:top_k])]

    tokens = _tokenize_query(query)
    ranked: List[Dict] = []
    for idx, chunk in enumerate(chunks):
        score = _score_chunk(query, tokens, chunk)
        if score <= 0:
            continue
        ranked.append({"chunk_index": idx, "score": round(score, 2), "text": chunk})

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]


def _tokenize_query(text: str) -> List[str]:
    return re.findall(r"[a-z0-9][a-z0-9._/-]+|[\u4e00-\u9fff]{2,}", text.lower())


def _score_chunk(query: str, tokens: List[str], chunk: str) -> float:
    lower_chunk = chunk.lower()
    score = 0.0

    if query in lower_chunk:
        score += 8.0

    for token in tokens:
        if token in lower_chunk:
            score += 1.6
            if lower_chunk[:220].find(token) >= 0:
                score += 0.4

    if "abstract" in lower_chunk:
        score += 0.3
    if "introduction" in lower_chunk:
        score += 0.2
    return score


def _clean_page_text(text: str) -> str:
    cleaned = re.sub(r"\s+\n", "\n", text or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned


def _match_section_heading(line: str) -> str:
    compact = re.sub(r"[^a-z]", "", str(line or "").lower())
    if not compact or len(compact) > 40:
        return ""

    for section_name, aliases in SECTION_ALIASES.items():
        if compact in aliases:
            return section_name
        if compact.startswith(tuple(alias for alias in aliases if len(alias) >= 4)):
            return section_name
    return ""
