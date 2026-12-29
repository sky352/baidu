import json
import os
import re
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional


def _json_loads(value: Any, default: Any) -> Any:
    if not value:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


def _canonical_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


class PaperDB:
    """SQLite-backed paper catalog, library and notes."""

    PAPER_COLUMNS = {
        "doi": "TEXT",
        "arxiv_id": "TEXT",
        "openalex_id": "TEXT",
        "best_pdf_url": "TEXT",
        "pdf_source": "TEXT",
        "access_license": "TEXT",
        "pdf_sha256": "TEXT",
        "download_status": "TEXT NOT NULL DEFAULT 'not_started'",
        "metadata_json": "TEXT NOT NULL DEFAULT '{}'",
        "updated_at": "TEXT NOT NULL DEFAULT ''",
    }

    def __init__(self, db_path: str = "data/papers.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        cursor = self.conn.cursor()
        cursor.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                authors TEXT NOT NULL DEFAULT '[]',
                venue TEXT,
                year INTEGER,
                abstract TEXT NOT NULL DEFAULT '',
                keywords TEXT NOT NULL DEFAULT '[]',
                source_url TEXT,
                pdf_path TEXT,
                pdf_available INTEGER NOT NULL DEFAULT 0,
                added_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS library_entries (
                entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                paper_id TEXT NOT NULL,
                collection_name TEXT NOT NULL DEFAULT 'default',
                saved_at TEXT NOT NULL,
                UNIQUE(user_id, paper_id, collection_name),
                FOREIGN KEY (paper_id) REFERENCES papers(paper_id)
            );

            CREATE TABLE IF NOT EXISTS paper_notes (
                note_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                paper_id TEXT NOT NULL,
                note_type TEXT NOT NULL DEFAULT 'note',
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (paper_id) REFERENCES papers(paper_id)
            );

            CREATE INDEX IF NOT EXISTS idx_library_user_id ON library_entries(user_id);
            CREATE INDEX IF NOT EXISTS idx_notes_user_id ON paper_notes(user_id);
            """
        )
        self.conn.commit()
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        cursor = self.conn.cursor()
        cursor.execute("PRAGMA table_info(papers)")
        existing = {row[1] for row in cursor.fetchall()}
        for column_name, column_type in self.PAPER_COLUMNS.items():
            if column_name in existing:
                continue
            cursor.execute(f"ALTER TABLE papers ADD COLUMN {column_name} {column_type}")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_papers_arxiv_id ON papers(arxiv_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_papers_openalex_id ON papers(openalex_id)")
        self.conn.commit()

    def seed_demo_data(self) -> None:
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM papers")
        if cursor.fetchone()[0] > 0:
            return

        now = datetime.now().isoformat()
        demo_papers = [
            {
                "paper_id": "PAPER-0001",
                "title": "Attention Is All You Need",
                "authors": ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"],
                "venue": "NeurIPS",
                "year": 2017,
                "abstract": "Introduces the Transformer architecture and shows that attention-only sequence modeling can outperform recurrent networks in machine translation.",
                "keywords": ["transformer", "attention", "sequence modeling", "machine translation"],
                "source_url": "https://arxiv.org/abs/1706.03762",
                "arxiv_id": "1706.03762",
            },
            {
                "paper_id": "PAPER-0002",
                "title": "Language Models are Few-Shot Learners",
                "authors": ["Tom Brown", "Benjamin Mann", "Nick Ryder"],
                "venue": "NeurIPS",
                "year": 2020,
                "abstract": "Studies scaling effects in autoregressive language models and demonstrates strong few-shot performance with GPT-3.",
                "keywords": ["gpt-3", "few-shot learning", "language model", "scaling laws"],
                "source_url": "https://arxiv.org/abs/2005.14165",
                "arxiv_id": "2005.14165",
            },
            {
                "paper_id": "PAPER-0003",
                "title": "LoRA: Low-Rank Adaptation of Large Language Models",
                "authors": ["Edward Hu", "Yelong Shen", "Phillip Wallis"],
                "venue": "ICLR",
                "year": 2022,
                "abstract": "Presents a parameter-efficient fine-tuning method that injects low-rank trainable adapters into frozen pretrained models.",
                "keywords": ["lora", "parameter-efficient fine-tuning", "llm", "adaptation"],
                "source_url": "https://arxiv.org/abs/2106.09685",
                "arxiv_id": "2106.09685",
            },
            {
                "paper_id": "PAPER-0004",
                "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "authors": ["Patrick Lewis", "Ethan Perez", "Aleksandara Piktus"],
                "venue": "NeurIPS",
                "year": 2020,
                "abstract": "Combines dense retrieval with generation so that language models can consult external documents at inference time.",
                "keywords": ["rag", "retrieval", "knowledge-intensive nlp", "dense retriever"],
                "source_url": "https://arxiv.org/abs/2005.11401",
                "arxiv_id": "2005.11401",
            },
            {
                "paper_id": "PAPER-0005",
                "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
                "authors": ["Jason Wei", "Xuezhi Wang", "Dale Schuurmans"],
                "venue": "NeurIPS",
                "year": 2022,
                "abstract": "Shows that intermediate reasoning steps in prompts improve multi-step problem solving for sufficiently large language models.",
                "keywords": ["chain of thought", "reasoning", "prompting", "llm"],
                "source_url": "https://arxiv.org/abs/2201.11903",
                "arxiv_id": "2201.11903",
            },
            {
                "paper_id": "PAPER-0006",
                "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
                "authors": ["Jacob Devlin", "Ming-Wei Chang", "Kenton Lee"],
                "venue": "NAACL",
                "year": 2019,
                "abstract": "Uses masked language modeling and next sentence prediction to build strong bidirectional language representations.",
                "keywords": ["bert", "pretraining", "transformer", "nlp"],
                "source_url": "https://arxiv.org/abs/1810.04805",
                "arxiv_id": "1810.04805",
            },
            {
                "paper_id": "PAPER-0007",
                "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
                "authors": ["Alexey Dosovitskiy", "Lucas Beyer", "Alexander Kolesnikov"],
                "venue": "ICLR",
                "year": 2021,
                "abstract": "Applies the Transformer architecture to image patches and shows strong vision performance with large-scale pretraining.",
                "keywords": ["vit", "vision transformer", "image classification", "pretraining"],
                "source_url": "https://arxiv.org/abs/2010.11929",
                "arxiv_id": "2010.11929",
            },
            {
                "paper_id": "PAPER-0008",
                "title": "Denoising Diffusion Probabilistic Models",
                "authors": ["Jonathan Ho", "Ajay Jain", "Pieter Abbeel"],
                "venue": "NeurIPS",
                "year": 2020,
                "abstract": "Builds a generative modeling framework based on gradually denoising Gaussian noise through a learned reverse process.",
                "keywords": ["ddpm", "diffusion", "generative model", "image synthesis"],
                "source_url": "https://arxiv.org/abs/2006.11239",
                "arxiv_id": "2006.11239",
            },
            {
                "paper_id": "PAPER-0009",
                "title": "Proximal Policy Optimization Algorithms",
                "authors": ["John Schulman", "Filip Wolski", "Prafulla Dhariwal"],
                "venue": "arXiv",
                "year": 2017,
                "abstract": "Proposes a clipped policy gradient method that is simple to implement and stable across a range of reinforcement learning tasks.",
                "keywords": ["ppo", "reinforcement learning", "policy gradient", "optimization"],
                "source_url": "https://arxiv.org/abs/1707.06347",
                "arxiv_id": "1707.06347",
            },
            {
                "paper_id": "PAPER-0010",
                "title": "Graph Attention Networks",
                "authors": ["Petar Velickovic", "Guillem Cucurull", "Arantxa Casanova"],
                "venue": "ICLR",
                "year": 2018,
                "abstract": "Introduces masked self-attention layers for graph-structured data without requiring expensive spectral operations.",
                "keywords": ["gat", "graph neural network", "attention", "node classification"],
                "source_url": "https://arxiv.org/abs/1710.10903",
                "arxiv_id": "1710.10903",
            },
        ]

        cursor.executemany(
            """
            INSERT INTO papers (
                paper_id, title, authors, venue, year, abstract, keywords,
                source_url, pdf_path, pdf_available, added_at, doi, arxiv_id,
                openalex_id, best_pdf_url, pdf_source, access_license, pdf_sha256,
                download_status, metadata_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', '', '', '', '', 'not_started', '{}', ?)
            """,
            [
                (
                    item["paper_id"],
                    item["title"],
                    json.dumps(item["authors"], ensure_ascii=False),
                    item["venue"],
                    item["year"],
                    item["abstract"],
                    json.dumps(item["keywords"], ensure_ascii=False),
                    item["source_url"],
                    item.get("pdf_path", ""),
                    int(bool(item.get("pdf_path"))),
                    now,
                    item.get("doi", ""),
                    item.get("arxiv_id", ""),
                    now,
                )
                for item in demo_papers
            ],
        )
        self.conn.commit()

    def _score_paper(self, query: str, paper: Dict[str, Any]) -> float:
        normalized_query = str(query or "").strip().lower()
        if not normalized_query:
            return 0.0

        title = paper["title"].lower()
        abstract = paper["abstract"].lower()
        venue = str(paper.get("venue", "")).lower()
        authors = " ".join(paper.get("authors", [])).lower()
        keywords = " ".join(paper.get("keywords", [])).lower()
        doi = str(paper.get("doi", "")).lower()
        arxiv_id = str(paper.get("arxiv_id", "")).lower()

        if normalized_query in title:
            return 12.0
        if normalized_query in authors:
            return 10.0
        if normalized_query in keywords:
            return 8.0
        if normalized_query in abstract:
            return 6.0
        if normalized_query in doi or normalized_query in arxiv_id:
            return 14.0

        score = 0.0
        for token in re.findall(r"[\w\u4e00-\u9fff./-]+", normalized_query):
            if token in title:
                score += 3.0
            if token in keywords:
                score += 2.0
            if token in authors:
                score += 1.5
            if token in abstract:
                score += 1.0
            if token in venue:
                score += 0.8
            if token in doi or token in arxiv_id:
                score += 4.0
        return score

    def _row_to_paper(self, row: sqlite3.Row) -> Dict[str, Any]:
        paper = dict(row)
        paper["authors"] = _json_loads(paper.get("authors"), [])
        paper["keywords"] = _json_loads(paper.get("keywords"), [])
        paper["metadata_json"] = _json_loads(paper.get("metadata_json"), {})
        paper["pdf_available"] = bool(paper.get("pdf_available"))
        return paper

    def _next_paper_id(self) -> str:
        cursor = self.conn.cursor()
        cursor.execute("SELECT paper_id FROM papers WHERE paper_id LIKE 'PAPER-%'")
        max_num = 0
        for row in cursor.fetchall():
            match = re.search(r"PAPER-(\d+)$", str(row[0] or ""))
            if match:
                max_num = max(max_num, int(match.group(1)))
        return f"PAPER-{max_num + 1:04d}"

    def get_by_openalex_id(self, openalex_id: str) -> Optional[Dict[str, Any]]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM papers WHERE lower(openalex_id) = lower(?)",
            (str(openalex_id or "").strip(),),
        )
        row = cursor.fetchone()
        return self._row_to_paper(row) if row else None

    def get_by_exact_title(self, title: str) -> Optional[Dict[str, Any]]:
        normalized = _canonical_text(title)
        if not normalized:
            return None
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM papers")
        for row in cursor.fetchall():
            paper = self._row_to_paper(row)
            if _canonical_text(paper.get("title")) == normalized:
                return paper
        return None

    def _find_existing_for_upsert(self, paper_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        doi = str(paper_data.get("doi", "") or "").strip()
        if doi:
            found = self.get_by_doi(doi)
            if found:
                return found

        arxiv_id = str(paper_data.get("arxiv_id", "") or "").strip()
        if arxiv_id:
            found = self.get_by_arxiv_id(arxiv_id)
            if found:
                return found

        openalex_id = str(paper_data.get("openalex_id", "") or "").strip()
        if openalex_id:
            found = self.get_by_openalex_id(openalex_id)
            if found:
                return found

        return self.get_by_exact_title(str(paper_data.get("title", "") or ""))

    def upsert_paper(self, paper_data: Dict[str, Any]) -> Dict[str, Any]:
        """Insert or update one paper using DOI/arXiv/OpenAlex/title as stable keys."""
        title = str(paper_data.get("title", "") or "").strip()
        if not title:
            raise ValueError("paper title is required")

        data = dict(paper_data)
        data["title"] = title
        data["authors"] = data.get("authors") or []
        data["keywords"] = data.get("keywords") or []
        data["metadata_json"] = data.get("metadata_json") or data.get("metadata") or {}

        existing = self._find_existing_for_upsert(data)
        serializable_fields = {"authors", "keywords", "metadata_json"}
        allowed_fields = {
            "title", "authors", "venue", "year", "abstract", "keywords", "source_url", "doi",
            "arxiv_id", "openalex_id", "best_pdf_url", "pdf_path", "pdf_source",
            "access_license", "pdf_sha256", "pdf_available", "download_status", "metadata_json",
        }

        if existing:
            updates: Dict[str, Any] = {}
            merged_metadata = dict(existing.get("metadata_json", {}))
            merged_metadata.update(data.get("metadata_json") or {})
            if merged_metadata != existing.get("metadata_json", {}):
                updates["metadata_json"] = merged_metadata

            for key in allowed_fields - {"metadata_json"}:
                value = data.get(key)
                if value in (None, "", []):
                    continue
                if key in {"pdf_available"}:
                    if bool(value) != bool(existing.get(key)):
                        updates[key] = bool(value)
                    continue
                if key in serializable_fields:
                    if value != existing.get(key):
                        updates[key] = value
                    continue
                if str(existing.get(key, "") or "").strip() != str(value).strip():
                    updates[key] = value

            if updates:
                self.update_paper_metadata(existing["paper_id"], **updates)
            return self.get_paper(existing["paper_id"]) or existing

        now = datetime.now().isoformat()
        paper_id = str(data.get("paper_id") or "").strip() or self._next_paper_id()
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT INTO papers (
                paper_id, title, authors, venue, year, abstract, keywords,
                source_url, pdf_path, pdf_available, added_at, doi, arxiv_id,
                openalex_id, best_pdf_url, pdf_source, access_license, pdf_sha256,
                download_status, metadata_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                paper_id,
                data["title"],
                json.dumps(data.get("authors", []), ensure_ascii=False),
                data.get("venue", ""),
                data.get("year"),
                data.get("abstract", ""),
                json.dumps(data.get("keywords", []), ensure_ascii=False),
                data.get("source_url", ""),
                data.get("pdf_path", ""),
                int(bool(data.get("pdf_available", False))),
                now,
                data.get("doi", ""),
                data.get("arxiv_id", ""),
                data.get("openalex_id", ""),
                data.get("best_pdf_url", ""),
                data.get("pdf_source", ""),
                data.get("access_license", ""),
                data.get("pdf_sha256", ""),
                data.get("download_status", "not_started"),
                json.dumps(data.get("metadata_json", {}), ensure_ascii=False),
                now,
            ),
        )
        self.conn.commit()
        return self.get_paper(paper_id) or {}

    def list_recent_papers(self, limit: int = 10) -> List[Dict[str, Any]]:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT * FROM papers
            ORDER BY year DESC, added_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [self._row_to_paper(row) for row in cursor.fetchall()]

    def get_paper(self, paper_id: str) -> Optional[Dict[str, Any]]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM papers WHERE paper_id = ?", (paper_id,))
        row = cursor.fetchone()
        return self._row_to_paper(row) if row else None

    def get_by_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM papers WHERE lower(doi) = lower(?)", (str(doi or "").strip(),))
        row = cursor.fetchone()
        return self._row_to_paper(row) if row else None

    def get_by_arxiv_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM papers WHERE lower(arxiv_id) = lower(?)", (str(arxiv_id or "").strip(),))
        row = cursor.fetchone()
        return self._row_to_paper(row) if row else None

    def find_by_title(self, title: str) -> Optional[Dict[str, Any]]:
        normalized = str(title or "").strip().lower()
        if not normalized:
            return None
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM papers")
        best = None
        best_score = 0.0
        for row in cursor.fetchall():
            paper = self._row_to_paper(row)
            score = self._score_paper(normalized, paper)
            if score > best_score:
                best = paper
                best_score = score
        return best

    def search_papers(self, query: str, limit: int = 8) -> List[Dict[str, Any]]:
        query = str(query or "").strip()
        papers = self.list_recent_papers(limit=100)
        if not query:
            return papers[:limit]

        ranked = []
        for paper in papers:
            score = self._score_paper(query, paper)
            if score <= 0:
                continue
            paper_copy = dict(paper)
            paper_copy["score"] = round(score, 2)
            ranked.append(paper_copy)

        ranked.sort(key=lambda item: (item.get("score", 0.0), item.get("year", 0)), reverse=True)
        return ranked[:limit]

    def update_paper_metadata(self, paper_id: str, **fields: Any) -> bool:
        if not fields:
            return False

        serializable_fields = {"authors", "keywords", "metadata_json"}
        updates: Dict[str, Any] = {}
        for key, value in fields.items():
            if key not in {"title", "authors", "venue", "year", "abstract", "keywords", "source_url", "doi",
                           "arxiv_id", "openalex_id", "best_pdf_url", "pdf_path", "pdf_source",
                           "access_license", "pdf_sha256", "pdf_available", "download_status", "metadata_json"}:
                continue
            if key in serializable_fields:
                updates[key] = json.dumps(value, ensure_ascii=False)
            elif key == "pdf_available":
                updates[key] = int(bool(value))
            else:
                updates[key] = value

        if not updates:
            return False

        updates["updated_at"] = datetime.now().isoformat()
        set_clause = ", ".join(f"{key} = ?" for key in updates.keys())
        values = list(updates.values()) + [paper_id]
        cursor = self.conn.cursor()
        cursor.execute(f"UPDATE papers SET {set_clause} WHERE paper_id = ?", values)
        self.conn.commit()
        return cursor.rowcount > 0

    def update_download_info(
        self,
        paper_id: str,
        *,
        best_pdf_url: str = "",
        pdf_path: str = "",
        pdf_source: str = "",
        access_license: str = "",
        pdf_sha256: str = "",
        pdf_available: bool = False,
        download_status: str = "",
        metadata_patch: Optional[Dict[str, Any]] = None,
    ) -> bool:
        paper = self.get_paper(paper_id) or {}
        metadata_json = dict(paper.get("metadata_json", {}))
        if metadata_patch:
            metadata_json.update(metadata_patch)
        return self.update_paper_metadata(
            paper_id,
            best_pdf_url=best_pdf_url or paper.get("best_pdf_url", ""),
            pdf_path=pdf_path or paper.get("pdf_path", ""),
            pdf_source=pdf_source or paper.get("pdf_source", ""),
            access_license=access_license or paper.get("access_license", ""),
            pdf_sha256=pdf_sha256 or paper.get("pdf_sha256", ""),
            pdf_available=pdf_available or paper.get("pdf_available", False),
            download_status=download_status or paper.get("download_status", "not_started"),
            metadata_json=metadata_json,
        )

    def add_to_library(self, user_id: str, paper_id: str, collection_name: str = "default") -> Optional[Dict[str, Any]]:
        paper = self.get_paper(paper_id)
        if not paper:
            return None
        cursor = self.conn.cursor()
        now = datetime.now().isoformat()
        cursor.execute(
            """
            INSERT OR IGNORE INTO library_entries (user_id, paper_id, collection_name, saved_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, paper_id, collection_name, now),
        )
        self.conn.commit()
        return paper

    def get_library(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT p.*, l.collection_name, l.saved_at
            FROM library_entries l
            JOIN papers p ON p.paper_id = l.paper_id
            WHERE l.user_id = ?
            ORDER BY l.saved_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        )
        return [self._row_to_paper(row) for row in cursor.fetchall()]

    def add_note(self, user_id: str, paper_id: str, content: str, note_type: str = "note") -> None:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT INTO paper_notes (user_id, paper_id, note_type, content, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, paper_id, note_type, content, datetime.now().isoformat()),
        )
        self.conn.commit()

    def get_notes(self, user_id: str, paper_id: str = "", limit: int = 20) -> List[Dict[str, Any]]:
        cursor = self.conn.cursor()
        if paper_id:
            cursor.execute(
                """
                SELECT n.*, p.title
                FROM paper_notes n
                JOIN papers p ON p.paper_id = n.paper_id
                WHERE n.user_id = ? AND n.paper_id = ?
                ORDER BY n.created_at DESC
                LIMIT ?
                """,
                (user_id, paper_id, limit),
            )
        else:
            cursor.execute(
                """
                SELECT n.*, p.title
                FROM paper_notes n
                JOIN papers p ON p.paper_id = n.paper_id
                WHERE n.user_id = ?
                ORDER BY n.created_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            )
        return [dict(row) for row in cursor.fetchall()]

    def get_statistics(self, user_id: str) -> Dict[str, Any]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM papers")
        total_papers = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM papers WHERE pdf_available = 1")
        downloaded_papers = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM library_entries WHERE user_id = ?", (user_id,))
        library_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM paper_notes WHERE user_id = ?", (user_id,))
        notes_count = cursor.fetchone()[0]

        return {
            "total_papers": total_papers,
            "downloaded_papers": downloaded_papers,
            "library_count": library_count,
            "notes_count": notes_count,
        }

    def close(self) -> None:
        self.conn.close()
