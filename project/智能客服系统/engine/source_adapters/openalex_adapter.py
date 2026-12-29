from typing import Dict, List, Optional
from urllib.parse import quote_plus

import requests

from .common import DownloadCandidate


class OpenAlexAdapter:
    """OpenAlex metadata and OA location adapter."""

    def __init__(self, session: requests.Session, email: str = "", api_key: str = ""):
        self.session = session
        self.email = email
        self.api_key = api_key

    def _base_params(self) -> Dict[str, str]:
        params: Dict[str, str] = {}
        if self.email:
            params["mailto"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def search_works(self, query: str, limit: int = 5) -> List[Dict]:
        """Search OpenAlex works and normalize results for PaperDB."""
        normalized_query = str(query or "").strip()
        if not normalized_query:
            return []

        params = self._base_params()
        params.update({"search": normalized_query, "per-page": max(1, min(int(limit), 25))})
        response = self.session.get("https://api.openalex.org/works", params=params, timeout=(10, 30))
        if response.status_code != 200:
            return []

        papers: List[Dict] = []
        for work in response.json().get("results", []) or []:
            paper = self._work_to_paper(work)
            if paper.get("title"):
                papers.append(paper)
        return papers

    def fetch_work(self, paper: Dict) -> Optional[Dict]:
        work_id = str(paper.get("openalex_id", "")).strip()
        doi = str(paper.get("doi", "")).strip()
        if not work_id and not doi:
            return None

        if work_id:
            url = f"https://api.openalex.org/works/{work_id}"
        else:
            url = f"https://api.openalex.org/works/https://doi.org/{quote_plus(doi)}"

        params = self._base_params()

        response = self.session.get(url, params=params, timeout=(10, 30))
        if response.status_code != 200:
            return None
        return response.json()

    def build_candidates(self, paper: Dict) -> List[DownloadCandidate]:
        work = self.fetch_work(paper)
        if not work:
            return []

        candidates: List[DownloadCandidate] = []
        best_oa = work.get("best_oa_location") or {}
        if best_oa:
            candidate = self._location_to_candidate(best_oa, confidence=0.94, work=work)
            if candidate:
                candidates.append(candidate)

        for location in work.get("locations", []) or []:
            candidate = self._location_to_candidate(location, confidence=0.82, work=work)
            if candidate:
                candidates.append(candidate)

        return candidates

    @staticmethod
    def _location_to_candidate(location: Dict, confidence: float, work: Dict) -> Optional[DownloadCandidate]:
        pdf_url = str(location.get("pdf_url") or "").strip()
        landing_page = str(location.get("landing_page_url") or "").strip()
        if not pdf_url and not landing_page:
            return None

        source = location.get("source") or {}
        metadata = {
            "openalex_id": work.get("id", ""),
            "host_organization": source.get("host_organization_name", ""),
            "display_name": source.get("display_name", ""),
        }
        target_url = pdf_url or landing_page
        return DownloadCandidate(
            source_name="openalex",
            url=target_url,
            landing_page_url=landing_page,
            is_direct_pdf=bool(pdf_url),
            is_oa=bool(location.get("is_oa", False)),
            license=str(location.get("license") or ""),
            version=str(location.get("version") or ""),
            host_type=str(location.get("host_type") or ""),
            confidence=confidence,
            metadata=metadata,
        )

    @staticmethod
    def _work_to_paper(work: Dict) -> Dict:
        primary_location = work.get("primary_location") or {}
        source = primary_location.get("source") or {}
        best_oa = work.get("best_oa_location") or {}
        doi = str(work.get("doi") or "").replace("https://doi.org/", "").strip()
        concepts = work.get("concepts") or []
        keywords = [str(item.get("display_name", "")).strip().lower() for item in concepts[:6]]

        return {
            "title": str(work.get("display_name") or "").strip(),
            "authors": [
                str((authorship.get("author") or {}).get("display_name") or "").strip()
                for authorship in work.get("authorships", [])[:12]
                if (authorship.get("author") or {}).get("display_name")
            ],
            "venue": str(source.get("display_name") or (work.get("host_venue") or {}).get("display_name") or "OpenAlex"),
            "year": work.get("publication_year"),
            "abstract": OpenAlexAdapter._abstract_from_inverted_index(work.get("abstract_inverted_index") or {}),
            "keywords": [keyword for keyword in keywords if keyword],
            "source_url": doi and f"https://doi.org/{doi}" or str(work.get("id") or ""),
            "doi": doi,
            "openalex_id": str(work.get("id") or ""),
            "best_pdf_url": str(best_oa.get("pdf_url") or ""),
            "pdf_source": "openalex" if best_oa.get("pdf_url") else "",
            "access_license": str(best_oa.get("license") or ""),
            "metadata_json": {
                "source": "openalex",
                "cited_by_count": work.get("cited_by_count", 0),
                "open_access": work.get("open_access") or {},
            },
        }

    @staticmethod
    def _abstract_from_inverted_index(index: Dict) -> str:
        if not index:
            return ""
        positions = []
        for token, token_positions in index.items():
            for pos in token_positions:
                positions.append((int(pos), token))
        positions.sort(key=lambda item: item[0])
        return " ".join(token for _, token in positions)
