from typing import Dict, List, Optional
from urllib.parse import quote

import requests

from .common import DownloadCandidate


class UnpaywallAdapter:
    """Unpaywall OA resolver for Crossref DOI papers."""

    def __init__(self, session: requests.Session, email: str):
        self.session = session
        self.email = email

    def fetch_record(self, paper: Dict) -> Optional[Dict]:
        doi = str(paper.get("doi", "")).strip()
        if not doi or not self.email:
            return None

        url = f"https://api.unpaywall.org/v2/{quote(doi, safe='')}"
        response = self.session.get(url, params={"email": self.email}, timeout=(10, 30))
        if response.status_code != 200:
            return None
        return response.json()

    def build_candidates(self, paper: Dict) -> List[DownloadCandidate]:
        record = self.fetch_record(paper)
        if not record:
            return []

        candidates: List[DownloadCandidate] = []
        best = record.get("best_oa_location") or {}
        if best:
            candidate = self._location_to_candidate(best, confidence=0.95)
            if candidate:
                candidates.append(candidate)

        for location in record.get("oa_locations", []) or []:
            candidate = self._location_to_candidate(location, confidence=0.84)
            if candidate:
                candidates.append(candidate)
        return candidates

    @staticmethod
    def _location_to_candidate(location: Dict, confidence: float) -> Optional[DownloadCandidate]:
        pdf_url = str(location.get("url_for_pdf") or "").strip()
        landing_page = str(location.get("url") or location.get("url_for_landing_page") or "").strip()
        if not pdf_url and not landing_page:
            return None
        return DownloadCandidate(
            source_name="unpaywall",
            url=pdf_url or landing_page,
            landing_page_url=landing_page,
            is_direct_pdf=bool(pdf_url),
            is_oa=True,
            license=str(location.get("license") or ""),
            version=str(location.get("version") or ""),
            host_type=str(location.get("host_type") or ""),
            confidence=confidence,
            metadata={"endpoint_id": location.get("endpoint_id", "")},
        )
