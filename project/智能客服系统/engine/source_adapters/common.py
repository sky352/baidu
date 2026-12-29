from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class DownloadCandidate:
    source_name: str
    url: str
    landing_page_url: str = ""
    is_direct_pdf: bool = True
    is_oa: bool = False
    license: str = ""
    version: str = ""
    host_type: str = ""
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
