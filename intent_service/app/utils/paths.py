"""项目运行目录路径配置。"""
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
LOG_DIR = RUNTIME_DIR / "logs"
OUTPUT_DIR = RUNTIME_DIR / "output"
TMP_DIR = RUNTIME_DIR / "tmp"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"

for directory in (RUNTIME_DIR, LOG_DIR, OUTPUT_DIR, TMP_DIR):
    directory.mkdir(parents=True, exist_ok=True)

_SAFE_PATH_SEGMENT = re.compile(r"^\w[\w.\-]{0,127}$")


def safe_path_segment(value: str) -> str:
    """校验请求里的 user/project 只能是单级目录名，阻止 ../ 或绝对路径。"""
    value = (value or "").strip()
    if not _SAFE_PATH_SEGMENT.fullmatch(value):
        raise ValueError("must be a single directory name (letters, digits, '_', '-', '.')")
    return value
