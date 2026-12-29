"""项目运行目录路径配置。"""
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
LOG_DIR = RUNTIME_DIR / "logs"
OUTPUT_DIR = RUNTIME_DIR / "output"
TMP_DIR = RUNTIME_DIR / "tmp"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"

for directory in (RUNTIME_DIR, LOG_DIR, OUTPUT_DIR, TMP_DIR):
    directory.mkdir(parents=True, exist_ok=True)
