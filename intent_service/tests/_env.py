"""测试公共环境：必须在导入 app.* 之前加载。"""
import os
import socket
import sys
import tempfile
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TMP = Path(tempfile.mkdtemp(prefix="intent_service_test_"))
MODEL_DIR = TMP / "model"
MODEL_DIR.mkdir()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


BACKEND_PORT = _free_port()

os.environ.update({
    "CAR_SERVICE_GPU_ID": "0",
    "CAR_DEFAULT_MODEL_PATH": str(MODEL_DIR),
    "CAR_INTENT_CACHE_PATH": str(TMP / "cache.pkl"),
    "CAR_BACKENDS": f"http://127.0.0.1:{BACKEND_PORT}",
    "CAR_BUSY_WAIT_SECONDS": "30",
    "BOS_INPUT_AK": "test-input-ak",
    "BOS_INPUT_SK": "test-input-sk",
    "BOS_IN_BUCKETS": "test-in-bucket",
    "BOS_OUTPUT_AK": "test-output-ak",
    "BOS_OUTPUT_SK": "test-output-sk",
    "BOS_OUT_BUCKET": "test-out-bucket",
    "SHARED_DIR": str(TMP / "shared"),
    "LOCAL_OUTPUT_ROOT": str(TMP / "output"),
})

# 推理代码只用到 vllm.SamplingParams；测试用假模型，不需要加载真实 vLLM。
sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=lambda **kwargs: kwargs))
