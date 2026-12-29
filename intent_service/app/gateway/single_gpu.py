#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单卡汽车意图网关服务模块。"""
import os
import uuid
import shutil
import re
import time
import asyncio
import ipaddress
import socket
import traceback
import logging
import ssl
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, AsyncIterator, List, Tuple
from collections import deque
from contextlib import asynccontextmanager
from urllib.parse import urlparse
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, field_validator
import json

from app.utils.bos_manager import BosManager
from app.utils.paths import OUTPUT_DIR, TMP_DIR, safe_path_segment


def _build_logger() -> logging.Logger:
    """执行 _build_logger 逻辑。"""
    logger = logging.getLogger("gateway_single_gpu")
    if logger.handlers:
        return logger

    level_name = os.getenv("GATEWAY_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    ))
    logger.setLevel(level)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = _build_logger()
GATEWAY_SERVICE_NAME = os.getenv("GATEWAY_SERVICE_NAME", "gateway-single-gpu").strip()
GATEWAY_PORT_HINT = os.getenv("GATEWAY_PORT_HINT", "unknown").strip()



@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """记录网关启动配置。"""
    logger.info(
        "gateway startup | service=%s | port=%s | car_backends=%s | stock_backend=%s | video_backend=%s "
        "| shared_intent_backend=%s",
        GATEWAY_SERVICE_NAME,
        GATEWAY_PORT_HINT,
        CAR_BACKENDS,
        BACKEND_CONFIG["stock"][0],
        BACKEND_CONFIG["video"][0],
        SHARED_INTENT_BACKEND if SHARED_INTENT_BACKEND_ENABLED else None,
    )
    yield


app = FastAPI(title="Unified Industry Gateway Single GPU", version="2.3", lifespan=_lifespan)

# =========================
# 异步任务状态存储（内存）+ 并发控制
# =========================
# 状态: pending -> processing -> done / failed
TASK_STORE: Dict[str, Dict[str, Any]] = {}
TASK_STORE_LOCK = asyncio.Lock()  # ✅ 保护 TASK_STORE 的读写
TASK_RUNNERS: Dict[str, asyncio.Task] = {}
TASK_RUNNERS_LOCK = asyncio.Lock()
TASK_TTL_SECONDS = float(os.getenv("GATEWAY_TASK_TTL_SECONDS", "86400"))
TASK_STORE_MAX = int(os.getenv("GATEWAY_TASK_STORE_MAX", "5000"))
_FINISHED_STATUSES = ("done", "failed", "canceled")
# 上一个任务被取消后，后端仍会跑完当前批次；提交新任务前最多等待这么久让后端空闲。
CAR_BUSY_WAIT_SECONDS = float(os.getenv("CAR_BUSY_WAIT_SECONDS", "900"))
GATEWAY_INSECURE_DOWNLOAD = os.getenv("GATEWAY_INSECURE_DOWNLOAD", "0").strip().lower() in {"1", "true", "yes", "on"}
GATEWAY_BLOCK_PRIVATE_DNS = os.getenv("GATEWAY_BLOCK_PRIVATE_DNS", "0").strip().lower() in {"1", "true", "yes", "on"}


def _prune_task_store() -> None:
    """删除过期的已结束任务；总数超限时再按完成时间淘汰最旧的已结束任务。"""
    now = time.time()
    finished = sorted(
        (task.get("finished_at") or task.get("created_at") or 0, task_id)
        for task_id, task in TASK_STORE.items()
        if task.get("status") in _FINISHED_STATUSES
    )
    overflow = max(0, len(TASK_STORE) - TASK_STORE_MAX)
    for index, (finished_at, task_id) in enumerate(finished):
        if index < overflow or now - finished_at > TASK_TTL_SECONDS:
            TASK_STORE.pop(task_id, None)

# ✅ 并发限制：非 car 行业继续用信号量
INDUSTRY_SEMAPHORES: Dict[str, asyncio.Semaphore] = {
    "stock": asyncio.Semaphore(3),   # 股票服务：最多 3 个并发
    "video": asyncio.Semaphore(2),   # 视频服务：最多 2 个并发
}


def _compact_log_value(value: Any, limit: int = 400) -> str:
    """执行 _compact_log_value 逻辑。"""
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple, set)):
        try:
            text = json.dumps(value, ensure_ascii=False)
        except Exception:
            text = repr(value)
    else:
        text = str(value)

    if len(text) > limit:
        return text[:limit] + "...(truncated)"
    return text


def _task_log(task_id: str, stage: str, **kwargs: Any) -> None:
    """执行 _task_log 逻辑。"""
    parts = [
        f"stage={stage}",
        f"service={GATEWAY_SERVICE_NAME}",
        f"port={GATEWAY_PORT_HINT}",
    ]
    for key, value in kwargs.items():
        parts.append(f"{key}={_compact_log_value(value)}")
    logger.info("[%s] %s", task_id, " | ".join(parts))


def _parse_backend_list(env_name: str, default: str) -> List[str]:
    """执行 _parse_backend_list 逻辑。"""
    raw = os.getenv(env_name, default)
    backends = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    if not backends:
        raise RuntimeError(f"{env_name} is empty")
    return backends


SHARED_INTENT_BACKEND = os.getenv("SHARED_INTENT_BACKEND", "").strip().rstrip("/")
SHARED_INTENT_BACKEND_ENABLED = (
    os.getenv("SHARED_INTENT_BACKEND_ENABLED", "0").strip().lower()
    in {"1", "true", "yes", "on"}
)
SHARED_INTENT_POLL_INTERVAL = float(os.getenv("SHARED_INTENT_POLL_INTERVAL", "10"))
# 总时长只作最后兜底；正常任务近 7 天最长约 3500s，按 3 倍余量
SHARED_INTENT_MAX_POLL_SECONDS = float(os.getenv("SHARED_INTENT_MAX_POLL_SECONDS", "10800"))
# 后端进度超过该时长未推进即判定 hang（正常每个批次约 1s）
SHARED_INTENT_STALL_SECONDS = float(os.getenv("SHARED_INTENT_STALL_SECONDS", "600"))
# 轮询连续失败（连接错误 / 5xx）超过该次数才判定后端不可达，容忍短暂抖动
SHARED_INTENT_MAX_POLL_ERRORS = int(os.getenv("SHARED_INTENT_MAX_POLL_ERRORS", "6"))
# Keep every industry in one configuration map.  All values are lists so car
# can use a pool while stock/video remain compatible with their single-backend
# environment variables.  The default service ports are video=8011, car=8012.
BACKEND_CONFIG: Dict[str, List[str]] = {
    "stock": _parse_backend_list(
        "STOCK_BACKENDS", os.getenv("STOCK_BACKEND", "http://127.0.0.1:6884")
    ),
    "video": _parse_backend_list(
        "VIDEO_BACKENDS", os.getenv("VIDEO_BACKEND", "http://127.0.0.1:8011")
    ),
    "car": _parse_backend_list("CAR_BACKENDS", "http://127.0.0.1:8012"),
}
CAR_BACKENDS = BACKEND_CONFIG["car"]

CAR_BACKEND_QUEUE: asyncio.Queue = asyncio.Queue(maxsize=max(len(CAR_BACKENDS), 1))
CAR_BACKEND_STATE_LOCK = threading.Lock()
CAR_BACKEND_IN_USE: Dict[str, int] = {backend: 0 for backend in CAR_BACKENDS}
for _backend in CAR_BACKENDS:
    CAR_BACKEND_QUEUE.put_nowait(_backend)


def _car_backend_state() -> Dict[str, Any]:
    """执行 _car_backend_state 逻辑。"""
    with CAR_BACKEND_STATE_LOCK:
        in_use = dict(CAR_BACKEND_IN_USE)
    return {
        "all": CAR_BACKENDS,
        "available_count": CAR_BACKEND_QUEUE.qsize(),
        "in_use": in_use,
    }


def _get_backend_base(industry: str) -> Optional[str]:
    """执行 _get_backend_base 逻辑。"""
    backends = BACKEND_CONFIG.get(industry, [])
    return backends[0] if backends else None


async def _acquire_car_backend() -> str:
    """执行 _acquire_car_backend 逻辑。"""
    backend = await CAR_BACKEND_QUEUE.get()
    with CAR_BACKEND_STATE_LOCK:
        CAR_BACKEND_IN_USE[backend] = CAR_BACKEND_IN_USE.get(backend, 0) + 1
    return backend


def _release_car_backend(backend: str) -> None:
    """执行 _release_car_backend 逻辑。"""
    backend = (backend or "").strip().rstrip("/")
    if not backend:
        return

    should_enqueue = False
    with CAR_BACKEND_STATE_LOCK:
        cur = CAR_BACKEND_IN_USE.get(backend, 0)
        if cur > 0:
            CAR_BACKEND_IN_USE[backend] = cur - 1
        else:
            CAR_BACKEND_IN_USE[backend] = 0

        if CAR_BACKEND_IN_USE[backend] == 0:
            should_enqueue = True

    if should_enqueue:
        try:
            CAR_BACKEND_QUEUE.put_nowait(backend)
        except asyncio.QueueFull:
            logger.warning("car backend queue already full when releasing backend=%s", backend)


class _BackendLease:
    """Backend 租约异步上下文管理器。"""

    def __init__(self, industry: str):
        """初始化行业对应的 backend 租约。"""
        self.industry = industry
        self.backend: Optional[str] = None
        self.semaphore: Optional[asyncio.Semaphore] = None

    async def __aenter__(self) -> str:
        """获取可用 backend。"""
        if self.industry == "car":
            self.backend = await _acquire_car_backend()
            return self.backend

        backend = _get_backend_base(self.industry)
        if not backend:
            raise HTTPException(400, f"unknown industry: {self.industry}")

        semaphore = INDUSTRY_SEMAPHORES.get(self.industry)
        if semaphore is None:
            semaphore = asyncio.Semaphore(2)
            INDUSTRY_SEMAPHORES[self.industry] = semaphore
        self.semaphore = semaphore
        await semaphore.acquire()
        self.backend = backend
        return backend

    async def __aexit__(self, exc_type, exc_value, traceback_obj) -> None:
        """释放已获取的 backend。"""
        if self.industry == "car" and self.backend:
            _release_car_backend(self.backend)
        elif self.semaphore is not None:
            self.semaphore.release()


def _lease_backend(industry: str) -> _BackendLease:
    """创建 backend 租约上下文管理器。"""
    return _BackendLease(industry)

DEFAULT_ENDPOINTS = {
    "stock": {"sync": "/infer_file", "stream": "/infer_file_stream"},
    "video": {"sync": "/video/infer_file", "stream": "/video/infer_file_stream"},
    "car": {"sync": "/car/infer_file", "stream": "/car/infer_file_stream"},
}
# =========================
# BOS 配置
# =========================
BOS_INPUT_AK = os.getenv("BOS_INPUT_AK", "").strip()
BOS_INPUT_SK = os.getenv("BOS_INPUT_SK", "").strip()
BOS_INPUT_HOST = os.getenv("BOS_INPUT_HOST", "bj.bcebos.com").strip()
BOS_OUTPUT_AK = os.getenv("BOS_OUTPUT_AK", "").strip()
BOS_OUTPUT_SK = os.getenv("BOS_OUTPUT_SK", "").strip()
BOS_OUTPUT_HOST = os.getenv("BOS_OUTPUT_HOST", "bj.bcebos.com").strip()
if not BOS_INPUT_AK or not BOS_INPUT_SK:
    raise RuntimeError("BOS_INPUT_AK/BOS_INPUT_SK must be set through the deployment environment")
if not BOS_OUTPUT_AK or not BOS_OUTPUT_SK:
    raise RuntimeError("BOS_OUTPUT_AK/BOS_OUTPUT_SK must be set through the deployment environment")

# ✅ 输入 bucket：支持多个，按顺序尝试
BOS_IN_BUCKETS = [
    b.strip()
    for b in os.getenv("BOS_IN_BUCKETS", "").split(",")
    if b.strip()
]
BOS_IN_PREFIX = os.getenv("BOS_IN_PREFIX", "").strip()

# 输出 bucket：仍是单个
BOS_OUT_BUCKET = os.getenv("BOS_OUT_BUCKET", "").strip()
BOS_OUT_PREFIX = os.getenv("BOS_OUT_PREFIX", "car_intent").strip()
if not BOS_OUT_BUCKET:
    raise RuntimeError("BOS_OUT_BUCKET must be set through the deployment environment")

# ✅ 输出 bos_out 可以保持全局单例（bucket 单一）
bos_out = BosManager(
    BOS_OUTPUT_AK,
    BOS_OUTPUT_SK,
    BOS_OUTPUT_HOST,
    BOS_OUT_BUCKET,
    BOS_OUT_PREFIX,
)

# =========================
# 路径配置
# =========================
SHARED_DIR = Path(os.getenv("SHARED_DIR", str(TMP_DIR)))
SHARED_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_OUTPUT_ROOT = Path(os.getenv("LOCAL_OUTPUT_ROOT", str(OUTPUT_DIR)))
LOCAL_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


class ModelParams(BaseModel):
    """统一模型参数封装"""
    model: str = "bert-base"          # 模型名称或类型
    batch_size: int = 256
    max_seq_len: int = 8192
    # 汽车场景额外参数
    tp_size: int = 1
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0


class OutputConfig(BaseModel):
    """输出配置：控制输出路径格式"""
    user: str = "default"
    project: str = "default"
    # 输出路径格式: {user}/{project}/result/{uuid}.json

    @field_validator("user", "project")
    @classmethod
    def _single_segment(cls, value: str) -> str:
        return safe_path_segment(value)


class InputBosConfig(BaseModel):
    """输入 BOS 配置：ak/sk 默认使用服务端输入专用凭证。"""
    ak: str = BOS_INPUT_AK
    sk: str = BOS_INPUT_SK
    host: str = BOS_INPUT_HOST
    bucket: str = BOS_IN_BUCKETS[0] if BOS_IN_BUCKETS else ""
    prefix: str = ""
    key: Optional[str] = None  # BOS 文件路径，有值时直接作为下载 key


class BosConfig(BaseModel):
    """用户自定义 BOS 配置（用于 output_bos_config）"""
    ak: str
    sk: str
    host: str = "bj.bcebos.com"
    bucket: str
    prefix: str = ""


class GatewayReq(BaseModel):
    """GatewayReq 数据结构或服务类。"""
    industry: str
    # prompt_id 是共享意图服务的统一场景路由字段。空值保持原汽车默认。
    prompt_id: Optional[str] = None
    promptID: Optional[str] = None
    scene: Optional[str] = None
    endpoint: Optional[str] = None
    body: Dict[str, Any] = {}
    x_api_key: Optional[str] = None

    # ===== 输入源（四选一）=====
    input_bos_key: Optional[str] = None       # 单个 BOS key（兼容旧字段）
    input_bos_keys: Optional[List[str]] = None  # 多个 BOS keys（兼容旧字段）
    input_bos_target: Optional[str] = None    # ✅ 统一BOS输入（可传单个或逗号分隔多个）
    input_url: Optional[str] = None           # HTTP URL
    input_local_path: Optional[str] = None    # ✅ 本地文件路径（单个或逗号分隔多个）

    # ===== 输入 BOS 配置（可选，不传则用默认 ak/sk + BOS_IN_BUCKETS）=====
    input_bos_config: Optional[InputBosConfig] = None

    # ===== 模型参数（统一封装）=====
    model_params: Optional[ModelParams] = None

    # ===== 输出配置 =====
    output_config: Optional[OutputConfig] = None

    # ===== 输出 BOS 配置（可选，不传则用默认 ak/sk + BOS_OUT_BUCKET）=====
    output_bos_config: Optional[BosConfig] = None

    # ===== 上传控制 =====
    upload_result_to_bos: bool = True
    upload_meta_to_bos: bool = True
    upload_outputs_to_bos: bool = True


# =========================
# SSRF 防护（只用于 input_url 兜底）
# =========================
def _literal_ip(host: str) -> Optional[ipaddress._BaseAddress]:
    """解析 IP 字面量，包括 0x7f000001、2130706433 这类 inet_aton 能识别的写法。"""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.ip_address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def _resolves_to_public(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    return all(ipaddress.ip_address(info[4][0].split("%")[0]).is_global for info in infos)


def _validate_public_url(url: str):
    """校验 input_url 不指向本机、内网、链路本地等非公网地址。"""
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "input_url must start with http:// or https://")
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except ValueError:
        host = ""
    if not host:
        raise HTTPException(400, "invalid input_url")
    if host == "localhost" or host.endswith(".localhost"):
        raise HTTPException(400, f"blocked host: {host}")
    ip = _literal_ip(host)
    if ip is not None and not ip.is_global:
        raise HTTPException(400, f"blocked host: {host}")
    if ip is None and GATEWAY_BLOCK_PRIVATE_DNS and not _resolves_to_public(host):
        raise HTTPException(400, f"blocked host (resolves to non-public address): {host}")


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """跟随重定向前重新校验目标地址，防止经公网地址跳转到内网。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _resolve_endpoint(industry: str, endpoint: Optional[str], prefer_stream: bool) -> str:
    """按行业解析默认 endpoint；若请求显式传 endpoint 则直接使用。"""
    if endpoint:
        return endpoint
    cfg = DEFAULT_ENDPOINTS.get(industry)
    if not cfg:
        raise HTTPException(400, f"unknown industry: {industry}")
    return cfg["stream"] if prefer_stream else cfg["sync"]


def _request_prompt_id(req: GatewayReq) -> str:
    """请求提示词标识。"""
    body = req.body if isinstance(req.body, dict) else {}
    return str(
        req.prompt_id
        or req.promptID
        or body.get("prompt_id")
        or body.get("promptID")
        or ""
    ).strip()


def _is_shared_intent_request(req: GatewayReq) -> bool:
    """Whether this request must use the car/home shared async backend."""
    prompt_id = _request_prompt_id(req).lower()
    return SHARED_INTENT_BACKEND_ENABLED and (
        req.industry == "car"
        or req.industry in {"jiazhuang", "home"}
        or prompt_id.startswith("jiazhuang")
    )


def _shared_intent_payload(req: GatewayReq, task_id: str) -> Dict[str, Any]:
    """Adapt the legacy gateway request to the shared car/home async contract."""
    body = _inject_model_params_to_body(req)
    requested_prompt_id = _request_prompt_id(req)
    is_home = (
        requested_prompt_id.lower().startswith("jiazhuang")
        or req.industry in {"jiazhuang", "home"}
        or (req.scene or "").lower() in {"jiazhuang", "home"}
    )
    prompt_id = requested_prompt_id or ("jiazhuang_v1" if is_home else "car_v1")
    body.update({
        "taskID": task_id,
        "task_id": task_id,
        "prompt_id": prompt_id,
        "promptID": prompt_id,
        "scene": req.scene or ("jiazhuang" if is_home else "car"),
        "industry": "jiazhuang" if is_home else "car",
        "taskType": body.get("taskType") or "se",
        "runLLM": True,
    })
    if "output_config" not in (req.body or {}):
        body.pop("output_config", None)
    if req.input_url:
        body["input_url"] = req.input_url
    if req.input_local_path:
        body["input_local_path"] = req.input_local_path
    if req.input_bos_config:
        body["input_bos_config"] = req.input_bos_config.dict(exclude_none=True)
    if req.output_bos_config:
        body["output_bos_config"] = req.output_bos_config.dict(exclude_none=True)
    return body


class SharedTaskError(Exception):
    """共享后端任务失败，携带返回给调用方的错误码与中文摘要。"""

    def __init__(self, code: str, message: str, detail: str = ""):
        """初始化共享任务异常。"""
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail


def _clean_error_text(text: str, limit: int = 300) -> str:
    """去掉多层 repr 转义、BCE SDK 内嵌堆栈和服务器路径，只留可读的原始报错。"""
    s = text or ""
    for _ in range(4):
        s = s.replace("\\\\", "\\")
    s = s.replace("\\n", " ").replace("\\'", "'").replace('\\"', '"')
    # 内嵌堆栈会被整段去掉，先把最底层的根因（如 BceServerError: Access Denied.）捞出来
    root_causes = re.findall(r"([A-Za-z_.]*(?:Error|Exception)): ([^'\"\n>]{1,120})", s)
    root = "%s: %s" % root_causes[-1] if root_causes else ""
    s = re.sub(r"All trace backs:.*", "", s)
    s = re.sub(r">>>>.*", "", s)
    s = re.sub(r"Traceback \(most recent call last\):.*", "", s)
    s = re.sub(r"/(?:ssd\d+|home|tmp|root|data\d*)/[^\s'\",)]*", "<path>", s)
    s = re.sub(r"\s+", " ", s).strip()
    root = re.sub(r"/(?:ssd\d+|home|tmp|root|data\d*)/[^\s'\",)]*", "<path>", root).strip()
    if root and root not in s:
        s = "%s | 根因: %s" % (s, root)
    return s[:limit]


def _summarize_shared_error(exc: BaseException) -> Tuple[str, str, str]:
    """把异常归类为 (error_code, 中文摘要, 精简原始信息)。"""
    if isinstance(exc, SharedTaskError):
        return exc.code, exc.message, exc.detail
    detail = _clean_error_text("%s: %s" % (type(exc).__name__, exc))
    raw = str(exc)

    if "BOS upload failed" in raw:
        if "Access Denied" in raw:
            return "RESULT_UPLOAD_DENIED", "结果上传 BOS 被拒绝（输出桶凭证或权限有误）", detail
        return "RESULT_UPLOAD_FAILED", "结果上传 BOS 失败（网络或存储异常），可重试", detail
    m = re.search(r"no BOS objects found under prefix: ([^\s'\"()]+)", raw)
    if m:
        return "INPUT_NOT_FOUND", "输入文件不存在：%s（上游未上传或路径有误）" % m.group(1), detail
    if "inputObjectKey or input_url is required" in raw:
        return "INVALID_REQUEST", "请求缺少输入：请在 body.inputObjectKey 提供 BOS key，或提供 input_url", detail
    if "longer than the maximum model length" in raw:
        return "QUERY_TOO_LONG", "输入中存在超长 query，超出模型上下文长度", detail
    if "out of memory" in raw.lower():
        return "GPU_OOM", "后端 GPU 显存不足", detail
    if isinstance(exc, IndexError) or "IndexError('list index out of range')" in raw:
        return "INFERENCE_MISMATCH", "后端推理结果错位（多任务并发冲突），可直接重试", detail
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)) or "All connection attempts failed" in raw:
        return "BACKEND_UNAVAILABLE", "后端服务不可达", detail
    return "BACKEND_ERROR", "后端处理失败：%s" % (detail[:120] or type(exc).__name__), detail


async def _cancel_shared_task(client: httpx.AsyncClient, upstream_task_id: str) -> None:
    """尽力通知后端取消，失败不影响网关返回结果。"""
    try:
        await client.post(f"{SHARED_INTENT_BACKEND}/cancel/{upstream_task_id}", timeout=10)
    except Exception:
        pass


async def _run_shared_intent_task(task_id: str, req: GatewayReq, started_at: float) -> None:
    """Submit and poll the shared service while retaining the gateway response contract."""
    if not SHARED_INTENT_BACKEND:
        raise RuntimeError("SHARED_INTENT_BACKEND is required when shared routing is enabled")

    payload = _shared_intent_payload(req, task_id)
    submit_url = SHARED_INTENT_BACKEND + "/async_submit"
    _task_log(
        task_id,
        "shared_backend_submit",
        backend=SHARED_INTENT_BACKEND,
        scene=payload["scene"],
        prompt_id=payload["prompt_id"],
        input_source=_describe_input_source(req),
    )
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(submit_url, json=payload)
        response.raise_for_status()
        submitted = response.json()
        upstream_task_id = submitted.get("task_id") or submitted.get("taskID")
        if not upstream_task_id:
            raise RuntimeError("shared backend response did not include task_id")

        deadline = time.monotonic() + SHARED_INTENT_MAX_POLL_SECONDS
        get_url = f"{SHARED_INTENT_BACKEND}/get/{upstream_task_id}"
        poll_errors = 0
        while True:
            if time.monotonic() >= deadline:
                await _cancel_shared_task(client, upstream_task_id)
                raise SharedTaskError(
                    "TIMEOUT",
                    "任务超过最长等待时间 %d 秒仍未完成，已取消" % int(SHARED_INTENT_MAX_POLL_SECONDS),
                    "upstream_task_id=%s" % upstream_task_id,
                )
            try:
                task_response = await client.get(get_url)
                if task_response.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        "backend %s" % task_response.status_code,
                        request=task_response.request,
                        response=task_response,
                    )
            except httpx.HTTPError as exc:
                poll_errors += 1
                _task_log(task_id, "shared_backend_poll_error", attempt=poll_errors, error=repr(exc))
                if poll_errors >= SHARED_INTENT_MAX_POLL_ERRORS:
                    raise SharedTaskError(
                        "BACKEND_UNAVAILABLE",
                        "后端服务不可达（连续 %d 次查询失败）" % poll_errors,
                        _clean_error_text(repr(exc)),
                    )
                await asyncio.sleep(SHARED_INTENT_POLL_INTERVAL)
                continue
            if task_response.status_code == 404:
                raise SharedTaskError(
                    "BACKEND_TASK_LOST",
                    "后端找不到该任务（后端可能已重启），请重新提交",
                    "upstream_task_id=%s" % upstream_task_id,
                )
            task_response.raise_for_status()
            poll_errors = 0
            result = task_response.json()
            status = result.get("status")
            progress = result.get("progress") or {}
            if progress:
                TASK_STORE[task_id]["progress"] = {
                    "processed": progress.get("processed"),
                    "total": progress.get("total"),
                }
            if status == "done":
                TASK_STORE[task_id].update({
                    "status": "done",
                    "backend_base": SHARED_INTENT_BACKEND,
                    "upstream_task_id": upstream_task_id,
                    "output_bos_urls": result.get("output_bos_urls", []),
                    "meta_bos_url": result.get("summary_bos_url"),
                    "finished_at": time.time(),
                    "time_cost_sec": round(time.time() - started_at, 2),
                })
                _task_log(
                    task_id,
                    "shared_backend_done",
                    upstream_task_id=upstream_task_id,
                    output_bos_urls=result.get("output_bos_urls", []),
                    elapsed_sec=round(time.time() - started_at, 2),
                )
                return
            if status in {"failed", "canceled"}:
                raise RuntimeError(result.get("error") or "shared backend task %s" % status)
            stalled_sec = progress.get("seconds_since_progress")
            if status == "processing" and stalled_sec is not None and stalled_sec >= SHARED_INTENT_STALL_SECONDS:
                await _cancel_shared_task(client, upstream_task_id)
                raise SharedTaskError(
                    "BACKEND_STALLED",
                    "后端推理停滞：已 %d 分钟无进度（已处理 %s/%s），任务已终止；如持续出现请重启该 GPU 后端"
                    % (int(stalled_sec) // 60, progress.get("processed"), progress.get("total") or "?"),
                    "upstream_task_id=%s seconds_since_progress=%s" % (upstream_task_id, stalled_sec),
                )
            await asyncio.sleep(SHARED_INTENT_POLL_INTERVAL)


def _try_parse_bos_http_url(url: str) -> Optional[Tuple[str, str]]:
    """
    解析 BOS 公网链接，返回 (bucket, key)。
    仅识别 *.bcebos.com 的 http(s) URL。
    """
    s = (url or "").strip()
    if not s:
        return None
    parsed = urlparse(s)
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").strip().lower()
    if not host.endswith("bcebos.com"):
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        return None
    bucket = parts[0].strip()
    key = "/".join(parts[1:]).strip()
    if not bucket or not key:
        return None
    return bucket, key


def _extract_bos_key_from_url(url: str, bucket: str) -> str:
    """
    在“已提供 input_bos_config.bucket”的前提下，从 http(s) URL 提取 BOS key。
    规则：
    - 若 path 以 /{bucket}/... 开头，去掉 bucket 前缀
    - 否则直接使用整个 path（去掉开头斜杠）作为 key
    """
    s = (url or "").strip()
    parsed = urlparse(s)
    if parsed.scheme not in ("http", "https"):
        raise RuntimeError("input_url for bos_config must start with http:// or https://")

    parts = [p for p in parsed.path.split("/") if p]
    if not parts:
        raise RuntimeError(f"cannot extract bos key from input_url: {url}")

    if parts[0] == (bucket or "").strip() and len(parts) >= 2:
        key = "/".join(parts[1:])
    else:
        key = "/".join(parts)

    key = key.strip().lstrip("/")
    if not key:
        raise RuntimeError(f"empty bos key extracted from input_url: {url}")
    return key


def _get_url_name(url_without_prefix: str) -> str:
    """执行 _get_url_name 逻辑。"""
    parsed = urlparse(url_without_prefix)
    name = os.path.basename(parsed.path.strip("/"))
    return name or f"download_{uuid.uuid4().hex}.json"


def _pick_input_suffix(*candidates: str) -> str:
    """
    从候选名字/路径中识别输入文件后缀，仅接受 .json/.csv。
    识别失败时默认回退 .json（兼容历史行为）。
    """
    for raw in candidates:
        if not raw:
            continue
        clean = str(raw).split("?", 1)[0].split("#", 1)[0].strip()
        suffix = Path(clean).suffix.lower()
        if suffix in (".json", ".csv"):
            return suffix
    return ".json"


def download_url(thumbnail_url: str, prefix: str, save_dir: str) -> Tuple[str, str]:
    """
    直接通过 HTTP/HTTPS 下载 URL 到本地（同步函数，带重试）。
    返回: (local_file_path, "success" 或 "failed, err_msg=...")
    """
    context = ssl._create_unverified_context() if GATEWAY_INSECURE_DOWNLOAD else ssl.create_default_context()
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=context),
        _ValidatingRedirectHandler(),
    )
    image_filename = ""
    msg = "failed, unknown error"

    for _ in range(3):
        try:
            image_name = _get_url_name(thumbnail_url.replace(prefix, "", 1))
            image_filename = os.path.join(save_dir, image_name)
            if os.path.exists(image_filename):
                msg = "success"
                break

            fret = opener.open(thumbnail_url, timeout=3)
            chunk_size = 16 * 1024
            with open(image_filename, "wb") as f:
                while True:
                    chunk = fret.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
            msg = "success"
            break
        except Exception as e:
            time.sleep(0.5)
            msg = f"failed, err_msg={e}"
            logger.error(msg)

    return image_filename, msg


async def _download_url_direct_to_shared(task_id: str, url: str) -> Path:
    """使用 download_url 直连下载，并落到共享目录，保留 .json/.csv 后缀。"""
    _validate_public_url(url)
    save_dir = SHARED_DIR / f"_tmp_{task_id}_url"
    save_dir.mkdir(parents=True, exist_ok=True)

    try:
        local_path_str, msg = await asyncio.to_thread(download_url, url, "", str(save_dir))
        if msg != "success" or not local_path_str:
            raise RuntimeError(f"direct download failed: {msg}")

        src = Path(local_path_str)
        if not src.exists():
            raise RuntimeError(f"direct download missing file: {src}")

        suffix = _pick_input_suffix(src.name, urlparse(url).path)
        final_path = SHARED_DIR / f"{task_id}{suffix}"
        try:
            shutil.move(str(src), str(final_path))
        except Exception:
            final_path.write_bytes(src.read_bytes())
            src.unlink(missing_ok=True)
        return final_path
    finally:
        shutil.rmtree(save_dir, ignore_errors=True)


def _extract_bucket_from_bos_url(url: str) -> Optional[str]:
    """
    从 BOS URL 自动提取 bucket 名（支持任意区域 *.bcebos.com）
    - 虚拟主机风格: https://{bucket}.{region}.bcebos.com/... → bucket
    - Path 风格: https://{region}.bcebos.com/{bucket}/... → bucket
    - 非 BOS URL 返回 None
    """
    try:
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        
        # 检查是否是 bcebos.com 域名
        if "bcebos.com" not in host:
            return None
        
        # 虚拟主机风格: {bucket}.{region}.bcebos.com
        # 例: acg-algo.bj.bcebos.com → bucket = "acg-algo"
        match = re.match(r'^([^.]+)\.[^.]+\.bcebos\.com$', host)
        if match:
            return match.group(1)
        
        # Path 风格: {region}.bcebos.com/{bucket}/...
        # 例: bj.bcebos.com/acg-algo/... → bucket = "acg-algo"
        match = re.match(r'^[^.]+\.bcebos\.com$', host)
        if match:
            parts = [p for p in parsed.path.split("/") if p]
            if parts:
                return parts[0]
    except Exception:
        pass
    return None


def _extract_key_from_any_url(url: str) -> str:
    """从任意 URL 提取路径作为 BOS key（去掉开头斜杠和 query 参数）"""
    parsed = urlparse(url)
    path = parsed.path.strip("/")
    return path if path else ""


async def _download_input_url_to_shared(task_id: str, req: "GatewayReq") -> Tuple[Path, Optional[str]]:
    """
    统一处理 input_url 下载：
    1) 传了 input_bos_config：按该配置走 BOS 鉴权下载
    2) 未传 input_bos_config：默认先尝试 BOS SDK 下载，失败则降级到 HTTP 直接下载
    返回：(local_path, hit_bucket)
    """
    if not req.input_url:
        raise RuntimeError("empty input_url")

    # 情况1: 显式传了 input_bos_config → 只用该配置下载
    if req.input_bos_config:
        try:
            cfg = req.input_bos_config
            bos_key = _extract_bos_key_from_url(req.input_url, cfg.bucket)
            local_path, hit_bucket = await asyncio.to_thread(_download_from_bos_key_to_shared, task_id, bos_key, cfg)
            return local_path, hit_bucket
        except Exception as e:
            raise RuntimeError(f"bos auth download failed: {repr(e)}")

    # 情况2: 未传 config → 默认先尝试 BOS SDK 下载
    # 优先从 URL 自动识别 bucket，否则遍历 BOS_IN_BUCKETS
    auto_bucket = _extract_bucket_from_bos_url(req.input_url)
    if auto_bucket:
        buckets_to_try = [auto_bucket]
        bos_key = _extract_bos_key_from_url(req.input_url, auto_bucket)
    else:
        buckets_to_try = BOS_IN_BUCKETS
        bos_key = _extract_key_from_any_url(req.input_url)

    if bos_key:
        for bucket in buckets_to_try:
            try:
                auto_cfg = InputBosConfig(bucket=bucket)
                local_path, hit_bucket = await asyncio.to_thread(
                    _download_from_bos_key_to_shared, task_id, bos_key, auto_cfg
                )
                logger.info(f"bos sdk download success: bucket={bucket}, key={bos_key}")
                return local_path, hit_bucket
            except Exception as e:
                logger.warning(f"bos sdk download failed: bucket={bucket}, key={bos_key}, err={repr(e)}")
                continue

    # 情况3: BOS 全部失败 → 降级到 HTTP 直接下载
    logger.info(f"fallback to http direct download: {req.input_url}")
    local_path = await _download_url_direct_to_shared(task_id, req.input_url)
    return local_path, None


# =========================
# ✅ 输入 bos_in：按 bucket 创建（bucket 必须是 str）
# =========================
def _bos_in_for_bucket(bucket: str) -> BosManager:
    """执行 _bos_in_for_bucket 逻辑。"""
    return BosManager(BOS_INPUT_AK, BOS_INPUT_SK, BOS_INPUT_HOST, bucket, BOS_IN_PREFIX)


def _hostname_of(host: str) -> str:
    host = (host or "").strip()
    return (urlparse(host if "://" in host else f"//{host}").hostname or "").lower()


def _is_trusted_bos_host(host: str) -> bool:
    name = _hostname_of(host)
    return bool(name) and (
        name == _hostname_of(BOS_INPUT_HOST) or name == "bcebos.com" or name.endswith(".bcebos.com")
    )


def _bos_in_from_config(cfg: "InputBosConfig") -> BosManager:
    """根据用户传入的 InputBosConfig 创建 BosManager；使用服务端凭证时只允许 BOS 域名。"""
    if (cfg.ak == BOS_INPUT_AK or cfg.sk == BOS_INPUT_SK) and not _is_trusted_bos_host(cfg.host):
        raise RuntimeError(f"input_bos_config.host must be a BOS endpoint when using server credentials: {cfg.host}")
    return BosManager(cfg.ak, cfg.sk, cfg.host, cfg.bucket, cfg.prefix)


# =========================
# ✅ 下载：单个 BOS key -> SHARED_DIR
# 如果传了 input_bos_config，则用它的 ak/sk/bucket/prefix 直接下载（不遍历 BOS_IN_BUCKETS）
# 否则逐 bucket 尝试默认配置
# 返回：(local_path, hit_bucket)
# =========================
def _download_from_bos_key_to_shared(
    task_id: str,
    bos_key: str,
    input_bos_config: Optional["InputBosConfig"] = None,
) -> Tuple[Path, str]:
    """执行 _download_from_bos_key_to_shared 逻辑。"""
    obj = (bos_key or "").lstrip("/")
    if not obj:
        raise RuntimeError("empty input_bos_key")

    last_err: Optional[str] = None

    # 用户指定了 input_bos_config → 只用这一个配置下载
    if input_bos_config:
        buckets_to_try = [input_bos_config.bucket]
        make_bos = lambda bucket: _bos_in_from_config(input_bos_config)
    else:
        buckets_to_try = BOS_IN_BUCKETS
        make_bos = _bos_in_for_bucket

    for bucket in buckets_to_try:
        save_dir = SHARED_DIR / f"_tmp_{task_id}"
        save_dir.mkdir(parents=True, exist_ok=True)

        try:
            bos = make_bos(bucket)
            file_paths, keep_urls, prob_urls = bos.get_data_and_dump([obj], str(save_dir))

            if not file_paths:
                raise RuntimeError(
                    f"empty file_paths (prob={prob_urls})"
                )

            downloaded_path = Path(file_paths[0])

            # 统一保留输入后缀（.json/.csv）
            suffix = _pick_input_suffix(downloaded_path.name, obj)
            final_path = SHARED_DIR / f"{task_id}{suffix}"
            try:
                shutil.move(str(downloaded_path), str(final_path))
            except Exception:
                final_path.write_bytes(downloaded_path.read_bytes())
                downloaded_path.unlink(missing_ok=True)

            shutil.rmtree(save_dir, ignore_errors=True)
            return final_path, bucket

        except Exception as e:
            last_err = f"bucket={bucket}, err={repr(e)}"
            shutil.rmtree(save_dir, ignore_errors=True)
            continue

    raise RuntimeError(
        f"bos download failed in all buckets: input_bos_key={bos_key}, last_err={last_err}"
    )


# =========================
# ✅ 下载：多个 BOS key -> SHARED_DIR（每个 key 逐 bucket 尝试）
# 返回：(local_paths, hit_buckets)
# =========================
def _download_from_bos_keys_to_shared(
    task_id: str,
    bos_keys: List[str],
    input_bos_config: Optional["InputBosConfig"] = None,
) -> Tuple[List[Path], List[str]]:
    """执行 _download_from_bos_keys_to_shared 逻辑。"""
    objs = [(k or "").lstrip("/") for k in (bos_keys or []) if (k or "").strip()]
    if not objs:
        raise RuntimeError("empty input_bos_keys")

    finals: List[Path] = []
    hits: List[str] = []

    # 用户指定了 input_bos_config → 只用这一个配置下载
    if input_bos_config:
        buckets_to_try = [input_bos_config.bucket]
        make_bos = lambda bucket: _bos_in_from_config(input_bos_config)
    else:
        buckets_to_try = BOS_IN_BUCKETS
        make_bos = _bos_in_for_bucket

    # ✅ 每个 obj 单独尝试 bucket（避免 get_data_and_dump 一次性失败导致整体没法 fallback）
    for i, obj in enumerate(objs, start=1):
        last_err: Optional[str] = None
        ok = False

        for bucket in buckets_to_try:
            save_dir = SHARED_DIR / f"_tmp_{task_id}_{i}"
            save_dir.mkdir(parents=True, exist_ok=True)

            try:
                bos = make_bos(bucket)
                file_paths, keep_urls, prob_urls = bos.get_data_and_dump([obj], str(save_dir))

                if not file_paths:
                    raise RuntimeError(f"empty file_paths (prob={prob_urls})")

                src = Path(file_paths[0])
                suffix = _pick_input_suffix(src.name, obj)
                final = SHARED_DIR / f"{task_id}_{i}{suffix}"
                try:
                    shutil.move(str(src), str(final))
                except Exception:
                    final.write_bytes(src.read_bytes())
                    src.unlink(missing_ok=True)

                shutil.rmtree(save_dir, ignore_errors=True)

                finals.append(final)
                hits.append(bucket)
                ok = True
                break

            except Exception as e:
                last_err = f"bucket={bucket}, err={repr(e)}"
                shutil.rmtree(save_dir, ignore_errors=True)
                continue

        if not ok:
            # 失败：把已经下载的清掉，避免脏文件残留
            for p in finals:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
            raise RuntimeError(
                f"bos multi-download failed at index={i}, key={bos_keys[i-1]}, last_err={last_err}"
            )

    return finals, hits


# =========================
# 上传：只用 put_data（不改 BosManager）
# 如果传了 output_bos_config，则用它上传；否则用默认的 bos_out
# =========================
def _get_bos_out(output_bos_config: Optional["BosConfig"] = None) -> BosManager:
    """获取输出 BosManager：优先用用户配置，否则用默认全局配置"""
    if output_bos_config:
        return BosManager(
            output_bos_config.ak, output_bos_config.sk,
            output_bos_config.host, output_bos_config.bucket,
            output_bos_config.prefix,
        )
    return bos_out


def _upload_text_to_bos(
    task_id: str,
    obj_name: str,
    text: str,
    output_bos_config: Optional["BosConfig"] = None,
) -> str:
    """执行 _upload_text_to_bos 逻辑。"""
    if text is None:
        raise RuntimeError("bos upload text is None (bug)")
    # ✅ 修复：task_id 为空时不拼接斜杠，避免生成 //
    obj = f"{task_id}/{obj_name}" if task_id else obj_name
    uploader = _get_bos_out(output_bos_config)
    code, msg = uploader.put_data(obj, text)
    if code != 0:
        raise RuntimeError(f"bos upload failed: {msg}")
    return uploader.get_url(obj)


def _upload_file_to_bos(
    task_id: str,
    local_path: Path,
    obj_name: str,
    output_bos_config: Optional["BosConfig"] = None,
) -> str:
    """直接上传本地文件，避免把大结果文件整体读进内存。"""
    obj = f"{task_id}/{obj_name}" if task_id else obj_name
    uploader = _get_bos_out(output_bos_config)
    code, msg = uploader.put_file(obj, str(local_path))
    if code != 0:
        raise RuntimeError(f"bos upload failed: {msg}")
    return uploader.get_url(obj)


async def _wait_car_backend_idle(client: httpx.AsyncClient, base: str, task_id: str) -> None:
    """等待汽车后端空闲；连不上时直接返回，由真正的请求报出连接错误。"""
    deadline = time.monotonic() + CAR_BUSY_WAIT_SECONDS
    waited = False
    while True:
        try:
            r = await client.get(f"{base.rstrip('/')}/health", timeout=10)
            if r.status_code != 200 or not r.json().get("busy"):
                break
        except (httpx.HTTPError, ValueError):
            break
        if time.monotonic() >= deadline:
            break
        if not waited:
            _task_log(task_id, "backend_busy_wait", backend=base)
            waited = True
        await asyncio.sleep(2)
    if waited:
        _task_log(task_id, "backend_busy_wait_done", backend=base)


_CAR_PROGRESS_RE = re.compile(r"\[进度\]\s*(?:miss=)?(\d+)/(\d+)\s*\|(.*)")
_CAR_PROGRESS_TOTAL_RE = re.compile(r"\btotal=(\d+)/(\d+)")
_QPS_RE = re.compile(r"QPS[=\s]*([\d.]+)")


def _parse_car_progress_line(line: str) -> Optional[Dict[str, Any]]:
    """解析后端进度行；优先使用含缓存命中的 total=已完成/总数。"""
    m = _CAR_PROGRESS_RE.match(line)
    if not m:
        return None
    processed, total = int(m.group(1)), int(m.group(2))
    detail = m.group(3).strip()
    total_match = _CAR_PROGRESS_TOTAL_RE.search(detail)
    if total_match:
        processed, total = int(total_match.group(1)), int(total_match.group(2))
    qps_match = _QPS_RE.search(detail)
    return {
        "event": "batch_progress",
        "processed": processed,
        "total": total,
        "percent": round(processed / total * 100, 1) if total > 0 else 0,
        "qps": float(qps_match.group(1)) if qps_match else None,
        "detail": line,
    }


def _build_meta(
    *,
    task_id: str,
    industry: str,
    endpoint: str,
    backend_url: str,
    input_url: Optional[str],
    input_bos_key: Optional[str],
    input_bos_keys: Optional[List[str]],
    input_path: Optional[str],
    input_paths: Optional[List[str]],
    output_files: List[str],
    output_bos_urls: List[str],
    started_at: float,
    success: bool,
    status_code: Optional[int],
    error: Optional[str],
    # ✅ 新增：命中的 bucket 信息
    input_hit_buckets: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """执行 _build_meta 逻辑。"""
    return {
        "task_id": task_id,
        "industry": industry,
        "endpoint": endpoint,
        "backend_url": backend_url,
        "input_url": input_url,
        "input_bos_key": input_bos_key,
        "input_bos_keys": input_bos_keys,
        "input_path": input_path,
        "input_paths": input_paths,
        "input_hit_buckets": input_hit_buckets,  # ✅
        "output_files": output_files,
        "output_bos_urls": output_bos_urls,
        "success": success,
        "status_code": status_code,
        "error": error,
        "time_cost_sec": round(time.time() - started_at, 6),
        "ts_start": started_at,
        "ts_end": time.time(),
        "bos_in": {"buckets": BOS_IN_BUCKETS, "prefix": BOS_IN_PREFIX},
        "bos_out": {"bucket": BOS_OUT_BUCKET, "prefix": BOS_OUT_PREFIX},
    }


# =========================
# SSE 解析（用于抓 file_done / done）
# =========================
_SSE_EVENT_RE = re.compile(r"^event:\s*(.+)\s*$", re.M)
_SSE_DATA_RE = re.compile(r"^data:\s*(.+)\s*$", re.M)

def _try_parse_sse_block(block: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """执行 _try_parse_sse_block 逻辑。"""
    em = _SSE_EVENT_RE.search(block)
    dm = _SSE_DATA_RE.search(block)
    if not em or not dm:
        return None, None
    ev = em.group(1).strip()
    data_line = dm.group(1).strip()
    try:
        payload = json.loads(data_line)
    except Exception:
        return ev, None
    return ev, payload if isinstance(payload, dict) else None

def _sse(event: str, data: Dict[str, Any]) -> str:
    """执行 _sse 逻辑。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# =========================
# ✅ 输入源统一解析
# =========================
def _normalize_bos_key(bos_input: str) -> str:
    """归一化 BOS 输入为 key。"""
    s = (bos_input or "").strip()
    if not s:
        raise HTTPException(400, "empty input_bos_key")

    if s.startswith("bos://"):
        path = s[6:]
        parts = path.split("/", 1)
        if len(parts) != 2 or not parts[1].strip():
            raise HTTPException(400, f"invalid bos:// path: {s}")
        return parts[1].strip()

    if s.startswith(("http://", "https://")):
        raise HTTPException(400, "HTTP URL must use input_url, not input_bos_key(s)")

    return s.lstrip("/")


def _parse_bos_uri(bos_input: str) -> Optional[Tuple[str, str]]:
    """解析 bos://bucket/key，返回 (bucket, key)。非 bos:// 返回 None。"""
    s = (bos_input or "").strip()
    if not s.startswith("bos://"):
        return None
    path = s[6:]
    parts = path.split("/", 1)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise HTTPException(400, f"invalid bos:// path: {s}")
    return parts[0].strip(), parts[1].strip()


def _parse_input_bos_keys(req: GatewayReq) -> Optional[List[str]]:
    """
    统一解析输入 BOS keys：
    - input_bos_target: 单个或逗号分隔多个
    - input_bos_keys: 列表
    - input_bos_key: 单个
    返回 None 表示没有 BOS 输入，需要用 input_url
    """
    raw_items: List[str] = []
    if req.input_bos_target:
        raw_items = [p.strip() for p in req.input_bos_target.split(",") if p.strip()]
    elif req.input_bos_keys:
        raw_items = [k.strip() for k in req.input_bos_keys if k and k.strip()]
    elif req.input_bos_key:
        raw_items = [str(req.input_bos_key).strip()]
    else:
        return None

    if not raw_items:
        return None

    inferred_buckets: set[str] = set()
    normalized_keys: List[str] = []
    for item in raw_items:
        parsed = _parse_bos_uri(item)
        if parsed:
            bkt, key = parsed
            inferred_buckets.add(bkt)
            normalized_keys.append(key)
        else:
            normalized_keys.append(_normalize_bos_key(item))

    # 对“单一 bos://bucket/key 且未显式提供 input_bos_config”的场景，自动补全默认凭证配置
    if len(inferred_buckets) == 1 and req.input_bos_config is None:
        inferred_bucket = next(iter(inferred_buckets))
        req.input_bos_config = InputBosConfig(
            ak=BOS_INPUT_AK,
            sk=BOS_INPUT_SK,
            host=BOS_INPUT_HOST,
            bucket=inferred_bucket,
            prefix=BOS_IN_PREFIX,
        )
    return normalized_keys


def _inject_model_params_to_body(req: GatewayReq) -> Dict[str, Any]:
    """将 model_params 注入到 body 中"""
    body = dict(req.body) if req.body else {}

    if req.output_config and "output_config" not in body:
        body["output_config"] = req.output_config.dict()
    
    if req.model_params:
        mp = req.model_params
        if req.industry == "stock":
            body.setdefault("batch_size", mp.batch_size)
            body.setdefault("max_seq_len", mp.max_seq_len)
        elif req.industry == "car":
            body.setdefault("batch_size", mp.batch_size)
            body.setdefault("max_seq_len", mp.max_seq_len)
            body.setdefault("tp_size", mp.tp_size)
            body.setdefault("max_tokens", mp.max_tokens)
            body.setdefault("temperature", mp.temperature)
            body.setdefault("top_p", mp.top_p)
            if "model_path" not in body and mp.model:
                body["model_path"] = mp.model
        else:
            body.setdefault("batch_size", mp.batch_size)
            body.setdefault("max_seq_len", mp.max_seq_len)
    return body


def _make_output_bos_path(task_id: str, filename: str = "result.json") -> str:
    """生成精简的输出路径: {task_id}/{filename}"""
    return f"{task_id}/{filename}"


def _describe_input_source(req: "GatewayReq") -> str:
    """执行 _describe_input_source 逻辑。"""
    if req.input_bos_config and req.input_bos_config.key:
        return f"bos_key:{req.input_bos_config.key}"
    if req.input_url:
        return f"url:{req.input_url}"
    if req.input_local_path:
        return f"local:{req.input_local_path}"
    return "unknown"


@app.get("/health")
def health():
    """执行 health 逻辑。"""
    return {
        "ok": True,
        "backends": BACKEND_CONFIG,
        "car_backend_pool": _car_backend_state(),
        "bos_in": {"buckets": BOS_IN_BUCKETS, "prefix": BOS_IN_PREFIX, "host": BOS_INPUT_HOST},
        "bos_out": {"bucket": BOS_OUT_BUCKET, "prefix": BOS_OUT_PREFIX, "host": BOS_OUTPUT_HOST},
        "shared_dir": str(SHARED_DIR),
        "active_tasks": len([t for t in TASK_STORE.values() if t.get("status") == "processing"]),
        "shared_intent_backend": SHARED_INTENT_BACKEND or None,
        "shared_intent_backend_enabled": SHARED_INTENT_BACKEND_ENABLED,
        "shared_intent_routes": ["car", "jiazhuang"] if SHARED_INTENT_BACKEND_ENABLED else [],
    }


# =========================
# 异步任务后台执行函数
# =========================
async def _run_task_async(task_id: str, req: GatewayReq):
    """后台异步执行任务（带并发控制）"""
    started_at = time.time()

    if _is_shared_intent_request(req):
        TASK_STORE[task_id].update({
            "status": "processing",
            "backend_base": SHARED_INTENT_BACKEND,
            "started_at": started_at,
        })
        try:
            await _run_shared_intent_task(task_id, req, started_at)
        except asyncio.CancelledError:
            TASK_STORE[task_id].update({
                "status": "canceled",
                "error": "task canceled by client",
                "finished_at": time.time(),
                "time_cost_sec": round(time.time() - started_at, 2),
            })
            _task_log(task_id, "shared_backend_canceled", elapsed_sec=round(time.time() - started_at, 2))
            raise
        except Exception as exc:
            error_code, error_message, error_detail = _summarize_shared_error(exc)
            TASK_STORE[task_id].update({
                "status": "failed",
                "error_code": error_code,
                "error": error_message,
                "error_detail": error_detail,
                "finished_at": time.time(),
                "time_cost_sec": round(time.time() - started_at, 2),
            })
            # 原始异常与堆栈只留在网关日志，不返回给调用方
            _task_log(
                task_id,
                "shared_backend_failed",
                error_code=error_code,
                error=repr(exc),
                elapsed_sec=round(time.time() - started_at, 2),
            )
            if not isinstance(exc, SharedTaskError):
                logger.warning("[%s] shared backend traceback:\n%s", task_id, traceback.format_exc())
        finally:
            async with TASK_RUNNERS_LOCK:
                TASK_RUNNERS.pop(task_id, None)
        return

    # ✅ 更新排队位置（用于查询时显示）
    async with TASK_STORE_LOCK:
        # 计算当前行业排队中的任务数
        queue_position = sum(
            1 for t in TASK_STORE.values()
            if t.get("industry") == req.industry and t.get("status") in ("pending", "processing")
        )
        TASK_STORE[task_id]["queue_position"] = queue_position
    _task_log(
        task_id,
        "task_queued",
        industry=req.industry,
        endpoint=req.endpoint,
        queue_position=queue_position,
        input_source=_describe_input_source(req),
    )

    try:
        async with _lease_backend(req.industry) as base:
            backend_url = base.rstrip("/") + req.endpoint
            async with TASK_STORE_LOCK:
                task = TASK_STORE.get(task_id)
                if task is not None:
                    task["backend_base"] = base
            _task_log(
                task_id,
                "backend_assigned",
                backend=base,
                endpoint=req.endpoint,
                car_backend_pool=_car_backend_state() if req.industry == "car" else None,
            )
            await _run_task_async_inner(task_id, req, backend_url, started_at)
    except asyncio.CancelledError:
        TASK_STORE[task_id].update({
            "status": "canceled",
            "error": "task canceled by client",
            "finished_at": time.time(),
            "time_cost_sec": round(time.time() - started_at, 2),
        })
        _task_log(task_id, "task_canceled", elapsed_sec=round(time.time() - started_at, 2))
        raise
    finally:
        async with TASK_RUNNERS_LOCK:
            TASK_RUNNERS.pop(task_id, None)


async def _run_task_async_inner(task_id: str, req: GatewayReq, backend_url: str, started_at: float):
    """实际执行任务的内部函数"""

    cfg = req.output_config
    user = cfg.user if cfg else "default"
    project = cfg.project if cfg else "default"
    workdir = LOCAL_OUTPUT_ROOT / user / project / "result"
    workdir.mkdir(parents=True, exist_ok=True)

    local_in_single: Optional[Path] = None
    local_in_many: List[Path] = []
    input_path_str: Optional[str] = None
    input_paths_strs: Optional[List[str]] = None
    input_hit_buckets: Optional[List[str]] = None
    output_bos_urls: List[str] = []
    status_code: Optional[int] = None
    error: Optional[str] = None
    error_detail: Optional[str] = None

    # 更新状态为 processing
    TASK_STORE[task_id]["status"] = "processing"
    TASK_STORE[task_id]["started_at"] = started_at

    body = _inject_model_params_to_body(req)
    if req.industry == "car":
        body.setdefault("task_id", task_id)
    _task_log(
        task_id,
        "task_start",
        backend_url=backend_url,
        stream=("_stream" in req.endpoint),
        input_source=_describe_input_source(req),
        output_config=req.output_config.dict() if req.output_config else None,
    )

    try:
        # 1) 输入准备
        _task_log(task_id, "input_prepare_start", input_source=_describe_input_source(req))
        # input_bos_config.key 有值时，直接用 BOS 鉴权下载
        if req.input_bos_config and req.input_bos_config.key:
            bos_key = req.input_bos_config.key.strip().lstrip("/")
            local_in_single, hit = await asyncio.to_thread(
                _download_from_bos_key_to_shared, task_id, bos_key, req.input_bos_config
            )
            input_hit_buckets = [hit]
            input_path_str = str(local_in_single)
            body["input_path"] = input_path_str

        elif req.input_url:
            local_in_single, hit = await _download_input_url_to_shared(task_id, req)
            if hit:
                input_hit_buckets = [hit]
            input_path_str = str(local_in_single)
            body["input_path"] = input_path_str

        elif req.input_local_path:
            local_paths = [p.strip() for p in req.input_local_path.split(",") if p.strip()]
            for lp in local_paths:
                if not Path(lp).exists():
                    raise RuntimeError(f"local file not found: {lp}")
            if len(local_paths) > 1:
                input_paths_strs = local_paths
                body["input_paths"] = input_paths_strs
            else:
                input_path_str = local_paths[0]
                body["input_path"] = input_path_str
        else:
            raise RuntimeError("missing input source")

        _task_log(
            task_id,
            "input_prepared",
            input_path=input_path_str,
            input_paths=input_paths_strs,
            input_hit_buckets=input_hit_buckets,
        )

        # 2) 调用后端
        headers = {"Content-Type": "application/json"}
        if req.x_api_key:
            headers["X-API-Key"] = req.x_api_key

        # ✅ 检测是否是流式端点
        is_stream_endpoint = "_stream" in req.endpoint
        _task_log(task_id, "backend_request_start", backend_url=backend_url, stream=is_stream_endpoint)

        output_files: List[str] = []
        data: Optional[Dict[str, Any]] = None

        async with httpx.AsyncClient(timeout=None if is_stream_endpoint else 1800) as client:
            if req.industry == "car":
                backend_base = TASK_STORE[task_id].get("backend_base") or backend_url[: -len(req.endpoint)]
                await _wait_car_backend_idle(client, backend_base, task_id)
            if is_stream_endpoint:
                # ✅ 流式端点：消费 SSE，提取 file_done / done 事件
                sse_buf = ""
                car_recent_lines = deque(maxlen=60)
                async with client.stream("POST", backend_url, json=body, headers=headers) as r:
                    status_code = r.status_code
                    if r.status_code >= 400:
                        err_body = await r.aread()
                        error = err_body.decode("utf-8", errors="replace")
                        error_detail = error
                        raise RuntimeError(f"backend error: {r.status_code} {error}")

                    async for chunk in r.aiter_bytes():
                        try:
                            sse_buf += chunk.decode("utf-8", errors="ignore")
                        except Exception:
                            continue

                        # ✅ 解析汽车服务的纯文本日志格式
                        # [FILE 1/3] input=xxx
                        # [进度] 1000/10000 | batch=256 | 1.23s | QPS=208.33 | in=1234 tok/s | out=567 tok/s
                        # [DONE] output_path=xxx
                        # [FILE DONE] output_path=xxx
                        # [ALL DONE]
                        if req.industry == "car":
                            # ✅ 修复：只解析完整的行，保留不完整的部分
                            while "\n" in sse_buf:
                                line, sse_buf = sse_buf.split("\n", 1)
                                line = line.strip()
                                if not line:
                                    continue
                                car_recent_lines.append(line)
                                
                                # 解析 [FILE x/y]
                                file_match = re.match(r"\[FILE\s+(\d+)/(\d+)\]", line)
                                if file_match:
                                    TASK_STORE[task_id]["progress"] = {
                                        "event": "file_processing",
                                        "file_index": int(file_match.group(1)),
                                        "total_files": int(file_match.group(2)),
                                        "detail": line,
                                    }
                                    _task_log(
                                        task_id,
                                        "file_processing",
                                        file_index=int(file_match.group(1)),
                                        total_files=int(file_match.group(2)),
                                        detail=line,
                                    )
                                    continue
                                
                                # ✅ 解析 [模型加载] 开始/完成
                                if "[模型加载]" in line:
                                    if "开始" in line:
                                        TASK_STORE[task_id]["progress"] = {
                                            "event": "model_loading",
                                            "status": "started",
                                            "detail": line,
                                        }
                                        _task_log(task_id, "model_loading_started", detail=line)
                                    elif "完成" in line:
                                        TASK_STORE[task_id]["progress"] = {
                                            "event": "model_loading",
                                            "status": "done",
                                            "detail": line,
                                        }
                                        _task_log(task_id, "model_loading_done", detail=line)
                                    continue
                                
                                progress = _parse_car_progress_line(line)
                                if progress:
                                    TASK_STORE[task_id]["progress"] = progress
                                    continue
                                
                                # 解析 [DONE] output_path=xxx / [FILE DONE] output_path=xxx
                                done_match = re.match(r"\[(?:DONE|FILE DONE)\]\s*output_path=(.+)", line)
                                if done_match:
                                    of = done_match.group(1).strip()
                                    if of:
                                        output_files.append(of)
                                    TASK_STORE[task_id]["progress"] = {
                                        "event": "file_done",
                                        "output_file": of,
                                    }
                                    _task_log(task_id, "file_done", output_file=of)
                                    continue
                                
                                # ✅ 解析 [ERROR] 错误信息
                                if "[ERROR]" in line:
                                    error_msg = line.replace("[ERROR]", "").strip()
                                    recent_text = "\n".join(car_recent_lines)
                                    error_detail = (
                                        f"car_stream_error: {error_msg}\n"
                                        f"recent_log_lines:\n{recent_text}"
                                    )
                                    TASK_STORE[task_id]["progress"] = {
                                        "event": "error",
                                        "detail": error_msg,
                                        "error_detail": error_detail,
                                    }
                                    _task_log(task_id, "backend_stream_error", detail=error_msg)
                                    raise RuntimeError(f"backend error: {error_msg}")
                                
                                # 解析 [ALL DONE]
                                if "[ALL DONE]" in line:
                                    data = {"ok": True, "output_files": output_files}
                            continue

                        # 解析 SSE 块（股票服务等）
                        while "\n\n" in sse_buf:
                            block, sse_buf = sse_buf.split("\n\n", 1)
                            block = block + "\n\n"
                            ev, payload = _try_parse_sse_block(block)
                            if not ev:
                                continue

                            # ✅ 实时更新进度到 TASK_STORE
                            if ev == "batch_done" and isinstance(payload, dict):
                                TASK_STORE[task_id]["progress"] = {
                                    "event": "batch_done",
                                    "batch_index": payload.get("batch_index"),
                                    "total_batches": payload.get("total_batches"),
                                    "processed_so_far": payload.get("processed_so_far"),
                                    "total_effective_est": payload.get("total_effective_est"),
                                    "batch_qps": payload.get("batch_qps"),
                                    "cum_qps": payload.get("cum_qps"),
                                }

                            # 收集 output_file
                            if ev == "file_done" and isinstance(payload, dict):
                                of = payload.get("output_file")
                                if isinstance(of, str) and of:
                                    output_files.append(of)
                                # ✅ 更新文件完成进度
                                TASK_STORE[task_id]["progress"] = {
                                    "event": "file_done",
                                    "file_index": payload.get("index"),
                                    "total_files": payload.get("total"),
                                    "output_file": of,
                                    "num_results": payload.get("num_results"),
                                }

                            # 收集最终数据
                            if ev == "done" and isinstance(payload, dict):
                                data = payload

                # 如果没有 done 事件，构造基本数据
                if data is None:
                    data = {"ok": True, "output_files": output_files}

            else:
                # ✅ 非流式端点：普通 POST
                r = await client.post(backend_url, json=body, headers=headers)
                status_code = r.status_code
                if r.status_code >= 400:
                    error = r.text
                    raise RuntimeError(f"backend error: {r.status_code} {r.text}")
                data = r.json()

        # 3) 上传结果到 BOS（优先用 output_bos_config，否则用默认配置）
        out_bos_cfg = req.output_bos_config
        if req.upload_result_to_bos and data:
            local_out = workdir / f"{task_id}.json"
            local_out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            obj_path = _make_output_bos_path(task_id, "result.json")
            out_url = await asyncio.to_thread(_upload_file_to_bos, "", local_out, obj_path, out_bos_cfg)
            output_bos_urls.append(out_url)
            _task_log(task_id, "result_uploaded", bos_url=out_url)

        # ✅ 流式端点：上传各个 output_file 到 BOS
        if req.upload_outputs_to_bos and output_files:
            for i, fp in enumerate(output_files, start=1):
                p = Path(fp)
                if not (p.exists() and p.is_file()):
                    continue
                obj_name = _make_output_bos_path(task_id, f"output_{i}.json")
                try:
                    url = await asyncio.to_thread(_upload_file_to_bos, "", p, obj_name, out_bos_cfg)
                    output_bos_urls.append(url)
                    _task_log(task_id, "output_uploaded", index=i, local_file=fp, bos_url=url)
                except Exception as exc:
                    _task_log(task_id, "output_upload_failed", index=i, local_file=fp, error=repr(exc))
                    continue

        # 4) 上传 meta
        if req.upload_meta_to_bos:
            meta = _build_meta(
                task_id=task_id,
                industry=req.industry,
                endpoint=req.endpoint,
                backend_url=backend_url,
                input_url=req.input_url,
                input_bos_key=req.input_bos_key,
                input_bos_keys=req.input_bos_keys,
                input_path=input_path_str,
                input_paths=input_paths_strs,
                input_hit_buckets=input_hit_buckets,
                output_files=[],
                output_bos_urls=output_bos_urls,
                started_at=started_at,
                success=True,
                status_code=status_code,
                error=None,
            )
            meta_json = json.dumps(meta, ensure_ascii=False, indent=2)
            meta_url = await asyncio.to_thread(_upload_text_to_bos, task_id, "meta.json", meta_json, out_bos_cfg)
            TASK_STORE[task_id]["meta_bos_url"] = meta_url
            _task_log(task_id, "meta_uploaded", meta_bos_url=meta_url)

        # 更新任务状态为 done
        TASK_STORE[task_id].update({
            "status": "done",
            "output_bos_urls": output_bos_urls,
            "finished_at": time.time(),
            "time_cost_sec": round(time.time() - started_at, 2),
        })
        _task_log(
            task_id,
            "task_done",
            output_bos_urls=output_bos_urls,
            output_files=output_files,
            elapsed_sec=round(time.time() - started_at, 2),
        )

    except Exception as e:
        error = repr(e)
        if error_detail is None:
            error_detail = traceback.format_exc()
        TASK_STORE[task_id].update({
            "status": "failed",
            "error": error,
            "error_detail": error_detail,
            "finished_at": time.time(),
            "time_cost_sec": round(time.time() - started_at, 2),
        })
        _task_log(
            task_id,
            "task_failed",
            error=error,
            error_detail=error_detail,
            elapsed_sec=round(time.time() - started_at, 2),
        )

    finally:
        # 清理临时文件
        if local_in_single and local_in_single.exists():
            try:
                local_in_single.unlink(missing_ok=True)
            except Exception:
                pass
        for p in local_in_many:
            if p.exists():
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass


# =========================
# /async_submit：异步提交任务（立即返回 task_id）
# =========================
@app.post("/async_submit")
async def async_submit(req: GatewayReq):
    """
    异步提交任务：立即返回 task_id，后台执行
    通过 GET /get/{task_id} 查询结果
    """
    _prune_task_store()
    use_shared_backend = _is_shared_intent_request(req)
    if use_shared_backend:
        if not SHARED_INTENT_BACKEND:
            raise HTTPException(500, "SHARED_INTENT_BACKEND is required when shared routing is enabled")
        # 共享服务使用自己的 /async_submit 协议，网关内部负责适配和轮询。
        req.endpoint = "/async_submit"
    else:
        base = _get_backend_base(req.industry)
        if not base:
            raise HTTPException(400, f"unknown industry: {req.industry}")
        req.endpoint = _resolve_endpoint(req.industry, req.endpoint, prefer_stream=True)

    task_id = uuid.uuid4().hex

    # 初始化任务状态
    TASK_STORE[task_id] = {
        "task_id": task_id,
        "status": "pending",
        "industry": req.industry,
        "endpoint": req.endpoint,
        "backend_base": SHARED_INTENT_BACKEND if use_shared_backend else None,
        "prompt_id": _request_prompt_id(req) or "car_v1",
        "created_at": time.time(),
        "output_bos_urls": [],
        "meta_bos_url": None,
        "error": None,
        "error_detail": None,
    }
    _task_log(
        task_id,
        "task_submitted",
        industry=req.industry,
        endpoint=req.endpoint,
        input_source=_describe_input_source(req),
    )

    # ✅ 用 asyncio.Task 执行，支持后续 cancel
    runner = asyncio.create_task(_run_task_async(task_id, req))
    async with TASK_RUNNERS_LOCK:
        TASK_RUNNERS[task_id] = runner

    return {
        "ok": True,
        "task_id": task_id,
        "status": "pending",
        "message": "任务已提交，请通过 GET /get/{task_id} 查询结果",
    }


@app.post("/cancel/{task_id}")
async def cancel_task(task_id: str):
    """取消异步任务（如果正在执行则中断）"""
    task = TASK_STORE.get(task_id)
    if not task:
        raise HTTPException(404, f"task not found: {task_id}")

    status = task.get("status")
    if status in ("done", "failed", "canceled"):
        return {
            "ok": True,
            "task_id": task_id,
            "status": status,
            "message": f"任务已结束，无需取消: {status}",
        }

    task["status"] = "canceling"
    task["cancel_requested_at"] = time.time()
    _task_log(task_id, "cancel_requested", current_status=status)

    runner = None
    async with TASK_RUNNERS_LOCK:
        runner = TASK_RUNNERS.get(task_id)

    if runner and not runner.done():
        runner.cancel()

    return {
        "ok": True,
        "task_id": task_id,
        "status": "canceling",
        "message": "已发送取消请求",
    }


# =========================
# /get/{task_id}：查询任务状态和结果
# =========================
@app.get("/get/{task_id}")
def get_task_status(task_id: str):
    """
    查询任务状态：
    - pending: 任务排队中
    - processing: 任务处理中
    - done: 任务完成，返回 output_bos_urls
    - failed: 任务失败，返回 error
    """
    task = TASK_STORE.get(task_id)
    if not task:
        raise HTTPException(404, f"task not found: {task_id}")

    status = task.get("status", "unknown")

    if status == "done":
        return {
            "task_id": task_id,
            "status": "done",
            "backend_base": task.get("backend_base"),
            "output_bos_urls": task.get("output_bos_urls", []),
            "meta_bos_url": task.get("meta_bos_url"),
            "time_cost_sec": task.get("time_cost_sec"),
            "message": "任务完成",
        }
    elif status == "failed":
        return {
            "task_id": task_id,
            "status": "failed",
            "backend_base": task.get("backend_base"),
            "error_code": task.get("error_code"),
            "error": task.get("error"),
            "error_detail": task.get("error_detail"),
            "time_cost_sec": task.get("time_cost_sec"),
            "message": "任务失败",
        }
    elif status == "canceled":
        return {
            "task_id": task_id,
            "status": "canceled",
            "error": task.get("error"),
            "time_cost_sec": task.get("time_cost_sec"),
            "message": "任务已取消",
        }
    elif status == "processing":
        progress = task.get("progress")
        return {
            "task_id": task_id,
            "status": "processing",
            "backend_base": task.get("backend_base"),
            "progress": progress,  # ✅ 返回实时进度
            "message": "任务处理中...",
        }
    else:
        # ✅ 显示排队位置
        queue_position = task.get("queue_position", 0)
        return {
            "task_id": task_id,
            "status": status,
            "backend_base": task.get("backend_base"),
            "queue_position": queue_position,
            "message": f"任务排队中（当前位置: {queue_position}）...",
        }


# =========================
# /tasks：列出所有任务（可选）
# =========================
@app.get("/tasks")
def list_tasks(status: Optional[str] = None, limit: int = 50):
    """列出任务列表"""
    tasks = list(TASK_STORE.values())

    if status:
        tasks = [t for t in tasks if t.get("status") == status]

    # 按创建时间倒序
    tasks.sort(key=lambda x: x.get("created_at", 0), reverse=True)

    return {
        "total": len(tasks),
        "tasks": tasks[:limit],
    }


# =========================
# /stream/{task_id}：订阅任务进度流（SSE）
# =========================
@app.get("/stream/{task_id}")
async def stream_task_progress(task_id: str):
    """
    订阅任务进度流：
    1. 先用 /async_submit 提交任务
    2. 然后用 /stream/{task_id} 实时订阅进度
    
    用法: curl -N http://localhost:8003/stream/{task_id}
    """
    task = TASK_STORE.get(task_id)
    if not task:
        raise HTTPException(404, f"task not found: {task_id}")

    async def gen() -> AsyncIterator[bytes]:
        """执行 gen 逻辑。"""
        last_progress = None
        last_status = None

        while True:
            task = TASK_STORE.get(task_id)
            if not task:
                yield _sse("error", {"detail": "task disappeared"}).encode("utf-8")
                break

            status = task.get("status")
            progress = task.get("progress")

            # 状态变化时推送
            if status != last_status:
                yield _sse("status", {"status": status}).encode("utf-8")
                last_status = status

            # 进度变化时推送
            if progress != last_progress and progress is not None:
                yield _sse("progress", progress).encode("utf-8")
                last_progress = progress

            # 任务完成
            if status == "done":
                yield _sse("done", {
                    "output_bos_urls": task.get("output_bos_urls", []),
                    "meta_bos_url": task.get("meta_bos_url"),
                    "time_cost_sec": task.get("time_cost_sec"),
                }).encode("utf-8")
                break

            # 任务失败
            if status == "failed":
                yield _sse("error", {
                    "error_code": task.get("error_code"),
                    "error": task.get("error"),
                    "error_detail": task.get("error_detail"),
                    "time_cost_sec": task.get("time_cost_sec"),
                }).encode("utf-8")
                break

            if status == "canceled":
                yield _sse("canceled", {
                    "error": task.get("error"),
                    "time_cost_sec": task.get("time_cost_sec"),
                }).encode("utf-8")
                break

            # ✅ 减少轮询间隔以提高实时性
            await asyncio.sleep(0.1)

    # ✅ 添加禁用缓冲的 headers，确保进度实时推送到客户端
    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "X-Accel-Buffering": "no",      # 禁用 Nginx 缓冲
            "Cache-Control": "no-cache",    # 禁用缓存
            "Connection": "keep-alive",     # 保持连接
        }
    )

# =========================
# /proxy：非流式（返回 JSON）
# =========================
@app.post("/proxy")
async def proxy(req: GatewayReq):
    """执行 proxy 逻辑。"""
    base = _get_backend_base(req.industry)
    if not base:
        raise HTTPException(400, f"unknown industry: {req.industry}")
    req.endpoint = _resolve_endpoint(req.industry, req.endpoint, prefer_stream=False)

    task_id = uuid.uuid4().hex
    started_at = time.time()
    backend_url = ""

    # ✅ 精简输出目录: {user}/{project}/result/
    cfg = req.output_config
    user = cfg.user if cfg else "default"
    project = cfg.project if cfg else "default"
    workdir = LOCAL_OUTPUT_ROOT / user / project / "result"
    workdir.mkdir(parents=True, exist_ok=True)

    local_in_single: Optional[Path] = None
    local_in_many: List[Path] = []
    input_path_str: Optional[str] = None
    input_paths_strs: Optional[List[str]] = None

    # ✅ 记录命中的 bucket
    input_hit_buckets: Optional[List[str]] = None

    status_code: Optional[int] = None
    error: Optional[str] = None
    success = False
    output_bos_urls: List[str] = []

    # ✅ 注入 model_params 到 body
    body = _inject_model_params_to_body(req)
    if req.industry == "car":
        body.setdefault("task_id", task_id)
    _task_log(
        task_id,
        "proxy_start",
        industry=req.industry,
        endpoint=req.endpoint,
        input_source=_describe_input_source(req),
    )

    try:
        try:
            # 1) 输入解析
            # input_bos_config.key 有值时，直接用 BOS 鉴权下载
            if req.input_bos_config and req.input_bos_config.key:
                bos_key = req.input_bos_config.key.strip().lstrip("/")
                local_in_single, hit = await asyncio.to_thread(_download_from_bos_key_to_shared, task_id, bos_key, req.input_bos_config)
                input_hit_buckets = [hit]
                input_path_str = str(local_in_single)
                body["input_path"] = input_path_str

            elif req.input_url:
                local_in_single, hit = await _download_input_url_to_shared(task_id, req)
                if hit:
                    input_hit_buckets = [hit]
                input_path_str = str(local_in_single)
                body["input_path"] = input_path_str

            elif req.input_local_path:
                # ✅ 本地路径：支持单个或逗号分隔多个
                local_paths = [p.strip() for p in req.input_local_path.split(",") if p.strip()]
                for lp in local_paths:
                    if not Path(lp).exists():
                        raise HTTPException(400, f"local file not found: {lp}")
                if len(local_paths) > 1:
                    input_paths_strs = local_paths
                    body["input_paths"] = input_paths_strs
                else:
                    input_path_str = local_paths[0]
                    body["input_path"] = input_path_str

            else:
                raise HTTPException(400, "missing input_bos_config.key/input_url/input_local_path")

            # 2) 调后端
            headers = {"Content-Type": "application/json"}
            if req.x_api_key:
                headers["X-API-Key"] = req.x_api_key

            async with _lease_backend(req.industry) as leased_base:
                backend_url = leased_base.rstrip("/") + req.endpoint
                _task_log(task_id, "backend_assigned", backend=leased_base, endpoint=req.endpoint)
                async with httpx.AsyncClient(timeout=600) as client:
                    r = await client.post(backend_url, json=body, headers=headers)
                    status_code = r.status_code
                    if r.status_code >= 400:
                        error = r.text
                        raise HTTPException(status_code=r.status_code, detail=r.text)
                    data = r.json()

            # 3) 上传 result.json（优先用 output_bos_config，否则用默认配置）
            out_bos_cfg = req.output_bos_config
            if req.upload_result_to_bos:
                local_out = workdir / f"{task_id}.json"
                local_out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                obj_path = _make_output_bos_path(task_id, "result.json")
                out_url = await asyncio.to_thread(_upload_file_to_bos, "", local_out, obj_path, out_bos_cfg)
                output_bos_urls.append(out_url)
                data["_result_bos_url"] = out_url
                _task_log(task_id, "result_uploaded", bos_url=out_url)

            success = True
            _task_log(task_id, "proxy_done", elapsed_sec=round(time.time() - started_at, 2))
            return data

        except Exception as e:
            if error is None:
                error = repr(e)
            _task_log(task_id, "proxy_failed", error=error, elapsed_sec=round(time.time() - started_at, 2))
            raise

    finally:
        # meta：success/fail 都上传
        if req.upload_meta_to_bos:
            try:
                meta = _build_meta(
                    task_id=task_id,
                    industry=req.industry,
                    endpoint=req.endpoint,
                    backend_url=backend_url,
                    input_url=req.input_url,
                    input_bos_key=req.input_bos_key,
                    input_bos_keys=req.input_bos_keys,
                    input_path=input_path_str,
                    input_paths=input_paths_strs,
                    input_hit_buckets=input_hit_buckets,  # ✅
                    output_files=[],
                    output_bos_urls=output_bos_urls,
                    started_at=started_at,
                    success=success,
                    status_code=status_code,
                    error=error,
                )
                meta_json = json.dumps(meta, ensure_ascii=False, indent=2)
                await asyncio.to_thread(_upload_text_to_bos, task_id, "meta.json", meta_json, req.output_bos_config)
            except Exception:
                pass

        # 清理共享输入
        if local_in_single and local_in_single.exists():
            try:
                local_in_single.unlink(missing_ok=True)
            except Exception:
                pass

        for p in local_in_many:
            if p.exists():
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass

        shutil.rmtree(workdir, ignore_errors=True)

# =========================
# /proxy_stream：流式（SSE 透传 + done 后补 result_bos_url）
# =========================
@app.post("/proxy_stream")
async def proxy_stream(req: GatewayReq):
    """执行 proxy_stream 逻辑。"""
    base = _get_backend_base(req.industry)
    if not base:
        raise HTTPException(400, f"unknown industry: {req.industry}")
    req.endpoint = _resolve_endpoint(req.industry, req.endpoint, prefer_stream=True)

    task_id = uuid.uuid4().hex
    started_at = time.time()
    backend_url = ""

    # ✅ 精简输出目录
    cfg = req.output_config
    user = cfg.user if cfg else "default"
    project = cfg.project if cfg else "default"
    workdir = LOCAL_OUTPUT_ROOT / user / project / "result"
    workdir.mkdir(parents=True, exist_ok=True)

    headers = {"Content-Type": "application/json"}
    if req.x_api_key:
        headers["X-API-Key"] = req.x_api_key

    local_in_single: Optional[Path] = None
    local_in_many: List[Path] = []
    input_path_str: Optional[str] = None
    input_paths_strs: Optional[List[str]] = None
    input_hit_buckets: Optional[List[str]] = None

    output_files: List[str] = []
    output_bos_urls: List[str] = []

    status_code: Optional[int] = None
    error: Optional[str] = None
    saw_done = False

    # ✅ 注入 model_params 到 body
    body = _inject_model_params_to_body(req)
    if req.industry == "car":
        body.setdefault("task_id", task_id)
    _task_log(
        task_id,
        "proxy_stream_start",
        industry=req.industry,
        endpoint=req.endpoint,
        input_source=_describe_input_source(req),
    )

    async def gen() -> AsyncIterator[bytes]:
        """执行 gen 逻辑。"""
        nonlocal local_in_single, local_in_many, input_path_str, input_paths_strs, input_hit_buckets
        nonlocal status_code, error, saw_done, body, backend_url

        sse_buf = ""
        meta_bos_url: Optional[str] = None
        post_err: Optional[str] = None

        try:
            # 1) 输入准备：统一使用 _parse_input_bos_keys
            try:
                # input_bos_config.key 有值时，直接用 BOS 鉴权下载
                if req.input_bos_config and req.input_bos_config.key:
                    bos_key = req.input_bos_config.key.strip().lstrip("/")
                    local_in_single, hit = await asyncio.to_thread(_download_from_bos_key_to_shared, task_id, bos_key, req.input_bos_config)
                    input_hit_buckets = [hit]
                    input_path_str = str(local_in_single)
                    body["input_path"] = input_path_str

                elif req.input_url:
                    local_in_single, hit = await _download_input_url_to_shared(task_id, req)
                    if hit:
                        input_hit_buckets = [hit]
                    input_path_str = str(local_in_single)
                    body["input_path"] = input_path_str

                elif req.input_local_path:
                    # ✅ 本地路径：支持单个或逗号分隔多个
                    local_paths = [p.strip() for p in req.input_local_path.split(",") if p.strip()]
                    for lp in local_paths:
                        if not Path(lp).exists():
                            raise RuntimeError(f"local file not found: {lp}")
                    if len(local_paths) > 1:
                        input_paths_strs = local_paths
                        body["input_paths"] = input_paths_strs
                    else:
                        input_path_str = local_paths[0]
                        body["input_path"] = input_path_str

                else:
                    raise RuntimeError("missing input_bos_config.key/input_url/input_local_path")

            except Exception as e:
                error = f"input_prepare_failed: {repr(e)}"
                yield _sse("error", {"stage": "input", "detail": error}).encode("utf-8")
                return

            # 2) 流式透传后端 SSE
            async with _lease_backend(req.industry) as leased_base:
                backend_url = leased_base.rstrip("/") + req.endpoint
                _task_log(task_id, "backend_assigned", backend=leased_base, endpoint=req.endpoint)
                async with httpx.AsyncClient(timeout=None) as client:
                    async with client.stream("POST", backend_url, json=body, headers=headers) as r:
                        status_code = r.status_code
                        if r.status_code >= 400:
                            err_body = await r.aread()
                            error = err_body.decode("utf-8", errors="replace")
                            yield _sse(
                                "error",
                                {"stage": "backend", "status_code": r.status_code, "detail": error}
                            ).encode("utf-8")
                            return

                        async for chunk in r.aiter_bytes():
                            yield chunk

                            try:
                                sse_buf += chunk.decode("utf-8", errors="ignore")
                            except Exception:
                                continue

                            while "\n\n" in sse_buf:
                                block, sse_buf = sse_buf.split("\n\n", 1)
                                block = block + "\n\n"
                                ev, payload = _try_parse_sse_block(block)
                                if not ev:
                                    continue

                                if ev == "file_done" and isinstance(payload, dict):
                                    of = payload.get("output_file")
                                    if isinstance(of, str) and of:
                                        output_files.append(of)

                                if ev == "done":
                                    saw_done = True

        finally:
            # 3) done 后处理：上传 outputs + meta + result_bos_url event
            out_bos_cfg = req.output_bos_config
            try:
                if req.upload_outputs_to_bos and output_files:
                    for i, fp in enumerate(output_files, start=1):
                        p = Path(fp)
                        if not (p.exists() and p.is_file()):
                            continue
                        # ✅ 精简输出路径
                        obj_name = _make_output_bos_path(task_id, f"output_{i}.json")
                        try:
                            url = await asyncio.to_thread(_upload_file_to_bos, "", p, obj_name, out_bos_cfg)
                            output_bos_urls.append(url)
                        except Exception:
                            continue

                if req.upload_meta_to_bos:
                    meta = _build_meta(
                        task_id=task_id,
                        industry=req.industry,
                        endpoint=req.endpoint,
                        backend_url=backend_url,
                        input_url=req.input_url,
                        input_bos_key=req.input_bos_key,
                        input_bos_keys=req.input_bos_keys,
                        input_path=input_path_str,
                        input_paths=input_paths_strs,
                        input_hit_buckets=input_hit_buckets,  # ✅
                        output_files=output_files,
                        output_bos_urls=output_bos_urls,
                        started_at=started_at,
                        success=bool(saw_done) and (status_code is not None and status_code < 400),
                        status_code=status_code,
                        error=error,
                    )
                    meta_json = json.dumps(meta, ensure_ascii=False, indent=2)
                    meta_bos_url = await asyncio.to_thread(
                        _upload_text_to_bos, task_id, "meta.json", meta_json, out_bos_cfg
                    )

            except Exception as e:
                post_err = f"post-process failed: {repr(e)}"

            extra = {
                "task_id": task_id,
                "meta_bos_url": meta_bos_url,
                "output_bos_urls": output_bos_urls,
                "output_files": output_files,
                "status_code": status_code,
                "error": post_err or error,
            }
            try:
                yield _sse("result_bos_url", extra).encode("utf-8")
            except Exception:
                pass

            if post_err or error:
                _task_log(
                    task_id,
                    "proxy_stream_failed",
                    error=post_err or error,
                    elapsed_sec=round(time.time() - started_at, 2),
                )
            else:
                _task_log(
                    task_id,
                    "proxy_stream_done",
                    output_bos_urls=output_bos_urls,
                    elapsed_sec=round(time.time() - started_at, 2),
                )

            # 4) 清理共享输入
            if local_in_single and local_in_single.exists():
                try:
                    local_in_single.unlink(missing_ok=True)
                except Exception:
                    pass

            for p in local_in_many:
                if p.exists():
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:
                        pass

            shutil.rmtree(workdir, ignore_errors=True)

    # ✅ 添加禁用缓冲的 headers，确保 SSE 数据实时推送到客户端
    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "X-Accel-Buffering": "no",      # 禁用 Nginx 缓冲
            "Cache-Control": "no-cache",    # 禁用缓存
            "Connection": "keep-alive",     # 保持连接
        }
    )
