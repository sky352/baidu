#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared intent pipeline for the deploy service.

Scope of this service:
1. Route requests by prompt_id; missing prompt_id means the legacy car route.
2. Reuse one resident LLM for both car and home prompts.
3. Keep the legacy car input/output contract available.
4. Run the home BOS-prefix query pipeline for prompt_id=jiazhuang_v1.

The home route keeps intermediate artifacts locally and publishes compact
business-facing result files.
"""
import csv
import glob
import json
import os
import re
import shutil
import sqlite3
import time
from datetime import datetime, timedelta
from urllib.parse import urlparse
from urllib.request import urlopen

PIPELINES_DIR = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.abspath(os.path.join(PIPELINES_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(APP_ROOT, ".."))

from app.utils.home_bos import download_prefix, resolve_bos_config, upload_file, upload_text

DEFAULT_MODEL_PATH = ""
DEFAULT_KEYWORDS_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "jiazhuang",
    "keyword",
    "home_keywords_high_v1.txt",
)
DEFAULT_RUNTIME_ROOT = os.path.join(PROJECT_ROOT, "runtime", "home")
DEFAULT_LLM_CACHE_DB_PATH = os.path.join(DEFAULT_RUNTIME_ROOT, "car_llm_query_cache.db")
DEFAULT_PROMPT_ROOT = os.path.join(PROJECT_ROOT, "prompts")
DEFAULT_SCENE = "car"
DEFAULT_PROMPT_ID = "car_v1"
DEFAULT_HOME_SCENE = "jiazhuang"
DEFAULT_HOME_PROMPT_ID = "jiazhuang_v1"
DEFAULT_SCENE_PROMPT_IDS = {DEFAULT_SCENE: DEFAULT_PROMPT_ID, DEFAULT_HOME_SCENE: DEFAULT_HOME_PROMPT_ID}
CAR_PROMPT_IDS = {"car", "car_v1"}
ALLOWED_TASK_TYPES = set(["se", "map_se", "map_poi", "feed"])
ALLOWED_VERSIONS = {"a", "c"}
KEEP_STAGE = {"装修实施"}
KEEP_DIRECTION = {"综合装修", "基础装修", "家居定制"}


def _env_bool(name, default=False):
    """读取布尔环境配置。"""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _yesterday():
    """返回昨天的日期字符串。"""
    return (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")


def _today():
    """返回今天的日期字符串。"""
    return datetime.now().strftime("%Y%m%d")


def _expand_tokens(value, task_id):
    """展开路径模板变量。"""
    value = (value or "").strip()
    return (
        value.replace("{T-1 datetime}", _yesterday())
        .replace("{T-1}", _yesterday())
        .replace("{yesterday}", _yesterday())
        .replace("{taskID}", task_id)
        .replace("{task_id}", task_id)
    )


def _default_version():
    """获取默认版本号。"""
    return os.getenv("HOME_VERSION") or "c"


def _normalize_version(version):
    """规范化版本号。"""
    resolved = version or _default_version()
    if resolved not in ALLOWED_VERSIONS:
        raise ValueError("unsupported version=%s, allowed=%s" % (resolved, sorted(ALLOWED_VERSIONS)))
    return resolved


def _request_prompt_id(payload):
    """读取请求中的提示词标识。"""
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("prompt_id") or payload.get("promptID") or "").strip()


def _resolve_scene(payload):
    """解析任务场景。"""
    prompt_id = _request_prompt_id(payload)
    if not prompt_id:
        explicit_scene = str(payload.get("scene") or payload.get("industry") or "").strip().lower()
        if explicit_scene == "home":
            return DEFAULT_HOME_SCENE
        return explicit_scene or DEFAULT_SCENE
    for mapped_scene, mapped_prompt_id in _load_scene_prompt_ids().items():
        if prompt_id == mapped_prompt_id:
            return mapped_scene
    scene = str(payload.get("scene") or "").strip()
    if scene:
        return scene
    return DEFAULT_SCENE if prompt_id in CAR_PROMPT_IDS else prompt_id.rsplit("_", 1)[0]


def _load_scene_prompt_ids():
    """加载场景与提示词映射。"""
    mapping = dict(DEFAULT_SCENE_PROMPT_IDS)
    raw = os.getenv("HOME_SCENE_PROMPT_IDS") or os.getenv("HOME_SCENE_PROMPT_MAP")
    if not raw:
        return mapping

    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            for scene, prompt_id in value.items():
                scene = str(scene).strip()
                prompt_id = str(prompt_id).strip()
                if scene and prompt_id:
                    mapping[scene] = prompt_id
            return mapping
    except Exception:
        pass

    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            scene, prompt_id = item.split(":", 1)
        elif "=" in item:
            scene, prompt_id = item.split("=", 1)
        else:
            continue
        scene = scene.strip()
        prompt_id = prompt_id.strip()
        if scene and prompt_id:
            mapping[scene] = prompt_id
    return mapping


def _resolve_prompt_id(scene):
    """根据场景解析提示词标识。"""
    scene = (scene or DEFAULT_SCENE).strip()
    return _load_scene_prompt_ids().get(scene) or "%s_v1" % scene


def resolve_scene(payload):
    """对外解析任务场景。"""
    return _resolve_scene(payload)


def resolve_prompt_id(payload=None):
    """对外解析提示词标识。"""
    if isinstance(payload, str):
        return _resolve_prompt_id(payload)
    payload = payload or {}
    return _request_prompt_id(payload) or _resolve_prompt_id(_resolve_scene(payload))


def is_car_prompt_id(prompt_id):
    """判断提示词是否属于汽车场景。"""
    return (prompt_id or "").strip().lower() in CAR_PROMPT_IDS


def _resolve_prompt_path(payload, prompt_id):
    """解析提示词文件路径。"""
    # A request-supplied prompt body is the highest-priority source.
    if payload.get("prompt") or payload.get("promptTemplate") or payload.get("prompt_template"):
        return None
    prompt_path = payload.get("promptPath") or payload.get("prompt_path") or os.getenv("HOME_PROMPT_PATH")
    if prompt_path:
        if not os.path.exists(prompt_path):
            raise FileNotFoundError("prompt path not found: %s" % prompt_path)
        return prompt_path

    prompt_root = (
        payload.get("promptRoot") or payload.get("prompt_root") or os.getenv("HOME_PROMPT_ROOT") or DEFAULT_PROMPT_ROOT
    )
    candidate = os.path.join(prompt_root, "%s.txt" % prompt_id)
    if os.path.exists(candidate):
        return candidate
    if prompt_id in {DEFAULT_PROMPT_ID, DEFAULT_HOME_PROMPT_ID}:
        return None
    raise FileNotFoundError("prompt_id=%s requires prompt file: %s" % (prompt_id, candidate))


def _resolve_version_strategy(version):
    """解析版本处理策略。"""
    if version == "a":
        return {"result_mode": "direct", "run_llm": False}
    if version == "c":
        return {"result_mode": "llm_recall", "run_llm": True}
    raise ValueError("unsupported version=%s, allowed=%s" % (version, sorted(ALLOWED_VERSIONS)))


def _read_keywords(path):
    """读取关键词文件。"""
    if not path or not os.path.exists(path):
        return []
    keywords = []
    with open(path, "r", encoding="utf-8") as file_obj:
        for line in file_obj:
            item = line.strip()
            if item:
                keywords.append(item)
    return keywords


def _write_lines(path, values):
    """将字符串列表写入文件。"""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file_obj:
        for value in values:
            file_obj.write(str(value).strip())
            file_obj.write("\n")


def _load_txt_queries(path):
    """加载文本查询。"""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as file_obj:
        for line in file_obj:
            query = line.strip()
            if query:
                rows.append({"query": query})
    return rows


def _load_csv_queries(path):
    """加载 CSV 查询。"""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as file_obj:
        reader = csv.DictReader(file_obj)
        if reader.fieldnames and "query" in reader.fieldnames:
            for row in reader:
                query = (row.get("query") or "").strip()
                if query:
                    item = dict(row)
                    item["query"] = query
                    rows.append(item)
            return rows

    # Fallback for headerless files: first column is treated as query.
    with open(path, "r", encoding="utf-8-sig") as file_obj:
        reader = csv.reader(file_obj)
        for row in reader:
            if row:
                query = (row[0] or "").strip()
                if query and query != "query":
                    rows.append({"query": query})
    return rows


def _load_json_queries(path):
    """加载 JSON 查询。"""
    rows = []
    with open(path, "r", encoding="utf-8") as file_obj:
        data = json.load(file_obj)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return rows
    for item in data:
        if not isinstance(item, dict):
            continue
        query = (item.get("query") or "").strip()
        if query:
            rows.append({"query": query})
            continue
        for query_info in item.get("query_info", []) or []:
            if isinstance(query_info, dict):
                query = (query_info.get("query") or "").strip()
                if query:
                    rows.append({"query": query})
    return rows


def _load_query_dataframe(input_dir):
    """Load supported input files into a pandas DataFrame with at least query."""
    import pandas as pd

    frames = []
    parquet_files = glob.glob(os.path.join(input_dir, "**", "*.parquet"), recursive=True)
    if parquet_files:
        import pyarrow.dataset as ds

        dataset = ds.dataset(parquet_files, format="parquet")
        wanted = ["event_day", "query", "query_level_1", "query_level_2", "query_level_3", "mobile_md5"]
        columns = [name for name in wanted if name in set(dataset.schema.names)]
        if "query" not in columns:
            raise ValueError("parquet input has no query column")
        table = dataset.to_table(columns=columns)
        frames.append(table.to_pandas())

    if not parquet_files:
        rows = []
        for path in glob.glob(os.path.join(input_dir, "**", "*.txt"), recursive=True):
            rows.extend(_load_txt_queries(path))
        for path in glob.glob(os.path.join(input_dir, "**", "*.csv"), recursive=True):
            rows.extend(_load_csv_queries(path))
        for path in glob.glob(os.path.join(input_dir, "**", "*.json"), recursive=True):
            rows.extend(_load_json_queries(path))
        if rows:
            frames.append(pd.DataFrame(rows))

    if not frames:
        raise ValueError("no supported input files found under %s" % input_dir)
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["query"] = df["query"].fillna("").astype(str).str.strip()
    df = df[df["query"] != ""].copy()
    if df.empty:
        raise ValueError("input has no non-empty query")
    return df


def _category_mask(df):
    """生成查询类别过滤掩码。"""
    import pandas as pd

    mask = pd.Series(False, index=df.index)
    has_category = False
    if "query_level_1" in df.columns:
        q1 = df["query_level_1"].fillna("").astype(str)
        mask = mask | q1.str.startswith("房产装修") | q1.str.startswith("装修建材")
        has_category = True
    if "query_level_2" in df.columns:
        q2 = df["query_level_2"].fillna("").astype(str)
        mask = mask | q2.str.startswith("家具家居") | q2.str.startswith("家用电器")
        has_category = True
    if not has_category:
        mask = pd.Series(True, index=df.index)
    return mask


def build_query_artifacts(input_dir, output_dir, task_type, keywords_path, max_queries=None, run_llm=True):
    """Build excluded-query and keyword-direct artifacts from local input files.

    Returns (artifacts, frames). `frames` carries the already loaded DataFrame and
    the keyword-direct subset so downstream stages do not re-read the input or
    re-run the keyword regex.
    """
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)
    intent_dir = os.path.join(output_dir, "intent_output")
    direct_dir = os.path.join(output_dir, "search_direct")
    os.makedirs(intent_dir, exist_ok=True)
    os.makedirs(direct_dir, exist_ok=True)

    df = _load_query_dataframe(input_dir)
    total_rows = int(df.shape[0])
    total_queries = int(df["query"].nunique())

    keywords = _read_keywords(keywords_path)
    cat_mask = _category_mask(df)
    if keywords:
        pattern = "|".join(re.escape(item) for item in keywords)
        keyword_mask = df["query"].str.contains(pattern, na=False)
    else:
        keyword_mask = pd.Series(False, index=df.index)

    direct_mask = cat_mask & keyword_mask
    direct_df = df[direct_mask].copy()

    day = _today()
    llm_candidate_path = os.path.join(intent_dir, "llm_candidate_queries_%s.txt" % day)
    llm_candidate_count_path = os.path.join(intent_dir, "llm_candidate_query_counts_%s.csv" % day)
    excluded_path = os.path.join(intent_dir, "excluded_queries_%s.txt" % day)
    excluded_count_path = os.path.join(intent_dir, "excluded_query_counts_%s.csv" % day)
    direct_count_path = os.path.join(direct_dir, "search_direct_query_counts_%s.csv" % day)
    direct_md5_path = os.path.join(direct_dir, "search_direct_md5_%s.txt" % day)

    # LLM candidate / excluded artifacts are only consumed by the LLM recall path.
    if run_llm:
        excluded_df = df[~direct_mask]
        llm_candidate_counts = df["query"].value_counts()
        excluded_counts = excluded_df["query"].value_counts()
        if max_queries:
            llm_candidate_counts = llm_candidate_counts.head(int(max_queries))
            excluded_counts = excluded_counts.head(int(max_queries))
        _write_lines(llm_candidate_path, list(llm_candidate_counts.index))
        _write_lines(excluded_path, list(excluded_counts.index))
        llm_candidate_counts.rename_axis("query").reset_index(name="count").to_csv(
            llm_candidate_count_path, index=False
        )
        excluded_counts.rename_axis("query").reset_index(name="count").to_csv(excluded_count_path, index=False)
        llm_candidate_query_count = int(len(llm_candidate_counts))
        excluded_rows = int(excluded_df.shape[0])
        excluded_query_count = int(len(excluded_counts))
    else:
        llm_candidate_query_count = 0
        excluded_rows = 0
        excluded_query_count = 0

    direct_counts = direct_df["query"].value_counts()
    direct_counts.rename_axis("query").reset_index(name="count").to_csv(direct_count_path, index=False)

    direct_md5_count = 0
    if "mobile_md5" in direct_df.columns:
        direct_md5 = sorted(set(
            str(item).strip() for item in direct_df["mobile_md5"].dropna().tolist() if str(item).strip()
        ))
        _write_lines(direct_md5_path, direct_md5)
        direct_md5_count = len(direct_md5)
    else:
        _write_lines(direct_md5_path, [])

    artifacts = {
        "task_type": task_type,
        "keywords_path": keywords_path,
        "keywords_count": len(keywords),
        "total_rows": total_rows,
        "total_queries": total_queries,
        "direct_rows": int(direct_df.shape[0]),
        "direct_queries": int(direct_df["query"].nunique()) if not direct_df.empty else 0,
        "direct_md5": direct_md5_count,
        "llm_candidate_queries": llm_candidate_query_count,
        "excluded_rows": excluded_rows,
        "excluded_queries": excluded_query_count,
        "files": {
            "llm_candidate_queries": llm_candidate_path,
            "llm_candidate_query_counts": llm_candidate_count_path,
            "excluded_queries": excluded_path,
            "excluded_query_counts": excluded_count_path,
            "search_direct_query_counts": direct_count_path,
            "search_direct_md5": direct_md5_path,
        },
    }
    return artifacts, {"df": df, "direct_df": direct_df}


def _llm_input_from_query_file(query_path, task_type):
    """从查询文件生成大模型输入。"""
    data = []
    with open(query_path, "r", encoding="utf-8") as file_obj:
        for line in file_obj:
            query = line.strip()
            if not query:
                continue
            data.append({"query_info": [{"query": query, "query_type": task_type}]})
    return data


def _normalize_llm_cache_query(query):
    """规范化大模型缓存查询键。"""
    return (query or "").strip()


def _llm_cache_key(query, prompt_template=None, scene=None, model_path=None):
    """Use query keys inside a DB dedicated to one promptID."""
    return _normalize_llm_cache_query(query)


def _llm_cache_enabled():
    """判断大模型缓存是否启用。"""
    return _env_bool("HOME_LLM_CACHE_ENABLED", True)


def _safe_prompt_id(prompt_id):
    """生成安全的提示词标识。"""
    value = str(prompt_id or DEFAULT_PROMPT_ID).strip()
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value or DEFAULT_PROMPT_ID


def _llm_cache_db_path(payload=None, prompt_id=None):
    """解析大模型缓存数据库路径。"""
    payload = payload or {}
    prompt_id = (prompt_id or DEFAULT_PROMPT_ID).strip()
    configured_path = payload.get("llmCacheDbPath") or os.getenv("HOME_LLM_CACHE_DB_PATH")
    if prompt_id == DEFAULT_PROMPT_ID:
        return configured_path or DEFAULT_LLM_CACHE_DB_PATH

    configured_dir = payload.get("llmCacheDbDir") or os.getenv("HOME_LLM_CACHE_DB_DIR")
    if configured_dir:
        cache_dir = configured_dir
    elif configured_path:
        cache_dir = os.path.dirname(os.path.abspath(configured_path))
    else:
        cache_dir = os.path.dirname(DEFAULT_LLM_CACHE_DB_PATH)
    return os.path.join(cache_dir, "home_llm_%s.db" % _safe_prompt_id(prompt_id))


def _open_llm_cache_db(db_path):
    """打开并初始化大模型缓存数据库。"""
    cache_dir = os.path.dirname(os.path.abspath(db_path))
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    timeout = float(os.getenv("HOME_LLM_CACHE_SQLITE_TIMEOUT", "30"))
    conn = sqlite3.connect(db_path, timeout=timeout, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS query_cache("
        "query TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL)"
    )
    for path in (db_path, db_path + "-wal", db_path + "-shm"):
        if os.path.exists(path):
            try:
                os.chmod(path, 0o664)
            except OSError:
                pass
    return conn


def _llm_cache_batch_get(conn, queries):
    """批量读取大模型缓存。"""
    result = {}
    uniq = [key for key in dict.fromkeys(_normalize_llm_cache_query(item) for item in queries) if key]
    chunk_size = int(os.getenv("HOME_LLM_CACHE_SQLITE_IN_CHUNK", "900"))
    for index in range(0, len(uniq), chunk_size):
        part = uniq[index:index + chunk_size]
        qmarks = ",".join("?" * len(part))
        rows = conn.execute(
            "SELECT query, value FROM query_cache WHERE query IN (%s)" % qmarks, part
        ).fetchall()
        for query, value in rows:
            try:
                parsed = json.loads(value)
            except Exception:
                continue
            if isinstance(parsed, dict):
                result[query] = parsed
    return result


def _llm_cache_upsert(conn, items):
    """批量写入大模型缓存。"""
    rows = []
    now = time.time()
    for query, value in items:
        query = _normalize_llm_cache_query(query)
        if not query or not isinstance(value, dict):
            continue
        rows.append((query, json.dumps(value, ensure_ascii=False, separators=(",", ":")), now))
    if not rows:
        return 0
    with conn:
        conn.executemany(
            "INSERT INTO query_cache(query, value, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(query) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            rows,
        )
    return len(rows)


def _llm_cache_count(conn):
    """统计大模型缓存条目数。"""
    try:
        return int(conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0])
    except Exception:
        return 0


def _extract_llm_query_items(data):
    """提取大模型输入查询项。"""
    items = []
    seen = set()
    for sample in data:
        for query_info in sample.get("query_info", []) or []:
            query = _normalize_llm_cache_query(query_info.get("query"))
            query_type = (query_info.get("query_type") or "").strip()
            if not query or not query_type:
                continue
            key = (query_type, query)
            if key in seen:
                continue
            seen.add(key)
            items.append({"query": query, "query_type": query_type})
    return items


def _make_llm_result_from_cache(query_item, prediction, prompt_id=None):
    """根据缓存预测构造结果项。"""
    if is_car_prompt_id(prompt_id):
        prediction = {"购买意向": prediction.get("购买意向", ""), "判断理由": prediction.get("判断理由", "")}
    return {"query": query_item["query"], "query_type": query_item["query_type"], "prediction": dict(prediction)}


def _make_llm_input_from_items(items):
    """根据查询项构造大模型输入。"""
    return [
        {"query_info": [{"query": item["query"], "query_type": item["query_type"]}]}
        for item in items
    ]


def run_llm_annotation(query_path, output_dir, task_type, payload, prompt_id=None, prompt_path=None):
    """执行大模型查询标注流程。"""
    run_llm = payload.get("runLLM")
    if run_llm is None:
        run_llm = _env_bool("HOME_RUN_LLM", True)
    if not run_llm:
        return {"enabled": False, "skipped_reason": "runLLM=false"}

    llm_result_dir = os.path.join(output_dir, "intent_output", "llm_result")
    os.makedirs(llm_result_dir, exist_ok=True)
    out_path = os.path.join(llm_result_dir, os.path.basename(query_path))

    data = _llm_input_from_query_file(query_path, task_type)
    query_items = _extract_llm_query_items(data)
    model_path = payload.get("modelPath") or os.getenv("HOME_MODEL_PATH", DEFAULT_MODEL_PATH)
    if not model_path:
        raise ValueError("HOME_MODEL_PATH or modelPath must be configured")
    prompt_template = payload.get("prompt") or payload.get("promptTemplate") or payload.get("prompt_template")
    scene = payload.get("scene") or DEFAULT_SCENE
    cache_enabled = _llm_cache_enabled()
    cache_db_path = _llm_cache_db_path(payload, prompt_id=prompt_id)
    cache_conn = None
    cache_hits = 0
    cache_updates = 0
    cache_entries = 0
    cached_predictions = {}

    if cache_enabled and query_items:
        try:
            cache_conn = _open_llm_cache_db(cache_db_path)
            cache_keys = [
                _llm_cache_key(item["query"], prompt_template, scene, model_path)
                for item in query_items
            ]
            cached_predictions = _llm_cache_batch_get(cache_conn, cache_keys)
            cache_entries = _llm_cache_count(cache_conn)
        except Exception as exc:
            print(
                "[CACHE_WARN] home llm cache disabled for this task | path=%s | err=%s" % (cache_db_path, repr(exc)),
                flush=True
            )
            cache_enabled = False
            cached_predictions = {}
            if cache_conn is not None:
                try:
                    cache_conn.close()
                except Exception:
                    pass
                cache_conn = None

    results_by_key = {}
    miss_items = []
    for item in query_items:
        cache_key = _llm_cache_key(item["query"], prompt_template, scene, model_path)
        cached = cached_predictions.get(cache_key)
        item_key = (item["query_type"], item["query"])
        if cached:
            results_by_key[item_key] = _make_llm_result_from_cache(item, cached, prompt_id=prompt_id)
            cache_hits += 1
        else:
            miss_items.append(item)

    print(
        "[CACHE] home_llm enabled=%s | hits=%s | misses=%s | entries=%s | db=%s" % (
            cache_enabled, cache_hits, len(miss_items), cache_entries, cache_db_path
        ),
        flush=True,
    )

    if miss_items:
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError("model path not found: %s" % model_path)

        # Lazy import: this imports vllm only when cache misses actually require LLM.
        from app.core.home.inference import run_inference

        batch_size = int(payload.get("llmBatchSize") or os.getenv("HOME_LLM_BATCH_SIZE", "16"))
        max_tokens = int(payload.get("maxTokens") or os.getenv("HOME_LLM_MAX_TOKENS", "128"))
        temperature = float(
            payload.get("temperature") if payload.get("temperature") is not None
            else os.getenv("HOME_LLM_TEMPERATURE", "0.0")
        )
        top_p = float(payload.get("topP") if payload.get("topP") is not None else os.getenv("HOME_LLM_TOP_P", "1.0"))
        tp_size = int(payload.get("tpSize") or os.getenv("HOME_LLM_TP_SIZE", "1"))
        max_model_len = int(payload.get("maxModelLen") or os.getenv("HOME_LLM_MAX_MODEL_LEN", "4096"))
        gpu_memory_utilization = float(
            payload.get("gpuMemoryUtilization") or os.getenv("HOME_LLM_GPU_MEMORY_UTILIZATION", "0.75")
        )
        max_num_seqs_raw = payload.get("maxNumSeqs") or os.getenv("HOME_LLM_MAX_NUM_SEQS", "16")
        max_num_seqs = int(max_num_seqs_raw) if max_num_seqs_raw else None

        miss_results = run_inference(
            _make_llm_input_from_items(miss_items),
            out_path,
            model_path=model_path,
            batch_size=batch_size,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            tensor_parallel_size=tp_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            prompt_path=prompt_path,
            prompt_id=prompt_id,
            prompt_template=prompt_template,
        )
        cache_delta = []
        for item in miss_results:
            if not isinstance(item, dict):
                continue
            query = _normalize_llm_cache_query(item.get("query"))
            query_type = (item.get("query_type") or task_type or "").strip()
            prediction = item.get("prediction")
            if not query or not query_type or not isinstance(prediction, dict):
                continue
            results_by_key[(query_type, query)] = item
            cache_delta.append((
                _llm_cache_key(query, prompt_template, scene, model_path),
                prediction,
            ))
        if cache_enabled and cache_conn is not None and cache_delta:
            try:
                cache_updates = _llm_cache_upsert(cache_conn, cache_delta)
                cache_entries = _llm_cache_count(cache_conn)
            except Exception as exc:
                print(
                    "[CACHE_WARN] home llm cache update failed | path=%s | err=%s" % (cache_db_path, repr(exc)),
                    flush=True
                )
    else:
        print("[CACHE] all home llm queries hit cache, skip model inference", flush=True)

    results = []
    for item in query_items:
        result = results_by_key.get((item["query_type"], item["query"]))
        if result is not None:
            results.append(result)

    with open(out_path, "w", encoding="utf-8") as file_obj:
        json.dump(results, file_obj, ensure_ascii=False, indent=2)

    if cache_conn is not None:
        cache_conn.close()

    return {
        "enabled": True,
        "model_path": model_path,
        "promptID": prompt_id,
        "promptPath": prompt_path,
        "promptProvided": bool(prompt_template),
        "input_queries": len(query_items),
        "cache_enabled": cache_enabled,
        "cache_db_path": cache_db_path,
        "cache_hits": cache_hits,
        "cache_misses": len(miss_items),
        "cache_updates": cache_updates,
        "cache_entries": cache_entries,
        "output_records": len(results),
        "output_file": out_path,
    }


def _load_llm_recall_queries(llm_output_file):
    """加载大模型召回查询。"""
    if not llm_output_file or not os.path.exists(llm_output_file):
        return []
    with open(llm_output_file, "r", encoding="utf-8") as file_obj:
        data = json.load(file_obj)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return []

    queries = []
    for item in data:
        if not isinstance(item, dict):
            continue
        query = (item.get("query") or "").strip()
        prediction = item.get("prediction") or {}
        if not query:
            continue
        if (
            prediction.get("decoration_stage") in KEEP_STAGE
            and prediction.get("decoration_direction") in KEEP_DIRECTION
        ):
            queries.append(query)
    return sorted(set(queries))


def run_llm_recall(output_dir, query_artifacts, llm_info, df):
    """执行大模型召回流程。"""
    if not llm_info.get("enabled"):
        return {"enabled": False, "skipped_reason": "llm disabled"}

    llm_output_file = llm_info.get("output_file")
    recall_queries = _load_llm_recall_queries(llm_output_file)
    if not recall_queries:
        llm_recall_dir = os.path.join(output_dir, "intent_output", "llm_recall")
        os.makedirs(llm_recall_dir, exist_ok=True)
        recall_path = os.path.join(llm_recall_dir, "llm_recalled_md5_%s.txt" % _today())
        _write_lines(recall_path, [])
        return {
            "enabled": True,
            "input_queries": 0,
            "recalled_md5": 0,
            "output_file": recall_path,
        }

    if "mobile_md5" not in df.columns:
        raise ValueError("input data has no mobile_md5 column")

    matched = df[df["query"].isin(recall_queries)]
    if matched.empty:
        llm_recall_dir = os.path.join(output_dir, "intent_output", "llm_recall")
        os.makedirs(llm_recall_dir, exist_ok=True)
        recall_path = os.path.join(llm_recall_dir, "llm_recalled_md5_%s.txt" % _today())
        _write_lines(recall_path, [])
        return {
            "enabled": True,
            "input_queries": len(recall_queries),
            "matched_rows": 0,
            "recalled_md5": 0,
            "output_file": recall_path,
        }

    llm_recall_dir = os.path.join(output_dir, "intent_output", "llm_recall")
    os.makedirs(llm_recall_dir, exist_ok=True)
    recall_path = os.path.join(llm_recall_dir, "llm_recalled_md5_%s.txt" % _today())

    recalled_md5 = sorted({str(item).strip() for item in matched["mobile_md5"].dropna().tolist() if str(item).strip()})
    _write_lines(recall_path, recalled_md5)
    return {
        "enabled": True,
        "input_queries": len(recall_queries),
        "matched_rows": int(matched.shape[0]),
        "recalled_md5": len(recalled_md5),
        "output_file": recall_path,
    }


def _unique_join(values):
    """去重并连接字符串值。"""
    seen = set()
    items = []
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        items.append(text)
    return " | ".join(items)


def build_final_result_files(output_dir, llm_info, result_mode, df, direct_df):
    """Aggregate the frame selected by result_mode into the published result files.

    `df` and `direct_df` come from build_query_artifacts, so the input files are
    never re-read and the keyword regex is never re-evaluated here.
    """
    import pandas as pd

    publish_dir = os.path.join(output_dir, "output")
    os.makedirs(publish_dir, exist_ok=True)

    if "mobile_md5" not in df.columns or "query" not in df.columns:
        raise ValueError("input data must contain query and mobile_md5 columns")

    # Only build the frame the current version actually publishes.
    if result_mode == "direct":
        matched = direct_df.copy()
        source_name = "search_direct"
    elif result_mode == "llm_recall":
        recall_queries = _load_llm_recall_queries(llm_info.get("output_file")) if llm_info.get("enabled") else []
        matched = df[df["query"].isin(recall_queries)].copy() if recall_queries else df.iloc[0:0].copy()
        source_name = "llm_recall"
    else:
        raise ValueError("unsupported result_mode=%s" % result_mode)

    detail_path = os.path.join(publish_dir, "intent_match_detail_%s.csv" % _today())
    score_path = os.path.join(publish_dir, "md5_score_%s.csv" % _today())

    detail_columns = [
        "mobile_md5",
        "score",
        "source",
        "query_count",
        "query",
        "query_level_1",
        "query_level_2",
        "query_level_3",
        "event_day",
        "city",
        "gender",
        "agepoint",
    ]

    if matched.empty:
        empty_detail = pd.DataFrame(columns=detail_columns)
        empty_detail.to_csv(detail_path, index=False)
        pd.DataFrame(columns=["mobile_md5", "score"]).to_csv(score_path, index=False)
        return {
            "enabled": True,
            "result_mode": result_mode,
            "score_field": "query_count",
            "detail_rows": 0,
            "score_rows": 0,
            "files": {
                "md5_score": score_path,
                "intent_match_detail": detail_path,
            },
        }

    matched["source"] = source_name
    group_cols = ["mobile_md5"]
    agg_spec = {"query": list, "source": _unique_join}
    for column in ["query_level_1", "query_level_2", "query_level_3", "city", "gender", "agepoint"]:
        if column in matched.columns:
            agg_spec[column] = "first"
    if "event_day" in matched.columns:
        agg_spec["event_day"] = list
    grouped = matched.groupby(group_cols, dropna=False).agg(agg_spec).reset_index()
    grouped["query_count"] = grouped["query"].apply(len)
    grouped = grouped.sort_values(["query_count", "mobile_md5"], ascending=[False, True]).reset_index(drop=True)
    grouped["score"] = grouped["query_count"]
    grouped["query"] = grouped["query"].apply(_unique_join)
    if "event_day" in grouped.columns:
        grouped["event_day"] = grouped["event_day"].apply(_unique_join)

    detail_df = grouped[[c for c in detail_columns if c in grouped.columns]].copy()
    if "query_count" in grouped.columns and "query_count" not in detail_df.columns:
        detail_df.insert(3, "query_count", grouped["query_count"])
    detail_df.to_csv(detail_path, index=False)

    score_df = grouped[["mobile_md5", "score"]].copy()
    score_df.to_csv(score_path, index=False)

    return {
        "enabled": True,
        "result_mode": result_mode,
        "score_field": "query_count",
        "detail_rows": int(detail_df.shape[0]),
        "score_rows": int(score_df.shape[0]),
        "files": {
            "md5_score": score_path,
            "intent_match_detail": detail_path,
        },
    }


def build_query_label_result_file(output_dir, llm_info):
    """Publish the query-granularity records produced by the home inference core."""
    source_file = llm_info.get("output_file") if isinstance(llm_info, dict) else None
    if not source_file or not os.path.exists(source_file):
        raise ValueError("LLM query label output is missing: %s" % source_file)
    publish_dir = os.path.join(output_dir, "output")
    os.makedirs(publish_dir, exist_ok=True)
    label_file = os.path.join(publish_dir, "query_intent_labels_%s.json" % _today())
    shutil.copyfile(source_file, label_file)
    return {
        "enabled": True,
        "result_mode": "query_labels",
        "records": int(llm_info.get("output_records", 0)),
        "files": {"query_intent_labels": label_file},
    }


def _select_publish_files(final_result_info):
    """选择需要发布的结果文件。"""
    label_file = final_result_info.get("files", {}).get("query_intent_labels")
    return [label_file] if label_file else []


def _sanitize_summary(summary):
    """清理任务摘要文本。"""
    sanitized = dict(summary)
    sanitized.pop("search_day", None)
    sanitized.pop("localWorkDir", None)
    sanitized.pop("localOutputDir", None)
    sanitized.pop("promptPath", None)

    query_artifacts = sanitized.get("queryArtifacts")
    if isinstance(query_artifacts, dict):
        qa = dict(query_artifacts)
        for key in ("keywords_path", "files", "search_day", "event_day_cutoff"):
            qa.pop(key, None)
        sanitized["queryArtifacts"] = qa

    llm_info = sanitized.get("llm")
    if isinstance(llm_info, dict):
        llm = dict(llm_info)
        for key in ("model_path", "output_file", "promptPath", "search_day", "event_day_cutoff"):
            llm.pop(key, None)
        sanitized["llm"] = llm

    llm_recall = sanitized.get("llm_recall")
    if isinstance(llm_recall, dict):
        lr = dict(llm_recall)
        for key in ("output_file", "search_day", "event_day_cutoff"):
            lr.pop(key, None)
        sanitized["llm_recall"] = lr

    final_result = sanitized.get("final_result")
    if isinstance(final_result, dict):
        fr = dict(final_result)
        for key in ("search_day", "event_day_cutoff", "files"):
            fr.pop(key, None)
        sanitized["final_result"] = fr

    query_labels = sanitized.get("query_labels")
    if isinstance(query_labels, dict):
        labels = dict(query_labels)
        labels.pop("files", None)
        sanitized["query_labels"] = labels

    outputs = sanitized.get("outputs")
    if isinstance(outputs, list):
        cleaned_outputs = []
        for item in outputs:
            if isinstance(item, dict):
                cleaned_outputs.append({k: v for k, v in item.items() if k != "local_file"})
            else:
                cleaned_outputs.append(item)
        sanitized["outputs"] = cleaned_outputs

    return sanitized


def _upload_publish_files(local_files, output_dir, output_key, bos_config):
    """上传结果文件并返回地址。"""
    uploaded = []
    output_prefix = output_key.rstrip("/")
    for local_file in local_files:
        if not local_file or not os.path.exists(local_file):
            continue
        rel_path = os.path.relpath(local_file, output_dir).replace(os.sep, "/")
        object_key = "/".join([output_prefix, rel_path])
        url = upload_file(local_file, object_key, bos_config)
        uploaded.append({
            "local_file": local_file,
            "object_key": object_key,
            "url": url,
        })
    return uploaded


def _parse_bos_input_url(url):
    """解析 BOS 输入 URL。"""
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").strip()
    parts = [item for item in parsed.path.split("/") if item]
    if not host.endswith("bcebos.com") or len(parts) < 2:
        return None
    return host, parts[0], "/".join(parts[1:])


def _resolve_legacy_input_key(payload):
    """解析兼容旧格式的输入键。"""
    key = _expand_tokens(payload.get("inputObjectKey"), payload.get("taskID", ""))
    cfg = payload.get("input_bos_config")
    if isinstance(cfg, dict) and cfg.get("key"):
        return str(cfg["key"]).strip()
    if not cfg:
        return key
    parsed = _parse_bos_input_url(payload.get("input_url"))
    if not parsed:
        return key
    _, _, key = parsed
    return key


def _download_shared_input(payload, input_dir, bos_config):
    """下载共享输入文件。"""
    input_key = _resolve_legacy_input_key(payload)
    if input_key:
        return input_key, download_prefix(input_key, input_dir, bos_config)
    local_path = payload.get("input_local_path") or payload.get("inputLocalPath")
    if local_path:
        local_path = os.path.abspath(local_path)
        if not os.path.exists(local_path):
            raise FileNotFoundError("input local path not found: %s" % local_path)
        target = os.path.join(input_dir, os.path.basename(local_path))
        shutil.copyfile(local_path, target)
        return local_path, [target]
    input_url = (payload.get("input_url") or "").strip()
    if not input_url:
        raise ValueError("inputObjectKey or input_url is required")
    target = os.path.join(input_dir, os.path.basename(urlparse(input_url).path) or "input.json")
    with urlopen(input_url, timeout=60) as response, open(target, "wb") as output:
        shutil.copyfileobj(response, output)
    return input_url, [target]


def _load_car_records(input_dir):
    """加载汽车场景记录。"""
    records = []
    def add(item):
        """规范化并追加单条汽车记录。"""
        if not isinstance(item, dict) or not str(item.get("query") or "").strip():
            return
        item = dict(item)
        item["query"] = str(item["query"]).strip()
        item["mobile"] = item.get("mobile") or item.get("mobile_md5") or ""
        if not item.get("day") and item.get("event_day"):
            item["day"] = item["event_day"]
        records.append(item)
    for path in sorted(glob.glob(os.path.join(input_dir, "**", "*.csv"), recursive=True)):
        with open(path, "r", encoding="utf-8-sig", newline="") as file_obj:
            for row in csv.DictReader(file_obj):
                add(row)
    for path in sorted(glob.glob(os.path.join(input_dir, "**", "*.json"), recursive=True)):
        with open(path, "r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)
        if isinstance(data, dict):
            data = [data]
        for item in data if isinstance(data, list) else []:
            if isinstance(item, dict) and item.get("query"):
                add(item)
    for path in sorted(glob.glob(os.path.join(input_dir, "**", "*.txt"), recursive=True)):
        for row in _load_txt_queries(path):
            add(row)
    return records


def _run_car_pipeline(payload, task_id, prompt_id, scene, version, prompt_template, prompt_path):
    """执行汽车场景处理流程。"""
    started_at = time.time()
    runtime_root = payload.get("runtimeRoot") or os.getenv("HOME_RUNTIME_ROOT", DEFAULT_RUNTIME_ROOT)
    work_dir = os.path.join(runtime_root, task_id)
    input_dir, output_dir = os.path.join(work_dir, "input"), os.path.join(work_dir, "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    _resolve_legacy_input_key(payload)
    input_bos_config = resolve_bos_config(payload, role="input")
    output_bos_config = resolve_bos_config(payload, role="output")
    input_source, downloaded = _download_shared_input(payload, input_dir, input_bos_config)
    records = _load_car_records(input_dir)
    if not records:
        raise ValueError("car input has no query records under %s" % input_dir)
    query_path = os.path.join(output_dir, "car_queries.txt")
    _write_lines(query_path, sorted({item["query"] for item in records}))
    llm_info = run_llm_annotation(
        query_path, output_dir, payload.get("taskType") or "se", payload, prompt_id=prompt_id, prompt_path=prompt_path
    )
    predictions = {}
    if llm_info.get("output_file"):
        with open(llm_info["output_file"], "r", encoding="utf-8") as file_obj:
            predictions = {
                item.get("query", ""): item.get("prediction") or {}
                for item in json.load(file_obj) if isinstance(item, dict)
            }
    result_rows = []
    for record in records:
        row = dict(record)
        prediction = predictions.get(record["query"], {})
        row["result"] = {"购买意向": prediction.get("购买意向", ""), "判断理由": prediction.get("判断理由", "")}
        result_rows.append(row)
    output_key = _expand_tokens(payload.get("outputObjectKey") or "kit/car/{taskID}/", task_id).rstrip("/")
    publish_dir = os.path.join(output_dir, "output")
    os.makedirs(publish_dir, exist_ok=True)
    result_path = os.path.join(publish_dir, "car_result_%s.json" % _today())
    with open(result_path, "w", encoding="utf-8") as file_obj:
        json.dump(result_rows, file_obj, ensure_ascii=False, indent=2)
    result_key = "%s/output/car_result_%s.json" % (output_key, _today())
    result_url = upload_file(result_path, result_key, output_bos_config)
    done_key = "%s/_SUCCESS" % output_key
    done_url = upload_text("", done_key, output_bos_config)
    summary = {
        "taskID": task_id, "taskType": payload.get("taskType") or "se", "scene": scene,
        "promptID": prompt_id, "prompt_id": prompt_id, "version": version, "status": "success",
        "inputObjectKey": input_source, "outputObjectKey": output_key, "downloaded_files": len(downloaded),
        "records": len(result_rows), "llm": llm_info, "result_bos_prefix": output_key + "/output/",
        "result_object_key_prefix": output_key + "/output/", "done_object_key": done_key, "done_bos_url": done_url,
        "outputs": [{"object_key": result_key, "url": result_url}],
        "time_cost_sec": round(time.time() - started_at, 2)
    }
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as file_obj:
        json.dump(summary, file_obj, ensure_ascii=False, indent=2)
    summary_url = upload_file(summary_path, output_key + "/output/summary.json", output_bos_config)
    summary["summary_bos_url"] = summary_url
    summary["output_bos_urls"] = [summary_url, result_url]
    return summary


def run_home_pipeline(payload):
    """Run one task on the shared model, routing by prompt_id."""
    started_at = time.time()
    task_id = payload.get("taskID") or payload.get("task_id")
    if not task_id:
        raise ValueError("taskID is required")

    prompt_id = resolve_prompt_id(payload)
    scene = _resolve_scene(payload)
    payload["prompt_id"] = prompt_id
    payload["promptID"] = prompt_id
    payload["scene"] = scene
    version = _normalize_version(payload.get("version"))
    prompt_template = payload.get("prompt") or payload.get("promptTemplate") or payload.get("prompt_template")
    if prompt_template is not None:
        if not isinstance(prompt_template, str) or not prompt_template.strip():
            raise ValueError("prompt must be a non-empty string when provided")
        max_prompt_chars = int(os.getenv("HOME_MAX_PROMPT_CHARS", "100000"))
        if len(prompt_template) > max_prompt_chars:
            raise ValueError("prompt exceeds HOME_MAX_PROMPT_CHARS=%s" % max_prompt_chars)
        payload["prompt"] = prompt_template
    prompt_path = _resolve_prompt_path(payload, prompt_id)
    payload["runLLM"] = True
    if is_car_prompt_id(prompt_id):
        return _run_car_pipeline(payload, task_id, prompt_id, scene, version, prompt_template, prompt_path)

    task_type = (payload.get("taskType") or "se").strip()
    if task_type not in ALLOWED_TASK_TYPES:
        raise ValueError("unsupported taskType=%s, allowed=%s" % (task_type, sorted(ALLOWED_TASK_TYPES)))
    input_key = _resolve_legacy_input_key(payload)
    output_key = _expand_tokens(payload.get("outputObjectKey") or "kit/home/{taskID}/", task_id)
    if not input_key and not payload.get("input_url") and not payload.get("input_local_path"):
        raise ValueError("inputObjectKey or input_url is required")

    runtime_root = payload.get("runtimeRoot") or os.getenv("HOME_RUNTIME_ROOT", DEFAULT_RUNTIME_ROOT)
    work_dir = os.path.join(runtime_root, task_id)
    input_dir = os.path.join(work_dir, "input")
    output_dir = os.path.join(work_dir, "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    payload["runLLM"] = True

    input_bos_config = resolve_bos_config(payload, role="input")
    output_bos_config = resolve_bos_config(payload, role="output")
    input_source, downloaded = _download_shared_input(payload, input_dir, input_bos_config)

    # The service publishes LLM annotations at query granularity only.
    keywords_path = payload.get("keywordsPath") or os.getenv("HOME_KEYWORDS_PATH", DEFAULT_KEYWORDS_PATH)
    max_queries = payload.get("maxQueries")
    query_artifacts, _ = build_query_artifacts(
        input_dir=input_dir,
        output_dir=output_dir,
        task_type=task_type,
        keywords_path=keywords_path,
        max_queries=max_queries,
        run_llm=True,
    )
    llm_info = run_llm_annotation(
        query_artifacts["files"]["llm_candidate_queries"],
        output_dir,
        task_type,
        payload,
        prompt_id=prompt_id,
        prompt_path=prompt_path,
    )
    final_result_info = build_query_label_result_file(output_dir, llm_info)

    publish_files = _select_publish_files(final_result_info)
    uploaded = _upload_publish_files(publish_files, output_dir, output_key, output_bos_config)
    summary = {
        "taskID": task_id,
        "taskType": task_type,
        "scene": scene,
        "promptID": prompt_id,
        "prompt_id": prompt_id,
        "promptPath": prompt_path,
        "promptProvided": bool(prompt_template),
        "version": version,
        "status": "success",
        "inputObjectKey": input_source,
        "outputObjectKey": output_key,
        "downloaded_files": len(downloaded),
        "localWorkDir": work_dir,
        "localOutputDir": output_dir,
        "queryArtifacts": query_artifacts,
        "llm": llm_info,
        "query_labels": final_result_info,
        "outputs": uploaded,
        "time_cost_sec": round(time.time() - started_at, 2),
    }
    result_prefix = "/".join([output_key.rstrip("/"), "output"]) + "/"
    done_object_key = "/".join([output_key.rstrip("/"), "_SUCCESS"])
    done_url = upload_text("", done_object_key, output_bos_config)

    summary["result_bos_prefix"] = result_prefix
    summary["result_object_key_prefix"] = result_prefix
    summary["done_object_key"] = done_object_key
    summary["done_bos_url"] = done_url
    summary = _sanitize_summary(summary)

    summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as file_obj:
        file_obj.write(summary_text)
    summary_url = upload_text(summary_text, result_prefix + "summary.json", output_bos_config)

    output_bos_urls = [item["url"] for item in uploaded]
    output_bos_urls.append(summary_url)
    summary["summary_bos_url"] = summary_url
    summary["output_bos_urls"] = output_bos_urls
    return summary
