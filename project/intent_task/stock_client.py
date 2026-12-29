#!/usr/bin/env python
# -*- coding: utf-8 -*-
import requests
from typing import List, Dict, Any, Optional

def stock_infer(
    base_url: str,
    queries: List[str],
    use_query_type: bool = False,
    dedup: bool = True,
    max_seq_len: int = 64,
    batch_size: int = 256,
    api_key: str = "",
) -> Dict[str, Any]:
    """走 /infer：直接传 query list 拿结果（小批量）"""
    url = base_url.rstrip("/") + "/infer"
    payload = {
        "data": [{"query": q, "query_type": "UNKNOWN"} for q in queries],
        "use_query_type": use_query_type,
        "dedup": dedup,
        "max_seq_len": max_seq_len,
        "batch_size": batch_size,
    }
    headers = {"X-API-Key": api_key} if api_key else {}
    r = requests.post(url, json=payload, headers=headers, timeout=60)
    r.raise_for_status()
    return r.json()


def stock_infer_file(
    base_url: str,
    input_path_in_container: str,              # 容器内输入文件路径（必须在 ALLOWED_BASE_DIR 下）
    output_path_in_container: Optional[str] = None,
    use_query_type: bool = False,
    dedup: bool = True,
    max_seq_len: int = 64,
    batch_size: int = 1024,
    default_query_type_for_txt: str = "UNKNOWN",
    api_key: str = "",
) -> Dict[str, Any]:
    """走 /infer_file：容器内文件批处理、落盘（大文件）"""
    url = base_url.rstrip("/") + "/infer_file"
    payload: Dict[str, Any] = {
        "input_path": input_path_in_container,
        "output_path": output_path_in_container,
        "use_query_type": use_query_type,
        "dedup": dedup,
        "max_seq_len": max_seq_len,
        "batch_size": batch_size,
        "default_query_type_for_txt": default_query_type_for_txt,
    }
    payload = {k: v for k, v in payload.items() if v is not None}

    headers = {"X-API-Key": api_key} if api_key else {}
    r = requests.post(url, json=payload, headers=headers, timeout=600)
    r.raise_for_status()
    return r.json()

