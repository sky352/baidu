#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone client for the home intent deploy service.

This file does not depend on car_intent_client_v2.py.
It only needs `requests` and can be copied to another machine as a single file.

Typical usage:
    python3.9 home_client_standalone.py \
        --url http://HOME_SERVICE_HOST:8092 \
        --task-id demo_home_task \
        --task-type se \
        --input-object-key 'kit/full/se_extend/home-keywords/20260723/' \
        --output-object-key 'kit/home/{taskID}' \
        --bos-ak xxx \
        --bos-sk xxx \
        --bos-bucket customer-insight-dev \
        --bos-host bj.bcebos.com
"""

import argparse
import json
import time
from typing import Any, Dict, Optional

import requests

DEFAULT_INTERVAL = 30
DEFAULT_MAX_RETRIES = 240
DEFAULT_TASK_TYPE = "se"
DEFAULT_VERSION = "c"
ALLOWED_TASK_TYPES = {"se", "map_se", "map_poi", "feed"}
ALLOWED_VERSIONS = {"a", "c"}
DONE_STATES = {"done", "failed", "canceled"}


def _request_json(url: str, method: str = "GET", body: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    body = body or {}
    if method.upper() == "GET":
        resp = requests.get(url, timeout=timeout)
    else:
        resp = requests.request(method.upper(), url, json=body, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise RuntimeError("unexpected response type: %r" % (type(data),))
    return data


def submit_task(base_url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return _request_json(base_url.rstrip("/") + "/async_submit", method="POST", body=payload)


def get_task(base_url: str, task_id: str) -> Dict[str, Any]:
    return _request_json(base_url.rstrip("/") + "/get/" + task_id, method="GET")


def run_pipeline(base_url: str, payload: Dict[str, Any], interval: int = DEFAULT_INTERVAL, max_retries: int = DEFAULT_MAX_RETRIES) -> Dict[str, Any]:
    submit = submit_task(base_url, payload)
    task_id = submit["task_id"]
    for _ in range(max_retries):
        status = get_task(base_url, task_id)
        if status.get("status") in DONE_STATES:
            return status
        time.sleep(interval)
    raise TimeoutError("task polling timeout: %s" % task_id)


def build_payload(args: argparse.Namespace) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "taskID": args.task_id,
        "taskType": args.task_type,
        "inputObjectKey": args.input_object_key,
        "outputObjectKey": args.output_object_key,
    }
    payload["version"] = args.version
    if args.max_queries is not None:
        payload["maxQueries"] = args.max_queries
    if args.keywords_path:
        payload["keywordsPath"] = args.keywords_path
    if args.model_path:
        payload["modelPath"] = args.model_path
    if args.llm_batch_size is not None:
        payload["llmBatchSize"] = args.llm_batch_size
    if args.max_tokens is not None:
        payload["maxTokens"] = args.max_tokens
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if args.top_p is not None:
        payload["topP"] = args.top_p
    if args.tp_size is not None:
        payload["tpSize"] = args.tp_size
    if args.runtime_root:
        payload["runtimeRoot"] = args.runtime_root
    if args.bos_ak:
        payload["bosAK"] = args.bos_ak
    if args.bos_sk:
        payload["bosSK"] = args.bos_sk
    if args.bos_bucket:
        payload["bosBucket"] = args.bos_bucket
    if args.bos_host:
        payload["bosHost"] = args.bos_host
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit a home intent deploy service task.")
    parser.add_argument("--url", required=True, help="Home service base URL, for example: http://10.x.x.x:8092")
    parser.add_argument("--task-id", required=True, help="Task identifier")
    parser.add_argument("--task-type", default=DEFAULT_TASK_TYPE, choices=sorted(ALLOWED_TASK_TYPES), help="Task type")
    parser.add_argument("--input-object-key", required=True, help="BOS input prefix")
    parser.add_argument("--output-object-key", required=True, help="BOS output prefix")
    parser.add_argument("--version", default=DEFAULT_VERSION, choices=sorted(ALLOWED_VERSIONS), help="Result version tag")
    parser.add_argument("--max-queries", type=int, default=None, help="Limit excluded queries sent to LLM")
    parser.add_argument("--keywords-path", default=None, help="Keyword file path override")
    parser.add_argument("--model-path", default=None, help="LLM model path override")
    parser.add_argument("--llm-batch-size", type=int, default=None, help="LLM batch size")
    parser.add_argument("--max-tokens", type=int, default=None, help="LLM generation max tokens")
    parser.add_argument("--temperature", type=float, default=None, help="LLM sampling temperature")
    parser.add_argument("--top-p", type=float, default=None, help="LLM sampling top_p")
    parser.add_argument("--tp-size", type=int, default=None, help="LLM tensor parallel size")
    parser.add_argument("--runtime-root", default=None, help="Runtime output root")
    parser.add_argument("--bos-ak", default=None, help="BOS access key override")
    parser.add_argument("--bos-sk", default=None, help="BOS secret key override")
    parser.add_argument("--bos-bucket", default=None, help="BOS bucket override")
    parser.add_argument("--bos-host", default=None, help="BOS host override")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL, help="Polling interval seconds")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES, help="Polling retries")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_payload(args)
    result = run_pipeline(args.url, payload, interval=args.interval, max_retries=args.max_retries)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
