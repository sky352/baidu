#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Home client with the same calling style as car_intent_client_v2.py.

The caller only needs to provide:
    run_pipeline(log_id, scene, url, input_bos_config=None)

This client always sends prompt_id=jiazhuang_v1 and uses the unified gateway.
"""
import argparse
import json
import os
import ssl
import time
import urllib.request
from urllib.parse import urlparse

import requests


# 统一网关入口：汽车与家装共用同一批常驻实例（GPU4/GPU5）。
# 8091 -> 后端 8092(GPU4)，8090 -> 后端 18191(GPU5)，两者等价、可任选其一。
# 注意：不要再用 8002，那条链路指向已停用的旧 8096 家装服务。
GATEWAY_URL = os.getenv(
    "GATEWAY_URL",
    "http://gajl-sys-rpm124alh2md.gajl:8091",
)
HOME_PROMPT_ID = "jiazhuang_v1"


def send_request(log_id, url, body, headers, method="POST"):
    """Send one JSON request with the same retry behavior as the car client."""
    error_message = ""
    for retry in range(3):
        try:
            response = requests.request(
                method,
                url,
                json=body,
                headers=headers,
                timeout=30,
            )
            response.raise_for_status()
            return 0, response.json(), ""
        except Exception as exc:
            error_message = str(exc)
            time.sleep(1 + retry)
    return -1, None, error_message


def download_url(log_id, url, save_dir):
    """Download the result JSON returned by BOS."""
    os.makedirs(save_dir, exist_ok=True)
    filename = os.path.basename(url.split("?", 1)[0]) or "%s.json" % log_id
    local_path = os.path.join(save_dir, filename)
    context = ssl._create_unverified_context()
    for retry in range(3):
        try:
            if not os.path.exists(local_path):
                with urllib.request.urlopen(
                    url,
                    timeout=30,
                    context=context,
                ) as response, open(local_path, "wb") as output:
                    output.write(response.read())
            return local_path, "success"
        except Exception as exc:
            if retry == 2:
                return local_path, str(exc)
            time.sleep(1 + retry)
    return local_path, "download failed"


def _input_bos_config(url, config):
    """Add the BOS key from a path-style URL when it was omitted."""
    result = dict(config or {})
    if result.get("key") or not url:
        return result
    parts = [part for part in urlparse(url).path.split("/") if part]
    if len(parts) >= 2:
        result["key"] = "/".join(parts[1:])
    elif parts:
        result["key"] = parts[0]
    return result


class IntentClassifyManagger(object):
    """Car-client-compatible manager for home intent requests."""

    def __init__(self):
        self.GATEWAY_URL = GATEWAY_URL
        self.save_dir = "tmp"
        self.max_retrys = 20
        self.interval = 30

    def run_pipeline(self, log_id, scene, url, input_bos_config=None):
        """Submit a home task and return the parsed home result list."""
        task_dir = os.path.join(self.save_dir, log_id)
        os.makedirs(task_dir, exist_ok=True)
        headers = {"Content-Type": "application/json"}
        payload = {
            "industry": scene,
            "scene": "jiazhuang",
            "prompt_id": HOME_PROMPT_ID,
        }

        if input_bos_config:
            payload["input_bos_config"] = _input_bos_config(
                url,
                input_bos_config,
            )
        else:
            payload["input_url"] = url

        submit_url = self.GATEWAY_URL.rstrip("/") + "/async_submit"
        code, response, error_message = send_request(
            log_id,
            submit_url,
            payload,
            headers,
        )
        if code != 0:
            return -1, error_message
        if not response.get("ok", True):
            return -2, response.get("message") or "task submit failed"

        task_id = response.get("task_id") or response.get("taskID")
        if not task_id:
            return -2, "task submit did not return task_id"

        poll_url = self.GATEWAY_URL.rstrip("/") + "/get/" + task_id
        result = None
        for retry in range(self.max_retrys):
            try:
                poll_response = requests.get(poll_url, timeout=30)
                poll_response.raise_for_status()
                result = poll_response.json()
                status = result.get("status")
                if status == "done":
                    break
                if status in ("failed", "canceled"):
                    return -3, result.get("error") or str(result)
            except Exception as exc:
                if retry == self.max_retrys - 1:
                    return -3, str(exc)
            time.sleep(self.interval)
        else:
            return -3, "task polling timeout: %s" % task_id

        bos_urls = result.get("output_bos_urls", [])
        result_urls = [
            item
            for item in bos_urls
            if "summary" not in os.path.basename(item).lower()
            and "_success" not in os.path.basename(item).lower()
        ]
        if not result_urls:
            return -4, "home result URL is empty: %s" % bos_urls

        local_file, message = download_url(
            log_id,
            result_urls[0],
            task_dir,
        )
        if not local_file or not os.path.exists(local_file):
            return -4, message

        with open(local_file, "r", encoding="utf-8") as file_obj:
            return json.load(file_obj)


def test_service():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["url", "bos"], default="url")
    parser.add_argument("--input", required=True, help="输入文件 URL 或 BOS 路径")
    parser.add_argument("--ak", default=None, help="BOS AK")
    parser.add_argument("--sk", default=None, help="BOS SK")
    parser.add_argument("--bucket", default="customer-insight-dev")
    parser.add_argument("--host", default="bj.bcebos.com")
    parser.add_argument("--key", default=None, help="BOS key")
    parser.add_argument("--gateway-url", default=GATEWAY_URL)
    args = parser.parse_args()

    manager = IntentClassifyManagger()
    manager.GATEWAY_URL = args.gateway_url
    bos_config = None
    if args.mode == "bos":
        bos_config = {
            "host": args.host,
            "bucket": args.bucket,
        }
        if args.ak:
            bos_config["ak"] = args.ak
        if args.sk:
            bos_config["sk"] = args.sk
        if args.key:
            bos_config["key"] = args.key

    result = manager.run_pipeline(
        "jiazhuang_test",
        "jiazhuang",
        args.input,
        input_bos_config=bos_config,
    )
    print(result)


if __name__ == "__main__":
    test_service()
