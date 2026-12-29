#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Client for services.home_service.

This file is self-contained. It inlines the HTTP request helper style from
car_intent_client_v2.py, but builds the home service payload and polls the
home service endpoints.

Usage:
    python home_client.py --task-id xxx --input-object-key ... --output-object-key ...

It submits the task, polls until completion and prints the result BOS urls.
Result files are not downloaded locally; consume them from BOS directly.
"""
import argparse
import json
import os
import sys
import time

SERVICE_DIR = os.path.dirname(os.path.abspath(__file__))
DEPLOY_ROOT = os.path.abspath(os.path.join(SERVICE_DIR, ".."))
INTENT_TASK_ROOT = os.path.abspath(os.path.join(DEPLOY_ROOT, ".."))
for _path in (INTENT_TASK_ROOT, DEPLOY_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import requests

HEADERS = {"Content-Type": "application/json"}
HOME_SERVICE_URL = os.getenv("HOME_SERVICE_URL", "http://gajl-sys-rpm124alh2md.gajl:8002")
DEFAULT_BOS_AK = os.getenv("HOME_BOS_AK") or os.getenv("bosAK") or os.getenv("BOS_AK") or "REDACTED"
DEFAULT_BOS_SK = os.getenv("HOME_BOS_SK") or os.getenv("bosSK") or os.getenv("BOS_SK") or "REDACTED"


def send_request(log_id, url, body, headers, auth=None, method='POST'):
    """Send http request with a small retry loop."""
    err_msg = ""
    for retry in range(3):
        try:
            data = json.dumps(body)
            response = requests.request(method, url, data=data, headers=headers, auth=auth)
            results = json.loads(response.text)
            return 0, results, ""
        except Exception as exc:
            err_msg = str(exc)
            time.sleep(1 + retry)
    return -1, None, err_msg


def _request_json(url, body=None, method="POST"):
    ret, result, err_msg = send_request("home_intent", url, body or {}, HEADERS, method=method)
    if ret != 0:
        raise RuntimeError("request failed: %s, url=%s" % (err_msg, url))
    return result


def submit_task(base_url, payload):
    return _request_json(base_url.rstrip("/") + "/async_submit", payload, method="POST")


def get_task(base_url, task_id):
    return _request_json(base_url.rstrip("/") + "/get/" + task_id, method="GET")


class HomeIntentClassifyManagger(object):
    """Car-client style manager for the home intent service."""

    def __init__(self, gateway_url=None, interval=30, max_retrys=240):
        self.GATEWAY_URL = gateway_url or HOME_SERVICE_URL
        self.interval = interval
        self.max_retrys = max_retrys

    def run_pipeline(
        self,
        log_id,
        scene="jiazhuang",
        input_object_key=None,
        output_object_key=None,
        task_type="se",
        prompt_id="jiazhuang_v1",
        **kwargs
    ):
        task_id = log_id
        output_key = output_object_key or "kit/home/%s/" % task_id
        payload = {
            "taskID": task_id,
            "taskType": task_type,
            "scene": scene,
            "prompt_id": prompt_id,
            "inputObjectKey": input_object_key,
            "outputObjectKey": output_key,
        }
        for key, value in kwargs.items():
            if value is not None:
                payload[key] = value
        return run_pipeline(
            self.GATEWAY_URL,
            payload,
            interval=self.interval,
            max_retries=self.max_retrys,
        )


IntentClassifyManagger = HomeIntentClassifyManagger


def run_pipeline(base_url, payload, interval=30, max_retries=240):
    """Submit task, poll until done and return the result BOS urls."""
    try:
        submit = submit_task(base_url, payload)
    except Exception as exc:
        return -1, str(exc)

    if not submit.get("ok", True):
        return -2, submit.get("message") or submit.get("error") or "task submit failed"

    task_id = submit["task_id"]

    for retry in range(max_retries):
        try:
            resp = get_task(base_url, task_id)
        except Exception as exc:
            if retry == max_retries - 1:
                return -3, str(exc)
            time.sleep(interval)
            continue

        status = resp.get("status")
        if status == "done":
            bos_urls = resp.get("output_bos_urls", [])
            if not bos_urls:
                return -4, "output_bos_urls is empty"

            result_bos_urls = [
                url for url in bos_urls
                if "summary" not in os.path.basename(url.split("?")[0]).lower()
                and "_success" not in os.path.basename(url.split("?")[0]).lower()
            ]
            return {"output_bos_urls": result_bos_urls}

        if status in ("failed", "canceled"):
            return -3, resp.get("error") or resp.get("message", "task %s" % status)

        time.sleep(interval)

    return -3, "task polling timeout: %s" % task_id


def main():
    parser = argparse.ArgumentParser(description="Submit a home intent deploy service task.")
    parser.add_argument("--url", default=HOME_SERVICE_URL, help="Home service base URL")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--task-type", default="se")
    parser.add_argument("--input-object-key", required=True)
    parser.add_argument("--output-object-key", required=True)
    parser.add_argument("--scene", default="jiazhuang", help="Scene name; the backend maps it to promptID and its SQLite cache")
    parser.add_argument("--prompt-id", default="jiazhuang_v1", help="Prompt route; empty means the legacy car prompt")
    parser.add_argument("--bos-ak", default=DEFAULT_BOS_AK)
    parser.add_argument("--bos-sk", default=DEFAULT_BOS_SK)
    parser.add_argument("--bos-bucket", default=None)
    parser.add_argument("--bos-host", default=None)
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()

    payload = {
        "taskID": args.task_id,
        "taskType": args.task_type,
        "scene": args.scene,
        "prompt_id": args.prompt_id,
        "inputObjectKey": args.input_object_key,
        "outputObjectKey": args.output_object_key,
    }
    if args.bos_ak:
        payload["bosAK"] = args.bos_ak
    if args.bos_sk:
        payload["bosSK"] = args.bos_sk
    if args.bos_bucket:
        payload["bosBucket"] = args.bos_bucket
    if args.bos_host:
        payload["bosHost"] = args.bos_host

    result = run_pipeline(args.url, payload, interval=args.interval)
    print(result)


if __name__ == "__main__":
    main()
