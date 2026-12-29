#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small BOS helpers for the home intent service.

The service works with BOS prefixes such as:
    kit/full/se_extend/home-keywords/20260723/

All functions keep object keys explicit. They do not rely on the older
`download.py` argument conventions, because this service receives a direct
inputObjectKey/outputObjectKey pair.
"""
import os
import sys

SERVICE_DIR = os.path.dirname(os.path.abspath(__file__))
DEPLOY_ROOT = os.path.abspath(os.path.join(SERVICE_DIR, ".."))
INTENT_TASK_ROOT = os.path.abspath(os.path.join(DEPLOY_ROOT, ".."))
for _path in (DEPLOY_ROOT, INTENT_TASK_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)



def _env_first(names, default=""):
    """按优先级读取第一个非空环境变量。"""
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


def resolve_bos_config(payload=None, *, require_auth=True, role="input"):
    """Resolve input or output BOS config without mixing their buckets.

    ``input_bos_config`` describes the source data. Output uploads use
    ``output_bos_config`` when provided, then service-level output settings,
    and finally the writable default bucket.
    """
    payload = payload or {}
    input_config = payload.get("input_bos_config")
    if not isinstance(input_config, dict):
        input_config = {}
    output_config = payload.get("output_bos_config")
    if not isinstance(output_config, dict):
        output_config = {}
    if role not in {"input", "output"}:
        raise ValueError("unsupported BOS config role=%s" % role)

    if role == "output":
        selected = output_config
        fallback = input_config
        config = {
            "ak": selected.get("ak")
                or payload.get("outputBosAK")
                or payload.get("bosAK")
                or payload.get("ak")
                or _env_first(["HOME_BOS_OUTPUT_AK", "HOME_BOS_AK", "bosAK", "BOS_AK"])
                or fallback.get("ak"),
            "sk": selected.get("sk")
                or payload.get("outputBosSK")
                or payload.get("bosSK")
                or payload.get("sk")
                or _env_first(["HOME_BOS_OUTPUT_SK", "HOME_BOS_SK", "bosSK", "BOS_SK"])
                or fallback.get("sk"),
            "host": selected.get("host")
                or payload.get("outputBosHost")
                or payload.get("bosHost")
                or payload.get("host")
                or _env_first(["HOME_BOS_OUTPUT_HOST", "HOME_BOS_HOST", "bosHost", "BOS_HOST"], "bj.bcebos.com")
                or fallback.get("host"),
            "bucket": selected.get("bucket")
                or payload.get("outputBosBucket")
                or payload.get("bosBucket")
                or payload.get("bucket")
                or _env_first(
                    ["HOME_BOS_OUTPUT_BUCKET", "HOME_BOS_BUCKET", "BOS_OUT_BUCKET"],
                    "acg-algo-public",
                )
                or fallback.get("bucket"),
        }
    else:
        selected = input_config
        config = {
            "ak": selected.get("ak")
                or payload.get("inputBosAK")
                or payload.get("bosAK")
                or payload.get("ak")
                or _env_first(["HOME_BOS_INPUT_AK", "HOME_BOS_AK", "bosAK", "BOS_AK"]),
            "sk": selected.get("sk")
                or payload.get("inputBosSK")
                or payload.get("bosSK")
                or payload.get("sk")
                or _env_first(["HOME_BOS_INPUT_SK", "HOME_BOS_SK", "bosSK", "BOS_SK"]),
            "host": selected.get("host")
                or payload.get("inputBosHost")
                or payload.get("bosHost")
                or payload.get("host")
                or _env_first(["HOME_BOS_INPUT_HOST", "HOME_BOS_HOST", "bosHost", "BOS_HOST"], "bj.bcebos.com"),
            "bucket": selected.get("bucket")
                or payload.get("inputBosBucket")
                or payload.get("bosBucket")
                or payload.get("bucket")
                or _env_first(
                    ["HOME_BOS_INPUT_BUCKET", "HOME_BOS_BUCKET", "BOS_IN_BUCKET"],
                    "customer-insight-dev",
                ),
        }
    if require_auth and (not config["ak"] or not config["sk"]):
        raise ValueError("missing BOS credentials: set HOME_BOS_AK/HOME_BOS_SK or bosAK/bosSK")
    return config


def make_client(config):
    """根据配置创建 BOS 客户端。"""
    try:
        from baidubce.auth.bce_credentials import BceCredentials
        from baidubce.bce_client_configuration import BceClientConfiguration
        from baidubce.services.bos.bos_client import BosClient
    except Exception as exc:
        raise ImportError("failed to import BOS SDK dependencies") from exc

    bce_config = BceClientConfiguration(
        credentials=BceCredentials(config["ak"], config["sk"]),
        endpoint=config["host"],
    )
    return BosClient(bce_config)


def normalize_key_prefix(prefix):
    """规范化 BOS 对象键前缀。"""
    return (prefix or "").strip().lstrip("/")


def list_objects(prefix, config):
    """List all objects under a BOS prefix.

    The legacy deploy helper only read the first listing page. This helper tries
    to follow pagination when the SDK exposes next_marker/is_truncated.
    """
    prefix = normalize_key_prefix(prefix)
    client = make_client(config)
    objects = []
    marker = None
    while True:
        if marker:
            response = client.list_objects(config["bucket"], prefix=prefix, marker=marker)
        else:
            response = client.list_objects(config["bucket"], prefix=prefix)
        for obj in getattr(response, "contents", []) or []:
            key = getattr(obj, "key", "")
            if key:
                objects.append(key)
        is_truncated = bool(getattr(response, "is_truncated", False) or getattr(response, "isTruncated", False))
        marker = getattr(response, "next_marker", None) or getattr(response, "nextMarker", None)
        if not is_truncated or not marker:
            break
    return objects


def download_prefix(prefix, local_dir, config):
    """Download every object under prefix into local_dir, preserving subpaths."""
    prefix = normalize_key_prefix(prefix)
    objects = list_objects(prefix, config)
    if not objects:
        raise FileNotFoundError("no BOS objects found under prefix: %s" % prefix)

    client = make_client(config)
    downloaded = []
    for key in objects:
        rel_path = os.path.relpath(key, prefix) if key.startswith(prefix) else os.path.basename(key)
        if rel_path == ".":
            rel_path = os.path.basename(key.rstrip("/"))
        local_path = os.path.join(local_dir, rel_path)
        parent = os.path.dirname(local_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        client.get_object_to_file(config["bucket"], key, local_path)
        downloaded.append(local_path)
    return downloaded


def upload_file(local_file, object_key, config):
    """Upload one local file to BOS and return its public URL."""
    object_key = normalize_key_prefix(object_key)
    client = make_client(config)
    try:
        client.put_object_from_file(config["bucket"], object_key, local_file)
    except Exception as exc:
        raise RuntimeError(
            "BOS upload failed: bucket=%s key=%s file=%s: %r"
            % (config["bucket"], object_key, local_file, exc)
        ) from exc
    return "https://%s/%s/%s" % (config["host"], config["bucket"], object_key)


def upload_text(text, object_key, config):
    """上传文本对象到 BOS。"""
    object_key = normalize_key_prefix(object_key)
    client = make_client(config)
    try:
        client.put_object_from_string(config["bucket"], object_key, text)
    except Exception as exc:
        raise RuntimeError(
            "BOS upload failed: bucket=%s key=%s: %r"
            % (config["bucket"], object_key, exc)
        ) from exc
    return "https://%s/%s/%s" % (config["host"], config["bucket"], object_key)


def upload_directory(local_dir, output_prefix, config):
    """Upload all files under local_dir to output_prefix, preserving layout."""
    output_prefix = normalize_key_prefix(output_prefix).rstrip("/")
    uploaded = []
    for root, _, files in os.walk(local_dir):
        for name in files:
            local_file = os.path.join(root, name)
            rel_path = os.path.relpath(local_file, local_dir)
            object_key = "/".join([output_prefix, rel_path.replace(os.sep, "/")])
            url = upload_file(local_file, object_key, config)
            uploaded.append({
                "local_file": local_file,
                "object_key": object_key,
                "url": url,
            })
    return uploaded
