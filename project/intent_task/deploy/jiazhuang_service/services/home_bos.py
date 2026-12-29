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
PACKAGE_ROOT = os.path.abspath(os.path.join(SERVICE_DIR, ".."))
DEPLOY_ROOT = os.path.abspath(os.path.join(PACKAGE_ROOT, ".."))
INTENT_TASK_ROOT = os.path.abspath(os.path.join(DEPLOY_ROOT, ".."))
for _path in (PACKAGE_ROOT, DEPLOY_ROOT, INTENT_TASK_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)



def _env_first(names, default=""):
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


def resolve_bos_config(payload=None, *, require_auth=True):
    """Resolve BOS config from request fields and environment variables."""
    payload = payload or {}
    config = {
        "ak": payload.get("bosAK") or payload.get("ak") or _env_first(["HOME_BOS_AK", "bosAK", "BOS_AK"]),
        "sk": payload.get("bosSK") or payload.get("sk") or _env_first(["HOME_BOS_SK", "bosSK", "BOS_SK"]),
        "host": payload.get("bosHost") or payload.get("host") or _env_first(["HOME_BOS_HOST", "bosHost", "BOS_HOST"], "bj.bcebos.com"),
        "bucket": payload.get("bosBucket") or payload.get("bucket") or _env_first(["HOME_BOS_BUCKET", "bosBucket", "BOS_BUCKET"], "customer-insight-dev"),
    }
    if require_auth and (not config["ak"] or not config["sk"]):
        raise ValueError("missing BOS credentials: set HOME_BOS_AK/HOME_BOS_SK or bosAK/bosSK")
    return config


def make_client(config):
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
    client.put_object_from_file(config["bucket"], object_key, local_file)
    return "https://%s/%s/%s" % (config["host"], config["bucket"], object_key)


def upload_text(text, object_key, config):
    object_key = normalize_key_prefix(object_key)
    client = make_client(config)
    client.put_object_from_string(config["bucket"], object_key, text)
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
