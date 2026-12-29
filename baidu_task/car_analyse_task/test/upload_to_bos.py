#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
上传本地文件到 BOS
支持直接指定 HTTPS 格式的 BOS 链接
"""
import os
import json
import argparse
from bos_manager import BosManager

# BOS 配置
BOS_AK = os.getenv("BCE_ACCESS_KEY_ID", "REDACTED")
BOS_SK = os.getenv("BCE_SECRET_ACCESS_KEY", "REDACTED")
BOS_HOST = os.getenv("BCE_BOS_ENDPOINT", "bj.bcebos.com")


def parse_bos_url(bos_url: str) -> tuple:
    """
    解析 BOS URL，支持两种格式：
    
    1. HTTPS 格式: https://bj.bcebos.com/acg-algo/user/tangxin/tmp/pos.json
       返回: ("bj.bcebos.com", "acg-algo", "user/tangxin/tmp", "pos.json")
    
    2. 简化格式: bos://bucket/path/to/file.json
       返回: (None, "bucket", "path/to", "file.json")
    
    返回: (host, bucket, obj_prefix, obj_name)
    """
    # 去掉前后空格
    bos_url = bos_url.strip()
    
    # 去掉查询参数（如 ?authorization=...）
    if "?" in bos_url:
        bos_url = bos_url.split("?")[0]
    
    # 格式1: HTTPS 链接
    if bos_url.startswith("https://") or bos_url.startswith("http://"):
        path = bos_url.split("://", 1)[1]
        parts = path.split("/", 1)
        if len(parts) != 2:
            raise ValueError(f"无效的 BOS 路径格式: {bos_url}")
        
        host = parts[0]
        remainder = parts[1]
        
        bucket_key_parts = remainder.split("/", 1)
        if len(bucket_key_parts) != 2:
            raise ValueError(f"无效的 BOS 路径格式: {bos_url}")
        
        bucket = bucket_key_parts[0]
        key = bucket_key_parts[1]
        
    # 格式2: bos:// 简化格式
    elif bos_url.startswith("bos://"):
        host = None
        path = bos_url[6:]
        parts = path.split("/", 1)
        if len(parts) != 2:
            raise ValueError(f"无效的 BOS 路径格式: {bos_url}")
        
        bucket = parts[0]
        key = parts[1]
    else:
        raise ValueError(f"无效的 BOS 路径格式: {bos_url}，应以 https:// 或 bos:// 开头")
    
    obj_prefix = os.path.dirname(key)
    obj_name = os.path.basename(key)
    
    return host, bucket, obj_prefix, obj_name


def upload_file(local_path: str, bos_url: str):
    """
    上传本地 JSON 文件到 BOS
    
    参数:
        local_path: 本地文件路径
        bos_url: BOS 目标路径，如 https://bj.bcebos.com/acg-algo/user/tangxin/tmp/pos.json
    """
    if not os.path.exists(local_path):
        raise FileNotFoundError(f"文件不存在: {local_path}")
    
    if not BOS_AK or not BOS_SK or BOS_SK == "在此填写你的SK":
        raise ValueError("请设置 BOS_SK 凭证")
    
    # 解析 BOS URL
    host, bucket, obj_prefix, obj_name = parse_bos_url(bos_url)
    actual_host = host if host else BOS_HOST
    
    # 读取本地文件
    with open(local_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # 上传到 BOS
    bos_manager = BosManager(BOS_AK, BOS_SK, actual_host, bucket, obj_prefix)
    ret_code, msg = bos_manager.put_data(obj_name, data)
    
    if ret_code != 0:
        raise RuntimeError(f"上传失败: {msg}")
    
    # 构建完整 BOS 链接
    full_key = os.path.join(obj_prefix, obj_name) if obj_prefix else obj_name
    output_url = f"https://{actual_host}/{bucket}/{full_key}"
    
    print(f"✅ 上传成功!")
    print(f"   本地文件: {local_path}")
    print(f"   BOS 链接: {output_url}")
    return output_url


def main():
    parser = argparse.ArgumentParser(description="上传本地文件到 BOS")
    parser.add_argument("--local", required=True, help="本地文件路径")
    parser.add_argument("--bos-url", required=True, help="BOS 目标路径，如 https://bj.bcebos.com/bucket/path/file.json")
    args = parser.parse_args()
    
    upload_file(args.local, args.bos_url)


if __name__ == "__main__":
    main()