#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
汽车购买意向分析脚本 - BOS 版本
输入：BOS 文件路径（支持品牌分组格式或打平的 query 列表格式）
输出：BOS 文件路径（每条记录增加 result 字段）
"""
import json
import argparse
import time
import os
from typing import List, Dict, Any
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import numpy as np

# 导入 BosManager
from bos_manager import BosManager


# ===========================
# BOS 配置（请填写你的凭证，或通过环境变量设置）
# ===========================
BOS_AK = os.getenv("BCE_ACCESS_KEY_ID", "REDACTED")  # 填写你的 Access Key
BOS_SK = os.getenv("BCE_SECRET_ACCESS_KEY", "REDACTED")           # ⬅️ 填写你的 Secret Key
BOS_HOST = os.getenv("BCE_BOS_ENDPOINT", "bj.bcebos.com")              # BOS 服务端点


# ===========================
# BOS 工具函数
# ===========================
def parse_bos_path(bos_path: str) -> tuple:
    """
    解析 BOS 路径，支持两种格式：
    
    1. HTTPS 格式（标准 BOS 链接）:
       https://bj.bcebos.com/acg-algo/user/tangxin/tmp/file.json?authorization=...
       返回: ("bj.bcebos.com", "acg-algo", "user/tangxin/tmp", "file.json")
    
    2. 简化格式:
       bos://bucket/path/to/file.json
       返回: (None, "bucket", "path/to", "file.json")
    
    返回: (host, bucket, obj_prefix, obj_name)
    """
    # 去掉前后空格
    bos_path = bos_path.strip()
    
    # 去掉查询参数（如 ?authorization=...）
    if "?" in bos_path:
        bos_path = bos_path.split("?")[0]
    
    # 格式1: HTTPS 链接
    if bos_path.startswith("https://") or bos_path.startswith("http://"):
        # 去掉协议头
        path = bos_path.split("://", 1)[1]
        
        # 分离 host 和路径
        parts = path.split("/", 1)
        if len(parts) != 2:
            raise ValueError(f"无效的 BOS 路径格式: {bos_path}")
        
        host = parts[0]  # 如 bj.bcebos.com
        remainder = parts[1]  # 如 acg-algo/user/tangxin/tmp/file.json
        
        # 分离 bucket 和 key
        bucket_key_parts = remainder.split("/", 1)
        if len(bucket_key_parts) != 2:
            raise ValueError(f"无效的 BOS 路径格式: {bos_path}")
        
        bucket = bucket_key_parts[0]
        key = bucket_key_parts[1]
        
    # 格式2: bos:// 简化格式
    elif bos_path.startswith("bos://"):
        host = None  # 使用默认 host
        path = bos_path[6:]  # 去掉 bos://
        parts = path.split("/", 1)
        if len(parts) != 2:
            raise ValueError(f"无效的 BOS 路径格式: {bos_path}")
        
        bucket = parts[0]
        key = parts[1]
    else:
        raise ValueError(f"无效的 BOS 路径格式: {bos_path}，应以 https:// 或 bos:// 开头")
    
    # 分离 obj_prefix 和 obj_name
    obj_prefix = os.path.dirname(key)
    obj_name = os.path.basename(key)
    
    return host, bucket, obj_prefix, obj_name


def get_bos_manager(bos_path: str) -> tuple:
    """
    根据 BOS 路径创建 BosManager 实例
    返回: (BosManager实例, obj_name)
    """
    if not BOS_AK or not BOS_SK:
        raise ValueError("请设置环境变量 BCE_ACCESS_KEY_ID 和 BCE_SECRET_ACCESS_KEY")
    
    host, bucket, obj_prefix, obj_name = parse_bos_path(bos_path)
    # 如果链接中包含 host 则使用，否则使用默认配置
    actual_host = host if host else BOS_HOST
    bos_manager = BosManager(BOS_AK, BOS_SK, actual_host, bucket, obj_prefix)
    return bos_manager, obj_name


def derive_output_bos_path(input_bos_path: str, prefix: str = "output_") -> str:
    """
    生成输出 BOS 路径，在文件名前加 output_ 前缀
    输入: bos://bucket/path/to/file.json
    输出: bos://bucket/path/to/output_file.json
    """
    host, bucket, obj_prefix, obj_name = parse_bos_path(input_bos_path)
    
    # 在文件名前加 output_ 前缀
    out_name = prefix + obj_name
    out_key = os.path.join(obj_prefix, out_name) if obj_prefix else out_name
    
    # 使用与输入相同的格式
    actual_host = host if host else BOS_HOST
    return f"https://{actual_host}/{bucket}/{out_key}"


# ===========================
# 数据加载函数
# ===========================
def load_input_data(data: Any) -> List[Dict[str, Any]]:
    """
    加载输入数据，支持两种格式：
    1. 品牌分组格式: {"品牌": [{mobile, query, ...}, ...], ...}
    2. 打平格式: [{mobile, query, ...}, ...]
    
    参数:
        data: 已解析的 JSON 数据（dict 或 list）
    """
    records = []
    
    # 格式1: 品牌分组 dict
    if isinstance(data, dict):
        for brand, items in data.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                q = (it.get("query") or "").strip()
                if not q:
                    continue
                record = {
                    "brand": str(brand),
                    "query": q,
                    "mobile": it.get("mobile", ""),
                    "day": it.get("day", ""),
                    "_original": it  # 保留原始数据
                }
                records.append(record)
    
    # 格式2: 打平的 list
    elif isinstance(data, list):
        for it in data:
            if not isinstance(it, dict):
                continue
            q = (it.get("query") or "").strip()
            if not q:
                continue
            record = {
                "brand": (it.get("brand") or "").strip(),
                "query": q,
                "mobile": it.get("mobile", ""),
                "day": it.get("day", ""),
                "_original": it  # 保留原始数据
            }
            records.append(record)
    else:
        raise ValueError("不支持的 JSON 结构（需要 dict 或 list）")
    
    return records


# ===========================
# Prompt 构建
# ===========================
def build_prompt(query: str) -> str:
    query = (query or "").strip()
    user_query_block = f"查询1：{query}"

    prompt = f"""
你是一名汽车营销场景下的用户意向识别专家。
请根据用户搜索 query 的含义，将每条 query 判定为以下四类之一：
分类说明：
1. 已购车人群
    *明确体现车辆已在使用中（如"我的车""用着""开了一段时间"）
    *涉及车辆设置、功能操作（询问车辆支不支持具体功能的算中购买意向）、系统使用、账号登录
    *涉及故障、异响、报警、维修、保养、保险、事故
    *涉及随车物品或车内工具的位置、使用或缺失问题，例如：
    *三角警示牌 / 充电枪 / 随车工具 / 备胎 / 补胎液 / 车内急救包位置
    *体现真实用车体验、吐槽、评价

2. 高购买意向
    * 明确处于购车决策阶段
    * 关注价格（包括二手车）、落地价、优惠、是否值得买
    * 或出现车型/品牌之间的明确决策型直接对比（如"哪个好""怎么选"）、问区别的算中意向

3. 中购买意向
    * 有明确车型兴趣、关注车辆的具体图片、但仍在评估阶段
    * 关注参数、配置、档次、版本差异、续航、电池选择，功能形态（如车机、座舱、智能系统）等但未体现实际使用行为
    * 未直接询问价格或最终购买决策

4. 低购买意向
    * 泛品牌认知、内容浏览、图片/视频、新闻、股票、市值等
    * 无明显购车或决策信号
    * 不适合外呼

输入
用户搜索 query：{ user_query_block }

输出格式（仅输出 JSON，不要附加说明）
{{
"购买意向": "已购车 / 高购买意向 / 中购买意向 / 低购买意向",
"判断理由": "简述触发判断的关键语义，不超过15个字",
}}
"""
    return prompt


# ===========================
# JSON 解析
# ===========================
def parse_model_json(text: str) -> dict:
    """解析模型输出为 JSON"""
    if not text:
        return {}

    cleaned = text.strip()

    # 去掉 ``` 包裹
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    # 1) 直接解析
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 2) json_repair
    try:
        from json_repair import repair_json
        repaired = repair_json(cleaned, return_objects=False)
        return json.loads(repaired)
    except Exception:
        pass

    # 3) 抽取 {...} 候选
    candidates = []
    depth = 0
    start_idx = None
    for i, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    candidates.append(cleaned[start_idx:i + 1])
                    start_idx = None

    if not candidates:
        return {}

    last_valid = None
    for cand in candidates:
        try:
            last_valid = json.loads(cand)
            continue
        except Exception:
            pass

        try:
            from json_repair import repair_json
            repaired = repair_json(cand, return_objects=False)
            last_valid = json.loads(repaired)
        except Exception:
            continue

    return last_valid or {}


# ===========================
# 推理函数
# ===========================
def run_inference(
    records: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
) -> List[Dict[str, Any]]:
    """
    执行推理，为每条记录添加 result 字段
    """
    num_samples = len(records)
    print(f"共 {num_samples} 条记录，batch={batch_size}")
    print(f"加载模型：{model_path}")

    # 模型加载
    t_load0 = time.time()
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=tensor_parallel_size,
    )
    t_load1 = time.time()
    print(f"模型加载耗时：{t_load1 - t_load0:.2f}s")

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    results: List[Dict[str, Any]] = []
    total_infer_time = 0.0

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = records[start_idx:end_idx]
        prompts = [build_prompt(x["query"]) for x in batch]

        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()

        batch_time = t1 - t0
        total_infer_time += batch_time
        qps = len(batch) / batch_time if batch_time > 0 else 0.0

        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            parsed = parse_model_json(raw)
            if isinstance(parsed, list):
                parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}

            # 构建输出：保留原始数据 + 添加 result 字段
            original = batch[i].get("_original", {})
            result_item = dict(original)  # 复制原始数据
            result_item["result"] = {
                "购买意向": parsed.get("购买意向", parsed.get("新车购买意向", "")),
                "判断理由": parsed.get("判断理由", ""),
            }
            results.append(result_item)

        print(f"[进度] {end_idx}/{num_samples} | batch={len(batch)} | {batch_time:.2f}s | QPS={qps:.2f}")

    print(f"\n推理完成，总耗时：{total_infer_time:.2f}s")
    return results


# ===========================
# 主函数
# ===========================
def parse_args():
    parser = argparse.ArgumentParser(description="汽车购买意向分析脚本 - BOS 版本")
    parser.add_argument("--input", required=True, nargs='+', help="输入 BOS 路径，支持多个，如 bos://bucket/path/to/input1.json bos://bucket/path/to/input2.json")
    parser.add_argument("--model-path", required=True, help="模型路径")
    parser.add_argument("--batch-size", type=int, default=512, help="批处理大小")
    parser.add_argument("--max-tokens", type=int, default=128, help="最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.0, help="采样温度")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p 采样")
    parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size")
    return parser.parse_args()


def process_single_file(
    input_bos_path: str,
    llm: LLM,
    sampling_params: SamplingParams,
    batch_size: int,
) -> str:
    """
    处理单个 BOS 文件
    返回输出 BOS 路径
    """
    output_bos_path = derive_output_bos_path(input_bos_path)
    
    print("-" * 60)
    print(f"输入: {input_bos_path}")
    print(f"输出: {output_bos_path}")
    
    # 1. 下载输入数据
    bos_in, obj_name_in = get_bos_manager(input_bos_path)
    ret_code, msg, data = bos_in.get_data(obj_name_in)
    if ret_code != 0:
        print(f"[ERROR] 下载失败: {msg}")
        return None
    
    # 2. 加载数据
    records = load_input_data(data)
    print(f"记录数: {len(records)}")
    
    if not records:
        print("[WARN] 无有效记录，跳过")
        return None
    
    # 3. 执行推理
    num_samples = len(records)
    results: List[Dict[str, Any]] = []
    total_infer_time = 0.0
    
    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = records[start_idx:end_idx]
        prompts = [build_prompt(x["query"]) for x in batch]
        
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()
        
        batch_time = t1 - t0
        total_infer_time += batch_time
        qps = len(batch) / batch_time if batch_time > 0 else 0.0
        
        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            parsed = parse_model_json(raw)
            if isinstance(parsed, list):
                parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}
            
            original = batch[i].get("_original", {})
            result_item = dict(original)
            result_item["result"] = {
                "购买意向": parsed.get("购买意向", parsed.get("新车购买意向", "")),
                "判断理由": parsed.get("判断理由", ""),
            }
            results.append(result_item)
        
        print(f"  [进度] {end_idx}/{num_samples} | {batch_time:.2f}s | QPS={qps:.2f}")
    
    print(f"  推理完成，耗时: {total_infer_time:.2f}s")
    
    # 4. 上传结果（results 是 list，需要先序列化为 JSON 字符串）
    bos_out, obj_name_out = get_bos_manager(output_bos_path)
    results_json = json.dumps(results, ensure_ascii=False, indent=2)
    ret_code, msg = bos_out.put_data(obj_name_out, results_json)
    if ret_code != 0:
        print(f"[ERROR] 上传失败: {msg}")
        return None
    
    print(f"  ✅ 已上传: {output_bos_path} | 条数={len(results)}")
    return output_bos_path


def main():
    args = parse_args()
    
    input_paths = args.input
    num_files = len(input_paths)
    
    print("=" * 80)
    print(f"共 {num_files} 个输入文件")
    for i, p in enumerate(input_paths, 1):
        print(f"  [{i}] {p}")
    print("=" * 80)
    
    # 1. 加载模型（只加载一次）
    print(f"\n加载模型: {args.model_path}")
    t_load0 = time.time()
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=args.tp_size,
    )
    t_load1 = time.time()
    print(f"模型加载耗时: {t_load1 - t_load0:.2f}s\n")
    
    sampling_params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p
    )
    
    # 2. 逐个处理文件
    output_paths = []
    for i, input_path in enumerate(input_paths, 1):
        print(f"\n[{i}/{num_files}] 处理文件...")
        output_path = process_single_file(
            input_bos_path=input_path,
            llm=llm,
            sampling_params=sampling_params,
            batch_size=args.batch_size,
        )
        if output_path:
            output_paths.append(output_path)
    
    # 3. 汇总
    print("\n" + "=" * 80)
    print(f"✅ 全部完成！成功处理 {len(output_paths)}/{num_files} 个文件")
    print("输出文件列表:")
    for p in output_paths:
        print(f"  - {p}")
    print("=" * 80)
    
    return output_paths


if __name__ == "__main__":
    main()
