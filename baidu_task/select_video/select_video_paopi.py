#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import argparse
import os
import csv
from typing import List, Dict, Any, Tuple, Set
from vllm import LLM, SamplingParams

# ===========================
# 1. 加载数据：输入必须是 list
# ===========================
def load_data(input_files: List[str]) -> List[Dict[str, Any]]:
    all_data = []
    for path in input_files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{path} 内容不是 list")
        all_data.extend(data)
    return all_data


def load_data_from_csv(input_path: str) -> List[Dict[str, Any]]:
    """
    读取 CSV，至少要有 query 列。
    可选 query_type 列（没有就填 'UNKNOWN'）。
    输出结构兼容 run_inference(): [{"query_info":[{"query":..., "query_type":...}]}]
    """
    all_data = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = (row.get("query") or "").strip()
            if not q:
                continue
            qt = (row.get("query_type") or "").strip() or "UNKNOWN"
            all_data.append({"query_info": [{"query": q, "query_type": qt}]})
    return all_data


def load_data_from_txt(input_path: str, default_query_type: str = "UNKNOWN") -> List[Dict[str, Any]]:
    """
    读取 TXT：每行一个 query（会跳过空行）
    输出结构兼容 run_inference(): [{"query_info":[{"query":..., "query_type":...}]}]
    """
    all_data = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            q = (line or "").strip()
            if not q:
                continue
            all_data.append({"query_info": [{"query": q, "query_type": default_query_type}]})
    return all_data


# ===========================
# 2. 构造 Prompt（你那一套规则）
# ===========================
def build_prompt(query: str) -> str:
    query = (query or "").strip()
    user_query_block = f"查询1：{query}"
    prompt = f"""
# 角色设定
你是一个资深的数据分析师，擅长从用户的文本行为中挖掘其潜在兴趣。你的分析逻辑严谨、结论清晰。

# 任务目标
根据用户的搜索 query，精确判断其是否对以下三个领域感兴趣：
1. 视频创作
2. 视频剪辑
3. 视频制作课程

# 背景知识
1. 常用的视频变现平台有：
   - 国内：抖音，快手，B站，西瓜视频，小红书，百家号，头条号，视频号
   - 国外：YouTube，TikTok，Vimeo On Demand，Pond5，Instagram Reels，Twitter，Facebook Watch

2. 常用的视频剪辑工具有：
   - 国内：剪映, 快影, 必剪, 快剪辑, WINK, 度加剪辑, 秒剪, 小影VivaVideo, 乐秀VideoShow, 蜜蜂剪辑, 爱拍剪辑, 新简剪辑, 爱剪辑, 万兴播爆, 模力视频, AutoCut, Funclip, AI解说大师, 花瓣剪辑, 巧影, 醒图视频, 一闪，醒图
   - 国外：Adobe Premiere Pro, Final Cut Pro, DaVinci Resolve, Lightworks, HitFilm Pro, Sony Vegas Pro, Avid Media Composer, iMovie, Filmora, Camtasia, Blender, Vegas Movie Studio, Runway ML, Shotcut, OpenShot, Clipchamp，CapCut

# 判断逻辑（按优先级依次判断）
1. 【最高优先级：剪辑软件名称】
   * query 中出现任何剪辑/视频制作软件名称（如：剪映、必剪、CapCut等）=> 必判“有意图”。

2. 【学习 / 课程相关】
   - 出现“怎么学剪辑”“自学剪辑”“剪辑教程”“剪辑培训班”“系统学习”“从零学”“视频剪辑课程”“报班”等 => “有意图”。

3. 【创作 / 剪辑 / 运营动作】
   - 出现拍短视频、自媒体运营、涨粉、变现、投稿、发布作品、剪辑、调色、加字幕、配音、混剪、卡点等 => “有意图”。

4. 【平台发布规则 / 内容规范】
   - 询问抖音/快手/B站/视频号/YouTube/TikTok 发布/上传短视频规则限制等 => “有意图”。

5. 【纯内容消费 / 非剪辑软件下载 => 无意图】
   - 仅看视频/找现成视频/看电影动漫/看直播等 => “无意图”。

# 输入数据
以下是用户的一系列query（每行一个）：
{user_query_block}

# 输出要求
- 你必须只输出一个合法 JSON 对象，不要输出任何多余文字。
- 不要使用 ```json 或 ``` 包裹，不要输出代码块。

{{
  "是否有意图": "是" 或 "否"
}}
"""
    return prompt


# ===========================
# 3. 工具：输出路径、原子写、断点续跑
# ===========================
def derive_output_path(input_path: str, prefix: str = "output_") -> str:
    dir_name = os.path.dirname(os.path.abspath(input_path))
    base_name = os.path.basename(input_path)
    stem, _ = os.path.splitext(base_name)
    return os.path.join(dir_name, f"{prefix}{stem}.json")


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def atomic_write_json(path: str, data: Any) -> None:
    ensure_parent_dir(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_existing_done_keys(out_path: str) -> Tuple[List[Dict[str, Any]], Set[Tuple[str, str]]]:
    """
    若 out_path 已存在且是 list JSON，则读取已完成结果并返回：
    - existing_results: 原有结果列表
    - done_keys: set((query_type, query))
    """
    if not out_path or (not os.path.exists(out_path)) or os.path.getsize(out_path) == 0:
        return [], set()

    try:
        with open(out_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, list):
            return [], set()
        done = set()
        for it in obj:
            q = (it.get("query") or "").strip()
            qt = (it.get("query_type") or "").strip()
            if q and qt:
                done.add((qt, q))
        return obj, done
    except Exception:
        # 文件损坏/非json，直接当没断点
        return [], set()


# ===========================
# 4. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> Dict[str, str]:
    if not text:
        return {"意图": ""}

    cleaned = text.strip()

    # 去掉可能的 ```json / ``` 包裹
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    try:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj_str = cleaned[start:end + 1]
            data = json.loads(obj_str)
            return {"意图": data.get("是否有意图", "")}
    except Exception:
        pass

    return {"意图": ""}


# ===========================
# 5. 按 query 粒度预测：支持断点续跑 & 定期保存
# ===========================
def run_inference(
    data: List[Dict[str, Any]],
    model_path: str,
    out_path: str,
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.75,
    max_num_seqs: int = 2,
    save_every_n_batches: int = 10,
) -> List[Dict[str, Any]]:

    # 1) 展开成 query 粒度 + 去重 (query_type, query)
    seen = set()
    query_samples: List[Dict[str, Any]] = []
    for sample in data:
        for qi in sample.get("query_info", []):
            query = (qi.get("query") or "").strip()
            query_type = (qi.get("query_type") or "").strip()
            if not query or not query_type:
                continue
            key = (query_type, query)
            if key in seen:
                continue
            seen.add(key)
            query_samples.append({"query": query, "query_type": query_type})

    total = len(query_samples)
    print(f"去重后总 query: {total} | batch={batch_size}")

    # 2) 断点续跑：跳过已完成
    existing_results, done_keys = load_existing_done_keys(out_path)
    if done_keys:
        query_samples = [x for x in query_samples if (x["query_type"], x["query"]) not in done_keys]
    remaining = len(query_samples)
    print(f"已完成: {len(done_keys)} | 待跑: {remaining} | 输出: {out_path}")

    if remaining == 0:
        print("无需推理，输出已是最新。")
        return existing_results

    # 3) 加载模型（注意：这个进程会直接占用 GPU）
    print(f"加载模型：{model_path} | tp={tensor_parallel_size} | gmem={gpu_memory_utilization} | max_num_seqs={max_num_seqs}")
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        max_num_seqs=max_num_seqs,
    )

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    merged_results = existing_results[:]
    done_batches = 0

    # 4) 批量生成
    for start_idx in range(0, remaining, batch_size):
        end_idx = min(start_idx + batch_size, remaining)
        batch = query_samples[start_idx:end_idx]

        prompts = [build_prompt(x["query"]) for x in batch]
        outputs = llm.generate(prompts, sampling_params)

        # vLLM 返回的 outputs 顺序通常与 prompts 一致，这里按 i 对齐
        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            parsed = parse_model_json(raw)
            qi = batch[i]
            merged_results.append({
                "query": qi["query"],
                "query_type": qi["query_type"],
                "prediction": {
                    "raw_output": raw,
                    "是否有意图": parsed.get("意图", ""),
                }
            })

        done_batches += 1
        finished_total = len(merged_results)
        newly_done = finished_total - len(existing_results)
        print(f"[batch完成] {done_batches} | 本次新增: {len(batch)} | 本次累计新增: {newly_done}/{remaining} | 总累计: {finished_total}/{total}")

        if save_every_n_batches > 0 and done_batches % save_every_n_batches == 0:
            atomic_write_json(out_path, merged_results)
            print(f"[已保存] {out_path}")

    atomic_write_json(out_path, merged_results)
    print(f"[最终保存] {out_path} | 总条数={len(merged_results)}")
    return merged_results


# ===========================
# 6. CLI
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="多个输入文件路径（json/csv/txt），用空格分隔")
    parser.add_argument("--outputs", nargs="+", required=False, help="多个输出文件路径（数量需与inputs一致）。不传则自动 output_<name>.json")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--save-every-n-batches", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.outputs:
        if len(args.inputs) != len(args.outputs):
            raise ValueError(f"--inputs 数量({len(args.inputs)}) 必须等于 --outputs 数量({len(args.outputs)})")
        pairs = list(zip(args.inputs, args.outputs))
    else:
        pairs = [(in_path, derive_output_path(in_path)) for in_path in args.inputs]

    for in_path, out_path in pairs:
        print("=" * 80)
        print(f"输入：{in_path}")
        print(f"输出：{out_path}")

        if not os.path.isfile(in_path):
            raise FileNotFoundError(f"输入文件不存在：{in_path}")

        lower = in_path.lower()
        if lower.endswith(".csv"):
            data = load_data_from_csv(in_path)
        elif lower.endswith(".txt"):
            data = load_data_from_txt(in_path)
        else:
            data = load_data([in_path])

        # 确保输出目录存在，避免 PermissionError/No such file
        ensure_parent_dir(out_path)

        run_inference(
            data=data,
            model_path=args.model_path,
            out_path=out_path,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.tp_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            save_every_n_batches=args.save_every_n_batches,
        )

        print(f"结果已写入：{out_path}")


if __name__ == "__main__":
    main()
