#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import json
import csv
import argparse
import random
import time
import threading
from typing import List, Dict, Any, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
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
# 2. 构造 Prompt（沿用你的规则）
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

1. 初步分析：
   - 仔细阅读用户query，理解其核心诉求。注意区分“看视频/找资源”和“做视频/剪视频/学习剪辑”等不同动机。

# 判断逻辑（按优先级依次判断）
1. 【最高优先级：剪辑软件名称】
    * 只要 query 中出现以下任意视频剪辑或视频制作软件名称（包括但不限于背景知识中列出的所有软件，如：剪映、必剪、CapCut），（注意这些词确实指向“剪辑软件本身” 而非其他同名却不是剪辑软件的），无论语义是在问下载、安装、教程、用途、前景、版本，修复报错、兼容性问题、配置问题（注意P图软件也与剪辑相关）
         均必须判定为 “有意图”。
        *若软件名是高度歧义缩写（如 cpr），必须结合语境判断，如果语境明显与视频制作/剪辑无关，则判定为“无意图”

2. 【学习 / 课程相关】
   - 出现“怎么学剪辑”“自学剪辑”“剪辑教程”“剪辑培训班”“系统学习”“从零学”“视频剪辑课程”“报班”等 → 判定为“有意图”。

3. 【创作 / 剪辑 / 运营动作】
* 若 query 中出现明显与“做视频/发视频/运营账号/剪辑视频”相关的需求、问题或操作指引，例如：
拍短视频、自媒体运营、涨粉、变现、投稿、发布作品、剪视频、剪辑、调色、加字幕、配音、混剪怎么做、卡点怎么剪、成品短视频、短视频制作步骤或流程，
以及与发布相关的标题/文案类需求（如：抖音标题、标题怎么写、文案模板），
则判定为 "是否有意图": "是"。

4. 【平台发布规则 / 内容规范】
   - 若 query 询问在平台（抖音、快手、B站、视频号、YouTube、TikTok 等）“发布/上传短视频”的规则或限制（实名、时长、尺寸、封面、敏感词、限流原因等），视为创作相关，“有意图”。
   - 若 query 仅涉及电商/店铺/流量运营、商品挂载等，且未涉及“制作/上传视频内容”，可判定为“无意图”。

且未涉及“制作视频本身”的行为（如剪辑、生成、制作、上传视频内容等），判定为否。

5. 【创作者语境词 + 分享行为】
   - 同时出现“原图、无水印、成片、素材包、封面图、模板、原视频、原素材、求三连、求点赞、分享作品”等 +
     “发链接、链接在这、素材在这、求同款素材”等，视为参与创作或二创，“有意图”。

6. 【商务 / 项目相关】
   - 如果 query 中出现与视频制作相关的商务/项目词汇，例如：报价单、预算、费用、单价、合同、协议、清单、流程、交付、验收单、需求文档、项目书、制作周期、成本 等
   - 即使没有出现“剪辑/拍摄/发布”等字眼，也视为视频制作相关，判定为 "是否有意图": "是"。

7. 【“剪辑版 / 混剪”相关的细分规则】
   - 仅是观看或评价现成视频（如“高燃混剪太帅了”），且没有“怎么做/如何剪/用什么软件/教程”等 → “无意图”。
   - 若在询问“混剪怎么做”“用什么软件”“混剪教程”等 → “有意图”。
   - 若 query 中出现“剪辑版”等，且重点在于该版本的剪辑、设置、制作、语言版本等，也视为剪辑相关内容，判定为 "是否有意图": "是"。

8. 【纯内容消费 / 非剪辑软件下载 → 无意图】
   - 仅看视频、刷视频、转发/分享现成视频、找现成视频、看直播、看比赛、看电影动漫等 → “无意图”；
     或仅是下载/登录/安装非剪辑软件或平台本身（如“YouTube 登录不上”），且无任何创作/剪辑/学习行为 → “无意图”。

9. 【概念解释 ≠ 创作意图】
   - 仅解释平台/概念含义，没有“怎么做/怎么剪/怎么发/如何学习”等 → “无意图”；
   - 若问题本身是在问剪辑/视频制作的专业方法或概念（如“什么是调色 LUT，怎么用在剪辑里”），则视为“有意图”。

# 输入数据
以下是用户的一系列query（每行一个）：
{user_query_block}

# 输出要求
- 你必须只输出一个合法 JSON 对象，不要输出任何多余文字。
- 不要使用 ```json 或 ``` 包裹，不要输出代码块。
- JSON 结构如下：

{{
  "是否有意图": "是" 或 "否"
}}

请直接给出上述 JSON。
"""
    return prompt


# ===========================
# 3. 解析模型输出 JSON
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
# 4. 在线调用（带重试 + metrics）
# ===========================
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _safe_pct(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    vs = sorted(values)
    k = int(round((p / 100.0) * (len(vs) - 1)))
    return vs[k]


def post_with_retry(
    session: requests.Session,
    url: str,
    payload: Dict[str, Any],
    timeout: int,
    max_retries: int,
    base_backoff: float,
    max_backoff: float,
    metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    attempt = 0
    while True:
        attempt += 1
        try:
            t0 = time.time()
            resp = session.post(url, json=payload, timeout=timeout)
            dt = time.time() - t0

            if metrics is not None:
                with metrics["lock"]:
                    metrics["http_latencies"].append(dt)
                    metrics["http_status_counts"][str(resp.status_code)] = metrics["http_status_counts"].get(
                        str(resp.status_code), 0
                    ) + 1
                    metrics["http_requests"] += 1

            if resp.status_code == 200:
                if metrics is not None:
                    with metrics["lock"]:
                        metrics["http_success"] += 1
                return resp.json()

            # 可重试状态码
            if resp.status_code in RETRY_STATUS and attempt <= max_retries:
                sleep_s = min(max_backoff, base_backoff * (2 ** (attempt - 1)))
                sleep_s *= (0.7 + 0.6 * random.random())
                ra = resp.headers.get("Retry-After")
                if ra:
                    try:
                        sleep_s = max(sleep_s, float(ra))
                    except Exception:
                        pass
                time.sleep(sleep_s)
                continue

            # 不可重试 or 超过次数
            if metrics is not None:
                with metrics["lock"]:
                    metrics["http_fail"] += 1
            resp.raise_for_status()
            return resp.json()

        except (requests.Timeout, requests.ConnectionError):
            if attempt <= max_retries:
                sleep_s = min(max_backoff, base_backoff * (2 ** (attempt - 1)))
                sleep_s *= (0.7 + 0.6 * random.random())
                time.sleep(sleep_s)
                continue
            if metrics is not None:
                with metrics["lock"]:
                    metrics["http_fail"] += 1
            raise
        except Exception:
            if metrics is not None:
                with metrics["lock"]:
                    metrics["http_fail"] += 1
            raise


# ===========================
# 5. 断点续跑
# ===========================
def load_existing_done_keys(out_path: str) -> Tuple[List[Dict[str, Any]], set]:
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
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
        return [], set()


def atomic_write_json(path: str, data: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def derive_output_path(input_path: str, prefix: str = "output_") -> str:
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    stem, _ = os.path.splitext(base_name)
    out_name = prefix + stem + ".json"
    return os.path.join(dir_name, out_name)


# ===========================
# 6. QPS/性能统计结构
# ===========================
def new_metrics() -> Dict[str, Any]:
    return {
        "lock": threading.Lock(),
        "start_ts": time.time(),
        "http_requests": 0,
        "http_success": 0,
        "http_fail": 0,
        "http_latencies": [],      # batch 请求耗时（秒）
        "http_status_counts": {},
        "items_done": 0,           # 完成的 query 数（item）
        "items_failed": 0,         # 解析/返回结构异常算 failed（可选）
    }


def snapshot_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    now = time.time()
    with metrics["lock"]:
        elapsed = now - metrics["start_ts"]
        snap = {
            "elapsed": elapsed,
            "http_requests": metrics["http_requests"],
            "http_success": metrics["http_success"],
            "http_fail": metrics["http_fail"],
            "http_latencies": list(metrics["http_latencies"]),
            "http_status_counts": dict(metrics["http_status_counts"]),
            "items_done": metrics["items_done"],
            "items_failed": metrics["items_failed"],
        }
    return snap


def format_qps_line(snap: Dict[str, Any], total_items: int) -> str:
    elapsed = snap["elapsed"]
    items_done = snap["items_done"]
    http_requests = snap["http_requests"]
    item_qps = items_done / elapsed if elapsed > 0 else 0.0
    req_qps = http_requests / elapsed if elapsed > 0 else 0.0
    lats = snap["http_latencies"]
    p50 = _safe_pct(lats, 50)
    p90 = _safe_pct(lats, 90)
    p99 = _safe_pct(lats, 99)

    def f(x):
        return "NA" if x is None else f"{x:.3f}s"

    return (
        f"items={items_done}/{total_items} item_qps={item_qps:.2f} | "
        f"http_reqs={http_requests} req_qps={req_qps:.2f} succ={snap['http_success']} fail={snap['http_fail']} | "
        f"lat(p50/p90/p99)={f(p50)}/{f(p90)}/{f(p99)} | "
        f"codes={snap['http_status_counts']}"
    )


# ===========================
# 7. 在线并发跑批（核心 + QPS测试）
# ===========================
def run_inference_online_upgrade(
    data: List[Dict[str, Any]],
    api_base: str,
    model_name: str,
    out_path: str,
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    concurrency: int = 4,
    timeout: int = 600,
    max_retries: int = 6,
    base_backoff: float = 1.0,
    max_backoff: float = 30.0,
    save_every_n_batches: int = 5,
    # QPS测试相关
    qps_limit: float = 0.0,           # 限制 item_qps，0=不限速（粗粒度）
    log_every_s: float = 5.0,         # 每隔多少秒打印一次性能（即使没有batch完成）
    report_path: str = "",            # 输出 qps 报告 json（可选）
) -> List[Dict[str, Any]]:

    metrics = new_metrics()

    # 1) 展开 + 去重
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

    # 2) 断点续跑：跳过已完成
    existing_results, done_keys = load_existing_done_keys(out_path)
    if done_keys:
        query_samples = [x for x in query_samples if (x["query_type"], x["query"]) not in done_keys]

    total = len(seen)
    remaining = len(query_samples)
    print(f"去重后总数: {total} | 已完成: {len(done_keys)} | 待跑: {remaining}")
    print(f"在线推理: {api_base} | model={model_name} | batch={batch_size} | concurrency={concurrency}")
    if qps_limit > 0:
        print(f"[QPS限制] 目标 item_qps <= {qps_limit}（粗粒度限速：按batch sleep）")
    print(f"[性能日志] 每 {log_every_s}s 输出一次")

    if remaining == 0:
        print("无需推理，输出已是最新。")
        return existing_results

    url = f"{api_base.rstrip('/')}/v1/completions"

    # 3) 切 batch
    batches: List[List[Dict[str, Any]]] = []
    for i in range(0, remaining, batch_size):
        batches.append(query_samples[i:i + batch_size])

    # 4) 定时打印线程（即使没有 batch 完成也能看到吞吐）
    stop_flag = threading.Event()

    def ticker():
        while not stop_flag.is_set():
            time.sleep(log_every_s)
            snap = snapshot_metrics(metrics)
            print("[perf]", format_qps_line(snap, total_items=total))

    t = threading.Thread(target=ticker, daemon=True)
    t.start()

    # 5) 并发执行 batch
    def worker_run(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # 粗粒度限速：让每个 batch 至少间隔 len(batch)/qps_limit
        if qps_limit and qps_limit > 0:
            time.sleep(len(batch) / qps_limit)

        sess = requests.Session()
        prompts = [build_prompt(x["query"]) for x in batch]
        payload = {
            "model": model_name,
            "prompt": prompts,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

        data_json = post_with_retry(
            session=sess,
            url=url,
            payload=payload,
            timeout=timeout,
            max_retries=max_retries,
            base_backoff=base_backoff,
            max_backoff=max_backoff,
            metrics=metrics,  # ✅ 关键：传入 metrics
        )

        choices = data_json.get("choices", [])
        if len(choices) != len(prompts):
            # 结构异常：记失败
            with metrics["lock"]:
                metrics["items_failed"] += len(batch)
            raise RuntimeError(f"返回 choices 数({len(choices)}) != prompts 数({len(prompts)})")

        out: List[Dict[str, Any]] = []
        for i, choice in enumerate(choices):
            raw = choice.get("text", "") or ""
            parsed = parse_model_json(raw)
            qi = batch[i]
            out.append({
                "query": qi["query"],
                "query_type": qi["query_type"],
                "prediction": {
                    "raw_output": raw,
                    "是否有意图": parsed.get("意图", ""),
                }
            })

        with metrics["lock"]:
            metrics["items_done"] += len(batch)
        return out

    merged_results = existing_results[:]
    done_batch = 0

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(worker_run, b) for b in batches]

            for fut in as_completed(futs):
                batch_res = fut.result()
                merged_results.extend(batch_res)
                done_batch += 1

                # batch 完成时即时打印一行性能
                snap = snapshot_metrics(metrics)
                print(f"[batch完成] {done_batch}/{len(batches)} | " + format_qps_line(snap, total_items=total))

                # 定期落盘
                if done_batch % save_every_n_batches == 0:
                    atomic_write_json(out_path, merged_results)
                    print(f"[已保存] {out_path}")

    finally:
        stop_flag.set()

    # 最终保存
    atomic_write_json(out_path, merged_results)
    print(f"[最终保存] {out_path} | 总条数={len(merged_results)}")

    # 最终汇总 & 可选写报告
    snap = snapshot_metrics(metrics)
    summary = {
        "elapsed_s": snap["elapsed"],
        "total_items": total,
        "done_items": snap["items_done"],
        "failed_items": snap["items_failed"],
        "item_qps": (snap["items_done"] / snap["elapsed"]) if snap["elapsed"] > 0 else 0.0,
        "http_requests": snap["http_requests"],
        "http_req_qps": (snap["http_requests"] / snap["elapsed"]) if snap["elapsed"] > 0 else 0.0,
        "http_success": snap["http_success"],
        "http_fail": snap["http_fail"],
        "latency_batch_p50_s": _safe_pct(snap["http_latencies"], 50),
        "latency_batch_p90_s": _safe_pct(snap["http_latencies"], 90),
        "latency_batch_p99_s": _safe_pct(snap["http_latencies"], 99),
        "status_codes": snap["http_status_counts"],
        "batch_size": batch_size,
        "concurrency": concurrency,
        "qps_limit": qps_limit,
        "api_base": api_base,
        "model_name": model_name,
        "out_path": out_path,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
    }

    print("\n" + "=" * 80)
    print("[QPS汇总]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 80 + "\n")

    if report_path:
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"[QPS报告已写入] {report_path}")
        except Exception as e:
            print(f"[QPS报告写入失败] {report_path} err={e}")

    return merged_results


# ===========================
# 8. CLI
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--inputs", nargs="+", required=True, help="多个输入文件路径（json/csv/txt），用空格分隔")
    parser.add_argument("--outputs", nargs="+", required=False, help="多个输出文件路径（数量需与inputs一致）")
    parser.add_argument("--api-base", required=True, help="vLLM OpenAI server base url, e.g. http://127.0.0.1:8000")
    parser.add_argument("--model-name", required=True, help="model field used in request payload")

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)

    parser.add_argument("--concurrency", type=int, default=4, help="并发 batch 数（线程数）")
    parser.add_argument("--timeout", type=int, default=600, help="单次请求超时（秒）")
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--base-backoff", type=float, default=1.0)
    parser.add_argument("--max-backoff", type=float, default=30.0)
    parser.add_argument("--save-every-n-batches", type=int, default=5, help="每完成多少个 batch 写一次输出文件")

    # QPS/性能测试参数
    parser.add_argument("--qps-limit", type=float, default=0.0, help="限制 item_qps（每秒query数），0表示不限速（粗粒度按batch sleep）")
    parser.add_argument("--log-every-s", type=float, default=5.0, help="每隔多少秒输出一次性能日志")
    parser.add_argument("--qps-report", type=str, default="", help="写出 QPS 汇总 JSON（可选）")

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

        lower = in_path.lower()
        if lower.endswith(".csv"):
            data = load_data_from_csv(in_path)
        elif lower.endswith(".txt"):
            data = load_data_from_txt(in_path)
        else:
            data = load_data([in_path])

        # 每个输入文件单独生成一个 qps report（如果指定了目录/文件名）
        report_path = args.qps_report
        if report_path and len(pairs) > 1:
            # 若多个输入，自动在同目录加后缀避免覆盖
            base = os.path.basename(out_path)
            report_path = os.path.join(os.path.dirname(out_path), f"qps_{base}.report.json")

        run_inference_online_upgrade(
            data=data,
            api_base=args.api_base,
            model_name=args.model_name,
            out_path=out_path,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            concurrency=args.concurrency,
            timeout=args.timeout,
            max_retries=args.max_retries,
            base_backoff=args.base_backoff,
            max_backoff=args.max_backoff,
            save_every_n_batches=args.save_every_n_batches,
            qps_limit=args.qps_limit,
            log_every_s=args.log_every_s,
            report_path=report_path,
        )

        print(f"结果已写入：{out_path}")


if __name__ == "__main__":
    main()
