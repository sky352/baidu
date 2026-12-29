#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
中医养生意图识别：rules_text 自监督闭环优化增强版（千帆 kimi-k2.5）
增强点：
1. 使用千帆 Bearer Token 调用 kimi-k2.5
2. 实时打印 batch 级进度日志
3. 内置全局请求计数、QPS、单次请求耗时日志
4. 内置简单 RPM 限速
5. 429 自动退避重试
6. 保留 train/valid 闭环优化逻辑

推荐用法：
export QIANFAN_BEARER_TOKEN="bce-v3/你的token"

python3 yangsheng_prompt_opt_qianfan.py \
  --input /ssd3/qianxiyu/task/yangsheng_task/mtk_yangsheng_intention_dataset.json \
  --rounds 1 \
  --batch-size 32 \
  --out-dir ./yangsheng_prompt_opt_out \
  --valid-ratio 0.3 \
  --n-candidates 2 \
  --max-workers 1 \
  --min-interval-sec 1.3 \
  --debug
"""

import os
import json
import time
import argparse
import random
import re
import threading
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


DEFAULT_INPUT_PATH = "/home/qianxiyu/task/yangsheng_task/mtk_yangsheng_intention_dataset.json"

VALID_LABELS = {"养生", "泛健康非养生", "非养生"}

# 这里按“210%”理解为 2.1
MAX_RULE_EXPAND_RATIO = 2.1

QIANFAN_BASE_URL = "https://qianfan.baidubce.com/v2/chat/completions"
DEFAULT_MODEL_NAME = "kimi-k2.5"


# =========================================================
# 全局请求统计
# =========================================================
GLOBAL_REQ_COUNT = 0
GLOBAL_REQ_LOCK = threading.Lock()
GLOBAL_START_TIME = time.time()


# =========================================================
# 1) 主任务 Prompt
# =========================================================
PROMPT_TEMPLATE = r"""
# 角色设定
你是一个资深的中医养生意图分析师，擅长从用户的搜索文本中精准判断其意图类别。

# 任务目标
根据用户的搜索 query，将其分类为以下三个标签之一：养生、泛健康非养生、非养生。

[RULES]
{rules_text}
[/RULES]

# 输入数据
用户查询：{query}

# 输出要求
- 你必须只输出一个合法 JSON 对象，不要输出任何多余文字。
- 不要使用 ```json 或 ``` 包裹，不要输出代码块。
- JSON 结构如下：
{{"label": "养生" 或 "泛健康非养生" 或 "非养生"}}

请直接给出上述 JSON。
""".strip()


DEFAULT_RULES_TEXT = r"""
规则：
1. 先看是否有明确中医/养生信号：
中医/中药/中成药/方剂/药材/食疗/针灸/经络/穴位/
阴虚阳虚/气血/痰湿/血瘀/肝火/脾肾/国医堂/中医馆。
无明确中医或养生信号，且只是普通食物/烹饪/营养/职业学业/采购招标/无关话题，判【非养生】。

2. 有中医信号默认【养生】：
功效作用、体质适配、症状分析、调理方法、
方剂配伍、药膳、针灸调理、舌象图、
美容祛斑祛疤抗衰生发（药物类）、
中成药/方剂的区别、哪个好、能否一起吃、怎么治，通常都算【养生】。
体质辨析、证型归属（如 XX 是 XX 还是 XX）、如何判断体质、症状与证型归属，明确归【养生】。
仅列出药材名/方剂成分，若无明确调理意图，需结合上下文；若隐含体质适配或调理意图，判【养生】。

3. 以下判【泛健康非养生】：
医院/医生/门诊/官网/研究所/国医馆/挂号/推荐/排名/附近/看什么科；
价格/费用/购买/品牌；
注射/医美/升白针/减肥药/保健品；
症状 + 是否治疗/用药/副作用；
涉及药物联用、搭配、是否同服的咨询；
医美/注射后饮食建议；
美容生发类若涉及医美修复、手术、明确治疗决策（如“修复毛囊”、“祛疤手术”），判【泛健康非养生】；
纯商业咨询、医生简介、医院行政、无中医语义的养生词（如单纯梦境解析无中医逻辑），判【非养生】。

4. 冲突时：
不确定时，不轻易判【非养生】；
中医调理/辨证/方剂/功效类优先【养生】；
只有就医、购买、注射医美、明确治疗决策时，才判【泛健康非养生】；
美容生发类区分：药物调理归【养生】，医美修复/治疗归【泛健康非养生】。

""".strip()


# =========================================================
# 2) 千帆客户端
# =========================================================
class QianfanChatClient:
    def __init__(
        self,
        bearer_token: str,
        model: str = DEFAULT_MODEL_NAME,
        base_url: str = QIANFAN_BASE_URL,
        timeout: int = 120,
        max_retries: int = 4,
        debug: bool = False,
        min_interval_sec: float = 1.3,
        req_log_every: int = 20,
    ) -> None:
        if not bearer_token:
            raise ValueError(
                "bearer_token 不能为空，请通过 --bearer-token 或环境变量 QIANFAN_BEARER_TOKEN 提供。"
            )

        self.bearer_token = bearer_token.strip()
        self.model = model.strip()
        self.base_url = base_url.strip()
        self.timeout = timeout
        self.max_retries = max_retries
        self.debug = debug
        self.min_interval_sec = float(min_interval_sec)
        self.req_log_every = max(1, int(req_log_every))

        self._rate_lock = threading.Lock()
        self._last_request_ts = 0.0

        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.bearer_token}",
                "Content-Type": "application/json",
            }
        )

    def _wait_for_rate_limit(self) -> None:
        with self._rate_lock:
            now = time.time()
            wait_sec = self.min_interval_sec - (now - self._last_request_ts)
            if wait_sec > 0:
                time.sleep(wait_sec)
            self._last_request_ts = time.time()

    def chat_once(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        response_format: Optional[Dict[str, Any]] = None,
        stop: Optional[List[str]] = None,
    ) -> str:
        global GLOBAL_REQ_COUNT

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }

        if response_format:
            payload["response_format"] = response_format
        if stop:
            payload["stop"] = stop

        last_err = None

        for retry in range(self.max_retries):
            try:
                self._wait_for_rate_limit()

                t0 = time.time()
                resp = self.session.post(
                    self.base_url,
                    data=json.dumps(payload, ensure_ascii=False),
                    timeout=self.timeout,
                )
                t1 = time.time()

                with GLOBAL_REQ_LOCK:
                    GLOBAL_REQ_COUNT += 1
                    if GLOBAL_REQ_COUNT % self.req_log_every == 0:
                        elapsed = max(time.time() - GLOBAL_START_TIME, 1e-6)
                        print(
                            f"[REQ] total={GLOBAL_REQ_COUNT} "
                            f"avg_qps={GLOBAL_REQ_COUNT / elapsed:.3f} "
                            f"last_latency={t1 - t0:.2f}s"
                        )

                if resp.status_code >= 400:
                    text = resp.text[:2000]

                    if resp.status_code == 429 or "rpm_rate_limit_exceeded" in text or "rate_limit" in text.lower():
                        sleep_sec = min(20 * (retry + 1), 90)
                        print(f"[429] hit rate limit, retry={retry+1}/{self.max_retries}, sleep {sleep_sec}s")
                        time.sleep(sleep_sec)
                        continue

                    if ("stop" in payload) and ("stop" in text.lower() or "invalid" in text.lower()):
                        payload.pop("stop", None)
                        if self.debug:
                            print("[debug] server may not accept stop, retry without stop")
                        continue

                    raise RuntimeError(f"HTTP {resp.status_code}: {text}")

                obj = resp.json()

                choices = obj.get("choices") or []
                if choices:
                    msg = choices[0].get("message") or {}
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        return content

                result = obj.get("result")
                if isinstance(result, str):
                    return result

                raise RuntimeError(
                    f"unexpected response format: {json.dumps(obj, ensure_ascii=False)[:2000]}"
                )

            except Exception as e:
                last_err = e
                err_text = str(e)

                if "429" in err_text or "rate_limit" in err_text or "rpm_rate_limit_exceeded" in err_text:
                    sleep_sec = min(20 * (retry + 1), 90)
                else:
                    sleep_sec = min(2 ** retry, 8)

                print(f"[ERROR] retry {retry + 1}/{self.max_retries}: {e}")
                time.sleep(sleep_sec)

        raise RuntimeError(f"千帆请求最终失败: {last_err}")


# =========================================================
# 3) 数据读取 / 划分
# =========================================================
def load_data(input_path: str) -> List[Dict[str, Any]]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{input_path} 内容不是 list")

    out = []
    for x in data:
        if not isinstance(x, dict):
            continue
        q = str(x.get("query", "")).strip()
        gt = str(x.get("人工确认", "")).strip()
        if not q:
            continue
        out.append({"query": q, "人工确认": gt})
    return out


def split_train_valid(
    data: List[Dict[str, Any]],
    valid_ratio: float = 0.3,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    labeled = [x for x in data if (x.get("人工确认") or "").strip()]
    unlabeled = [x for x in data if not (x.get("人工确认") or "").strip()]

    rnd = random.Random(seed)

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "养生": [],
        "泛健康非养生": [],
        "非养生": [],
        "其他": [],
    }

    for x in labeled:
        gt = str(x.get("人工确认", "")).strip()
        if gt in buckets:
            buckets[gt].append(x)
        else:
            buckets["其他"].append(x)

    train: List[Dict[str, Any]] = []
    valid: List[Dict[str, Any]] = []

    for _, arr in buckets.items():
        rnd.shuffle(arr)
        n_valid = int(len(arr) * valid_ratio)
        valid.extend(arr[:n_valid])
        train.extend(arr[n_valid:])

    rnd.shuffle(train)
    rnd.shuffle(valid)

    if unlabeled:
        print(f"[提示] 发现无标注样本 {len(unlabeled)} 条，这些样本不会参与 train/valid 评估闭环。")

    return train, valid


# =========================================================
# 4) Prompt 构造
# =========================================================
def build_prompt(query: str, rules_text: str) -> str:
    return PROMPT_TEMPLATE.format(query=(query or "").strip(), rules_text=rules_text)


# =========================================================
# 5) JSON 解析
# =========================================================
def parse_model_json(text: str) -> Dict[str, Any]:
    if not text:
        return {}

    cleaned = text.strip()

    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    try:
        from json_repair import repair_json  # type: ignore
        repaired = repair_json(cleaned, return_objects=False)
        return json.loads(repaired)
    except Exception:
        pass

    candidates: List[str] = []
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

    last_valid = None
    for cand in candidates:
        try:
            last_valid = json.loads(cand)
            continue
        except Exception:
            pass
        try:
            from json_repair import repair_json  # type: ignore
            repaired = repair_json(cand, return_objects=False)
            last_valid = json.loads(repaired)
        except Exception:
            continue

    return last_valid or {}


def extract_json_string_field(text: str, field: str) -> str:
    if not text or not field:
        return ""
    m = re.search(r'"' + re.escape(field) + r'"\s*:\s*"', text)
    if not m:
        return ""
    i = m.end()
    out = []
    esc = False
    while i < len(text):
        ch = text[i]
        if esc:
            out.append(ch)
            esc = False
        else:
            if ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                return "".join(out)
            else:
                out.append(ch)
        i += 1
    return ""


def normalize_label(label: str) -> str:
    value = (label or "").strip()
    if value in VALID_LABELS:
        return value

    value = value.replace(" ", "")
    aliases = {
        "泛健康": "泛健康非养生",
        "泛健康非养生类": "泛健康非养生",
        "非养生类": "非养生",
        "养生类": "养生",
    }
    return aliases.get(value, "")


# =========================================================
# 6) 千帆并发生成
# =========================================================
def safe_generate_batch(
    client: QianfanChatClient,
    prompts: List[str],
    init_max_tokens: int,
    temperature: float,
    top_p: float,
    max_limit: int = 2048,
    stop: Optional[List[str]] = None,
    response_format: Optional[Dict[str, Any]] = None,
    max_workers: int = 16,
) -> List[str]:
    results = [""] * len(prompts)

    def one_call(idx: int, prompt: str) -> Tuple[int, str]:
        max_tokens = init_max_tokens
        last_text = ""
        while True:
            text = client.chat_once(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                response_format=response_format,
                stop=stop,
            )
            last_text = text or ""

            if max_tokens < max_limit:
                stripped = last_text.strip()
                if stripped.count("{") > stripped.count("}"):
                    max_tokens = min(max_tokens * 2, max_limit)
                    continue
            break
        return idx, last_text

    if max_workers <= 1:
        for i, p in enumerate(prompts):
            idx, text = one_call(i, p)
            results[idx] = text
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(one_call, i, p) for i, p in enumerate(prompts)]
        for fu in as_completed(futures):
            idx, text = fu.result()
            results[idx] = text

    return results


# =========================================================
# 7) 推理 / 评估
# =========================================================
def infer_batch(
    client: QianfanChatClient,
    batch: List[Dict[str, Any]],
    rules_text: str,
    max_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_workers: int = 16,
) -> List[Dict[str, Any]]:
    prompts = [build_prompt(item.get("query", ""), rules_text) for item in batch]

    texts = safe_generate_batch(
        client=client,
        prompts=prompts,
        init_max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        max_limit=512,
        stop=["}"],
        response_format={"type": "json_object"},
        max_workers=max_workers,
    )

    fixed_texts: List[str] = []
    for t in texts:
        tt = (t or "").strip()
        if tt.count("{") > tt.count("}"):
            tt += "}"
        fixed_texts.append(tt)

    out: List[Dict[str, Any]] = []
    for item, raw in zip(batch, fixed_texts):
        parsed = parse_model_json(raw)
        pred_label = normalize_label(str(parsed.get("label", "")))
        out.append(
            {
                "query": item.get("query", ""),
                "人工确认": item.get("人工确认", ""),
                "prediction": pred_label,
                "raw_output": raw,
            }
        )
    return out


def run_eval_collect_badcases(
    client: QianfanChatClient,
    dataset: List[Dict[str, Any]],
    rules_text: str,
    batch_size: int = 64,
    max_tokens: int = 96,
    max_workers: int = 16,
    desc: str = "eval",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    all_results: List[Dict[str, Any]] = []
    total_batches = (len(dataset) + batch_size - 1) // batch_size

    print(f"[{desc}] start total_samples={len(dataset)} total_batches={total_batches}")

    for batch_idx, start in enumerate(range(0, len(dataset), batch_size), 1):
        batch = dataset[start:start + batch_size]
        t0 = time.time()

        batch_results = infer_batch(
            client=client,
            batch=batch,
            rules_text=rules_text,
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            max_workers=max_workers,
        )
        all_results.extend(batch_results)

        t1 = time.time()
        print(
            f"[{desc}] batch {batch_idx}/{total_batches} "
            f"size={len(batch)} elapsed={t1 - t0:.2f}s total_done={len(all_results)}"
        )

    metrics, errors = evaluate(all_results)
    print(
        f"[{desc}] done "
        f"3cls_exact={metrics['三分类精确匹配准确率']:.4f} "
        f"binary_f1={metrics['binary_f1']:.4f} "
        f"badcases={len(errors)}"
    )
    return metrics, errors, all_results


def evaluate(results: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    tp = fp = fn = tn = 0
    exact_match = 0
    total = 0
    errors: List[Dict[str, Any]] = []

    pred_dist = {"养生": 0, "泛健康非养生": 0, "非养生": 0, "其他": 0}
    gt_dist = {"养生": 0, "泛健康非养生": 0, "非养生": 0, "其他": 0}

    for r in results:
        gt = (r.get("人工确认") or "").strip()
        pred = (r.get("prediction") or "").strip()
        if not gt:
            continue

        total += 1

        if gt in gt_dist:
            gt_dist[gt] += 1
        else:
            gt_dist["其他"] += 1

        if pred in pred_dist:
            pred_dist[pred] += 1
        else:
            pred_dist["其他"] += 1

        if gt == pred:
            exact_match += 1

        gt_positive = gt in ("养生", "泛健康非养生")
        pred_positive = pred in ("养生", "泛健康非养生")

        if gt_positive and pred_positive:
            tp += 1
            if gt != pred:
                errors.append(
                    {
                        "query": r.get("query", ""),
                        "gold": gt,
                        "pred": pred,
                        "type": "正类内部混淆",
                        "raw_snippet": (r.get("raw_output") or "")[:240],
                    }
                )
        elif gt_positive and not pred_positive:
            fn += 1
            errors.append(
                {
                    "query": r.get("query", ""),
                    "gold": gt,
                    "pred": pred,
                    "type": "漏判(正→负)",
                    "raw_snippet": (r.get("raw_output") or "")[:240],
                }
            )
        elif not gt_positive and pred_positive:
            fp += 1
            errors.append(
                {
                    "query": r.get("query", ""),
                    "gold": gt,
                    "pred": pred,
                    "type": "误判(负→正)",
                    "raw_snippet": (r.get("raw_output") or "")[:240],
                }
            )
        else:
            tn += 1

        if gt != pred and not any(
            e["query"] == r.get("query", "") and e["gold"] == gt and e["pred"] == pred for e in errors
        ):
            errors.append(
                {
                    "query": r.get("query", ""),
                    "gold": gt,
                    "pred": pred,
                    "type": "三分类错分",
                    "raw_snippet": (r.get("raw_output") or "")[:240],
                }
            )

    accuracy_binary = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy_3cls = exact_match / total if total else 0.0

    metrics = {
        "total": total,
        "binary_accuracy": round(accuracy_binary, 4),
        "binary_precision": round(precision, 4),
        "binary_recall": round(recall, 4),
        "binary_f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "三分类精确匹配准确率": round(accuracy_3cls, 4),
        "exact_match": exact_match,
        "gt_distribution": gt_dist,
        "pred_distribution": pred_dist,
    }
    return metrics, errors


def build_metrics_summary(metrics: Dict[str, Any]) -> str:
    return json.dumps(
        {
            "three_class_accuracy": metrics.get("三分类精确匹配准确率"),
            "binary_f1": metrics.get("binary_f1"),
            "binary_precision": metrics.get("binary_precision"),
            "binary_recall": metrics.get("binary_recall"),
            "gt_distribution": metrics.get("gt_distribution"),
            "pred_distribution": metrics.get("pred_distribution"),
        },
        ensure_ascii=False,
    )


def score_metrics(metrics: Dict[str, Any]) -> float:
    return float(metrics.get("三分类精确匹配准确率", 0.0))


# =========================================================
# 8) badcase 分桶采样
# =========================================================
def sample_badcases_stratified(
    badcases: List[Dict[str, Any]],
    max_badcases: int = 60,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    if len(badcases) <= max_badcases:
        return badcases

    rnd = random.Random(seed)
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for x in badcases:
        key = (str(x.get("gold", "")).strip(), str(x.get("pred", "")).strip())
        buckets.setdefault(key, []).append(x)

    sorted_items = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)

    picked: List[Dict[str, Any]] = []
    for _, arr in sorted_items:
        take = max(1, round(max_badcases * len(arr) / len(badcases)))
        arr_copy = arr[:]
        rnd.shuffle(arr_copy)
        picked.extend(arr_copy[:take])

    uniq = []
    seen = set()
    for x in picked:
        sig = (x.get("query", ""), x.get("gold", ""), x.get("pred", ""))
        if sig in seen:
            continue
        seen.add(sig)
        uniq.append(x)

    if len(uniq) > max_badcases:
        uniq = uniq[:max_badcases]

    return uniq


# =========================================================
# 9) Step A：错误归因
# =========================================================
def llm_error_analysis(
    client: QianfanChatClient,
    current_rules_text: str,
    current_metrics_summary: str,
    badcases: List[Dict[str, Any]],
    max_badcases: int = 60,
    temperature: float = 0.2,
    max_tokens: int = 3000,
    debug: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    print(f"[StepA] badcases={len(badcases)}")
    sample = sample_badcases_stratified(badcases, max_badcases=max_badcases, seed=seed)

    badcases_json = json.dumps(
        [{"query": x["query"], "gold": x.get("gold", ""), "pred": x.get("pred", "")} for x in sample],
        ensure_ascii=False,
    )

    prompt = r"""
你是“中医养生意图规则诊断工程师”。
任务：阅读 CURRENT_RULES、CURRENT_METRICS 和 BADCASES，做“错误类型归因总结”，不允许直接改写规则全文。

硬约束：
1) 你必须输出【唯一一个】JSON 对象，JSON 之外不得有任何字符
2) JSON 必须可被 json.loads 解析
3) 字段必须且只能包含：error_buckets, top_conflicts, must_not_change
4) error_buckets 是数组，每个元素必须包含 name, pattern, fix_hint
5) pattern 用关键词模式、触发表达、边界类型描述，不要写很长
6) fix_hint 只写“应该怎么补规则”，不要直接给完整新规则
7) top_conflicts 列出最常见的类别混淆
8) must_not_change 列出当前规则中必须保持不变的边界
9) 请结合 CURRENT_METRICS 判断当前主要问题是：recall 过低 / precision 过低 / 泛健康非养生预测过多 / 非养生预测过多 / 正类内部混淆严重

[CURRENT_METRICS]
{current_metrics}
[/CURRENT_METRICS]

[CURRENT_RULES]
{current_rules}
[/CURRENT_RULES]

[BADCASES]
{badcases}
[/BADCASES]

只输出 JSON，例如：
{{
  "error_buckets":[
    {{"name":"中成药体质适配 vs 药品联用混淆","pattern":"能不能一起吃|搭配吃|联合用药","fix_hint":"明确联用问题归入泛健康非养生，体质适配归入养生"}}
  ],
  "top_conflicts":[
    "养生 vs 泛健康非养生: 中成药属性咨询 vs 联用/治病咨询",
    "泛健康非养生 vs 非养生: 中医相关商业/行政场景"
  ],
  "must_not_change":[
    "三大标签含义不变",
    "找医院/挂号仍归泛健康非养生",
    "完全无关话题仍归非养生"
  ]
}}
""".strip()

    final_prompt = prompt.format(
        current_metrics=current_metrics_summary,
        current_rules=current_rules_text,
        badcases=badcases_json,
    )

    texts = safe_generate_batch(
        client=client,
        prompts=[final_prompt],
        init_max_tokens=max_tokens,
        temperature=temperature,
        top_p=1.0,
        max_limit=4096,
        stop=None,
        response_format={"type": "json_object"},
        max_workers=1,
    )

    raw = (texts[0] if texts else "").strip()
    parsed = parse_model_json(raw)

    if debug:
        print("\n[debug] STEP_A_RAW_HEAD:\n", raw[:1000])
        print("[debug] STEP_A_PARSED_KEYS:", list(parsed.keys()) if isinstance(parsed, dict) else type(parsed))

    if not isinstance(parsed, dict):
        return {}

    required = {"error_buckets", "top_conflicts", "must_not_change"}
    if not required.issubset(set(parsed.keys())):
        return {}

    if not isinstance(parsed.get("error_buckets"), list) or len(parsed.get("error_buckets")) == 0:
        return {}

    return parsed


# =========================================================
# 10) Step B：最小改写 rules_text
# =========================================================
def llm_rewrite_rules_minimal(
    client: QianfanChatClient,
    current_rules_text: str,
    current_metrics_summary: str,
    analysis: Dict[str, Any],
    badcases: List[Dict[str, Any]],
    max_badcases: int = 60,
    temperature: float = 0.2,
    max_tokens: int = 2200,
    debug: bool = False,
    seed: int = 42,
) -> str:
    print("[StepB] rewriting rules...")
    sample = sample_badcases_stratified(badcases, max_badcases=max_badcases, seed=seed)

    badcases_json = json.dumps(
        [{"query": x["query"], "gold": x.get("gold", ""), "pred": x.get("pred", "")} for x in sample],
        ensure_ascii=False,
    )
    analysis_json = json.dumps(analysis, ensure_ascii=False)
    max_allowed_len = int(len(current_rules_text) * MAX_RULE_EXPAND_RATIO)

    prompt = r"""
你是“中医养生意图规则工程师”。
任务：基于 STEP_A_ANALYSIS 中的错误桶，对 CURRENT_RULES 做“最小改动”，以提升分类效果。

硬约束：
1) 你必须输出【唯一一个】JSON 对象，JSON 之外不得有任何字符
2) JSON 必须可被 json.loads 解析
3) 字段必须且只能包含：new_rules_text
4) new_rules_text 必须是“完整规则文本”，不是补丁
5) 在 JSON 字符串里，换行必须写成 "\n"，不要输出真实换行
6) 只能做局部修改，尽量复用 CURRENT_RULES 原句
7) 新规则长度不得超过 MAX_ALLOWED_LEN
8) 不允许把“泛健康非养生”扩成默认兜底类
9) 不允许把“非养生”缩到几乎不用
10) 三类标签定义不能改变：养生 / 泛健康非养生 / 非养生
11) 必须遵守 must_not_change
12) 中医调理/辨证/方剂/功效/体质适配/能否一起吃，默认优先保留在【养生】
13) 医院/医生/挂号/价格购买/副作用/注射医美/明确治疗决策，才进入【泛健康非养生】
14) 普通食物/烹饪/营养/职业学业/采购招标/无中医信号的西医问题，保留在【非养生】
15) 必须与 CURRENT_RULES 有至少一处明确不同
16) 不要大改结构，不要越改越长

[CURRENT_METRICS]
{current_metrics}
[/CURRENT_METRICS]

[STEP_A_ANALYSIS]
{analysis}
[/STEP_A_ANALYSIS]

[CURRENT_RULES]
{current_rules}
[/CURRENT_RULES]

[REPRESENTATIVE_BADCASES]
{badcases}
[/REPRESENTATIVE_BADCASES]

[MAX_ALLOWED_LEN]
{max_allowed_len}
[/MAX_ALLOWED_LEN]

只输出 JSON，例如：
{{"new_rules_text":"第一行\n第二行\n第三行"}}
""".strip()

    final_prompt = prompt.format(
        current_metrics=current_metrics_summary,
        analysis=analysis_json,
        current_rules=current_rules_text,
        badcases=badcases_json,
        max_allowed_len=max_allowed_len,
    )

    texts = safe_generate_batch(
        client=client,
        prompts=[final_prompt],
        init_max_tokens=max_tokens,
        temperature=temperature,
        top_p=1.0,
        max_limit=4096,
        stop=["}"],
        response_format={"type": "json_object"},
        max_workers=1,
    )

    raw = (texts[0] if texts else "").strip()
    if raw.count("{") > raw.count("}"):
        raw += "}"

    parsed = parse_model_json(raw)

    if isinstance(parsed, dict):
        new_rules_escaped = (parsed.get("new_rules_text") or "").strip()
    else:
        new_rules_escaped = ""

    if not new_rules_escaped:
        new_rules_escaped = extract_json_string_field(raw, "new_rules_text").strip()

    if debug:
        print("\n[debug] STEP_B_RAW_HEAD:\n", raw[:1000])
        print("[debug] STEP_B_NEW_RULES_ESCAPED_HEAD:\n", new_rules_escaped[:400])

    if not new_rules_escaped or len(new_rules_escaped) < 80:
        return ""

    if "\\n" in new_rules_escaped:
        new_rules = new_rules_escaped.replace("\\n", "\n")
    else:
        new_rules = new_rules_escaped

    if len(new_rules) > max_allowed_len:
        if debug:
            print(f"[debug] StepB output too long: {len(new_rules)} > {max_allowed_len}")
        return ""

    if new_rules.strip() == current_rules_text.strip():
        return ""

    return new_rules


# =========================================================
# 11) 两步法生成候选规则
# =========================================================
def llm_propose_new_rules_text_2step(
    client: QianfanChatClient,
    current_rules_text: str,
    metrics_summary: str,
    badcases: List[Dict[str, Any]],
    max_badcases: int = 60,
    temperature_a: float = 0.2,
    temperature_b: float = 0.2,
    max_tokens_a: int = 3000,
    max_tokens_b: int = 2200,
    debug: bool = False,
    seed: int = 42,
) -> str:
    analysis = llm_error_analysis(
        client=client,
        current_rules_text=current_rules_text,
        current_metrics_summary=metrics_summary,
        badcases=badcases,
        max_badcases=max_badcases,
        temperature=temperature_a,
        max_tokens=max_tokens_a,
        debug=debug,
        seed=seed,
    )
    if not analysis:
        if debug:
            print("[debug] StepA failed, skip this candidate")
        return ""

    new_rules = llm_rewrite_rules_minimal(
        client=client,
        current_rules_text=current_rules_text,
        current_metrics_summary=metrics_summary,
        analysis=analysis,
        badcases=badcases,
        max_badcases=max_badcases,
        temperature=temperature_b,
        max_tokens=max_tokens_b,
        debug=debug,
        seed=seed,
    )
    return new_rules


# =========================================================
# 12) 单轮优化：生成多个候选，用 valid 选优
# =========================================================
def improve_rules_one_round(
    client: QianfanChatClient,
    train_set: List[Dict[str, Any]],
    valid_set: List[Dict[str, Any]],
    current_rules: str,
    batch_size: int,
    n_candidates: int = 4,
    debug: bool = False,
    seed: int = 42,
    max_workers: int = 16,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    base_train_metrics, base_bad, _ = run_eval_collect_badcases(
        client, train_set, current_rules, batch_size=batch_size, max_workers=max_workers, desc="round_base_train"
    )
    eval_set = valid_set if valid_set else train_set
    base_valid_metrics, _, _ = run_eval_collect_badcases(
        client, eval_set, current_rules, batch_size=batch_size, max_workers=max_workers, desc="round_base_valid"
    )

    best_rules = current_rules
    best_train_metrics = base_train_metrics
    best_valid_metrics = base_valid_metrics
    best_valid_score = score_metrics(base_valid_metrics)

    metrics_summary = build_metrics_summary(base_train_metrics)

    for k in range(n_candidates):
        print(f"[candidate {k + 1}/{n_candidates}] start propose")
        cand_rules = llm_propose_new_rules_text_2step(
            client=client,
            current_rules_text=current_rules,
            metrics_summary=metrics_summary,
            badcases=base_bad,
            max_badcases=60,
            temperature_a=0.2,
            temperature_b=0.2,
            max_tokens_a=3000,
            max_tokens_b=2200,
            debug=debug,
            seed=seed + k,
        )

        if not cand_rules:
            print(f"[candidate {k + 1}/{n_candidates}] empty/parse_failed/no_diff -> skip")
            continue

        cand_train_metrics, _, _ = run_eval_collect_badcases(
            client, train_set, cand_rules, batch_size=batch_size, max_workers=max_workers, desc=f"cand{k+1}_train"
        )
        cand_valid_metrics, _, _ = run_eval_collect_badcases(
            client, eval_set, cand_rules, batch_size=batch_size, max_workers=max_workers, desc=f"cand{k+1}_valid"
        )
        cand_valid_score = score_metrics(cand_valid_metrics)

        print(
            f"[candidate {k + 1}/{n_candidates}] "
            f"train_exact={cand_train_metrics['三分类精确匹配准确率']:.4f} "
            f"valid_exact={cand_valid_metrics['三分类精确匹配准确率']:.4f}"
        )

        if cand_valid_score > best_valid_score:
            best_rules = cand_rules
            best_train_metrics = cand_train_metrics
            best_valid_metrics = cand_valid_metrics
            best_valid_score = cand_valid_score
            print(f"[candidate {k + 1}/{n_candidates}] becomes new best")

    return best_rules, best_train_metrics, best_valid_metrics


# =========================================================
# 13) 主优化循环
# =========================================================
def optimize_rules(
    client: QianfanChatClient,
    train_set: List[Dict[str, Any]],
    valid_set: List[Dict[str, Any]],
    init_rules: str,
    rounds: int = 5,
    batch_size: int = 64,
    out_dir: str = ".",
    n_candidates: int = 4,
    debug: bool = False,
    seed: int = 42,
    max_workers: int = 16,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    os.makedirs(out_dir, exist_ok=True)

    print(f"[START] train={len(train_set)} valid={len(valid_set)}")

    best_rules = init_rules
    eval_set = valid_set if valid_set else train_set

    base_train_metrics, base_train_bad, _ = run_eval_collect_badcases(
        client, train_set, best_rules, batch_size=batch_size, max_workers=max_workers, desc="baseline_train"
    )
    base_valid_metrics, base_valid_bad, _ = run_eval_collect_badcases(
        client, eval_set, best_rules, batch_size=batch_size, max_workers=max_workers, desc="baseline_valid"
    )

    print(
        f"[baseline] "
        f"train_exact={base_train_metrics['三分类精确匹配准确率']:.4f}, train_bad={len(base_train_bad)} | "
        f"valid_exact={base_valid_metrics['三分类精确匹配准确率']:.4f}, valid_bad={len(base_valid_bad)}"
    )

    with open(os.path.join(out_dir, "rules_round_0.txt"), "w", encoding="utf-8") as f:
        f.write(best_rules)
    with open(os.path.join(out_dir, "best_rules.txt"), "w", encoding="utf-8") as f:
        f.write(best_rules)

    best_train_metrics = base_train_metrics
    best_valid_metrics = base_valid_metrics
    best_valid_score = score_metrics(base_valid_metrics)

    for r in range(1, rounds + 1):
        print(f"\n========== ROUND {r} ==========")

        curr_train_metrics, curr_train_bad, _ = run_eval_collect_badcases(
            client, train_set, best_rules, batch_size=batch_size, max_workers=max_workers, desc=f"round{r}_curr_train"
        )
        curr_valid_metrics, curr_valid_bad, _ = run_eval_collect_badcases(
            client, eval_set, best_rules, batch_size=batch_size, max_workers=max_workers, desc=f"round{r}_curr_valid"
        )
        curr_valid_score = score_metrics(curr_valid_metrics)

        print(
            f"[round {r}] "
            f"current train_exact={curr_train_metrics['三分类精确匹配准确率']:.4f} bad={len(curr_train_bad)} | "
            f"valid_exact={curr_valid_metrics['三分类精确匹配准确率']:.4f} bad={len(curr_valid_bad)}"
        )

        if not curr_train_bad:
            print("[stop] train 上没有 badcase，提前停止。")
            break

        cand_rules, cand_train_metrics, cand_valid_metrics = improve_rules_one_round(
            client=client,
            train_set=train_set,
            valid_set=valid_set,
            current_rules=best_rules,
            batch_size=batch_size,
            n_candidates=n_candidates,
            debug=debug,
            seed=seed + r * 1000,
            max_workers=max_workers,
        )
        cand_valid_score = score_metrics(cand_valid_metrics)

        with open(os.path.join(out_dir, f"rules_round_{r}.txt"), "w", encoding="utf-8") as f:
            f.write(cand_rules if cand_rules else best_rules)

        curr_valid_exact = curr_valid_metrics["三分类精确匹配准确率"]
        cand_valid_exact = cand_valid_metrics["三分类精确匹配准确率"]

        if cand_rules and (cand_valid_score > best_valid_score):
            print(
                f"[round {r}] ✅ valid improved: "
                f"valid_exact {curr_valid_exact:.4f} -> {cand_valid_exact:.4f} | "
                f"train_exact {curr_train_metrics['三分类精确匹配准确率']:.4f} -> "
                f"{cand_train_metrics['三分类精确匹配准确率']:.4f}"
            )
            best_rules = cand_rules
            best_train_metrics = cand_train_metrics
            best_valid_metrics = cand_valid_metrics
            best_valid_score = cand_valid_score

            with open(os.path.join(out_dir, "best_rules.txt"), "w", encoding="utf-8") as f:
                f.write(best_rules)
        else:
            print(f"[round {r}] ❌ valid 未提升，丢弃候选，保持当前规则。")

    with open(os.path.join(out_dir, "best_rules.txt"), "w", encoding="utf-8") as f:
        f.write(best_rules)

    return best_rules, best_train_metrics, best_valid_metrics


# =========================================================
# 14) CLI
# =========================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="中医养生意图识别 rules_text 自监督优化增强版（千帆 kimi-k2.5）")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="输入 JSON 文件路径")

    parser.add_argument(
        "--bearer-token",
        default=os.environ.get("QIANFAN_BEARER_TOKEN", ""),
        help="千帆 Bearer Token，也可通过环境变量 QIANFAN_BEARER_TOKEN 提供",
    )
    parser.add_argument("--base-url", default=QIANFAN_BASE_URL, help="千帆接口地址")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="千帆模型名，默认 kimi-k2.5")
    parser.add_argument("--timeout", type=int, default=120, help="单次请求超时秒数")
    parser.add_argument("--max-retries", type=int, default=4, help="单次请求最大重试次数")
    parser.add_argument("--max-workers", type=int, default=1, help="并发请求数")
    parser.add_argument("--min-interval-sec", type=float, default=1.3, help="两次请求最小间隔秒数")
    parser.add_argument("--req-log-every", type=int, default=20, help="每多少次请求打印一次请求统计")

    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--valid-ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-candidates", type=int, default=6)
    parser.add_argument("--out-dir", type=str, default="./yangsheng_prompt_opt_out")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


# =========================================================
# 15) main
# =========================================================
def main() -> None:
    args = parse_args()

    data = load_data(args.input)
    labeled_count = sum(1 for x in data if (x.get("人工确认") or "").strip())
    print(f"加载数据: {len(data)} 条，其中有标注 {labeled_count} 条")

    train_set, valid_set = split_train_valid(
        data=data,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
    )
    print(f"切分完成: train={len(train_set)} valid={len(valid_set)}")

    if len(train_set) == 0:
        raise ValueError("训练集为空，请检查数据或 valid_ratio。")
    if len(valid_set) == 0:
        print("[警告] valid 为空，将退化为只在 train 上挑规则，容易过拟合。")

    client = QianfanChatClient(
        bearer_token=args.bearer_token,
        model=args.model,
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=args.max_retries,
        debug=args.debug,
        min_interval_sec=args.min_interval_sec,
        req_log_every=args.req_log_every,
    )

    t0 = time.time()
    best_rules, best_train_metrics, best_valid_metrics = optimize_rules(
        client=client,
        train_set=train_set,
        valid_set=valid_set,
        init_rules=DEFAULT_RULES_TEXT,
        rounds=args.rounds,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
        n_candidates=args.n_candidates,
        debug=args.debug,
        seed=args.seed,
        max_workers=args.max_workers,
    )
    t1 = time.time()

    final_summary = {
        "best_train_metrics": best_train_metrics,
        "best_valid_metrics": best_valid_metrics,
        "best_rules_path": os.path.join(args.out_dir, "best_rules.txt"),
        "elapsed_sec": round(t1 - t0, 2),
        "train_size": len(train_set),
        "valid_size": len(valid_set),
        "best_valid_exact": round(score_metrics(best_valid_metrics), 4),
        "max_rule_expand_ratio": MAX_RULE_EXPAND_RATIO,
        "model": args.model,
        "base_url": args.base_url,
        "global_req_count": GLOBAL_REQ_COUNT,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "final_summary.json"), "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=2)

    print("\n========== DONE ==========")
    print(f"model = {args.model}")
    print(f"best_train_exact = {best_train_metrics['三分类精确匹配准确率']:.4f}")
    print(f"best_valid_exact = {best_valid_metrics['三分类精确匹配准确率']:.4f}")
    print(f"best_valid_exact(score) = {score_metrics(best_valid_metrics):.4f}")
    print(f"best_rules saved to: {os.path.join(args.out_dir, 'best_rules.txt')}")
    print(f"max_rule_expand_ratio = {MAX_RULE_EXPAND_RATIO}")
    print(f"global_req_count = {GLOBAL_REQ_COUNT}")
    print(f"elapsed: {t1 - t0:.2f}s")

    preview = best_rules.splitlines()[:20]
    print("\n[best_rules preview]")
    print("\n".join(preview))


if __name__ == "__main__":
    main()