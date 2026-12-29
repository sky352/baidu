#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
自动优化 rules_text 的闭环版本（vLLM）- 两步法稳定可解析版（StepA 归因 -> StepB 最小改动改规则）

在你原版基础上新增/修改点：
1) Step A：先让 LLM 做 error analysis（结构化输出 error_buckets/top_conflicts/must_not_change），不改规则
2) Step B：把 Step A 的分析结果喂回去，让 LLM 基于 bucket 做“最小改动”生成 new_rules_text
3) 仍保持：严格 JSON 可解析、规则文本在 JSON 字符串中用 \\n 表示换行（避免 json.loads 崩）
4) 增加：badcases 采样更稳（按 (gold,pred) 分桶采样，避免只取前 60 条偏置）
5) debug 可打印 StepA/StepB 的 raw 和解析结果

推荐用法：

CUDA_VISIBLE_DEVICES=4,5 python optimizer_module_b.py \
  --dev-csv /home/qianxiyu/prompt_coldstart/data/train.csv\
  --model-path /home/qianxiyu/Qwen3-30B-A3B-Instruct-2507\
  --rounds 5 \
  --batch-size 128 \
  --tp-size 2 \
  --out-dir ./prompt_opt_out \
  --n-candidates 8 \
  --valid-ratio 0.5 \
  --debug
"""

import os
import csv
import json
import time
import argparse
import random
import re
from typing import List, Dict, Any, Tuple, Optional

from vllm import LLM, SamplingParams


# =========================================================
# 0) 读取 dev.csv: query,label 或 query,query_type,label
# =========================================================
def load_dev_from_csv(path: str) -> List[Dict[str, Any]]:
    """
    支持两种表头：
    1) query,label
    2) query,query_type,label   (query_type 可选)
    """
    data: List[Dict[str, Any]] = []
    if path.lower().endswith((".xlsx", ".xls")):
        try:
            import pandas as pd  # type: ignore
        except Exception as exc:
            raise RuntimeError("读取 xlsx 需要 pandas/openpyxl") from exc

        df = pd.read_excel(path, engine="openpyxl")
        for _, row in df.iterrows():
            q = str(row.get("query", "")).strip()
            if not q:
                continue
            gold = str(row.get("label", "")).strip()
            qt = str(row.get("query_type", "UNKNOWN")).strip() or "UNKNOWN"
            data.append({"query": q, "query_type": qt, "gold": gold})
        return data

    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV 缺少表头。请使用 query,label 或 query,query_type,label 作为表头。")

        for row in reader:
            q = (row.get("query") or "").strip()
            if not q:
                continue
            gold = str((row.get("label") or "").strip())
            qt = (row.get("query_type") or "UNKNOWN").strip() or "UNKNOWN"
            data.append({"query": q, "query_type": qt, "gold": gold})
    return data


def split_train_valid(
    data: List[Dict[str, Any]],
    valid_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if valid_ratio <= 0:
        return data, []
    rnd = random.Random(seed)
    idx = list(range(len(data)))
    rnd.shuffle(idx)
    n_valid = int(len(data) * valid_ratio)
    valid_idx = set(idx[:n_valid])
    train = [data[i] for i in range(len(data)) if i not in valid_idx]
    valid = [data[i] for i in range(len(data)) if i in valid_idx]
    return train, valid


# =========================================================
# 1) Prompt：模板 + rules_text
# =========================================================
PROMPT_TEMPLATE = r"""
# 角色设定
你是一个专业的少儿编程顾问和意图理解专家，你的任务是根据用户输入的query，判断其是否为少儿编程课的目标人群，以及对少儿编程课的购买意向，并完成分类标注。

# 任务目标
基于用户query，精准识别目标人群属性与少儿编程课购买需求，将用户划分为<高意向>，<中意向>，<无意向>，<不确定>四个类别，为后续跟进提供明确依据。

## 背景知识

### 少儿编程目标人群

- 3-15孩子的父母（小学至初中阶段为主）。
- 80后、90后，年龄约在28-45岁之间。
- 地域集中在一二线城市以及部分发达的三线城市
- 有稳定收入和教育预算

### 少儿编程品牌

- 少儿编程工具: Scratch, ScratchJr, codeSpark Academy, Hopscotch, Tynker, 编程猫Kitten, 慧编程mBlock, Microsoft MakeCode, Code.org, Khan Academy, Swift Playgrounds
- 少儿编程品牌: 小码王, 编程猫, 童程童美, 核桃编程, 学而思编程, 西瓜创客, 猿编程, 妙小程, 极客晨星, VIPCODE, 和码编程, 代码星球, 傲梦编程

[RULES]
{rules_text}
[/RULES]

#输入数据
用户搜索query: {q}

#输出格式
只输出 JSON，不要包含多余文字或注释，例如：
{{
  "意图判别": "高意向" | "中意向" | "无意向" | "不确定",
  "判断理由": "用简短中文说明你做出这个判断的关键依据，例如出现了哪些关键词或表达了什么需求。"
}}

输出:
""".strip()


DEFAULT_RULES_TEXT = r"""
## 少儿编程课程意向规则

### 1. 高意向
判定依据：明确提及少儿编程课程，且表现出认知探索/价值评估/购买决策需求，或明确提到少儿编程品牌。
包含但不限于：
- 购买/决策咨询：报名、价格、试听、选课、对比（如“编程猫和猿编程哪个好”“一年多少钱”“怎么报名”）
- 概念/价值认知：少儿编程是什么、好处、升学帮助等
- 适配性评估：几岁学、零基础、学什么语言/工具合适
- 品牌明确出现：小码王、编程猫、童程童美、核桃编程、西瓜创客等

判定：意图判别 = 高意向

---
### 2. 中意向
判定依据：与少儿编程相关，但不满足高意向。
包含但不限于：
- 直接相关：明确与少儿编程相关但无购买决策信号
- 间接相关：未直接提少儿编程，但可合理迁移（如孩子对机器人感兴趣、提升逻辑思维能力）

判定：意图判别 = 中意向

---
### 3. 无意向
判定依据：与少儿编程课程完全无关，或包含明显拒绝/负面情绪，或无效输入。
包含但不限于：
- 完全无关话题：借用品牌词但指向非课程（如“核桃怎么吃”“猫怎么编程”恶作剧）
- 负面/拒绝：明确拒绝推销或辱骂
- 无效输入：乱码、无意义字符

判定：意图判别 = 无意向

---
### 4. 不确定
判定依据：query 过短/模糊，无法判断具体意图，缺少上下文。
包含但不限于：
- 缺少核心名词：多少钱、怎么报名、哪家好（未提编程或教育）
- 表达不完整：我想…、那个…

判定：意图判别 = 不确定
""".strip()


def build_prompt_for_query(sample: Dict[str, Any], rules_text: str) -> str:
    q = (sample.get("query") or "").strip()
    return PROMPT_TEMPLATE.format(q=q, rules_text=rules_text)


# =========================================================
# 2) JSON 解析（robust）
# =========================================================
def parse_model_json(text: str) -> dict:
    """
    尽量从模型输出里解析出 JSON object。
    """
    if not text:
        return {}

    cleaned = text.strip()

    # 去掉 ``` 包裹
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 尝试 json_repair（可选依赖）
    try:
        from json_repair import repair_json  # type: ignore
        repaired = repair_json(cleaned, return_objects=False)
        return json.loads(repaired)
    except Exception:
        pass

    # 从文本中截取 {...} 片段尝试解析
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
    """
    Best-effort extraction of a JSON string field without full parsing.
    Handles escaped quotes and backslashes.
    """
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


# =========================================================
# 3) 批量生成（支持 length 截断重试 + stop）
# =========================================================
def safe_generate_batch(
    llm: LLM,
    prompts: List[str],
    init_max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_limit: int = 2048,
    stop: Optional[List[str]] = None,
) -> List[str]:
    remaining_indices = list(range(len(prompts)))
    results = [""] * len(prompts)
    max_tokens = init_max_tokens
    current_prompts = prompts[:]

    while remaining_indices:
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        outputs = llm.generate(current_prompts, sampling_params)

        next_round_prompts = []
        next_round_indices = []

        for i, output in enumerate(outputs):
            global_idx = remaining_indices[i]
            text = output.outputs[0].text if output.outputs else ""
            finish_reason = output.outputs[0].finish_reason if output.outputs else None

            if finish_reason == "length":
                next_round_prompts.append(prompts[global_idx])
                next_round_indices.append(global_idx)
            else:
                results[global_idx] = text

        if not next_round_prompts:
            break

        remaining_indices = next_round_indices
        current_prompts = next_round_prompts
        max_tokens *= 2
        if max_tokens > max_limit:
            break

    return results


# =========================================================
# 4) 推理 + badcase
# =========================================================
def infer_strength_batch(
    llm: LLM,
    batch: List[Dict[str, Any]],
    rules_text: str,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> List[Dict[str, Any]]:
    prompts = [build_prompt_for_query(x, rules_text) for x in batch]

    # 评测任务：尽量在 JSON 结束 "}" 停止
    texts = safe_generate_batch(
        llm,
        prompts,
        init_max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        max_limit=512,
        stop=["}"],
    )

    # stop 会把 '}' 吃掉，这里做一次补全（仅当看起来缺 '}'）
    fixed_texts: List[str] = []
    for t in texts:
        tt = (t or "").strip()
        if tt.count("{") > tt.count("}"):
            tt = tt + "}"
        fixed_texts.append(tt)

    out: List[Dict[str, Any]] = []
    for x, raw in zip(batch, fixed_texts):
        parsed = parse_model_json(raw)
        inten = str((parsed.get("意图判别", "") or "")).strip()
        out.append(
            {
                "query": x.get("query", ""),
                "query_type": x.get("query_type", "UNKNOWN"),
                "gold": str(x.get("gold", "")).strip(),
                "pred": inten,
                "raw_output": raw,
            }
        )
    return out


def eval_on_dev_collect_badcases(
    llm: LLM,
    dev: List[Dict[str, Any]],
    rules_text: str,
    batch_size: int = 128,
) -> Tuple[float, List[Dict[str, Any]]]:
    all_preds: List[Dict[str, Any]] = []
    for start in range(0, len(dev), batch_size):
        batch = dev[start: start + batch_size]
        all_preds.extend(infer_strength_batch(llm, batch, rules_text))

    total = len(all_preds)
    correct = 0
    badcases: List[Dict[str, Any]] = []

    for r in all_preds:
        gold = r["gold"]
        pred = r["pred"]
        if gold and pred == gold:
            correct += 1
        else:
            badcases.append(
                {
                    "query": r["query"],
                    "query_type": r["query_type"],
                    "gold": gold,
                    "pred": pred,
                    "raw_snippet": (r["raw_output"] or "")[:240],
                }
            )

    acc = correct / total if total else 0.0
    return acc, badcases


# =========================================================
# 4.5) badcases 分桶采样（关键：避免只取前 N 条偏置）
# =========================================================
def sample_badcases_stratified(
    badcases: List[Dict[str, Any]],
    max_badcases: int = 60,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    按 (gold, pred) 分桶，每桶均匀抽样，提升覆盖。
    """
    if len(badcases) <= max_badcases:
        return badcases

    rnd = random.Random(seed)
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for x in badcases:
        key = (str(x.get("gold", "")).strip(), str(x.get("pred", "")).strip())
        buckets.setdefault(key, []).append(x)

    keys = list(buckets.keys())
    rnd.shuffle(keys)

    # 每桶先抽一个，尽量覆盖
    picked: List[Dict[str, Any]] = []
    for k in keys:
        if buckets[k]:
            picked.append(rnd.choice(buckets[k]))
        if len(picked) >= max_badcases:
            return picked

    # 余量再按桶轮询补齐
    while len(picked) < max_badcases:
        progressed = False
        for k in keys:
            if len(picked) >= max_badcases:
                break
            if buckets[k]:
                picked.append(rnd.choice(buckets[k]))
                progressed = True
        if not progressed:
            break

    # 去重（按 query+gold+pred）
    seen = set()
    uniq = []
    for x in picked:
        sig = (x.get("query", ""), x.get("gold", ""), x.get("pred", ""))
        if sig in seen:
            continue
        seen.add(sig)
        uniq.append(x)
    return uniq[:max_badcases]


# =========================================================
# 5) Step A: error analysis（结构化归因，不改规则）
# =========================================================
def llm_error_analysis(
    llm: LLM,
    current_rules_text: str,
    badcases: List[Dict[str, Any]],
    max_badcases: int = 60,
    temperature: float = 0.2,
    max_tokens: int = 6000,
    debug: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    输出结构：
    {
      "error_buckets":[{"name":..., "pattern":..., "fix_hint":...}, ...],
      "top_conflicts":[...],
      "must_not_change":[...]
    }
    失败返回 {}。
    """
    sample = sample_badcases_stratified(badcases, max_badcases=max_badcases, seed=seed)

    badcases_json = json.dumps(
        [{"query": x["query"], "gold": x.get("gold", ""), "pred": x.get("pred", "")} for x in sample],
        ensure_ascii=False,
    )

    prompt = r"""
你是“规则诊断工程师”。任务：阅读 CURRENT_RULES 和 BADCASES，做“错误类型归因总结”，不允许改写规则。

硬约束（非常重要）：
1) 你必须输出【唯一一个】JSON 对象，且 JSON 之外不得有任何字符
2) JSON 必须可被 json.loads 解析（严格 JSON）
3) 字段必须且只能包含：error_buckets, top_conflicts, must_not_change
4) error_buckets 是数组，每个元素必须包含 name, pattern, fix_hint 三个字段
5) pattern 用“可匹配的语言模式/关键词集合”描述（不要写长段文字）
6) fix_hint 用“如何改规则的最小建议”描述（不要直接给新规则全文）
7) top_conflicts：列出最容易混淆的 3~8 对类别/强度（如 0 vs 2，1 vs 2）及其典型触发词
8) must_not_change：列出必须保持不变的点（如意图类别含义、已有明显正确的规则边界）

[CURRENT_RULES]
{current_rules}
[/CURRENT_RULES]

[BADCASES]
{badcases}
[/BADCASES]

只输出 JSON，例如：
{{
  "error_buckets":[{{"name":"上市问法混淆","pattern":"是否上市|在哪上市|上市时间|IPO进度","fix_hint":"区分纯事实查询与投资判断"}}],
  "top_conflicts":["0vs2: 是否上市 vs 上市进度/利好","1vs2: 财务科目金额 vs 估值/财务分析"],
  "must_not_change":["强度定义不变","证券开户/行情走势仍为3"]
}}
""".strip()

    final_prompt = prompt.format(current_rules=current_rules_text, badcases=badcases_json)

    texts = safe_generate_batch(
        llm,
        [final_prompt],
        init_max_tokens=max_tokens,
        temperature=temperature,
        top_p=1.0,
        max_limit=2048,
        stop=None,
    )

    raw = (texts[0] if texts else "").strip()
    parsed = parse_model_json(raw)

    if debug:
        print("\n[debug] STEP_A_RAW_HEAD:\n", raw[:800])
        if isinstance(parsed, dict):
            print("[debug] STEP_A_KEYS:", list(parsed.keys()))
        else:
            print("[debug] STEP_A_PARSED_TYPE:", type(parsed))

    if not isinstance(parsed, dict):
        return {}

    # 轻度校验字段
    need_keys = {"error_buckets", "top_conflicts", "must_not_change"}
    if not need_keys.issubset(set(parsed.keys())):
        return {}

    if not isinstance(parsed.get("error_buckets"), list) or len(parsed.get("error_buckets")) == 0:
        return {}

    return parsed


# =========================================================
# 6) Step B: rule rewrite（带约束，按 bucket 做最小改动）
# =========================================================
def llm_rewrite_rules_minimal(
    llm: LLM,
    current_rules_text: str,
    analysis: Dict[str, Any],
    badcases: List[Dict[str, Any]],
    max_badcases: int = 60,
    temperature: float = 0.2,
    max_tokens: int = 4000,
    debug: bool = False,
    seed: int = 42,
) -> str:
    """
    返回完整 new_rules_text（字符串，内部为真实换行）。
    失败则返回 ""。
    """
    # 再喂一点点“代表性 badcases”（可选，但建议保留用于定位）
    sample = sample_badcases_stratified(badcases, max_badcases=max_badcases, seed=seed)
    badcases_json = json.dumps(
        [{"query": x["query"], "gold": x.get("gold", ""), "pred": x.get("pred", "")} for x in sample],
        ensure_ascii=False,
    )
    analysis_json = json.dumps(analysis, ensure_ascii=False)

    prompt = r"""
你是“规则工程师”。任务：基于 STEP_A_ANALYSIS 中的错误桶（error_buckets），对 CURRENT_RULES 做“最小改动”以提升准确率。
注意：你不是写作文；你必须精确修改边界规则，减少歧义，并保持规则尽量短。

硬约束（非常重要）：
1) 你必须输出【唯一一个】JSON 对象，且 JSON 之外不得有任何字符
2) JSON 必须可被 json.loads 解析（严格 JSON）
3) 字段必须且只能包含：new_rules_text
4) new_rules_text 是“完整规则文本”（不是补丁），尽量复用原规则结构与编号
5) new_rules_text 在 JSON 字符串中表达换行：必须使用字符序列 "\n" 表示换行（禁止输出真实换行）
6) 新增规则最多 8 条；优先“改边界/加例外/补充判定条件”，不要大改整体结构
7) 意图类别定义不变（高/中/无/不确定 含义不改）
8) 必须有差异：new_rules_text 必须与 CURRENT_RULES 不同（至少 1 处明确修改）
9) 必须遵守 must_not_change（来自 STEP_A_ANALYSIS）
10) 修改要覆盖 error_buckets 的主要问题：至少对每个 bucket 给出对应修复（可以合并多个 bucket）

[STEP_A_ANALYSIS]
{analysis}
[/STEP_A_ANALYSIS]

[CURRENT_RULES]
{current_rules}
[/CURRENT_RULES]

[REPRESENTATIVE_BADCASES]
{badcases}
[/REPRESENTATIVE_BADCASES]

只输出 JSON，例如：
{{"new_rules_text":"第一行\n第二行\n第三行"}}
""".strip()

    final_prompt = prompt.format(
        analysis=analysis_json,
        current_rules=current_rules_text,
        badcases=badcases_json,
    )

    # 注意：StepB 不能用 stop=["}"]，因为 new_rules_text 内部可能包含 '}'，
    # 会导致 JSON 在规则文本中途被提前截断。让模型完整输出整个 JSON 对象。
    texts = safe_generate_batch(
        llm,
        [final_prompt],
        init_max_tokens=max_tokens,
        temperature=temperature,
        top_p=1.0,
        max_limit=4096,
        stop=None,
    )

    raw = (texts[0] if texts else "").strip()
    parsed = parse_model_json(raw)
    if isinstance(parsed, dict):
        new_rules_escaped = (parsed.get("new_rules_text") or "").strip()
    else:
        new_rules_escaped = ""
    if not new_rules_escaped:
        new_rules_escaped = extract_json_string_field(raw, "new_rules_text").strip()

    if debug:
        print("\n[debug] STEP_B_RAW_HEAD:\n", raw[:800])
        if isinstance(parsed, dict):
            print("[debug] STEP_B_KEYS:", list(parsed.keys()))
        print("[debug] STEP_B_NEW_RULES_ESCAPED_HEAD:", new_rules_escaped[:250])

    if not new_rules_escaped or len(new_rules_escaped) < 80:
        return ""

    # json.loads 后通常 "\n" 会变成真实换行；若模型输出了 "\\n"，再替换一次
    if "\\n" in new_rules_escaped:
        new_rules = new_rules_escaped.replace("\\n", "\n")
    else:
        new_rules = new_rules_escaped

    if new_rules.strip() == current_rules_text.strip():
        return ""

    return new_rules


# =========================================================
# 7) 候选生成：StepA + StepB 合并成一条“提议新规则”的函数
# =========================================================
def llm_propose_new_rules_text_2step(
    llm: LLM,
    current_rules_text: str,
    badcases: List[Dict[str, Any]],
    max_badcases: int = 60,
    temperature_a: float = 0.2,
    temperature_b: float = 0.2,
    max_tokens_a: int = 3000,
    max_tokens_b: int = 2000,
    debug: bool = False,
    seed: int = 42,
) -> str:
    analysis = llm_error_analysis(
        llm=llm,
        current_rules_text=current_rules_text,
        badcases=badcases,
        max_badcases=max_badcases,
        temperature=temperature_a,
        max_tokens=max_tokens_a,
        debug=debug,
        seed=seed,
    )
    if not analysis:
        if debug:
            print("[debug] StepA failed -> skip candidate")
        return ""

    new_rules = llm_rewrite_rules_minimal(
        llm=llm,
        current_rules_text=current_rules_text,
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
# 8) 一轮提升：search + select
# =========================================================
def improve_rules_one_round(
    llm: LLM,
    train_set: List[Dict[str, Any]],
    valid_set: List[Dict[str, Any]],
    current_rules: str,
    batch_size: int,
    base_train_acc: float,
    base_valid_acc: float,
    base_bad: List[Dict[str, Any]],
    n_candidates: int = 4,
    max_tokens_a: int = 1200,
    debug: bool = False,
    seed: int = 42,
) -> Tuple[str, float, float]:
    """
    基于调用方已算好的 baseline（base_train_acc/base_valid_acc/base_bad）产出候选 rules；
    用 valid_set 选最好的；若没有 valid_set 就用 train_set 选。
    返回：best_rules, best_train_acc, best_valid_acc
    """
    eval_set = valid_set if valid_set else train_set

    best_rules = current_rules
    best_train_acc = base_train_acc
    best_valid_acc = base_valid_acc

    # 每轮生成多个候选，做“搜索 + 选择”
    for k in range(n_candidates):
        cand_rules = llm_propose_new_rules_text_2step(
            llm=llm,
            current_rules_text=current_rules,
            badcases=base_bad,
            max_badcases=60,
            temperature_a=0.2,
            temperature_b=0.2,
            max_tokens_a=max_tokens_a,
            max_tokens_b=1800,
            debug=debug,
            seed=seed + k,
        )
        if not cand_rules:
            print(f"    [candidate {k+1}/{n_candidates}] (empty / parse_failed / no_diff) -> skip")
            continue

        cand_train_acc, _ = eval_on_dev_collect_badcases(llm, train_set, cand_rules, batch_size=batch_size)
        cand_valid_acc, _ = eval_on_dev_collect_badcases(llm, eval_set, cand_rules, batch_size=batch_size)

        # 以 valid_acc 为主（泛化）；valid 持平时用 train_acc 做次级排序
        if (cand_valid_acc > best_valid_acc) or (
            cand_valid_acc == best_valid_acc and cand_train_acc > best_train_acc
        ):
            best_rules = cand_rules
            best_train_acc = cand_train_acc
            best_valid_acc = cand_valid_acc

        print(f"    [candidate {k+1}/{n_candidates}] train={cand_train_acc:.4f} valid={cand_valid_acc:.4f}")

    return best_rules, best_train_acc, best_valid_acc


# =========================================================
# 9) 主循环：只保留“真提升”的规则
# =========================================================
def optimize_rules(
    llm: LLM,
    train_set: List[Dict[str, Any]],
    valid_set: List[Dict[str, Any]],
    init_rules: str,
    rounds: int = 5,
    batch_size: int = 128,
    out_dir: str = ".",
    n_candidates: int = 4,
    max_tokens_a: int = 1200,
    debug: bool = False,
    seed: int = 42,
) -> Tuple[str, float, float]:
    os.makedirs(out_dir, exist_ok=True)

    best_rules = init_rules
    eval_set = valid_set if valid_set else train_set

    # baseline
    base_train_acc, base_train_bad = eval_on_dev_collect_badcases(llm, train_set, best_rules, batch_size=batch_size)
    base_valid_acc, base_valid_bad = eval_on_dev_collect_badcases(llm, eval_set, best_rules, batch_size=batch_size)

    print(
        f"[baseline] train_acc={base_train_acc:.4f}, train_bad={len(base_train_bad)} | "
        f"valid_acc={base_valid_acc:.4f}, valid_bad={len(base_valid_bad)}"
    )

    with open(os.path.join(out_dir, "rules_round_0.txt"), "w", encoding="utf-8") as f:
        f.write(best_rules)
    with open(os.path.join(out_dir, "best_rules.txt"), "w", encoding="utf-8") as f:
        f.write(best_rules)

    best_train_acc = base_train_acc
    best_valid_acc = base_valid_acc

    for r in range(1, rounds + 1):
        curr_train_acc, curr_train_bad = eval_on_dev_collect_badcases(llm, train_set, best_rules, batch_size=batch_size)
        curr_valid_acc, curr_valid_bad = eval_on_dev_collect_badcases(llm, eval_set, best_rules, batch_size=batch_size)

        print(
            f"[round {r}] current train={curr_train_acc:.4f} bad={len(curr_train_bad)} | "
            f"valid={curr_valid_acc:.4f} bad={len(curr_valid_bad)}"
        )

        if not curr_train_bad:
            print("[stop] no badcases on train, done.")
            break

        cand_rules, cand_train_acc, cand_valid_acc = improve_rules_one_round(
            llm=llm,
            train_set=train_set,
            valid_set=valid_set,
            current_rules=best_rules,
            batch_size=batch_size,
            base_train_acc=curr_train_acc,
            base_valid_acc=curr_valid_acc,
            base_bad=curr_train_bad,
            n_candidates=n_candidates,
            max_tokens_a=max_tokens_a,
            debug=debug,
            seed=seed + r * 1000,
        )

        # 保存本轮候选（即使没提升也保存，便于对比）
        with open(os.path.join(out_dir, f"rules_round_{r}.txt"), "w", encoding="utf-8") as f:
            f.write(cand_rules if cand_rules else best_rules)

        # 关键：用“本轮 current 的 curr_valid_acc”做对比，避免 best_valid_acc 滞后引发假提升
        if cand_rules and (cand_valid_acc > curr_valid_acc):
            print(
                f"[round {r}] ✅ improved valid: {curr_valid_acc:.4f} -> {cand_valid_acc:.4f} "
                f"(train {curr_train_acc:.4f}->{cand_train_acc:.4f})"
            )
            best_rules = cand_rules
            best_train_acc = cand_train_acc
            best_valid_acc = cand_valid_acc
            with open(os.path.join(out_dir, "best_rules.txt"), "w", encoding="utf-8") as f:
                f.write(best_rules)
        else:
            print(f"[round {r}] ❌ no improvement on valid (keep current_valid={curr_valid_acc:.4f})")

    # 最终落盘
    with open(os.path.join(out_dir, "best_rules.txt"), "w", encoding="utf-8") as f:
        f.write(best_rules)

    return best_rules, best_train_acc, best_valid_acc


# =========================================================
# 10) CLI
# =========================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dev-csv", required=True, help="dev.csv，至少包含 query,label 两列")
    p.add_argument("--model-path", required=True, help="vLLM 模型路径")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--out-dir", type=str, default="./prompt_opt_out")
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument("--gpu-mem", type=float, default=0.85, help="gpu_memory_utilization")
    p.add_argument("--valid-ratio", type=float, default=0.5, help="划分验证集比例(0表示不划分)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-candidates", type=int, default=8, help="每轮候选规则数量")
    p.add_argument("--max-tokens-a", type=int, default=3000, help="StepA max_tokens")
    p.add_argument("--max-model-len", type=int, default=81920)
    p.add_argument("--debug", action="store_true", help="打印 StepA/StepB 的 raw 输出与解析信息")
    return p.parse_args()


def main():
    args = parse_args()
    dev = load_dev_from_csv(args.dev_csv)
    print(f"Loaded dev: {len(dev)} rows")

    train_set, valid_set = split_train_valid(dev, valid_ratio=args.valid_ratio, seed=args.seed)
    print(f"Split: train={len(train_set)} valid={len(valid_set)}")

    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        tensor_parallel_size=args.tp_size,
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
    )

    t0 = time.time()
    best_rules, best_train_acc, best_valid_acc = optimize_rules(
        llm=llm,
        train_set=train_set,
        valid_set=valid_set,
        init_rules=DEFAULT_RULES_TEXT,
        rounds=args.rounds,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
        n_candidates=args.n_candidates,
        max_tokens_a=args.max_tokens_a,
        debug=args.debug,
        seed=args.seed,
    )
    t1 = time.time()

    print("\n========== DONE ==========")
    print(f"best_train_acc = {best_train_acc:.4f}")
    print(f"best_valid_acc = {best_valid_acc:.4f}")
    print(f"best_rules saved to: {os.path.join(args.out_dir, 'best_rules.txt')}")
    print(f"elapsed: {t1 - t0:.2f}s")

    # 打印一点点规则头部，方便快速确认
    preview = best_rules.splitlines()[:20]
    print("\n[best_rules preview]")
    print("\n".join(preview))


if __name__ == "__main__":
    main()
