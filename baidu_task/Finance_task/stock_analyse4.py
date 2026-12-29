#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import argparse
import time
from typing import List, Dict, Any
from vllm import LLM, SamplingParams
import csv
def load_query_data_from_csv(input_path: str):
    """
    输入 CSV 文件，至少包含 query, query_type 两列
    """
    items = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = (row.get("query") or "").strip()
            if not q:
                continue
            items.append({
                "query": q,
                "query_type": (row.get("query_type") or "").strip(),
            })
    return items
# ===========================
# 1. 加载数据：输入必须是 list[query]
# ===========================
def load_query_data(input_path: str):
    """
    兼容两种 JSON 输入：
    1) query 粒度 list:
       [{"query":"...", "query_type":"...", "location":"..."}]
    2) user 粒度 list:
       [{"user_info":{"user_id":"..."},
         "query_info":[{"query":"...", "query_type":"..."}]}]
    """
    import json
    from typing import List, Dict, Any

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items: List[Dict[str, Any]] = []

    if not isinstance(data, list):
        return items

    for x in data:
        if not isinstance(x, dict):
            continue

        # Case 1: 已经是 query 粒度
        if "query" in x:
            q = (x.get("query") or "").strip()
            if not q:
                continue
            items.append({
                "query": q,
                "query_type": (x.get("query_type") or "").strip(),
                "location": (x.get("location") or "").strip(),
                # 可选：保留 user_id（如果有）
                "user_id": ((x.get("user_info") or {}).get("user_id") or "").strip()
            })
            continue

        # Case 2: user 粒度：从 query_info 里展开
        qlist = x.get("query_info")
        if isinstance(qlist, list):
            user_id = ((x.get("user_info") or {}).get("user_id") or "").strip()
            for qi in qlist:
                if not isinstance(qi, dict):
                    continue
                q = (qi.get("query") or "").strip()
                if not q:
                    continue
                items.append({
                    "query": q,
                    "query_type": (qi.get("query_type") or "").strip(),
                    "location": "",   # 你原数据没有 location
                })

    return items

def safe_generate_batch(
    llm,
    prompts: List[str],
    init_max_tokens=256,
    temperature=0.0,
    top_p=1.0,
    max_limit=1024
):
    remaining_indices = list(range(len(prompts)))
    results = [""] * len(prompts)
    max_tokens = init_max_tokens
    current_prompts = prompts[:]
    while remaining_indices:
        print(f"[safe_generate_batch] 本轮推理 {len(current_prompts)} 条 | max_tokens={max_tokens}")

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p
        )
        outputs = llm.generate(current_prompts, sampling_params)
        next_round_prompts = []
        next_round_indices = []
        for i, output in enumerate(outputs):
            global_idx = remaining_indices[i]
            text = output.outputs[0].text if output.outputs else ""
            finish_reason = output.outputs[0].finish_reason if output.outputs else None
            if finish_reason == "length":
                print(f"[警告] prompt[{global_idx}] 输出截断，将提升 max_tokens 重跑")
                next_round_prompts.append(prompts[global_idx])
                next_round_indices.append(global_idx)
            else:
                results[global_idx] = text
        if not next_round_prompts:
            break
        remaining_indices = next_round_indices
        current_prompts = next_round_prompts
        max_tokens *= 2
        if max_tokens > 1024:
            print(f"[终止] 已达最大 max_tokens={max_limit}，仍有部分未完整生成。")
            break

    return results
# ===========================
# 2. 构造 Prompt：单条 query
# ===========================
def build_prompt_for_query(sample: Dict[str, Any]) -> str:
    q = (sample.get("query") or "").strip()
    qt = (sample.get("query_type") or "").strip()
    return f"""
【角色设定】
你是一个资深的数据分析师，擅长从用户的文本行为中挖掘其潜在投资倾向。你的分析逻辑严谨、判断依据明确、输出格式稳定。

【任务目标】
给定“同一个用户”的多条搜索 query 记录，你需要：
1. 对每条 query 判断该用户在这条 query 上是否具备以下任一行为倾向：
   - 买股票
   - 交易股票
   - 学习股票投资

【股票相关语义分类（用于意图判断）】
【1】证券服务类（高优先级）
行为含义：开户、权限、券商服务、交易操作
关键词参考：
证券、开户、证券开户、炒股开户、证券账户
操作权限、交易权限
证券官网、券商 APP、证券投资类官网网址、手续费
→ 命中此类语义 = 强买股意向
→ “是否有股票意向” = 是
→ “语义优先级” = 高
→ “股票意向强度” = 高
包括但不限于新股申购、打新、中签率等与新股交易直接相关的行为，均属于强投资语义 → 判定为“是（高优先级，高意向强度）”。

【2】股票建议类（高优先级）
行为含义：询问买什么、哪个股票好、收益多少
关键词参考：
股市、市场、股票
概念股、基金
排行榜、热榜
哪个好、值得买、能赚多少
大跌、涨停、跌停、暴涨
单位“元”“块”等与股价讨论相关表达
→ 通常代表用户正在考虑交易
→ “是否有股票意向” = 是
→ “语义优先级” = 高
→ “股票意向强度” = 高
炒股群、股票交流群、荐股群、带单群、股友群
→ 若这些内容明确用于股票：
   “是否有股票意向” = 是
   “语义优先级” = 低
   “股票意向强度” = 低

【3】行情分析类（高优先级）
涉及价格/走势/行情：
股票代码、基金代码
今日股价、走势、行情、指数（上证指数）、利好/利空，停牌
XXX 为什么涨/为什么跌。涉及股票买卖点
→ 通常代表交易行为倾向
→ “是否有股票意向” = 是
→ “语义优先级” = 高
→ “股票意向强度” = 高

【4】基本面分析类（中优先级）
行为含义：公司研究 / 商业分析
关键词参考：
基本面、财务数据
公司名称（仅出现公司名 ≠ 基本面分析，要明确涉及“基本面信息”才算）
重组、并购、持股、合伙、资本
市值、估值、IPO、中报、年报、季报
上市、投资、战略
→ 通常代表用户在收集投资研究信息
→ “是否有股票意向” = 是
→ “语义优先级” = 中
→ “股票意向强度” = 中

【上市规则】
只有当用户询问上市相关内容具有投资目的时，才计入投资意向。
以下属于 强投资语义（中优先级），一律视为“有股票意向”：
“预计上市时间”
“上市后股价/估值影响”
“上市利好吗”
“发行价、募资用途、IPO 分析”等
凡用户主动询问“上市时间”，均视为用户在判断上市前景、IPO 机会，必然包含投资动机：
→ “是否有股票意向” = 是
→ “语义优先级” = 中
→ “股票意向强度” = 中

以下属于中性信息查询（默认无投资意图）：
仅询问“是否上市”“在哪上市”，且未出现任何投资目的：
→ “是否有股票意向” = 否
→ “语义优先级” = 低
→ “股票意向强度” = 无

若仅查询某上市公司单一财务科目金额（如审计费、内控审计费、财务费用等），视为“弱投资研究”：
→ “是否有股票意向” = 是
→ “语义优先级” = 低
→ “股票意向强度” = 低

【5】泛投资建议类（中优先级）
行为含义：投资相关但不局限于股票
关键词参考：
黄金、白银、金价
期货、国债、指数
杠杆、铂金、金条
美国股市、美股、港股
→ 若 query 同时明确涉及以上泛投资建议类投资语义（即使不包含股票语义也可以算作中等强度意图）：
   “是否有股票意向” = 是
   “语义优先级” = 中
   “股票意向强度” = 中

量化投资、量化策略、投顾、资金投入并与股票相关的均属于证券投资行为：
→ 默认“是否有股票意向” = 是
→ “语义优先级” = 中
→ “股票意向强度” = 中

【6】技术学习类（低优先级）
只有当 query 学习的“方法/指标/策略”明确属于股票领域时，才判为技术学习类。
必须包含以下特征之一：
股票技术指标（MACD / KDJ / RSI）
K线、量价关系
买点卖点原理
股票风险判断
股票交易策略
股票图形分析
→ 若 query 同时明确涉及以上跟股票相关的技术类投资语义：
   “是否有股票意向” = 是
   “语义优先级” = 低
   “股票意向强度” = 低

若学习的技巧与股票无关（如赌博策略、游戏算法、生活技巧），必须判定为：
→ “是否有股票意向” = 否
→ “语义优先级” = 低
→ “股票意向强度” = 无

### 7. 其他（无意向）
判定原则
凡是未明确体现以上任一行为倾向且与股票不相关的 query，均判定为无股票意向：
包括但不限于：
不包含明确投资、交易、分析、学习意图的查询
判定
股票意向强度为无


【语义优先级 与 股票意向强度】
- “语义优先级”只由所属语义分类决定：高/中/低。
- “股票意向强度”用于描述该条 query 的股票意向强弱：高/中/低/无。
- 即使“是否有股票意向”=否，也可以有“语义优先级”（例如泛投资类但不涉及股票）。

-----------------------------

## 当前 Query
query: {q}
query_type: {qt}

-----------------------------

# 输出要求
- 你必须只输出一个合法 JSON 对象，不要输出任何多余文字。
- 不要使用 ```json 或 ``` 包裹，不要输出代码块。
- 判断理由尽量精简，不要超过15个字
- JSON 结构必须严格为下面俩个字段，不能多也不能少：

{{
    "股票意向强度": "高意向" | "中意向" | "低意向" | "无意向",
    "判断理由": "……",
}}
请直接给出上述 JSON。
"""


# ===========================
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> dict:
    if not text:
        return {}

    cleaned = text.strip()

    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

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
                    candidates.append(cleaned[start_idx:i+1])
                    start_idx = None

    if not candidates:
        return {}

    last_valid = None
    for cand in candidates:
        try:
            last_valid = json.loads(cand)
        except Exception:
            continue
    return last_valid or {}


# ===========================
# 4. 按“单条 query”推理：返回 list
# ===========================
def run_inference(
    data: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 64,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
) -> List[Dict[str, Any]]:
    n = len(data)
    print(f"共 {n} 条 query，batch_size={batch_size}")
    print(f"加载模型：{model_path}")

    t_global0 = time.time()

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=tensor_parallel_size,
        enable_prefix_caching=True
    )

    results: List[Dict[str, Any]] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = data[start:end]

        prompts = [build_prompt_for_query(x) for x in batch]

        t0 = time.time()
        texts = safe_generate_batch(
            llm,
            prompts,
            init_max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            max_limit=4096
        )
        t1 = time.time()

        for i, raw in enumerate(texts):
            parsed = parse_model_json(raw)

            x = batch[i]
            out = {
                "query": x.get("query", ""),
                "query_type": x.get("query_type", ""),
                "prediction": {
                    "股票意向强度": parsed.get("股票意向强度", ""),
                },
                "model_json": parsed,
                "raw_output": raw.split("\n"),
            }
            results.append(out)

        print(f"[进度] {end}/{n} | batch={len(batch)} | 耗时 {t1-t0:.2f}s | 单条 {(t1-t0)/len(batch):.4f}s")

    t_global1 = time.time()
    print(f"总耗时（含加载）：{t_global1 - t_global0:.2f}s")
    return results


# ===========================
# 5. CLI
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="输入 JSON 或 csv文件：list[query]")
    parser.add_argument("--output", required=True, help="输出 JSON 文件：list[prediction]")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    return parser.parse_args()
def main():
    args = parse_args()
    if args.input.endswith(".csv"):
        data = load_query_data_from_csv(args.input)
    else:
        data = load_query_data(args.input)  # 原 JSON 读取函数

    print(f"读取 {len(data)} 条 query")

    results = run_inference(
        data=data,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tp_size,
    )
    # ===========================
    # query 粒度强度统计（直接写在 main 里）
    # ===========================
    total = len(results)
    cnt_0 = cnt_1 = cnt_2 = cnt_3 = cnt_other = 0

    for r in results:
        inten = str(
            (r.get("prediction", {}) or {}).get("股票意向强度", "")
        ).strip()
        if inten == "无意向":
            cnt_0 += 1
        elif inten == "低意向":
            cnt_1 += 1
        elif inten == "中意向":
            cnt_2 += 1
        elif inten == "高意向":
            cnt_3 += 1
        else:
            cnt_other += 1

    def pct(x):
        return round(x * 100.0 / total, 4) if total else 0.0

    print("\n========== 股票意向强度分布（query 粒度） ==========")
    print(f"总 query 数        : {total}")
    print(f"高强度(3) query 数 : {cnt_3}  | 占比 {pct(cnt_3)}%")
    print(f"中强度(2) query 数 : {cnt_2}  | 占比 {pct(cnt_2)}%")
    print(f"低强度(1) query 数 : {cnt_1}  | 占比 {pct(cnt_1)}%")
    print(f"无意向(0) query 数 : {cnt_0}  | 占比 {pct(cnt_0)}%")
    if cnt_other > 0:
        print(f"异常值(other)     : {cnt_other} | 占比 {pct(cnt_other)}%")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"单条 query 预测结果已写入：{args.output}")

if __name__ == "__main__":
    main()
