#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import argparse
import time
from typing import List, Dict, Any
from vllm import LLM, SamplingParams
import csv
import os

def derive_output_path(input_path: str, prefix: str = "output_") -> str:
    """
    保留输入路径的完整目录结构，只修改文件名：
    hiyuIntersect-1223v12Num1250w/match/select_detail.json
    -> hiyuIntersect-1223v12Num1250w/match/output_select_detail.json
    """
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    stem, _ = os.path.splitext(base_name)

    out_name = prefix + stem + ".json"
    return os.path.join(dir_name, out_name)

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
    init_max_tokens=128,
    temperature=0.0,
    top_p=1.0,
    max_limit=256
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
        if max_tokens > 256:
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
# 股票意向强度判断任务
## 角色设定
你是一个资深的数据分析师，擅长从**单条搜索 query**中判断其是否存在**股票相关意图**。
你必须严格遵循规则进行判断，最终只输出指定格式的结果。
---
## 任务目标
给定一条 query，判断其是否存在以下任一行为倾向：
- 买股票
- 交易股票
- 学习股票投资
并根据规则，输出该 query 对应的**股票意向强度**以及简短的判断理由（不超过20个字）
---
## 股票意向强度定义
股票意向强度用数字表示：
- 3：高（证件服务 / 股票建议 / 行情分析）
- 2：中（基本面分析 / 泛投资建议）
- 1：低（股票相关的学习）
- 0：无（与股票无关）
---
## 股票语义分类与强度映射规则
### 1. 证券服务类（强意向）
行为含义：开户、权限、券商服务、交易操作
关键词参考：
证券、开户、证券开户、炒股开户、证券账户
操作权限、交易权限
证券官网（东方财富）、券商 APP、证券投资类官网网址、手续费
命中此类语义 = 强买股意向
“股票意向强度” = 高
包括但不限于新股申购、打新、中签率等与新股交易直接相关的行为，均属于强投资语义，判定为“是（高优先级，高意向强度）”
**判定**
- 股票意向强度判定为3
---
### 2. 股票建议类（强意向）
行为含义：询问买什么、哪个股票好、收益多少
关键词参考：
股市、市场、股票
概念股、基金
排行榜、热榜
哪个好、值得买、能赚多少
大跌、涨停、跌停、暴涨
单位“元”“块”等与股价讨论相关表达
公司名后面带股票代码和股票的（比如“平安证券”、“中国石化600028”）
股吧、炒股群、股票交流群、荐股群、带单群
通常代表用户正在考虑交易
所以“股票意向强度” = 高
**判定**
- 股票意向强度判定为3

---
### 3. 行情分析类（强意向）
**行为特征**
涉及价格/走势/行情：
股票代码、基金代码
今日股价、走势、行情、指数（上证指数）、利好/利空，停牌
XXX 为什么涨/为什么跌。涉及股票买卖点
通常代表交易行为倾向
所以“股票意向强度” = 高
**判定**
- 股票意向强度判定为3

---
### 4. 基本面分析类（中意向）
**行为特征**
- 公司研究 / 商业分析
- 基本面、财务数据、市值、估值
- 重组、并购、IPO、年报、中报、调研
- 上市相关但用于投资判断
- 公司名称
- （仅出现公司名 ≠ 基本面分析，要明确涉及“基本面信息”才算）
**判定**
- 股票意向强度判定为2
#### 上市规则补充
- 询问上市时间、IPO 进度、上市利好 → 股票意向强度强制判定为 2
- 仅询问“是否上市 / 在哪上市” → 股票意向强度判定为 0
- 单一公司财务科目金额查询(如审计费、内控审计费、财务费用)等，股票意向强度判定为 1

---
### 5. 泛投资建议类（中意向）
**行为特征**
- 黄金、白银、期货、国债、指数、铂金、杠杆
- 美股、港股等海外市场
- 量化投资、投顾、与股票相关的资金投入
**与上面关键词相关的判定为股票意向强度为2**

---
### 6. 技术学习类（低意向）
**判定前提（必须同时满足）**
1. 属于股票领域
2. 学习指标 / 方法 / 策略本身，而非具体行情对象
**行为特征**
- MACD / KDJ / RSI
- K 线、量价关系
- 买点卖点原理
- 股票交易策略、图形分析
- 股票风险判断
**判定**
- 股票意向强度为1
**非股票学习内容**
- 赌博、游戏、生活技巧等
**判定**
- 股票意向强度为0

### 7. 其他（无意向）
判定原则
凡是未明确体现以上任一行为倾向且与股票不想关的 query，均判定为无股票意向：
包括但不限于：
不包含明确投资、交易、分析、学习意图的查询
判定
股票意向强度为0

---
## 当前 Query
query: {q}
query_type: {qt}
---

## 输出要求（必须严格遵守）
无论规则中出现多少分类或判定示例，
你都只能基于【当前 Query】输出【唯一一个】判断结果，
禁止输出多个 JSON 或示例。
- 不使用代码块标记
- 判断理由必须简短一点
- 判断理由不要超过15个字
- 输出必须是一行 JSON，JSON 之外不得有任何字符。
当你输出完成上述 JSON 后，立即停止生成，不要输出任何解释、示例、提示或多余字符。
输出格式必须严格如下：
 {{ 
    "股票意向强度": "0" | "1" | "2" | "3",
     "判断理由": "……"
 }}
""".strip()


# ===========================
# 3. 解析模型输出 JSON
# ===========================
# ===========================
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> dict:
    """
    解析模型输出为 JSON：
    1) 直接 json.loads
    2) json_repair 修复后再 loads
    3) 从文本中抽取 { ... } 候选块（你原来的逻辑）
       - 对每个候选块先 loads，不行再 repair+loads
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

    # 1) 先直接解析
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 2) 再尝试 json_repair
    try:
        from json_repair import repair_json
        repaired = repair_json(cleaned, return_objects=False)
        # repair_json 可能返回字符串，也可能返回对象（取决于版本参数），这里按字符串处理
        return json.loads(repaired)
    except Exception:
        pass

    # 3) 抽取所有 {...} 候选（你原来的括号深度法）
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
        # 3.1 候选直接 loads
        try:
            last_valid = json.loads(cand)
            continue
        except Exception:
            pass

        # 3.2 候选 repair 后 loads
        try:
            from json_repair import repair_json
            repaired = repair_json(cand, return_objects=False)
            last_valid = json.loads(repaired)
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
        gpu_memory_utilization=0.9,
        tensor_parallel_size=tensor_parallel_size,
        enable_prefix_caching=True,    # 关键：禁用 fused kernel
    )

    # ✅ 统计：只统计“推理阶段”的耗时（不含模型加载）
    total_infer_time = 0.0
    total_infer_queries = 0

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

        batch_time = t1 - t0
        batch_cnt = len(batch)

        # ✅ 累加到全局
        total_infer_time += batch_time
        total_infer_queries += batch_cnt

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

        print(f"[进度] {end}/{n} | batch={batch_cnt} | 耗时 {batch_time:.2f}s | 单条 {batch_time/batch_cnt:.4f}s")

    t_global1 = time.time()
    print(f"总耗时（含加载）：{t_global1 - t_global0:.2f}s")

    # ✅ 最终平均推理速度（每条 query）
    if total_infer_queries > 0 and total_infer_time > 0:
        avg_sec_per_query = total_infer_time / total_infer_queries
        avg_qps = total_infer_queries / total_infer_time
        print("\n========== 最终平均推理速度（query 粒度） ==========")
        print(f"推理总耗时(不含加载): {total_infer_time:.4f}s")
        print(f"推理总 query 数     : {total_infer_queries}")
        print(f"平均耗时(秒/条)     : {avg_sec_per_query:.6f}")
        print(f"平均速度(条/秒)     : {avg_qps:.6f}")

    return results
# ===========================
# 5. CLI
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="输入 JSON 或 csv文件：list[query]")
    parser.add_argument("--output", required=False, help="输出 JSON 文件：list[prediction]")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    return parser.parse_args()
def main():
    args = parse_args()
    if args.output:
      output_path = args.output
    else:
      output_path = derive_output_path(args.input)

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
        if inten == "0":
            cnt_0 += 1
        elif inten == "1":
            cnt_1 += 1
        elif inten == "2":
            cnt_2 += 1
        elif inten == "3":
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
    with open(output_path, "w", encoding="utf-8") as f:
      json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"单条 query 预测结果已写入：{output_path}")
if __name__ == "__main__":
    main()
