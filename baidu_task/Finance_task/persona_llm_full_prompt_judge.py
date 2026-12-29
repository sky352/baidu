#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把完整正负画像 prompt 直接给大模型做用户级正向人群判断。"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


from stock_recommend_eval import (
    TARGET_LABEL_KEY,
    TARGET_REASON_KEY,
    load_data,
    preprocess_queries,
)


POSITIVE_PROMPT = """
# 正向人群画像（7 类高阶画像）

1. 焦虑型散户：持仓被套，情绪主导决策  
   关键表达：被套了怎么办、跌停怎么办、监管函怎么办、退市怎么办、还有希望吗  
   关键行为：被套、监管函、退市、跌停、高位接盘  
   联动：风险提示、止损建议、情绪疏导

2. 价值焦虑型投资者：长期持有者，反复验证决策合理性  
   关键表达：值得长期持有吗、可以长期持有吗、适合长期持有吗  
   关键行为：长期持有、估值、目标价  
   联动：基本面分析、长期收益对比

3. 技术依赖型散户：迷信主力行为与技术指标  
   关键表达：主力净流入为什么还在涨、主力吸筹、主力洗盘、主力封仓  
   关键行为：主力、庄家、吸筹、洗盘、拉升、出货、大单压盘  
   联动：技术面工具、反向操作提醒

4. 信息整合型用户：主动筛选龙头股与概念股  
   关键表达：十大龙头股、龙头股一览表、概念股有哪些、XXX龙头、XXX概念股  
   关键行为：龙头、概念股、十大、一览表、排名、选股  
   联动：行业龙头、概念股池

5. 未来预期型投资者：关注长期目标价与估值  
   关键表达：2026目标价、5年估值、10年目标、目标价多少、合理估值  
   关键行为：目标价、估值、预测  
   联动：分析师目标价汇总

6. 事件驱动型投机者：追逐"最受益""重大利好"  
   关键表达：最受益十股、重大利好、XXX迎来利好  
   关键行为：最受益、重大利好、受益股  
   联动：事件驱动机会池

7. 社区互动型用户：深度参与股吧讨论  
   关键表达：XXX股吧、XXX股吧最新  
   关键行为：股吧、讨论、社区  
   联动：股吧热帖、情绪指数

# 正向强信号
被套了怎么办、值得长期持有吗、主力净流入为什么还在涨、2026目标价、最受益十股、XXX股吧、十大龙头

# 正向意图词（必须出现至少一个动作词才算正向）
买、推荐、怎么选、持仓、配置、止损、收益、赚钱、策略、目标价、长期持有

# 负向人群画像（7 类）

1. 信息查询型用户：今日金价多少钱、上证指数今天涨跌、十大股东名单、XXX股票代码
2. 金融工具与服务使用者：贷款、信用卡、公积金、征信、银行服务
3. 基础金融知识学习者：ETF和股票的区别、ST股票指什么股、概念、定义、入门
4. 市场情绪与热点追踪者：妖股有哪些、概念股龙头、十年涨500倍大牛股、最厉害三个股票
5. 数据与图表查看者：K线图、走势图、价格走势、实时行情
6. 长期价值观察者：英伟达市值、博云新材三季报、中国卫星未来十年市值预测、基金净值天天查询
7. 平台与工具使用者：同花顺下载、天天基金网官网、客服电话、app、手续费

# 负向强信号
今日金价多少钱、K线图、区别、官网、下载、征信、贷款、信用卡、公积金、走势图、名单、代码

# 误判预防机制

1. 第一层：关键词排除（硬规则）  
   直接过滤词：下载、官网、电话、区别、定义、怎么用、实时、今日、名单、走势图、K线图、征信、贷款、信用卡、公积金

2. 第二层：意图词检测（语义判断）  
   正向意图词：买、推荐、怎么选、持仓、配置、止损、收益、赚钱、策略、目标价、长期持有

3. 第三层：上下文组合模式  
   正向组合：
   - 股票名 + 长期持有吗
   - 主力 + 净流入 + 为什么
   - 事件 + 最受益 + 股票
   - 股票名 + 2026目标价
   负向组合：
   - 股票名 + K线图
   - 概念 + 龙头（无动作词）
   - 数据 + 今日 + 价格

# 易混淆边界
概念股、龙头股、涨跌、三季报、市值、走势图  
判断关键：是否含买/推荐/怎么选/持仓/配置/止损等动作词

# 判断原则

1. 必须做用户级综合判断，不要只盯某一条 query；
2. 按时间顺序理解用户行为演进，Q1 最早，最后一条最新；
3. 优先看后半段和最后阶段的 query；
4. 至少出现一次明确的"买/选/推荐/长期持有/目标价/被套/主力/龙头"等动作或决策信号才判 1；
5. 只有金价、汇率、官网、下载、概念解释等查询的判 0；
6. 若同时有正负信号，以正向信号是否真的形成决策链为主；
7. 若不确定，优先判 0。
"""


def build_prompt(queries: Sequence[Dict[str, Any]]) -> str:
    if not queries:
        block = "（该用户无有效金融检索记录）"
    else:
        lines = []
        for idx, q in enumerate(queries, start=1):
            date = str(q.get("date") or "").strip()
            date = re.sub(r"\D", "", date)[:8] or "unknown"
            query = str(q.get("query") or "").strip()
            lines.append(f"[Q{idx}] {date} | {query}")
        block = "\n".join(lines)
    return f"""基于下面这份正负人群画像定义，判断该用户是否属于"正向人群"。

{POSITIVE_PROMPT}

# 检索记录（按时间从早到晚）
{block}

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字的判断理由"}}
"""


def extract_label(raw: str, fallback_text: str) -> Tuple[int, str]:
    text = (raw or "").strip()
    m = re.search(r"\{[^{}]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            label = int(obj.get(TARGET_LABEL_KEY, 0))
            reason = str(obj.get(TARGET_REASON_KEY, "")).strip() or "模型未给理由"
            if label in (0, 1):
                return label, reason
        except Exception:
            pass
    digits = re.findall(r"[01]", fallback_text or text)
    if digits:
        return int(digits[0]), "从输出片段推断"
    return 0, "解析失败默认0"


def run_inference(
    users: List[Dict[str, Any]],
    model_path: str,
    batch_size: int,
    temperature: float,
    top_p: float,
    tensor_parallel_size: int,
    top_n: int,
    top_days: int,
    dedup_key: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    log_source_filter: Optional[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    print(f"共 {len(users)} 个用户，batch_size={batch_size}, top_n={top_n}, top_days={top_days}")
    print(f"加载模型：{model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_token_ids = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else None

    sampling_params = SamplingParams(
        max_tokens=96,
        temperature=temperature,
        top_p=top_p,
        stop_token_ids=stop_token_ids,
    )

    t_load0 = time.time()
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        max_num_seqs=batch_size,
        enforce_eager=True,
    )
    t_load1 = time.time()
    print(f"模型加载耗时：{t_load1 - t_load0:.2f}s")

    results: List[Dict[str, Any]] = []
    t_infer0 = time.time()
    total_in_tokens = 0
    total_out_tokens = 0

    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        batch = users[start:end]
        processed_batch: List[List[Dict[str, Any]]] = []
        prompts: List[str] = []
        for user in batch:
            processed = preprocess_queries(
                user["query_info"],
                top_n=top_n,
                top_days=top_days,
                dedup_key=dedup_key,
                equity_only=False,
                log_source_filter=log_source_filter,
            )
            processed_batch.append(processed)
            user_text = build_prompt(processed)
            messages = [{"role": "user", "content": user_text}]
            chat_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts.append(chat_text)

        outputs = llm.generate(prompts, sampling_params)
        for i, out in enumerate(outputs):
            raw = (out.outputs[0].text if out.outputs else "").strip()
            pred, reason = extract_label(raw, fallback_text=raw)
            user = batch[i]
            user_info = user.get("user_info", {})
            processed = processed_batch[i]
            results.append(
                {
                    "user_id": user_info.get("user_id", ""),
                    "label": int(user.get("label", 0)),
                    "prediction": int(pred),
                    "reason": reason,
                    "finance_query_count": len(processed),
                    "finance_queries": [
                        {
                            "query": q.get("query", ""),
                            "query_type": q.get("query_type", ""),
                            "date": q.get("date", ""),
                        }
                        for q in processed[:10]
                    ],
                    "raw_output": raw,
                }
            )
            total_in_tokens += len(out.prompt_token_ids) if getattr(out, "prompt_token_ids", None) else 0
            total_out_tokens += len(out.outputs[0].token_ids) if out.outputs else 0

        if (end // batch_size) % 5 == 0 or end == len(users):
            print(f"[进度] {end}/{len(users)}")

    t_infer1 = time.time()
    elapsed = t_infer1 - t_infer0
    perf = {
        "inference_seconds": round(elapsed, 4),
        "qps": round(len(users) / elapsed, 4) if elapsed > 0 else 0.0,
        "avg_seconds_per_user": round(elapsed / len(users), 6) if users else 0.0,
        "in_tokens": total_in_tokens,
        "out_tokens": total_out_tokens,
        "in_tok_s": round(total_in_tokens / elapsed, 2) if elapsed > 0 else 0.0,
        "out_tok_s": round(total_out_tokens / elapsed, 2) if elapsed > 0 else 0.0,
    }
    print("\n========== 推理性能汇总 ==========")
    print(json.dumps(perf, ensure_ascii=False, indent=2))
    return results, perf


def evaluate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    for r in results:
        label = int(r["label"])
        pred = int(r["prediction"])
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    total = len(results)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "total": total,
        "positive_count": tp + fn,
        "negative_count": fp + tn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="完整画像 prompt 逐用户判断")
    parser.add_argument("--input", default="/ssd3/qianxiyu/task/Finance_task/test_sample.json")
    parser.add_argument(
        "--output",
        default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_full_top20_d7.json",
    )
    parser.add_argument(
        "--report",
        default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining/persona_llm_full_top20_d7.md",
    )
    parser.add_argument("--model-path", default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--top-days", type=int, default=7)
    parser.add_argument("--dedup-key", default="query", choices=["query", "query_type_query"])
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--log-source", default=None)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    users = load_data(args.input)
    if args.limit and args.limit > 0:
        users = users[: args.limit]
    pos = sum(1 for u in users if u.get("label") == 1)
    print(f"读取 {len(users)} 个用户，正样本 {pos}")

    results, perf = run_inference(
        users=users,
        model_path=args.model_path,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tp_size,
        top_n=args.top_n,
        top_days=args.top_days,
        dedup_key=args.dedup_key,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        log_source_filter=args.log_source,
    )

    metrics = evaluate(results)
    output = {
        "config": {
            "input": args.input,
            "top_n": args.top_n,
            "top_days": args.top_days,
            "dedup_key": args.dedup_key,
            "model_path": args.model_path,
            "batch_size": args.batch_size,
            "tp_size": args.tp_size,
            "max_model_len": args.max_model_len,
            "limit": args.limit,
        },
        "performance": perf,
        "metrics": metrics,
        "all_results": results,
    }
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 完整画像 prompt 逐用户正向人群判断评估",
        "",
        "## 评估配置",
        f"- 输入样本：`{args.input}`",
        f"- 用户近期 query：最近 `{args.top_days}` 天、最多 `{args.top_n}` 条金融 query",
        f"- 模型：`{args.model_path}`",
        f"- batch_size={args.batch_size}, tp_size={args.tp_size}, max_model_len={args.max_model_len}",
        "",
        "## Prompt 内容来源",
        "- 正向 7 类画像：overall_summary_based_analysis.md",
        "- 负向 7 类画像：negative_overall_analysis.md",
        "- 强信号、易混淆边界、误判预防机制：positive_negative_persona_compare.md",
        "",
        "## 效果指标",
        f"- 总样本：{metrics['total']}，正样本：{metrics['positive_count']}，负样本：{metrics['negative_count']}",
        f"- Accuracy：{metrics['accuracy']}",
        f"- Precision：{metrics['precision']}",
        f"- Recall：{metrics['recall']}",
        f"- F1：{metrics['f1']}",
        f"- 混淆矩阵：TP={metrics['confusion_matrix']['TP']}，FP={metrics['confusion_matrix']['FP']}，FN={metrics['confusion_matrix']['FN']}，TN={metrics['confusion_matrix']['TN']}",
        "",
        "## 推理性能",
        f"- 推理耗时：{perf['inference_seconds']} 秒",
        f"- 平均 QPS：{perf['qps']} 用户/秒",
        f"- 平均耗时：{perf['avg_seconds_per_user']} 秒/用户",
        f"- 输入 tokens：{perf['in_tokens']}，输出 tokens：{perf['out_tokens']}",
        f"- 输入 tok/s：{perf['in_tok_s']}",
        f"- 输出 tok/s：{perf['out_tok_s']}",
    ]
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"结果已写入：{args.output}")
    print(f"报告已写入：{args.report}")


if __name__ == "__main__":
    main()
