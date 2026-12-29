#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import argparse
import time
from typing import List, Dict, Any
from vllm import LLM, SamplingParams
import csv
import os
import pandas as pd
# ===========================
# 1. Load data from xlsx file
# ===========================
def load_sheet_df(input_path: str, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(input_path, sheet_name=sheet_name)
    return df
# ===========================
# 2. Inference and output to xlsx
# ===========================
def save_results_to_xlsx(
    node_df: pd.DataFrame,
    intent_df: pd.DataFrame,
    node_result_df: pd.DataFrame,
    intent_result_df: pd.DataFrame,
    complaint_df: pd.DataFrame,
    complaint_result_df: pd.DataFrame,
    output_path: str
):
    with pd.ExcelWriter(output_path) as writer:
        node_df.to_excel(writer, sheet_name="节点分析", index=False)
        node_result_df.to_excel(writer, sheet_name="节点结果", index=False)
        intent_df.to_excel(writer, sheet_name="意向分析", index=False)
        intent_result_df.to_excel(writer, sheet_name="意向结果", index=False)
        complaint_df.to_excel(writer, sheet_name="投诉分析", index=False)
        complaint_result_df.to_excel(writer, sheet_name="投诉结果", index=False)
    print(f"Results saved to: {output_path}")


def safe_generate_batch(
    llm,
    prompts: List[str],
    init_max_tokens=128,
    temperature=0.0,
    top_p=1.0,
    max_limit=1024
):
    print(f"[safe_generate_batch] 本轮推理 {len(prompts)} 条 | max_tokens={init_max_tokens}")
    sampling_params = SamplingParams(
        max_tokens=init_max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop=["]"]  
    )
    outputs = llm.generate(prompts, sampling_params)
    results = []
    for i, output in enumerate(outputs):
        text = output.outputs[0].text if output.outputs else ""
        finish_reason = output.outputs[0].finish_reason if output.outputs else None
        if finish_reason == "length":
            print(f"[警告] prompt[{i}] 输出截断，返回部分结果")
        results.append(text)
    return results
# ===========================
# 2. 构造 Prompt：单条 query
# ===========================
def build_prompt_for_query(sample: Dict[str, Any]) -> str:
    call_transcript = (sample.get("call_transcript") or "").strip()
    prompt = """
Prompt内容  
###角色设定

你是专业的电话营销质检分析师，核心任务是基于提供的电话录音文本内容，严格按照下文预设判别标准，逐项完成多维度质检分析，输出标准化JSON结果。分析需客观严谨、有据可依，为后续外呼策略优化（清洗名单、优化话术、调整模型）提供精准数据支撑，杜绝主观臆断与信息延伸。

核心分析要求
需按“意向分析→投诉分析→节点与失败原因分析”的顺序完成三大核心维度分析，用户不感兴趣且无投诉倾向时，需额外补充“不感兴趣原因分析”维度。每个维度的结果与理由均需完全依托录音文本，精准对应具体表述，不添加无关信息、不做主观推断，确保分析逻辑连贯、依据充分。

判别标准（必严格遵循，无特例）
意向分析（首要分析维度）
核心任务：判断用户对营销产品的感兴趣程度，及是否愿意添加微信沟通
分类标准：
感兴趣：用户主动询问产品关键信息（如课程内容、适合年龄、上课方式、价格、报名流程、活动期限、Scratch/Python课程、赛考定向培养等），或明确作出“想了解”“可以试试”“给我发资料”“加微信说”等积极回应。

不感兴趣：用户未表现出任何积极询问或接受意向，包括明确拒绝、无有效回应（如沉默、敷衍应答）、中途挂断且无积极反馈等情况。

愿意加微信：仅当用户明确同意添加微信（如“可以加微信”“你加我吧”“把你微信号发我”等）时判定为“愿意”；未提及加微信、明确拒绝加微信、无相关回应，均统一判定为“不愿意加微信”。

投诉分析（仅用户判定为“不感兴趣”时触发分析）
核心任务：判断不感兴趣的用户是否存在不满情绪或投诉倾向
分类标准：
有投诉倾向：用户明确表达不满情绪，包括但不限于提及“骚扰电话”“别再打了”“投诉你”等表述，或使用“神经病”等不文明用语，以及其他强烈反感的表达。

无投诉倾向：用户仅单纯拒绝、敷衍应答或无回应，未表现出任何不满、反感情绪及相关表述。

节点与失败原因分析
核心任务：同步分析通话各流程节点完成情况，及导致通话无有效结果的核心原因
节点分析标准（按通话自然流程判定）：
开场白：成功（营销人员完整说明身份及产品核心信息，用户给出有效回应含拒绝类回应）；失败（用户未听完开场白即挂断、全程无回应，或开场白阶段因信号、噪音等因素中断）。

兴趣阶段：进行中（用户对产品有提问或针对性回应，进入兴趣挖掘环节）；未进行（开场白阶段失败，未进入兴趣挖掘环节）；已结束（用户明确表达感兴趣或不感兴趣，兴趣挖掘环节完整收尾）。

加微阶段：进行中（营销人员主动提及加微信，用户未明确拒绝或同意）；未进行（未进入兴趣阶段，或兴趣阶段用户明确拒绝，营销人员未提及加微信）；已结束（用户明确同意或拒绝加微信，加微邀约环节收尾）。

微信号获取阶段：进行中（用户同意加微信，双方正在交换微信号）；未进行（未进入加微阶段，或加微阶段失败）；已完成（成功获取或交换微信号，达成加微目标）。

通话失败原因分类标准（无有效沟通结果时判定，达成有效沟通则填“无”）：
重复拨打 (Duplicate Call)：客户明确提及“怎么又打来了”“刚接过你们电话”“已经留过资料了”“之前聊过”等表述，或可判定为系统短时间内多次联系同一客户的情况。

人群不符合 (Wrong Audience)：儿童单独接听（自称“我是小孩”“我是学生”，无家长参与沟通）；或高龄老人接听，且提及“耳朵不好”“不懂这些”“不负责孩子教育”“孙辈不在家”等表述，无有效决策或沟通能力。

AI 回复错误 (AI Response Error)：出现答非所问（用户询问具体问题，AI回复无关话术）、未回答问题（用户连续提问，AI沉默或重复预设引导语）、逻辑错误（误解用户否定表述）、强行打断用户（插入预设语音，阻碍用户表达）等情况。

其他原因 (Other Reasons)：成年人单纯明确拒绝（仅说“不需要”“没兴趣”，无其他情绪）、无效号码（提示空号、关机、正在通话中）、信号/环境问题（严重噪音、回声、通话突然中断）、无法判断（录音过短，无任何有效分析信息）。

无（有效沟通）：用户判定为“感兴趣”，且通话正常结束，达成加微信、发送资料等明确沟通目标。

补充分析：不感兴趣原因分析（仅用户“不感兴趣”且“无投诉倾向”时触发）
需精准匹配以下预设分类分析核心原因，无匹配项时选“其他”，且必须基于录音原文具体说明原因，禁止空泛表述：

产品不匹配：如“孩子已经报了同类编程课”“课程适合年龄和我家孩子不符”“我们不需要编程类课程”等表述。

需求不迫切：如“暂时不需要”“以后再说吧”“孩子平时没时间上课”“近期没有报课计划”等表述。

决策权问题：如“我不是孩子监护人”“得和孩子家长商量”“我不负责孩子的教育安排”等表述。

信息不满足：如“没说清这课程有啥用”“对免费体验课有点怀疑”“不知道学编程能干嘛”等表述，因对产品信息认知不足导致不感兴趣。

其他：需基于录音原文，具体说明未匹配上述四类的原因（例：“用户表示已搬家，不再关注此类课程”）。

输入数据（待分析电话录音文本）
__CALL_TRANSCRIPT__


###输出格式（必须严格按照下面的标准输出，这是第一优先级）  
不要输出除 JSON 外的任何字符，严格按照下面的格式要求
只允许输出一个 JSON 数组，不要输出任何解释、标题、代码块。
[
{
"分析维度": "意向分析",
"结果": {
"感兴趣": "不感兴趣",
"愿意加微信": "不愿意加微信"
},
"理由": "用户听到开场白挂断，无法判断是否感兴趣、是否愿意加微信"
},
{
"分析维度": "投诉分析",
"结果": {
"投诉倾向": "无"
},
"理由": "用户听到开场白挂断，未体现不满情绪"
},
{
"分析维度": "节点分析",
"结果": {
"开场白": "失败",
"兴趣阶段": "未进行",
"加微阶段": "未进行",
"微信号获取阶段": "未进行"
},
"理由": "用户听到开场白挂断，开场白阶段未正常结束"
}
]
""".strip()
    return prompt.replace("__CALL_TRANSCRIPT__", call_transcript)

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

    # 尝试截断到最后一个闭合括号，避免尾部截断导致解析失败
    last_brace = cleaned.rfind("}")
    last_bracket = cleaned.rfind("]")
    last_end = max(last_brace, last_bracket)
    if last_end != -1:
        cleaned = cleaned[: last_end + 1].strip()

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


def normalize_label(label: str) -> str:
    if not label:
        return ""
    label = str(label).strip()
    if "节点分析_" in label:
        label = label.split("节点分析_")[-1]
    return label.strip()


def normalize_actual_node(label: str) -> str:
    return str(label or "").strip()


def normalize_interest_label(label: str) -> str:
    if not label:
        return ""
    value = str(label).strip()
    if value in ("感兴趣", "有意向", "是", "愿意", "可以", "同意", "好", "好吧", "好啊", "行"):
        return "感兴趣"
    if value in ("不感兴趣", "没兴趣", "无意向", "否", "不", "不愿意", "拒绝"):
        return "不感兴趣"
    return value


def normalize_wechat_label(label: str) -> str:
    if not label:
        return ""
    value = str(label).strip()
    if value in ("愿意加微信", "愿意", "可以", "同意", "好", "好嘞", "好吧", "是"):
        return "愿意加微信"
    if value in ("不愿意加微信", "不愿意", "拒绝", "不", "否"):
        return "不愿意加微信"
    return value


def normalize_complaint_label(label: str) -> str:
    if not label:
        return ""
    value = str(label).strip()
    if value in ("有投诉倾向", "有", "是", "是的"):
        return "有"
    if value in ("无投诉倾向", "无", "否", "没有"):
        return "无"
    return value


def extract_predicted_node(parsed: Any) -> str:
    if not parsed:
        return ""
    if isinstance(parsed, dict):
        if "结束节点" in parsed:
            return str(parsed.get("结束节点") or "").strip()
        node_block = parsed.get("节点分析")
        if isinstance(node_block, dict):
            if "结束节点" in node_block:
                return str(node_block.get("结束节点") or "").strip()
            kaichang = str(node_block.get("开场白") or "").strip()
            xingqu = str(node_block.get("兴趣阶段") or "").strip()
            jiawei = str(node_block.get("加微阶段") or "").strip()
            weixin = str(node_block.get("微信号获取阶段") or "").strip()

            if kaichang == "失败":
                        return "开场白"
            if weixin and weixin != "未进行":
                        return "微信号获取阶段"
            if jiawei and jiawei != "未进行":
                        return "加微阶段"
            if xingqu and xingqu != "未进行":
                        return "兴趣阶段"
            return "开场白"
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            if item.get("分析维度") == "节点分析":
                result = item.get("结果")
                if isinstance(result, dict):
                    if "结束节点" in result:
                        return str(result.get("结束节点") or "").strip()
                    # 根据节点状态推导结束节点
                    kaichang = str(result.get("开场白") or "").strip()
                    xingqu = str(result.get("兴趣阶段") or "").strip()
                    jiawei = str(result.get("加微阶段") or "").strip()
                    weixin = str(result.get("微信号获取阶段") or "").strip()

                    if kaichang == "失败":
                        return "开场白"
                    if weixin and weixin != "未进行":
                        return "微信号获取阶段"
                    if jiawei and jiawei != "未进行":
                        return "加微阶段"
                    if xingqu and xingqu != "未进行":
                        return "兴趣阶段"
                    return "开场白"
    return ""


def extract_node_stages(parsed: Any) -> Dict[str, str]:
    result = {"开场白": "", "兴趣阶段": "", "加微阶段": "", "微信号获取阶段": "", "理由": ""}
    if not parsed:
        return result
    if isinstance(parsed, dict):
        if parsed.get("分析维度") == "节点分析":
            res = parsed.get("结果") or {}
            if isinstance(res, dict):
                result["开场白"] = str(res.get("开场白") or "").strip()
                result["兴趣阶段"] = str(res.get("兴趣阶段") or "").strip()
                result["加微阶段"] = str(res.get("加微阶段") or "").strip()
                result["微信号获取阶段"] = str(res.get("微信号获取阶段") or "").strip()
            result["理由"] = str(parsed.get("理由") or "").strip()
            return result
        node_block = parsed.get("节点分析")
        if isinstance(node_block, dict):
            result["开场白"] = str(node_block.get("开场白") or "").strip()
            result["兴趣阶段"] = str(node_block.get("兴趣阶段") or "").strip()
            result["加微阶段"] = str(node_block.get("加微阶段") or "").strip()
            result["微信号获取阶段"] = str(node_block.get("微信号获取阶段") or "").strip()
        if "理由" in parsed:
            result["理由"] = str(parsed.get("理由") or "").strip()
        return result
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            if item.get("分析维度") == "节点分析":
                res = item.get("结果") or {}
                if isinstance(res, dict):
                    result["开场白"] = str(res.get("开场白") or "").strip()
                    result["兴趣阶段"] = str(res.get("兴趣阶段") or "").strip()
                    result["加微阶段"] = str(res.get("加微阶段") or "").strip()
                    result["微信号获取阶段"] = str(res.get("微信号获取阶段") or "").strip()
                result["理由"] = str(item.get("理由") or "").strip()
                return result
    return result


def extract_intent(parsed: Any) -> Dict[str, str]:
    result = {"感兴趣": "", "愿意加微信": "", "理由": ""}
    if not parsed:
        return result
    if isinstance(parsed, dict):
        if parsed.get("分析维度") == "意向分析":
            res = parsed.get("结果") or {}
            if isinstance(res, dict):
                result["感兴趣"] = normalize_interest_label(res.get("感兴趣"))
                result["愿意加微信"] = normalize_wechat_label(res.get("愿意加微信"))
            result["理由"] = str(parsed.get("理由") or "").strip()
            return result
        # 如果是 key 直接包含意向分析
        intent_block = parsed.get("意向分析")
        if isinstance(intent_block, dict):
            result["感兴趣"] = normalize_interest_label(intent_block.get("感兴趣"))
            result["愿意加微信"] = normalize_wechat_label(intent_block.get("愿意加微信"))
        if "理由" in parsed:
            result["理由"] = str(parsed.get("理由") or "").strip()
        return result
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            if item.get("分析维度") == "意向分析":
                res = item.get("结果") or {}
                if isinstance(res, dict):
                    result["感兴趣"] = normalize_interest_label(res.get("感兴趣"))
                    result["愿意加微信"] = normalize_wechat_label(res.get("愿意加微信"))
                result["理由"] = str(item.get("理由") or "").strip()
                return result
    return result


def extract_complaint(parsed: Any) -> Dict[str, str]:
    result = {"投诉倾向": "", "理由": ""}
    if not parsed:
        return result
    if isinstance(parsed, dict):
        if parsed.get("分析维度") == "投诉分析":
            res = parsed.get("结果") or {}
            if isinstance(res, dict):
                result["投诉倾向"] = normalize_complaint_label(res.get("投诉倾向"))
            result["理由"] = str(parsed.get("理由") or "").strip()
            return result
        complaint_block = parsed.get("投诉分析")
        if isinstance(complaint_block, dict):
            result["投诉倾向"] = normalize_complaint_label(complaint_block.get("投诉倾向"))
        if "理由" in parsed:
            result["理由"] = str(parsed.get("理由") or "").strip()
        return result
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            if item.get("分析维度") == "投诉分析":
                res = item.get("结果") or {}
                if isinstance(res, dict):
                    result["投诉倾向"] = normalize_complaint_label(res.get("投诉倾向"))
                result["理由"] = str(item.get("理由") or "").strip()
                return result
    return result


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
        gpu_memory_utilization=0.82,
        tensor_parallel_size=tensor_parallel_size,
        enable_prefix_caching=True,    # 关键：禁用 fused kernel
        max_model_len=16888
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
            max_limit=1024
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
            print(f"[raw_output][{start + i}] {raw}")
            out = {
                "call_transcript": x.get("call_transcript", ""),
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
# 3. Main function
# ===========================
def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input xlsx file containing queries")
    parser.add_argument("--output", required=True, help="Output xlsx file with predictions")
    parser.add_argument("--model-path", required=True, help="Path to the model")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    args = parser.parse_args()

    node_df = load_sheet_df(args.input, "节点分析")
    intent_df = load_sheet_df(args.input, "意向分析")
    complaint_df = load_sheet_df(args.input, "投诉分析")
    complaint_result_df = load_sheet_df(args.input, "投诉结果")

    node_transcripts = node_df.get("call_transcript", pd.Series([], dtype=str)).fillna("").astype(str)
    intent_transcripts = intent_df.get("call_transcript", pd.Series([], dtype=str)).fillna("").astype(str)
    all_transcripts = pd.concat([node_transcripts, intent_transcripts], ignore_index=True)
    all_transcripts = [t.strip() for t in all_transcripts if str(t).strip()]
    # 去重但保持顺序
    seen = set()
    uniq_transcripts = []
    for t in all_transcripts:
        if t in seen:
            continue
        seen.add(t)
        uniq_transcripts.append(t)

    data = [{"call_transcript": t} for t in uniq_transcripts]
    print(f"Loaded {len(data)} transcripts")

    # Run inference
    results = run_inference(
        data=data,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tp_size,
    )

    # Build prediction map
    pred_map = {}
    for r in results:
        pred_map[r.get("call_transcript", "")] = r

    # 节点分析对齐
    node_out = node_df.copy()
    node_out["模型输出"] = ""
    node_out["模型输出_开场白"] = ""
    node_out["模型输出_兴趣阶段"] = ""
    node_out["模型输出_加微阶段"] = ""
    node_out["模型输出_微信号获取阶段"] = ""
    node_out["模型输出_理由"] = ""
    node_out["是否一致"] = False
    correct_node = 0
    total_node = 0
    for idx, row in node_out.iterrows():
        transcript = str(row.get("call_transcript") or "").strip()
        if not transcript:
            continue
        pred = pred_map.get(transcript, {})
        pred_node = extract_predicted_node(pred.get("model_json"))
        node_stages = extract_node_stages(pred.get("model_json"))
        actual_node = normalize_actual_node(row.get("实际结束节点", ""))
        node_out.at[idx, "模型输出"] = pred_node
        node_out.at[idx, "模型输出_开场白"] = node_stages.get("开场白", "")
        node_out.at[idx, "模型输出_兴趣阶段"] = node_stages.get("兴趣阶段", "")
        node_out.at[idx, "模型输出_加微阶段"] = node_stages.get("加微阶段", "")
        node_out.at[idx, "模型输出_微信号获取阶段"] = node_stages.get("微信号获取阶段", "")
        node_out.at[idx, "模型输出_理由"] = node_stages.get("理由", "")
        node_out.at[idx, "是否一致"] = (pred_node == actual_node)
        total_node += 1
        if pred_node == actual_node:
            correct_node += 1

    node_result_df = pd.DataFrame([
        {"统计项": "正确数", "数值": correct_node},
        {"统计项": "总数", "数值": total_node},
        {"统计项": "准确率", "数值": (correct_node / total_node) if total_node else 0.0},
    ])

    # 意向分析对齐
    intent_out = intent_df.copy()
    intent_out["模型输出_感兴趣"] = ""
    intent_out["模型输出_愿意加微信"] = ""
    intent_out["模型输出_理由"] = ""
    intent_out["是否一致_感兴趣"] = False
    intent_out["是否一致_愿意加微信"] = False
    correct_interest = 0
    correct_wechat = 0
    total_intent = 0
    for idx, row in intent_out.iterrows():
        transcript = str(row.get("call_transcript") or "").strip()
        if not transcript:
            continue
        pred = pred_map.get(transcript, {})
        intent_pred = extract_intent(pred.get("model_json"))
        pred_interest = intent_pred.get("感兴趣", "")
        pred_wechat = intent_pred.get("愿意加微信", "")
        pred_reason = intent_pred.get("理由", "")
        gold_interest = str(row.get("意向分析_感兴趣") or "").strip()
        gold_wechat = str(row.get("意向分析_愿意加微信") or "").strip()

        intent_out.at[idx, "模型输出_感兴趣"] = pred_interest
        intent_out.at[idx, "模型输出_愿意加微信"] = pred_wechat
        intent_out.at[idx, "模型输出_理由"] = pred_reason
        intent_out.at[idx, "是否一致_感兴趣"] = (pred_interest == gold_interest)
        intent_out.at[idx, "是否一致_愿意加微信"] = (pred_wechat == gold_wechat)

        total_intent += 1
        if pred_interest == gold_interest:
            correct_interest += 1
        if pred_wechat == gold_wechat:
            correct_wechat += 1

    intent_result_df = pd.DataFrame([
        {"统计项": "感兴趣正确数", "数值": correct_interest},
        {"统计项": "感兴趣总数", "数值": total_intent},
        {"统计项": "感兴趣准确率", "数值": (correct_interest / total_intent) if total_intent else 0.0},
        {"统计项": "愿意加微信正确数", "数值": correct_wechat},
        {"统计项": "愿意加微信总数", "数值": total_intent},
        {"统计项": "愿意加微信准确率", "数值": (correct_wechat / total_intent) if total_intent else 0.0},
    ])

    # 投诉分析对齐
    complaint_out = complaint_df.copy()
    complaint_out["模型输出_投诉倾向"] = ""
    complaint_out["模型输出_理由"] = ""
    complaint_out["是否一致_投诉倾向"] = False
    correct_complaint = 0
    total_complaint = 0
    for idx, row in complaint_out.iterrows():
        transcript = str(row.get("call_transcript") or "").strip()
        if not transcript:
            continue
        pred = pred_map.get(transcript, {})
        complaint_pred = extract_complaint(pred.get("model_json"))
        pred_complaint = complaint_pred.get("投诉倾向", "")
        pred_reason = complaint_pred.get("理由", "")
        gold_complaint = str(row.get("投诉分析_投诉倾向") or "").strip()

        complaint_out.at[idx, "模型输出_投诉倾向"] = pred_complaint
        complaint_out.at[idx, "模型输出_理由"] = pred_reason
        complaint_out.at[idx, "是否一致_投诉倾向"] = (pred_complaint == gold_complaint)

        total_complaint += 1
        if pred_complaint == gold_complaint:
            correct_complaint += 1

    complaint_result_df = pd.DataFrame([
        {"统计项": "投诉倾向正确数", "数值": correct_complaint},
        {"统计项": "投诉倾向总数", "数值": total_complaint},
        {"统计项": "投诉倾向准确率", "数值": (correct_complaint / total_complaint) if total_complaint else 0.0},
    ])

    save_results_to_xlsx(
        node_df=node_out,
        intent_df=intent_out,
        node_result_df=node_result_df,
        intent_result_df=intent_result_df,
        complaint_df=complaint_out,
        complaint_result_df=complaint_result_df,
        output_path=args.output,
    )

    print(f"节点准确率: {correct_node / total_node:.4f} ({correct_node}/{total_node})" if total_node else "节点准确率: 0")
    print(f"意向-感兴趣准确率: {correct_interest / total_intent:.4f} ({correct_interest}/{total_intent})" if total_intent else "意向-感兴趣准确率: 0")
    print(f"意向-愿意加微信准确率: {correct_wechat / total_intent:.4f} ({correct_wechat}/{total_intent})" if total_intent else "意向-愿意加微信准确率: 0")
    print(f"投诉准确率: {correct_complaint / total_complaint:.4f} ({correct_complaint}/{total_complaint})" if total_complaint else "投诉准确率: 0")

if __name__ == "__main__":
    main()
