"""
分析 JSON 格式的通话数据（如 ys_dialog_filter_assist_0227_pos.json），提取：
1. 感兴趣的人
2. 愿意加微信的人
3. 失败的原因（非愿意加微信的人）
4. 与原始 sop_node 标签对比

运行示例：
CUDA_VISIBLE_DEVICES=0,1,2,3 python analyse_0227_json.py \
  --input /home/qianxiyu/task/call_analyse_task/ys_dialog_filter_assist_0227_pos.json \
  --output /home/qianxiyu/task/call_analyse_task/ys_dialog_0227_分析结果.xlsx \
  --model-path /home/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
  --batch-size 4 \
  --tp-size 4 \
  --max-tokens 888
"""
import json
import argparse
import time
from typing import List, Dict, Any
from vllm import LLM, SamplingParams
import pandas as pd


# ===========================
# 1. Prompt 构造
# ===========================
def build_prompt_for_query(call_transcript: str) -> str:
    prompt = """
###角色设定

你是专业的电话营销质检分析师，核心任务是基于提供的电话录音文本内容，严格按照下文预设判别标准，逐项完成多维度质检分析，输出标准化JSON结果。分析需客观严谨、有据可依，为后续外呼策略优化（清洗名单、优化话术、调整模型）提供精准数据支撑，杜绝主观臆断与信息延伸。

###核心分析要求
需按"意向分析→投诉分析→节点与失败原因分析"的顺序完成三大核心维度分析。每个维度的结果与理由均需完全依托录音文本，精准对应具体表述，不添加无关信息、不做主观推断，确保分析逻辑连贯、依据充分。

###判别标准（必严格遵循，无特例）

**意向分析（首要分析维度）**
核心任务：判断用户对营销产品的感兴趣程度，及是否愿意添加微信沟通
分类标准：
- 感兴趣：满足以下任一条件即可判定为感兴趣：
1. 用户主动询问产品关键信息（课程内容、价格、报名方式等）
2. 用户明确表达积极意向（"想了解""可以试试""给我发资料"等）
3. 用户配合完成关键操作（如打开微信、搜索服务号、关注服务号等行为）
4. 用户持续配合对话超过2分钟且未明确拒绝
- 不感兴趣：用户未表现出任何积极询问或接受意向，包括明确拒绝、无有效回应（如沉默、敷衍应答）、中途挂断且无积极反馈等情况。
- 愿意加微信：仅当用户明确同意添加微信（如"可以加微信""你加我吧""把你微信号发我"等）时判定为"愿意"；未提及加微信、明确拒绝加微信、无相关回应，均统一判定为"不愿意加微信"。

**投诉分析（仅用户判定为"不感兴趣"时触发分析）**
核心任务：判断不感兴趣的用户是否存在不满情绪或投诉倾向
分类标准：
- 有投诉倾向：用户明确表达不满情绪，包括但不限于提及"骚扰电话""别再打了""投诉你"等表述，或使用不文明用语，以及其他强烈反感的表达。
- 无投诉倾向：用户仅单纯拒绝、敷衍应答或无回应，未表现出任何不满、反感情绪及相关表述。

**节点分析**
核心任务：判断通话结束在哪个阶段

通话流程阶段（按顺序）：产品说明 → 打开微信 → 搜索服务号 → 关注服务号 → 添加微信

请判断通话最终停留在哪个阶段，输出"结束节点"字段，值只能是以下之一：
- "产品说明"：用户在产品说明阶段就挂断/拒绝，未进入微信引导流程
- "打开微信"：进入到引导用户打开微信的阶段
- "搜索服务号"：进入到引导用户搜索服务号的阶段
- "关注服务号"：进入到引导用户关注服务号的阶段
- "添加微信"：进入到引导用户添加微信的阶段（最终阶段）

**不愿意加微信的原因分析（重要：由你自行归纳总结）**
针对不愿意加微信的用户，请根据对话内容，自行归纳总结用户不愿意加微信的具体原因。不要使用泛化的分类如"其他原因"，而是要具体描述：
1. 用户明确给出的拒绝理由（如"不需要"、"已经有了"、"没时间"等）
2. 或者对话未能成功引导的原因（如用户快速挂断、转入语音留言等）

常见原因示例（仅供参考，请根据实际对话内容自由归纳）：
- "用户明确表示不需要该课程"
- "用户表示已经报了类似课程"
- "用户表示正在忙，没时间"
- "用户表示孩子已经长大/不在身边"
- "用户不信任电话营销，拒绝添加陌生人"
- "用户要求不要再打电话"
- "接听者非目标人群（老人/小孩），无法决策"
- "用户快速挂断，未等产品介绍完"
- "通话转入语音留言信箱，未能与用户沟通"
- "AI回复不当，导致用户反感"
- 如果用户愿意加微信，填写"无（用户已同意加微信）"

###输入数据（待分析电话录音文本）
__CALL_TRANSCRIPT__

###输出要求
- 只输出一个 JSON 数组，必须以 `[` 开头，以 `]` 结尾，最后一个字符必须是 `]`。
- 数组内包含 3 个对象，按顺序：意向分析、投诉分析、节点分析。
- 禁止输出任何非 JSON 字符：包括 Markdown、标题、说明、注意事项、注释。
- 输出完 `]` 立即停止生成，不要再输出任何内容。

###输出格式
[
{
"分析维度": "意向分析",
"结果": {
"感兴趣": "不感兴趣",
"愿意加微信": "不愿意加微信"
},
"理由": "用户听到产品说明后明确表示不需要"
},
{
"分析维度": "投诉分析",
"结果": {
"投诉倾向": "无"
},
"理由": "用户仅表示不需要，未体现不满情绪"
},
{
"分析维度": "节点分析",
"结果": {
"结束节点": "产品说明",
"不愿意加微信原因": "用户明确表示不需要该课程"
},
"理由": "营销人员完成产品说明，用户给出拒绝回应后结束通话"
}
]

""".strip()
    return prompt.replace("__CALL_TRANSCRIPT__", call_transcript.strip())


# ===========================
# 2. 安全批量推理
# ===========================
def safe_generate_batch(
    llm,
    prompts: List[str],
    init_max_tokens=512,
    temperature=0.0,
    top_p=1.0,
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
# 3. 解析模型输出
# ===========================
def parse_model_json(text: str) -> list:
    if not text:
        return []

    cleaned = text.strip()

    # 去掉 ``` 包裹
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    # 补全尾部 ]
    if not cleaned.endswith("]"):
        cleaned = cleaned + "]"

    # 尝试直接解析
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 尝试 json_repair
    try:
        from json_repair import repair_json
        repaired = repair_json(cleaned, return_objects=False)
        return json.loads(repaired)
    except Exception:
        pass

    return []


def extract_intent(parsed: list) -> Dict[str, str]:
    """从解析结果中提取意向分析"""
    result = {"感兴趣": "", "愿意加微信": "", "理由": ""}
    if not parsed or not isinstance(parsed, list):
        return result
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if item.get("分析维度") == "意向分析":
            res = item.get("结果") or {}
            if isinstance(res, dict):
                result["感兴趣"] = str(res.get("感兴趣") or "").strip()
                result["愿意加微信"] = str(res.get("愿意加微信") or "").strip()
            result["理由"] = str(item.get("理由") or "").strip()
            return result
    return result


def extract_complaint(parsed: list) -> Dict[str, str]:
    """从解析结果中提取投诉分析"""
    result = {"投诉倾向": "", "理由": ""}
    if not parsed or not isinstance(parsed, list):
        return result
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if item.get("分析维度") == "投诉分析":
            res = item.get("结果") or {}
            if isinstance(res, dict):
                result["投诉倾向"] = str(res.get("投诉倾向") or "").strip()
            result["理由"] = str(item.get("理由") or "").strip()
            return result
    return result


def extract_node_and_failure(parsed: list) -> Dict[str, str]:
    """从解析结果中提取节点分析（结束节点）和不愿意加微信原因"""
    result = {"结束节点": "", "不愿意加微信原因": "", "理由": ""}
    if not parsed or not isinstance(parsed, list):
        return result
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if item.get("分析维度") == "节点分析":
            res = item.get("结果") or {}
            if isinstance(res, dict):
                result["结束节点"] = str(res.get("结束节点") or "").strip()
                result["不愿意加微信原因"] = str(res.get("不愿意加微信原因") or "").strip()
            result["理由"] = str(item.get("理由") or "").strip()
            return result
    return result


# ===========================
# 4. sop_node 标签映射
# ===========================
def map_sop_node_to_label(sop_node: str) -> Dict[str, str]:
    """
    将原始 sop_node 标签映射为标准化标签
    A: 愿意加微信
    B: 感兴趣（但未加微信）
    C: 不感兴趣
    拒绝/投诉/非目标人群/无网络: 其他情况
    """
    sop_node = str(sop_node).strip().upper() if sop_node else ""
    
    if sop_node == "A":
        return {"原始_感兴趣": "感兴趣", "原始_愿意加微信": "愿意加微信"}
    elif sop_node == "B":
        return {"原始_感兴趣": "感兴趣", "原始_愿意加微信": "不愿意加微信"}
    elif sop_node == "C":
        return {"原始_感兴趣": "不感兴趣", "原始_愿意加微信": "不愿意加微信"}
    elif sop_node in ["拒绝", "投诉", "非目标人群", "无网络"]:
        return {"原始_感兴趣": "不感兴趣", "原始_愿意加微信": "不愿意加微信"}
    else:
        return {"原始_感兴趣": "未知", "原始_愿意加微信": "未知"}


# ===========================
# 5. 主推理流程
# ===========================
def run_inference(
    data: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 4,
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
) -> List[Dict[str, Any]]:
    n = len(data)
    print(f"共 {n} 条记录，batch_size={batch_size}")
    print(f"加载模型：{model_path}")

    t_global0 = time.time()

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.82,
        tensor_parallel_size=tensor_parallel_size,
        enable_prefix_caching=True,
        max_model_len=32618
    )

    total_infer_time = 0.0
    results: List[Dict[str, Any]] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = data[start:end]

        prompts = [build_prompt_for_query(x["通话内容"]) for x in batch]

        t0 = time.time()
        texts = safe_generate_batch(
            llm,
            prompts,
            init_max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        t1 = time.time()

        batch_time = t1 - t0
        total_infer_time += batch_time

        for i, raw in enumerate(texts):
            parsed = parse_model_json(raw)
            x = batch[i]
            
            intent = extract_intent(parsed)
            complaint = extract_complaint(parsed)
            node_failure = extract_node_and_failure(parsed)
            
            # 获取原始标签映射
            original_label = map_sop_node_to_label(x.get("sop_node", ""))

            out = {
                "通话ID": x.get("通话ID", ""),
                "被叫号码": x.get("被叫号码", ""),
                "原始sop_node": x.get("sop_node", ""),
                "原始_感兴趣": original_label.get("原始_感兴趣", ""),
                "原始_愿意加微信": original_label.get("原始_愿意加微信", ""),
                "通话内容": x.get("通话内容", ""),
                # 模型输出 - 意向分析
                "模型_感兴趣": intent.get("感兴趣", ""),
                "模型_愿意加微信": intent.get("愿意加微信", ""),
                "意向分析理由": intent.get("理由", ""),
                # 投诉分析
                "投诉倾向": complaint.get("投诉倾向", ""),
                "投诉分析理由": complaint.get("理由", ""),
                # 节点分析
                "结束节点": node_failure.get("结束节点", ""),
                "不愿意加微信原因": node_failure.get("不愿意加微信原因", ""),
                "节点分析理由": node_failure.get("理由", ""),
                # 对比结果
                "感兴趣_是否一致": "",
                "愿意加微信_是否一致": "",
                # 原始输出
                "raw_output": raw,
            }
            
            # 计算一致性
            out["感兴趣_是否一致"] = "一致" if out["原始_感兴趣"] == out["模型_感兴趣"] else "不一致"
            out["愿意加微信_是否一致"] = "一致" if out["原始_愿意加微信"] == out["模型_愿意加微信"] else "不一致"
            
            results.append(out)

        print(f"[进度] {end}/{n} | batch={len(batch)} | 耗时 {batch_time:.2f}s | 单条 {batch_time/len(batch):.4f}s")

    t_global1 = time.time()
    print(f"总耗时（含加载）：{t_global1 - t_global0:.2f}s")
    print(f"推理总耗时(不含加载): {total_infer_time:.4f}s")

    return results


# ===========================
# 6. 结果汇总与输出
# ===========================
def generate_summary_sheets(results: List[Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
    """生成汇总的 Sheet"""
    df_all = pd.DataFrame(results)
    
    # 1. 感兴趣的人（模型判断）
    df_interested = df_all[df_all["模型_感兴趣"] == "感兴趣"][
        ["通话ID", "被叫号码", "原始sop_node", "原始_感兴趣", "模型_感兴趣", 
         "感兴趣_是否一致", "通话内容", "意向分析理由"]
    ].copy()
    
    # 2. 愿意加微信的人（模型判断）
    wechat_positive_values = ["愿意加微信", "愿意", "是"]
    df_wechat = df_all[df_all["模型_愿意加微信"].isin(wechat_positive_values)][
        ["通话ID", "被叫号码", "原始sop_node", "原始_愿意加微信", "模型_愿意加微信", 
         "愿意加微信_是否一致", "通话内容", "意向分析理由"]
    ].copy()
    
    # 3. 不愿意加微信原因分析（非愿意加微信的人）
    df_failure = df_all[~df_all["模型_愿意加微信"].isin(wechat_positive_values)][
        ["通话ID", "被叫号码", "原始sop_node", "通话内容", "模型_感兴趣", "模型_愿意加微信", 
         "结束节点", "不愿意加微信原因", "节点分析理由"]
    ].copy()
    
    # 4. 不一致的样本（重点分析）
    df_inconsistent_interest = df_all[df_all["感兴趣_是否一致"] == "不一致"][
        ["通话ID", "被叫号码", "原始sop_node", "原始_感兴趣", "模型_感兴趣", 
         "通话内容", "意向分析理由"]
    ].copy()
    
    df_inconsistent_wechat = df_all[df_all["愿意加微信_是否一致"] == "不一致"][
        ["通话ID", "被叫号码", "原始sop_node", "原始_愿意加微信", "模型_愿意加微信", 
         "通话内容", "意向分析理由"]
    ].copy()
    
    # 5. 统计汇总
    total = len(df_all)
    
    # 模型统计
    model_interested_count = len(df_interested)
    model_wechat_count = len(df_wechat)
    
    # 原始标签统计
    original_interested_count = len(df_all[df_all["原始_感兴趣"] == "感兴趣"])
    original_wechat_count = len(df_all[df_all["原始_愿意加微信"] == "愿意加微信"])
    
    # 一致性统计
    interest_consistent = len(df_all[df_all["感兴趣_是否一致"] == "一致"])
    wechat_consistent = len(df_all[df_all["愿意加微信_是否一致"] == "一致"])
    
    # 混淆矩阵 - 感兴趣
    tp_interest = len(df_all[(df_all["原始_感兴趣"] == "感兴趣") & (df_all["模型_感兴趣"] == "感兴趣")])
    fp_interest = len(df_all[(df_all["原始_感兴趣"] != "感兴趣") & (df_all["模型_感兴趣"] == "感兴趣")])
    fn_interest = len(df_all[(df_all["原始_感兴趣"] == "感兴趣") & (df_all["模型_感兴趣"] != "感兴趣")])
    tn_interest = len(df_all[(df_all["原始_感兴趣"] != "感兴趣") & (df_all["模型_感兴趣"] != "感兴趣")])
    
    # 混淆矩阵 - 愿意加微信
    tp_wechat = len(df_all[(df_all["原始_愿意加微信"] == "愿意加微信") & (df_all["模型_愿意加微信"].isin(wechat_positive_values))])
    fp_wechat = len(df_all[(df_all["原始_愿意加微信"] != "愿意加微信") & (df_all["模型_愿意加微信"].isin(wechat_positive_values))])
    fn_wechat = len(df_all[(df_all["原始_愿意加微信"] == "愿意加微信") & (~df_all["模型_愿意加微信"].isin(wechat_positive_values))])
    tn_wechat = len(df_all[(df_all["原始_愿意加微信"] != "愿意加微信") & (~df_all["模型_愿意加微信"].isin(wechat_positive_values))])
    
    # 计算精确率、召回率、F1
    precision_interest = tp_interest / (tp_interest + fp_interest) if (tp_interest + fp_interest) > 0 else 0
    recall_interest = tp_interest / (tp_interest + fn_interest) if (tp_interest + fn_interest) > 0 else 0
    f1_interest = 2 * precision_interest * recall_interest / (precision_interest + recall_interest) if (precision_interest + recall_interest) > 0 else 0
    
    precision_wechat = tp_wechat / (tp_wechat + fp_wechat) if (tp_wechat + fp_wechat) > 0 else 0
    recall_wechat = tp_wechat / (tp_wechat + fn_wechat) if (tp_wechat + fn_wechat) > 0 else 0
    f1_wechat = 2 * precision_wechat * recall_wechat / (precision_wechat + recall_wechat) if (precision_wechat + recall_wechat) > 0 else 0
    
    summary_data = [
        {"指标": "===== 基本统计 =====", "数量": "", "占比": ""},
        {"指标": "总通话数", "数量": total, "占比": "100%"},
        {"指标": "---", "数量": "---", "占比": "---"},
        {"指标": "===== 感兴趣判断 =====", "数量": "", "占比": ""},
        {"指标": "原始标签-感兴趣数", "数量": original_interested_count, "占比": f"{original_interested_count/total*100:.2f}%"},
        {"指标": "模型判断-感兴趣数", "数量": model_interested_count, "占比": f"{model_interested_count/total*100:.2f}%"},
        {"指标": "感兴趣判断一致数", "数量": interest_consistent, "占比": f"{interest_consistent/total*100:.2f}%"},
        {"指标": "感兴趣判断不一致数", "数量": len(df_inconsistent_interest), "占比": f"{len(df_inconsistent_interest)/total*100:.2f}%"},
        {"指标": "---", "数量": "---", "占比": "---"},
        {"指标": "感兴趣-精确率(Precision)", "数量": f"{precision_interest:.4f}", "占比": ""},
        {"指标": "感兴趣-召回率(Recall)", "数量": f"{recall_interest:.4f}", "占比": ""},
        {"指标": "感兴趣-F1分数", "数量": f"{f1_interest:.4f}", "占比": ""},
        {"指标": "---", "数量": "---", "占比": "---"},
        {"指标": "===== 愿意加微信判断 =====", "数量": "", "占比": ""},
        {"指标": "原始标签-愿意加微信数", "数量": original_wechat_count, "占比": f"{original_wechat_count/total*100:.2f}%"},
        {"指标": "模型判断-愿意加微信数", "数量": model_wechat_count, "占比": f"{model_wechat_count/total*100:.2f}%"},
        {"指标": "愿意加微信判断一致数", "数量": wechat_consistent, "占比": f"{wechat_consistent/total*100:.2f}%"},
        {"指标": "愿意加微信判断不一致数", "数量": len(df_inconsistent_wechat), "占比": f"{len(df_inconsistent_wechat)/total*100:.2f}%"},
        {"指标": "---", "数量": "---", "占比": "---"},
        {"指标": "愿意加微信-精确率(Precision)", "数量": f"{precision_wechat:.4f}", "占比": ""},
        {"指标": "愿意加微信-召回率(Recall)", "数量": f"{recall_wechat:.4f}", "占比": ""},
        {"指标": "愿意加微信-F1分数", "数量": f"{f1_wechat:.4f}", "占比": ""},
        {"指标": "---", "数量": "---", "占比": "---"},
        {"指标": "===== 混淆矩阵-感兴趣 =====", "数量": "", "占比": ""},
        {"指标": "TP(原始=感兴趣,模型=感兴趣)", "数量": tp_interest, "占比": ""},
        {"指标": "FP(原始≠感兴趣,模型=感兴趣)", "数量": fp_interest, "占比": ""},
        {"指标": "FN(原始=感兴趣,模型≠感兴趣)", "数量": fn_interest, "占比": ""},
        {"指标": "TN(原始≠感兴趣,模型≠感兴趣)", "数量": tn_interest, "占比": ""},
        {"指标": "---", "数量": "---", "占比": "---"},
        {"指标": "===== 混淆矩阵-愿意加微信 =====", "数量": "", "占比": ""},
        {"指标": "TP(原始=愿意,模型=愿意)", "数量": tp_wechat, "占比": ""},
        {"指标": "FP(原始≠愿意,模型=愿意)", "数量": fp_wechat, "占比": ""},
        {"指标": "FN(原始=愿意,模型≠愿意)", "数量": fn_wechat, "占比": ""},
        {"指标": "TN(原始≠愿意,模型≠愿意)", "数量": tn_wechat, "占比": ""},
    ]
    
    # 原始 sop_node 分布
    sop_dist = df_all["原始sop_node"].value_counts().to_dict()
    summary_data.append({"指标": "---", "数量": "---", "占比": "---"})
    summary_data.append({"指标": "===== 原始sop_node分布 =====", "数量": "", "占比": ""})
    for node, cnt in sop_dist.items():
        if node:
            summary_data.append({"指标": f"  {node}", "数量": cnt, "占比": f"{cnt/total*100:.2f}%"})
    
    df_summary = pd.DataFrame(summary_data)
    
    return {
        "汇总统计": df_summary,
        "感兴趣的人(模型)": df_interested,
        "愿意加微信的人(模型)": df_wechat,
        "失败原因分析": df_failure,
        "感兴趣不一致样本": df_inconsistent_interest,
        "愿意加微信不一致样本": df_inconsistent_wechat,
        "全部结果": df_all,
    }


def save_to_xlsx(sheets: Dict[str, pd.DataFrame], output_path: str):
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"结果已保存到: {output_path}")


# ===========================
# 7. Main
# ===========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="输入 JSON 文件路径")
    parser.add_argument("--output", required=True, help="输出 xlsx 文件路径")
    parser.add_argument("--model-path", required=True, help="模型路径")
    parser.add_argument("--limit", type=int, default=0, help="限制处理条数 (0=不限制)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    args = parser.parse_args()

    # 读取 JSON 数据
    print(f"读取数据: {args.input}")
    with open(args.input, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    print(f"原始数据量: {len(raw_data)}")

    # 字段映射：JSON 字段 -> 统一字段
    data = []
    for item in raw_data:
        # 从 context 提取通话内容
        context = item.get("context", [])
        if isinstance(context, list):
            # context 是对话列表，拼接为文本
            call_content = "\n".join([
                f"{turn.get('role', 'unknown')}: {turn.get('content', '')}" 
                for turn in context if isinstance(turn, dict)
            ])
        else:
            call_content = str(context)
        
        mapped = {
            "通话ID": item.get("session_id", ""),
            "被叫号码": item.get("mobile", item.get("mobile_md5", "")),
            "通话内容": call_content.strip(),
            "sop_node": item.get("sop_node", ""),
            # 保留其他原始字段
            "location": item.get("location", ""),
            "date": item.get("date", ""),
            "ring_du": item.get("ring_du", ""),
            "answer_du": item.get("answer_du", ""),
            "robot_round": item.get("robot_round", ""),
            "user_round": item.get("user_round", ""),
        }
        data.append(mapped)

    # 过滤有效通话内容
    data = [x for x in data if x["通话内容"].strip()]
    print(f"有效通话数据量: {len(data)}")

    # 限制条数
    if args.limit and args.limit > 0:
        data = data[:args.limit]
        print(f"限制处理条数: {len(data)}")

    # 运行推理
    results = run_inference(
        data=data,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tp_size,
    )

    # 生成汇总结果
    sheets = generate_summary_sheets(results)

    # 保存结果
    save_to_xlsx(sheets, args.output)

    # 打印简要统计
    print("\n========== 分析结果汇总 ==========")
    print(sheets["汇总统计"].to_string(index=False))


if __name__ == "__main__":
    main()