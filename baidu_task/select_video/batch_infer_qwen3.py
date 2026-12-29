#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import argparse
import time
from typing import List, Dict, Any
from copy import deepcopy

from vllm import LLM, SamplingParams


# ===========================
# 1. 加载数据：输入必须是 list
# ===========================
def load_data(input_path: str) -> List[Dict[str, Any]]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("输入必须是 list（[ {...}, {...}, ... ]）")
    return data

# ===========================
# 2. 构造 Prompt（优化版：Chat格式 + 逐条分析 + CoT）
# ===========================
def build_prompt(sample: Dict[str, Any]) -> str:
    query_info = sample.get("query_info", [])

    # 拼接所有查询文本
    queries = []
    for idx, qi in enumerate(query_info, 1):
        query = (qi.get("query") or "").strip()
        date = qi.get("date", "")
        if query:
            queries.append(f"查询{idx}（{date}）：{query}")

    user_query_block = "\n".join(queries) if queries else "无"

    # System Prompt: 定义角色和输出格式
    system_content = """你是一个资深的数据分析师，擅长从用户搜索行为中挖掘“视频创作/剪辑/制作”的潜在兴趣。
你的任务是根据用户的搜索历史，不仅要判断用户整体意向，还要对每一条查询进行意图判定。

# 输出要求
1. 必须输出标准的 JSON 格式，不要包含 Markdown 标记（如 ```json）。
2. JSON 需包含以下字段：
   - "query_details": (List[Object]) 逐条分析结果，每项包含：
     - "query_idx": (String) 对应输入的查询编号（如 "查询1"）
     - "query_text": (String) 查询文本
     - "has_intent": (String) "是" 或 "否"
     - "reason": (String) 简短判据
   - "user_analysis": (String) 综合分析用户的整体意图。
   - "user_has_intent": (String) 用户整体结论，固定为 "是" 或 "否"。
   - "user_reason": (String) 一句话总结用户整体意图判断依据。"""

    # User Prompt: 包含规则、示例和待处理数据
    user_content = f"""
# 核心判断规则 (优先级从高到低)
1. 【强意图】搜索 视频剪辑软件(如剪映/PR/CapCut/必剪等) 的下载、教程、使用技巧、报错解决。
2. 【强意图】明确表达 学习意图 (如"怎么学剪辑", "剪辑教程", "视频制作课程", "自媒体运营").
3. 【强意图】具体的 创作/运营行为 (如"拍视频", "加字幕", "配音", "去水印(用于二创)", "投稿", "视频变现").
4. 【中意图】询问 平台发布规则 (如"抖音发视频时长", "违规限流原因").
5. 【无意图】纯内容消费 (如"看电视剧", "刷搞笑视频", "下载视频看"), 或仅下载非创作类软件 (如"YouTube登录").

# 典型示例 (Few-Shot Examples)
<example>
用户搜索:
查询1：剪映电脑版怎么下载
查询2：好听的背景音乐mp3
查询3：庆余年2在线观看
结论JSON:
{{
  "query_details": [
    {{
      "query_idx": "查询1",
      "query_text": "剪映电脑版怎么下载",
      "has_intent": "是",
      "reason": "涉及剪辑软件下载，强创作意图"
    }},
    {{
      "query_idx": "查询2",
      "query_text": "好听的背景音乐mp3",
      "has_intent": "是",
      "reason": "素材收集行为，通常辅助创作"
    }},
    {{
      "query_idx": "查询3",
      "query_text": "庆余年2在线观看",
      "has_intent": "否",
      "reason": "纯内容消费"
    }}
  ],
  "user_analysis": "用户有明确的剪辑工具获取行为（剪映下载）和素材收集行为，尽管有娱乐消费，但创作画像清晰。",
  "user_has_intent": "是",
  "user_reason": "核心命中剪映下载及素材搜索，判定为潜在创作者。"
}}
</example>

# 待分析用户数据
{user_query_block}

请根据上述规则和示例进行分析，直接输出 JSON 结果。
"""

    # 手动拼接 Qwen Chat Template (<|im_start|>system...<|im_end|>)
    prompt = f"<|im_start|>system\n{system_content}<|im_end|>\n<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
    return prompt


# ===========================
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> Dict[str, Any]:
    """
    从模型输出中尽量提取 JSON；失败则返回空字段。
    """
    default_res = {
        "意图": "",
        "理由": "",
        "details": []
    }
    
    if not text:
        return default_res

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
            
            # 提取字段
            user_intent = data.get("user_has_intent") or data.get("是否有意图") or "否"
            user_reason = data.get("user_reason") or data.get("判断理由") or ""
            query_details = data.get("query_details", [])
            
            return {
                "意图": user_intent,
                "理由": user_reason,
                "details": query_details
            }
    except Exception:
        pass

    return default_res


# ===========================
# 4. 按用户粒度预测：返回一个 list
# ===========================
def run_inference(
    data: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
) -> List[Dict[str, Any]]:
    """
    按用户粒度预测：
    - 输入：data 是一个 list，每个元素是一个用户样本（包含 user_info / query_info / latest_search）
    - 输出：同样是一个 list，每个元素 = 原样数据 + prediction 字段
    """
    num_samples = len(data)
    print(f"共 {num_samples} 个用户，batch={batch_size}")
    print(f"加载模型：{model_path}")

    global_start = time.time()

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=tensor_parallel_size,
    )

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    infer_start = time.time()

    results: List[Dict[str, Any]] = []

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = data[start_idx:end_idx]

        prompts = [build_prompt(x) for x in batch]

        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()

        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            parsed = parse_model_json(raw)

            # 深拷贝一份用户原始数据，按“用户粒度”保留原样
            sample_copy = deepcopy(batch[i])

            # 挂上 prediction 字段（你也可以改名）
            sample_copy["prediction"] = {
                "raw_output": raw,
                "是否有意图": parsed["意图"],
                "判断理由": parsed["理由"],
                "query_details": parsed["details"]
            }

            results.append(sample_copy)

        print(
            f"[进度] {end_idx}/{num_samples} | batch={len(batch)} | "
            f"耗时 {t1 - t0:.2f}s | 单用户 {(t1 - t0)/len(batch):.3f}s"
        )

    infer_end = time.time()
    global_end = time.time()

    print("\n====== 耗时统计 ======")
    print(f"纯推理总耗时：{infer_end - infer_start:.2f}s")
    print(f"总耗时（含加载）：{global_end - global_start:.2f}s")
    print(f"平均每用户（纯推理）：{(infer_end - infer_start)/num_samples:.4f}s")
    print("======================\n")

    return results


# ===========================
# 5. CLI：读 JSON → 跑预测 → 输出 JSON（list）
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="输入 JSON 文件，内容是 list")
    parser.add_argument("--output", required=True, help="输出 JSON 文件路径，内容是 list，每个元素多一个 prediction 字段")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1024) # 调大 token 以支持逐条分析
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    data = load_data(args.input)

    results = run_inference(
        data=data,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tp_size,
    )

    # 输出仍然是一个 list，按用户粒度，一条样本一个 dict
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"带预测结果的 list 已写入：{args.output}")


if __name__ == "__main__":
    main()
