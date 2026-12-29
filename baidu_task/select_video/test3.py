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
# 2. 构造 Prompt（你那一套规则）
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
2. 关键词识别：
   - 找出query中与“视频创作”相关的关键词或表达，例如：拍短视频、做短视频、自媒体运营、涨粉、变现、带货视频、投稿、发布作品、发视频等。
   - 找出query中与“视频剪辑”相关的关键词或表达，例如：剪辑、剪视频、混剪、卡点、调色、加字幕、配音，或出现各类剪辑软件名称（如剪映、PR、Final Cut等）及其使用问题。
   - 找出query中与“视频制作课程/学习”相关的关键词或表达，例如：怎么学剪辑、剪辑教程、剪辑培训班、系统学习、从零学、视频剪辑课程、报班等。
# 判断逻辑（按优先级依次判断，一旦命中上层规则就给出结果，不再被下层覆盖）
1. 【最高优先级：剪辑软件名称】
    * 只要 query 中出现以下任意视频剪辑或视频制作软件名称（包括但不限于背景知识中列出的所有软件，如：剪映、必剪、CapCut），（注意这些词确实指向“剪辑软件本身” 而非其他同名却不是剪辑软件的），无论语义是在问下载、安装、教程、用途、前景、版本，修复报错、兼容性问题、配置问题（注意P图软件也与剪辑相关）
         均必须判定为 “有意图”。
        *若软件名是高度歧义缩写（如 cpr），必须结合语境判断，如果语境明显与视频制作/剪辑无关，则判定为“无意图”

2. 【学习 / 课程相关】
   - 若 query 中出现与视频制作课程或学习相关的词，如：
     - “怎么学剪辑”“自学剪辑”“剪辑教程”“剪辑培训班”“系统学习”“从零学”“视频剪辑课程”“报班”
   - 说明用户有学习剪辑或视频制作课程的意图，判定为 `"是否有意图": "是"`。

3. 【创作 / 剪辑 / 运营动作】
* 若 query 中出现明显与“做视频/发视频/运营账号/剪辑视频”相关的需求、问题或操作指引，例如：
拍短视频、自媒体运营、涨粉、变现、带货视频、投稿、发布作品、剪视频、剪辑、调色、加字幕、配音、混剪怎么做、卡点怎么剪、成品短视频、短视频制作步骤或流程，
以及与发布相关的标题/文案类需求（如：抖音标题、标题怎么写、文案模板、封面文案），
则判定为 "是否有意图": "是"。


4. 【平台发布规则 / 内容规范】
   - 特别规则：如果 query 在询问在某个平台“发布/上传/短视频”时的规则或限制，如：
     - 是否需要实名认证、是否需要身份证件或资质（例如“发布抖音要实名吗”）
     - 短视频长度、比例、封面要求、文案敏感词、限流原因
   - 说明用户有在平台发布内容的意图，视为视频创作相关兴趣，判定为 `"是否有意图": "是"`。
   -若 query 仅涉及平台的商业化功能（如：店铺、商品挂载、权限开通、流量运营），
且未涉及“制作视频本身”的行为（如剪辑、生成、制作、上传视频内容等），判定为否。
5. 【创作者语境词 + 分享行为】
   - 当 query 中同时出现：
     - “创作者语境词”：原图、无水印、成片、素材包、封面图、模板、原视频、原素材、求三连、求点赞、分享作品 等
     - 和“分享行为”：发链接、链接在这里、原图在这里、素材放这里、求同款素材 等
   - 说明用户参与创作/二创素材的获取或分享，判定为 `"是否有意图": "是"`。

6. 【商务 / 项目相关】
   - 如果 query 中出现与视频制作相关的商务/项目词汇，例如：
     - 报价单、预算、费用、单价、合同、协议、清单、流程、交付、验收单、需求文档、项目书、制作周期、成本 等
   - 即使没有出现“剪辑/拍摄/发布”等字眼，也视为视频制作相关，判定为 `"是否有意图": "是"`。

7. 【“剪辑版 / 混剪”相关的细分规则】
     -  若 query 中出现“混剪、高燃混剪、卡点混剪、剪辑版、剪辑合集”等词语：
     - **如果语义是观看或评价现成视频**，如“高燃混剪太帅了”，
       且没有出现“怎么做/如何剪/用什么软件/教程”等操作或学习词汇，则属于内容消费行为，判定为 `"是否有意图": "否"`。
     - **如果语义是在询问制作方法或工具**，如“高燃混剪怎么做”“混剪用什么软件”“求混剪教程”，
       则视为视频剪辑相关，判定为 `"是否有意图": "是"`。
   - 若 query 中出现“剪辑版”等，且重点在于该版本的剪辑、设置、制作、语言版本等，也视为剪辑相关内容，判定为 `"是否有意图": "是"`。

8. 【纯内容消费 / 非剪辑软件下载 → 无意图】
   - 如果 query 仅仅是：
     - 看视频/刷视频/转发视频/分享现成视频/找现成视频/看直播/看比赛回放/看电影动漫等 **内容消费行为**；
     - 或只是下载/登录/安装 **非剪辑软件或平台本身**（如：“youtube登录不上“），
       且没有出现任何发布/创作/剪辑/学习相关行为，
   - 则判定为 `"是否有意图": "否"`。

9. 【概念解释 ≠ 创作意图】
   - 仅仅是解释概念、了解某个平台或名词含义，
     且没有进一步提问“怎么做/怎么剪/怎么发/如何运营/如何学习”等操作或课程相关内容，
   - 视为无创作/剪辑/课程意图，判定为 `"是否有意图": "否"`。
    -但涉及问专业或比较具体剪辑/专业视频制作和方法的概念，要认为有意图
   - 判断时要结合整体语义，不要仅因为提到了平台名称（如抖音、YouTube）就认为有意图。

# 输入数据
以下是该用户的一系列搜索 query（每行一个）：
{user_query_block}

# 输出要求
- 你必须只输出一个合法 JSON 对象，不要输出任何多余文字。
- 不要使用 ```json 或 ``` 包裹，不要输出代码块。
- JSON 结构如下：

{{
  "是否有意图": "是" 或 "否",
  "判断理由": "用简短中文说明你做出这个判断的关键依据，例如出现了哪些关键词或表达了什么需求。"
}}

请直接给出上述 JSON。
"""
    return prompt


# ===========================
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> Dict[str, str]:
    """
    从模型输出中尽量提取 JSON；失败则返回空字段。
    同时处理可能的 ```json 代码块。
    """
    if not text:
        return {"意图": "", "理由": ""}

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
            return {
                "意图": data.get("是否有意图", ""),
                "理由": data.get("判断理由", "")
            }
    except Exception:
        pass

    return {"意图": "", "理由": ""}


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

    # ===== 新增：统计意图人数 =====
    intent_count = 0   # 是否有意图 = "是" 的人数
    total_count = num_samples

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

            # 统计有意图人数（严格按 "是" 计数）
            if parsed["意图"] == "是":
                intent_count += 1

            # 深拷贝一份用户原始数据，按“用户粒度”保留原样
            sample_copy = deepcopy(batch[i])

            # 挂上 prediction 字段
            sample_copy["prediction"] = {
                "raw_output": raw,
                "是否有意图": parsed["意图"],
                "判断理由": parsed["理由"],
            }

            results.append(sample_copy)

        print(
            f"[进度] {end_idx}/{num_samples} | batch={len(batch)} | "
            f"耗时 {t1 - t0:.2f}s | 单用户 {(t1 - t0)/len(batch):.3f}s"
        )

    infer_end = time.time()
    global_end = time.time()

    # ===== 新增：意图占比统计输出 =====
    ratio = (intent_count / total_count) if total_count > 0 else 0.0
    print("\n====== 意图占比统计 ======")
    print(f"有意图人数：{intent_count}")
    print(f"总人数：{total_count}")
    print(f"有意图占比：{ratio:.4f} （约 {ratio * 100:.2f}% ）")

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
    parser.add_argument("--max-tokens", type=int, default=128)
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
