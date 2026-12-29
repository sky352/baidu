#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import argparse
import time
from typing import List, Dict, Any
from copy import deepcopy
from vllm import LLM, SamplingParams
import os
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
import csv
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
            all_data.append({
                "query_info": [
                    {"query": q, "query_type": qt}
                ]
            })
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
            all_data.append({
                "query_info": [
                    {"query": q, "query_type": default_query_type}
                ]
            })
    return all_data
def expand_input_paths(path: str) -> List[str]:
    """
    如果是文件，直接返回 [path]
    如果是目录，返回该目录下所有 .json/.csv/.txt 文件（非递归）
    """
    if os.path.isfile(path):
        return [path]

    if os.path.isdir(path):
        files = []
        for name in os.listdir(path):
            full_path = os.path.join(path, name)
            if os.path.isfile(full_path) and name.lower().endswith((".json", ".csv", ".txt")):
                files.append(full_path)
        if not files:
            raise ValueError(f"目录 {path} 下没有可用的 json/csv/txt 文件")
        return sorted(files)

    raise ValueError(f"路径不存在：{path}")
# ===========================
# 2. 构造 Prompt（你那一套规则）
# ===========================
def build_prompt(query: str) -> str:
    query = (query or "").strip()
    user_query_block = f"查询1：{query}"

    prompt = f"""
# 角色设定
你是一个资深的数据分析师，擅长从用户的搜索 query / 文本行为中挖掘其潜在的创作与生产意图。你的分析逻辑严谨、结论清晰，能够区分“内容消费”和“内容创作/生产”的本质差异。

# 任务目标
根据用户的搜索 query，分别判断其是否对以下四个方向存在明确兴趣或需求（可多选）：
1) 视频创作
2) 视频剪辑
3) 视频制作课程 / 学习
4) 图文生成 / 图文创作

你需要输出 JSON，包含：
- 是否有创作意图: "是" / "否"
- 命中方向: 以上四类的数组（可为空）
- 判断依据: 一句话说明命中的规则

# 背景知识
【视频平台（发布/变现）】
国内：抖音，快手，B站，西瓜视频，小红书，百家号，头条号，视频号
国外：YouTube，TikTok，Vimeo On Demand，Pond5，Instagram Reels，Twitter，Facebook Watch

【视频剪辑/制作工具（不限于）】
国内：剪映, 快影, 必剪, 快剪辑, WINK, 度加剪辑, 秒剪, 小影VivaVideo, 乐秀VideoShow, 蜜蜂剪辑, 爱拍剪辑, 新简剪辑, 爱剪辑, 万兴播爆, 模力视频, AutoCut, Funclip, AI解说大师, 花瓣剪辑, 巧影, 醒图视频, 一闪, 醒图
国外：Adobe Premiere Pro, Premiere, PR, Final Cut Pro, FCP, DaVinci Resolve, Resolve, Lightworks, HitFilm Pro, Sony Vegas Pro, Vegas, Avid Media Composer, iMovie, Filmora, Camtasia, Blender, Vegas Movie Studio, Runway ML, Shotcut, OpenShot, Clipchamp, CapCut

【图文创作/生成场景】
自媒体图文（公众号、小红书、百家号、头条号、知乎等）
营销文案、种草笔记、长文/短文写作
AI 图文生成（文生图、图文混排、封面图+文案）
海报、封面、配图、信息图、长图文

【图文/设计/AI 生成工具（不限于）】
AI写作：ChatGPT、Claude、通义千问、文心一言、豆包、Notion AI
设计图文：Canva、稿定设计、创客贴、醒图、PicsArt、Photoshop
AI作图：Midjourney、Stable Diffusion、DALL·E、文心一格、通义万相
排版笔记：Notion、飞书文档、石墨文档

# 统一判断逻辑（按优先级）
0) 初步分析：仔细阅读 query，理解核心诉求。区分“看/找资源/欣赏/评价”(消费) vs “做/剪/发/运营/学习/交付”(创作生产)。

1) 【最高优先级：工具/软件名称命中 → 必有意图】
- 只要 query 中出现明确指向“视频剪辑/视频制作/图文设计/AI写作/AI作图”的工具名称（如：剪映、CapCut、Premiere、DaVinci Resolve、Canva、Photoshop、ChatGPT、Midjourney 等），
  无论语义是在问下载、安装、教程、用途、前景、版本、修复报错、兼容性、配置问题、收费、模板效果等，
  均判定为：是否有创作意图="是"。
- 若软件名是高度歧义缩写（如 cpr），必须结合语境判断；语境明显与创作/剪辑/图文生成无关，则为“否”。

2) 【学习/课程相关 → 有意图】
- 出现：怎么学剪辑/自学剪辑/剪辑教程/剪辑培训班/系统学习/从零学/视频剪辑课程/视频制作课/报班
- 或：怎么写文案/图文怎么做/从零学图文/AI画图教程/图文排版技巧/小红书图文教程/公众号写作教程
  → 判定为“是”，并命中方向含“视频制作课程/学习”或“图文生成/图文创作”。

3) 【明确的创作/剪辑/运营动作 → 有意图】
- 视频方向：拍短视频/做视频/剪视频/剪辑/调色/加字幕/配音/混剪/卡点/成品短视频/短视频制作流程/账号运营/涨粉/变现/投稿/发布作品
  → 判定为“是”，命中方向含“视频创作/视频剪辑”（按语义区分，剪辑动作优先命中“视频剪辑”）。
- 图文方向：做图文/配图/做封面/排版/生成图片/图文并茂/长图文/笔记制作/信息图/AI出图/文生图/海报制作
  → 判定为“是”，命中方向含“图文生成/图文创作”。

4) 【平台发布规则/内容规范（创作视角）→ 有意图】
- query 询问在平台（抖音/快手/B站/视频号/YouTube/TikTok/小红书/公众号/知乎等）发布/上传内容的规则或限制（实名、时长、尺寸、封面、比例、敏感词、限流原因、审核等）
  → 判定为“是”，命中方向：视频平台则“视频创作”，图文平台则“图文生成/图文创作”（若不确定可两者都不填但仍判“是”）。
- 若仅涉及电商/店铺/流量/挂载商品等，且未涉及制作或上传内容本身（剪辑/生成/制作/发布内容），则判定为“否”。

5) 【创作者语境词 + 分享行为 → 有意图】
- 同时出现（任一创作者语境词：原图/无水印/成片/素材包/封面图/模板/原视频/原素材/同款） +
  （任一分享线索：发链接/链接在这/求同款素材/素材在这/求三连/求点赞/分享作品）
  → 判定为“是”，命中方向按内容类型选择“视频创作/视频剪辑”或“图文生成/图文创作”。

6) 【商务/项目相关（制作交付）→ 有意图】
- 出现：报价单/预算/费用/单价/合同/协议/清单/流程/交付/验收/需求文档/项目书/制作周期/成本/代做/接单
  → 判定为“是”，命中方向按语境选择视频或图文；不明确则至少判“是”。

7) 【“剪辑版/混剪”细分规则】
- 仅是观看/评价现成内容（如“高燃混剪太帅了”），且没有“怎么做/如何剪/用什么软件/教程/模板/素材”等 → “否”
- 若询问“混剪怎么做/用什么软件/混剪教程/剪辑版怎么弄”等 → “是”，命中方向“视频剪辑”（可同时命中“视频创作”）。

8) 【纯内容消费/非创作使用 → 无意图】
- 仅看视频/刷视频/找现成视频/电影动漫/比赛直播/欣赏作品/阅读文章/看图，且无任何“制作/剪辑/生成/学习/发布/交付”意图 → 判定为“否”
- 仅下载/登录/安装非剪辑/非图文创作软件或平台本身（如“YouTube 登录不上”），且无创作/剪辑/学习行为 → “否”。

9) 【概念解释 ≠ 创作意图】
- 仅解释平台/概念含义，没有“怎么做/怎么剪/怎么发/如何学习/怎么生成/模板” → “否”
- 若问题是在问创作方法或专业概念的用法（如“什么是 LUT，怎么用在剪辑里”“信息图怎么做”） → “是”。


# 输入数据
以下是用户的一系列 query（每行一个）：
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

# ===========================
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> Dict[str, str]:
    """
    从模型输出中尽量提取 JSON；失败则返回空字段。
    同时处理可能的 ```json 代码块。
    """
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
            return {
                "意图": data.get("是否有意图", ""),
            }
    except Exception:
        pass

    return {"意图": ""}
# ===========================
# 4. 按query粒度预测：返回一个 list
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

    # 1) 展开成 query 粒度 + 去重 (query_type, query)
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

            # 只保留必要字段（避免把一堆无用字段带着跑）
            query_samples.append({
                "query": query,
                "query_type": query_type,
            })

    num_samples = len(query_samples)
    print(f"共 {num_samples} 条去重后的 query，batch={batch_size}")
    print(f"加载模型：{model_path}")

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

    results: List[Dict[str, Any]] = []

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = query_samples[start_idx:end_idx]

        prompts = [build_prompt(x["query"]) for x in batch]
        outputs = llm.generate(prompts, sampling_params)

        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            parsed = parse_model_json(raw)

            qi = batch[i]
            results.append({
                "query": qi["query"],
                "query_type": qi["query_type"],
                "prediction": {
                    "raw_output": raw,
                    "是否有意图": parsed.get("意图", ""),
                }
            })

        print(f"[进度] {end_idx}/{num_samples}")

    return results

# ===========================
# 5. CLI：读 JSON → 跑预测 → 输出 JSON（list）
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", help="多个输入文件路径（json/csv/txt），用空格分隔")
    parser.add_argument("--outputs", nargs="+",required=False, help="多个输出文件路径（数量需与inputs一致）")
    parser.add_argument("--output", required=False, help="输出 JSON 文件路径，内容是 list，每个元素多一个 prediction 字段")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    return parser.parse_args()

def main():
    args = parse_args()
    if not args.inputs:
      raise ValueError("必须指定 --inputs")

    for in_path in args.inputs:
      input_files = expand_input_paths(in_path)

      for file_path in input_files:
        out_path = derive_output_path(file_path)  # ✅ 注意这里用 file_path

        print("=" * 80)
        print(f"输入：{file_path}")
        print(f"输出：{out_path}")

        data = []
        lower = file_path.lower()
        if lower.endswith(".csv"):
            data.extend(load_data_from_csv(file_path))
        elif lower.endswith(".txt"):
            data.extend(load_data_from_txt(file_path))
        else:
            data.extend(load_data([file_path]))

        results = run_inference(
            data=data,
            model_path=args.model_path,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.tp_size,
        )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"结果已写入：{out_path} | 条数={len(results)}")


if __name__ == "__main__":
    main()
