#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import argparse
import time
from typing import List, Dict, Any
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams
from transformers import AutoTokenizer
import csv
import os
import pickle
try:
    import polars as pl
except ImportError:
    pl = None
 
from loguru import logger

FINE_LABELS = ["小学全科", "初中全科", "高中全科", "写作提分", "学段未明", "复读相关", "非K12"]
INTENT_LABELS = ["高", "中", "低"]
 
 
def load_pickle(filename):
    """
    Read pickle file
    """
    try:
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        return data
    except Exception as e:
        logger.error('Read PickleFile={} failed, err_msg={}'.format(filename, e))
        raise e
 
 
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


def load_query_data_from_txt(input_path: str):
    """
    输入 TXT 文件，每行一个 query。
    """
    items = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            q = line.strip()
            if not q:
                continue
            items.append({"query": q, "query_type": ""})
    return items
 
def load_query_data_from_parquet(input_path: str):
    """
    输入 parquet 文件，兼容两种结构：
    1) query 粒度：包含 query/query_type 列
    2) user 粒度：包含 search 列，search 为 list[struct]，从中展开 query/query_type
    """
    if pl is None:
        raise ImportError("polars is required for parquet input; use txt/csv/json or install polars")
    df = pl.read_parquet(input_path)
    items = []
    df = df.head(200)
    # if "query" in df.columns:
    #     for row in df.to_dicts():
    #         q = str(row.get("query") or "").strip()
    #         if not q:
    #             continue
    #         items.append({
    #             "query": q,
    #             "query_type": str(row.get("query_type") or "").strip(),
    #             "mobile_md5": str(row.get("mobile_md5") or "").strip(),
    #         })
    #     return items
 
    # if "search" not in df.columns:
    #     raise KeyError(f"Parquet file must contain query or search column: {input_path}")
 
    for row in df.to_dicts():
        mobile_md5 = str(row.get("mobile_md5") or "").strip()
        search_infos = row.get("search") or []
        if not isinstance(search_infos, list):
            continue
        for search_info in search_infos:
            if not isinstance(search_info, dict):
                continue
            q = str(search_info.get("query") or "").strip()
            if not q:
                continue
            query_type = search_info.get("query_type")
            if not query_type:
                query_type = '{}|{}|{}'.format(
                    search_info.get("query_level_1", ""),
                    search_info.get("query_level_2", ""),
                    search_info.get("query_level_3", ""),
                ).replace("-", "")
            items.append({
                "query": q,
                "query_type": str(query_type or "").strip(),
                "mobile_md5": mobile_md5,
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
        
        json_schema = {
            "type": "object",
            "properties": {
                "细分类": {"type": "string", "enum": FINE_LABELS},
                "报课意图": {"type": "string", "enum": INTENT_LABELS},
                "理由": {"type": "string", "maxLength": 30}
            },
            "required": ["细分类", "报课意图", "理由"],
            "additionalProperties": False
        }
        guided_params = GuidedDecodingParams(json=json_schema)
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.2,
            guided_decoding=guided_params,
        )
        outputs = llm.generate(current_prompts, sampling_params)
        next_round_prompts = []
        next_round_indices = []
        for i, output in enumerate(outputs):
            global_idx = remaining_indices[i]
 
            text = output.outputs[0].text if output.outputs else ""
            print(f"第{global_idx}条样本", "prompt", current_prompts[i], "output", output, "text", text)
            
            finish_reason = output.outputs[0].finish_reason if output.outputs else None
            if finish_reason == "length":
                print(f"[警告] prompt[{global_idx}] 输出截断，将提升 max_tokens 重跑")
                
                print("prompt", prompts[global_idx], "text", text)
                next_round_prompts.append(prompts[global_idx])
                next_round_indices.append(global_idx)
            else:
                results[global_idx] = text
        if not next_round_prompts:
            break
        
        remaining_indices = next_round_indices
        current_prompts = next_round_prompts
        max_tokens *= 2
        if max_tokens > 4096:
            print(f"[终止] 已达最大 max_tokens={max_limit}，仍有部分未完整生成。")
            break
 
    return results
# ===========================
# 2. 构造 Prompt：单条 query
# ===========================
def build_prompt_for_query(sample: Dict[str, Any], format_retry: bool = False) -> str:
    q = (sample.get("query") or "").strip()
    qt = (sample.get("query_type") or "").strip()
    #关键词参考：股票收益排行榜、哪个板块收益高、哪个股票值得买、xx方向的股票有哪些等股票询问、建议、分析类；股票代码，股票名称等；投顾、股吧、炒股群、股票交流群、荐股群、带单群等股票分析讨论论坛和群聊等；
 
    # ## 股票意向强度定义
    # 
    # 股票意向强度等级数字表示：
    # - 7: 包含<证券服务与交易类>
    # - 6: 包含<个股/组合投资决策类>
    # - 5: 包含<股票行情与市场研判类>
    # - 4: 包含<公司基本面与估值分析类>
    # - 3: 包含<泛资产配置类>
    # - 2: 包含<交易策略与技术学习类> 和 <股票资讯获取与信息查询类>
    # - 1: 包含<宏观与政策驱动类>
    # - 0: 其他类型
    prompt = f"""
        # K12教育高意向Query识别Prompt
 
        ## 角色设定
        你是数据挖掘专家，专注识别初高中家长的报课搜索意图。你的目标是优先保证“高意图”判断的准确率，宁可将不确定样本降为“中/低”，也不要把泛搜索误判为高意图。
 
        ## 业务目标
        - **核心人群**：有初中/高中报课需求的家长，尤其关注中考、高考、初高中学科补习、冲刺提分、网课/辅导班/一对一等场景。
        - **判定原则**：高意图必须高精度，不能因为出现教育品牌、价格、课程词就直接判高。
 
        ## K12业务背景
        - **目标人群**：30-50岁母亲为主，孩子年龄段9-18岁（小初高）
        - **核心特征**：教育焦虑、认可方法&gt;努力、对低价体验课敏感
        - **主流品牌**：有道领世、猿辅导、作业帮、学而思、高途课堂、新东方、清北网校等
 
        ## 细分类类别（7类）
        | 类别 | 说明 |
        |------|------|
        | 小学全科 | 明确小学阶段、小升初或小学年级/教材/课程场景 |
        | 初中全科 | 初中阶段学科、中考 |
        | 高中全科 | 高中阶段学科、高考 |
        | 写作提分 | 作文、写作、阅读理解专项（不分学段） |
        | 学段未明 | K12相关但未指明学段、K12品牌相关 |
        | 复读相关 | 高考复读、中考复读 |
        | 非K12 | 编程、成人教育、考研、留学、职场培训、无K12上下文 |
 
        **学科涵盖**：
        - 小学：明确出现小学、小升初、一年级至六年级、四年级摘抄、口算、拼音、看图写话、小学生等小学阶段线索时归为小学全科
        - 初中：数学、物理、语文、英语、化学、生物、历史、地理、政治、中考
        - 高中：数学、物理、语文、英语、化学、生物、历史、地理、政治、高考
 
        ## 报课意图判定规则
 
        ### 高意图
        **必须同时满足**：明确K12上下文 + 明确报课决策语义。
        报课决策语义包括：报名/购买/领取/试听，也包括明确学段下的辅导班、补习班、网课、一对一、全托班、冲刺班、培训机构、平台/老师/机构选择、费用咨询。
        优先识别初高中高意图；小学、小升初也可按规则判断，但不能影响初高中判断质量。
 
        | 类型 | 判高条件 | 示例 |
        |------|------|------|
        | 明确报名/购买 | K12品牌/学段/学科 + 报名/购买/领取/入口/官网课 | ✅ "初中数学辅导班怎么报名" ✅ "作业帮初中课报名入口" ❌ "怎么报名" |
        | 课程品类搜索 | 明确学段/考试/学科 + 辅导班/补习班/网课/一对一/全托班/冲刺班/集训班/培训机构 | ✅ "初中补习班" ✅ "初三数学一对一辅导" ✅ "高三冲刺班" |
        | 机构/课程推荐 | 明确初高中场景 + 机构/课程/平台/老师推荐、排行、哪个好、怎么选 | ✅ "初中物理辅导机构推荐" ✅ "高中网课平台哪个好" ✅ "高中化学网课老师排行榜" |
        | 品牌报课评估 | K12品牌 + 明确学段/学科/课程 + 怎么样/哪个好/靠谱吗 | ✅ "猿辅导初中数学课怎么样" ❌ "猿辅导怎么样" |
        | 价格/费用咨询 | 明确学段/考试 + 辅导班/补习班/网课/一对一/冲刺班/集训班/复读班/复读学校 + 费用/价格/收费/价目表/多少钱 | ✅ "高三冲刺班收费标准" ✅ "初中一对一补课多少钱" ✅ "高考复读学校价格" ❌ "高途多少钱" ❌ "高中学费多少钱" |
        | 体验课行动 | K12品牌/学段/课程 + 体验课/试听课 + 领取/报名/预约 | ✅ "作业帮初中数学体验课领取" ❌ "体验课领取" |
        | 复读报班 | 高考/中考复读 + 学校/机构/班/报名/费用/推荐 | ✅ "高考复读学校推荐" ✅ "中考复读班报名" |
 
        ### 中意图
        表达学习需求、品牌/课程了解或价格询问，但报课动作不够明确。对高意图拿不准时，优先判为中意图。
        如果 query 已经出现明确学段 + 具体课程/班型/平台/老师选择，不要因缺少“报名/购买”字样降为中意图。
        | 类型 | 示例 |
        |------|------|
        | 学科问题求助 | "孩子数学计算老出错怎么办" |
        | 学习方法寻求 | "如何提高作文水平" |
        | 阶段性规划 | "小升初暑假如何规划" "高一数学怎么补" |
        | 一般性课程询问 | "有什么好的线上数学课" |
        | 价格询问 | "猿辅导多少钱" "作业帮课程多少钱一节" |
        | 品牌简单搜索 | "猿辅导数学课" "学而思高中课" |
        | 品牌泛评估 | "猿辅导怎么样" "作业帮靠谱吗" |
 
        ### 低意图
        仅查询知识点、资料、免费资源，或没有K12教育上下文。
 
        | 类型 | 示例 |
        |------|------|
        | 知识点查询 | "鸡兔同笼问题讲解" |
        | 资料下载 | "初中数学知识点汇总" |
        | 免费资源 | "免费学习视频" |
        | 纯了解 | "了解一下在线教育" |
        | 无上下文动作词 | "怎么报名" "体验课领取" |
        | 非K12 | "少儿编程" "成人英语" "考研培训" |
 
        ## 关键边界规则
        1. **高意图从严**：只要缺少明确K12上下文或明确报课决策语义，不能判高；但明确学段下的具体课程/班型/平台/老师选择本身就是报课决策语义。
        2. **初高中优先**：出现“初中/初一/初二/初三/中考/高中/高一/高二/高三/高考”等，按对应学段归类。
        3. **品牌泛搜索不判高**：仅“品牌 + 怎么样/靠谱吗/多少钱”默认中意图，除非同时出现明确学段、学科、课程或报名动作。
        4. **课程费用情况判定**：明确学段/考试 + 辅导班/补习班/网课/一对一/冲刺班/集训班/复读班/复读学校 + 费用/价格/收费/价目表/多少钱，可判高；学历学校学费、考试报名费、系统缴费不属于报课费用，不能判高。
        5. **无K12上下文不判高**：纯“报名、优惠、体验课、领取、入口”等词，没有K12品牌/学段/学科时，归为非K12 + 低意图。
        6. **知识学习不等于报课**：查知识点、要资料、找免费课，通常为低意图；如果带明确报班/机构/课程购买语义才升级。
        7. **小学全科从严**：泛词语、组词、读音、成语、诗句意思、造句、近反义词等基础知识查询，若没有明确小学/年级/小升初/小学生上下文，不要归为小学全科，归为非K12 + 低意图。
        8. **学校报名排除**：中考报名、高考报名、志愿填报、学业水平考试报名、登录入口、小升初升学报名，属于考试/升学流程，不是报课意图，不能判高。
        9. **学段未明约束**：若 query 只有学科/补课/辅导/一对一/机构推荐等报课语义，但没有明确小学、初中、高中、中考、高考或年级线索，细分类必须为“学段未明”，不能根据学科或课程形式推断学段。
        10. **不确定时降级**：高/中之间犹豫时判中。
 
        ## 示例
 
        ### 高意图
        - "猿辅导初中数学辅导班怎么样" → {json.dumps({"细分类":"初中全科","报课意图":"高","理由":"初中课程评估"}, ensure_ascii=False)}
        - "初三物理一对一辅导哪家好" → {json.dumps({"细分类":"初中全科","报课意图":"高","理由":"初三机构选择"}, ensure_ascii=False)}
        - "高考数学冲刺班报名" → {json.dumps({"细分类":"高中全科","报课意图":"高","理由":"高考冲刺报名"}, ensure_ascii=False)}
        - "初中补习班" → {json.dumps({"细分类":"初中全科","报课意图":"高","理由":"初中补习需求"}, ensure_ascii=False)}
        - "高中网课平台哪个好" → {json.dumps({"细分类":"高中全科","报课意图":"高","理由":"高中平台选择"}, ensure_ascii=False)}
        - "高三冲刺班" → {json.dumps({"细分类":"高中全科","报课意图":"高","理由":"高三冲刺需求"}, ensure_ascii=False)}
        - "高三冲刺班收费标准" → {json.dumps({"细分类":"高中全科","报课意图":"高","理由":"高三课程费用"}, ensure_ascii=False)}
        - "初中一对一补课多少钱" → {json.dumps({"细分类":"初中全科","报课意图":"高","理由":"初中补课费用"}, ensure_ascii=False)}
        - "高考复读机构推荐" → {json.dumps({"细分类":"复读相关","报课意图":"高","理由":"复读机构选择"}, ensure_ascii=False)}
 
        ### 中意图
        - "猿辅导多少钱" → {json.dumps({"细分类":"学段未明","报课意图":"中","理由":"品牌价格询问"}, ensure_ascii=False)}
        - "猿辅导怎么样" → {json.dumps({"细分类":"学段未明","报课意图":"中","理由":"品牌泛评估"}, ensure_ascii=False)}
        - "孩子作文写不出来" → {json.dumps({"细分类":"写作提分","报课意图":"中","理由":"写作问题求助"}, ensure_ascii=False)}
        - "高一数学怎么补" → {json.dumps({"细分类":"高中全科","报课意图":"中","理由":"高中学习需求"}, ensure_ascii=False)}
 
        ### 低意图
        - "体验课领取" → {json.dumps({"细分类":"非K12","报课意图":"低","理由":"无K12上下文"}, ensure_ascii=False)}
        - "怎么报名" → {json.dumps({"细分类":"非K12","报课意图":"低","理由":"无K12上下文"}, ensure_ascii=False)}
        - "鸡兔同笼问题讲解" → {json.dumps({"细分类":"非K12","报课意图":"低","理由":"知识点查询"}, ensure_ascii=False)}
        - "苹组词" → {json.dumps({"细分类":"非K12","报课意图":"低","理由":"泛词语查询"}, ensure_ascii=False)}
        - "谒怎么读" → {json.dumps({"细分类":"非K12","报课意图":"低","理由":"泛读音查询"}, ensure_ascii=False)}
        - "现代诗四年级摘抄" → {json.dumps({"细分类":"小学全科","报课意图":"低","理由":"四年级资料查询"}, ensure_ascii=False)}
        - "少儿编程培训" → {json.dumps({"细分类":"非K12","报课意图":"低","理由":"编程非K12"}, ensure_ascii=False)}
        - "成人英语培训" → {json.dumps({"细分类":"非K12","报课意图":"低","理由":"成人教育"}, ensure_ascii=False)}
 
        ## 输入数据
        只分析以下Query，不要生成新Query，不要续写示例，不要回答任何额外问题。
 
        &lt;Query&gt;
        {q}
        &lt;/Query&gt;
 
        ## 输出要求（最高优先级，必须严格遵守）
        1. 你只能输出一行合法JSON对象，JSON之外不得包含任何字符。
        2. 输出的第一个字符必须是左大括号，最后一个字符必须是右大括号。
        3. 不要输出Markdown代码块标记、解释、注释、前后缀、空行、换行后的补充说明或“请根据xxx”等续写内容。
        4. 不要输出思考过程，不要复述规则，不要回答Query本身。
        5. JSON字段只能包含且必须包含："细分类"、"报课意图"、"理由"。
        6. "细分类"只能取以下枚举之一："小学全科"、"初中全科"、"高中全科"、"写作提分"、"学段未明"、"复读相关"、"非K12"。
        7. "报课意图"只能取以下枚举之一："高"、"中"、"低"。
        8. "理由"不超过15个汉字，禁止照抄长Query，禁止使用英文双引号。
        9. 生成JSON对象后立即停止输出。
 
        ## 正确输出格式示例
        {json.dumps({"细分类":"非K12","报课意图":"低","理由":"无K12上下文"}, ensure_ascii=False)}
 
        ## 禁止输出内容
        1. 禁止输出Markdown代码块标记。
        2. 禁止在JSON前添加解释性前缀。
        3. 禁止在JSON后添加解释、注释、换行补充或第二段内容。
        4. 禁止输出多个JSON对象。
        5. 禁止输出未转义的英文双引号；理由中如需引用原Query，请用中文引号或省略引号。
        """.strip()
    if not format_retry:
        return prompt
    return f"""{prompt}

注意：上一次输出格式不合法。请重新输出，只允许输出一行JSON对象。
必须包含且仅包含字段：细分类、报课意图、理由。
不要输出解释、Markdown、代码块或多余字符。"""
 
    # return f"""
    #     # K12教育高意向Query识别Prompt
 
    #     ## 角色设定
    #     你是数据挖掘专家，专注识别初高中家长的报课搜索意图。你的目标是优先保证“高意图”判断的准确率，宁可将不确定样本降为“中/低”，也不要把泛搜索误判为高意图。
 
    #     ## 业务目标
    #     - **核心人群**：有初中/高中报课需求的家长，尤其关注中考、高考、初高中学科补习、冲刺提分、网课/辅导班/一对一等场景。
    #     - **判定原则**：高意图必须高精度，不能因为出现教育品牌、价格、课程词就直接判高。
 
    #     ## K12业务背景
    #     - **目标人群**：30-50岁母亲为主，孩子年龄段9-18岁（小初高）
    #     - **核心特征**：教育焦虑、认可方法>努力、对低价体验课敏感
    #     - **主流品牌**：有道领世、猿辅导、作业帮、学而思、高途课堂、新东方、清北网校等
 
    #     ## 细分类类别（7类）
    #     | 类别 | 说明 |
    #     |------|------|
    #     | 小学全科 | 明确小学阶段、小升初或小学年级/教材/课程场景 |
    #     | 初中全科 | 初中阶段学科、中考 |
    #     | 高中全科 | 高中阶段学科、高考 |
    #     | 写作提分 | 作文、写作、阅读理解专项（不分学段） |
    #     | 学段未明 | K12相关但未指明学段、K12品牌相关 |
    #     | 复读相关 | 高考复读、中考复读 |
    #     | 非K12 | 编程、成人教育、考研、留学、职场培训、无K12上下文 |
 
    #     **学科涵盖**：
    #     - 小学：明确出现小学、小升初、一年级至六年级、四年级摘抄、口算、拼音、看图写话、小学生等小学阶段线索时归为小学全科
    #     - 初中：数学、物理、语文、英语、化学、生物、历史、地理、政治、中考
    #     - 高中：数学、物理、语文、英语、化学、生物、历史、地理、政治、高考
 
    #     ## 报课意图判定规则
 
    #     ### 高意图
    #     **必须同时满足**：明确K12上下文 + 明确报课决策语义。
    #     报课决策语义包括：报名/购买/领取/试听，也包括明确学段下的辅导班、补习班、网课、一对一、全托班、冲刺班、培训机构、平台/老师/机构选择、费用咨询。
    #     优先识别初高中高意图；小学、小升初也可按规则判断，但不能影响初高中判断质量。
 
    #     | 类型 | 判高条件 | 示例 |
    #     |------|------|------|
    #     | 明确报名/购买 | K12品牌/学段/学科 + 报名/购买/领取/入口/官网课 | ✅ "初中数学辅导班怎么报名" ✅ "作业帮初中课报名入口" ❌ "怎么报名" |
    #     | 课程品类搜索 | 明确学段/考试/学科 + 辅导班/补习班/网课/一对一/全托班/冲刺班/集训班/培训机构 | ✅ "初中补习班" ✅ "初三数学一对一辅导" ✅ "高三冲刺班" |
    #     | 机构/课程推荐 | 明确初高中场景 + 机构/课程/平台/老师推荐、排行、哪个好、怎么选 | ✅ "初中物理辅导机构推荐" ✅ "高中网课平台哪个好" ✅ "高中化学网课老师排行榜" |
    #     | 品牌报课评估 | K12品牌 + 明确学段/学科/课程 + 怎么样/哪个好/靠谱吗 | ✅ "猿辅导初中数学课怎么样" ❌ "猿辅导怎么样" |
    #     | 价格/费用咨询 | 明确学段/考试 + 辅导班/补习班/网课/一对一/冲刺班/集训班/复读班/复读学校 + 费用/价格/收费/价目表/多少钱 | ✅ "高三冲刺班收费标准" ✅ "初中一对一补课多少钱" ✅ "高考复读学校价格" ❌ "高途多少钱" ❌ "高中学费多少钱" |
    #     | 体验课行动 | K12品牌/学段/课程 + 体验课/试听课 + 领取/报名/预约 | ✅ "作业帮初中数学体验课领取" ❌ "体验课领取" |
    #     | 复读报班 | 高考/中考复读 + 学校/机构/班/报名/费用/推荐 | ✅ "高考复读学校推荐" ✅ "中考复读班报名" |
 
    #     ### 中意图
    #     表达学习需求、品牌/课程了解或价格询问，但报课动作不够明确。对高意图拿不准时，优先判为中意图。
    #     如果 query 已经出现明确学段 + 具体课程/班型/平台/老师选择，不要因缺少“报名/购买”字样降为中意图。
    #     | 类型 | 示例 |
    #     |------|------|
    #     | 学科问题求助 | "孩子数学计算老出错怎么办" |
    #     | 学习方法寻求 | "如何提高作文水平" |
    #     | 阶段性规划 | "小升初暑假如何规划" "高一数学怎么补" |
    #     | 一般性课程询问 | "有什么好的线上数学课" |
    #     | 价格询问 | "猿辅导多少钱" "作业帮课程多少钱一节" |
    #     | 品牌简单搜索 | "猿辅导数学课" "学而思高中课" |
    #     | 品牌泛评估 | "猿辅导怎么样" "作业帮靠谱吗" |
 
    #     ### 低意图
    #     仅查询知识点、资料、免费资源，或没有K12教育上下文。
 
    #     | 类型 | 示例 |
    #     |------|------|
    #     | 知识点查询 | "鸡兔同笼问题讲解" |
    #     | 资料下载 | "初中数学知识点汇总" |
    #     | 免费资源 | "免费学习视频" |
    #     | 纯了解 | "了解一下在线教育" |
    #     | 无上下文动作词 | "怎么报名" "体验课领取" |
    #     | 非K12 | "少儿编程" "成人英语" "考研培训" |
 
    #     ## 关键边界规则
    #     1. **高意图从严**：只要缺少明确K12上下文或明确报课决策语义，不能判高；但明确学段下的具体课程/班型/平台/老师选择本身就是报课决策语义。
    #     2. **初高中优先**：出现“初中/初一/初二/初三/中考/高中/高一/高二/高三/高考”等，按对应学段归类。
    #     3. **品牌泛搜索不判高**：仅“品牌 + 怎么样/靠谱吗/多少钱”默认中意图，除非同时出现明确学段、学科、课程或报名动作。
    #     4. **课程费用情况判定**：明确学段/考试 + 辅导班/补习班/网课/一对一/冲刺班/集训班/复读班/复读学校 + 费用/价格/收费/价目表/多少钱，可判高；学历学校学费、考试报名费、系统缴费不属于报课费用，不能判高。
    #     5. **无K12上下文不判高**：纯“报名、优惠、体验课、领取、入口”等词，没有K12品牌/学段/学科时，归为非K12 + 低意图。
    #     6. **知识学习不等于报课**：查知识点、要资料、找免费课，通常为低意图；如果带明确报班/机构/课程购买语义才升级。
    #     7. **小学全科从严**：泛词语、组词、读音、成语、诗句意思、造句、近反义词等基础知识查询，若没有明确小学/年级/小升初/小学生上下文，不要归为小学全科，归为非K12 + 低意图。
    #     8. **学校报名排除**：中考报名、高考报名、志愿填报、学业水平考试报名、登录入口、小升初升学报名，属于考试/升学流程，不是报课意图，不能判高。
    #     9. **学段未明约束**：若 query 只有学科/补课/辅导/一对一/机构推荐等报课语义，但没有明确小学、初中、高中、中考、高考或年级线索，细分类必须为“学段未明”，不能根据学科或课程形式推断学段。
    #     10. **不确定时降级**：高/中之间犹豫时判中。
 
    #     ## 示例
 
    #     ### 高意图
    #     - "猿辅导初中数学辅导班怎么样" → {{"细分类": "初中全科", "报课意图": "高", "理由": "初中数学课程评估，有报课比较意图"}}
    #     - "初三物理一对一辅导哪家好" → {{"细分类": "初中全科", "报课意图": "高", "理由": "初三学科辅导机构选择"}}
    #     - "高考数学冲刺班报名" → {{"细分类": "高中全科", "报课意图": "高", "理由": "高考冲刺课程报名"}}
    #     - "初中补习班" → {{"细分类": "初中全科", "报课意图": "高", "理由": "初中补习班品类搜索"}}
    #     - "高中网课平台哪个好" → {{"细分类": "高中全科", "报课意图": "高", "理由": "高中网课平台选择"}}
    #     - "高三冲刺班" → {{"细分类": "高中全科", "报课意图": "高", "理由": "高三冲刺班品类搜索"}}
    #     - "高三冲刺班收费标准" → {{"细分类": "高中全科", "报课意图": "高", "理由": "高三课程费用咨询"}}
    #     - "初中一对一补课多少钱" → {{"细分类": "初中全科", "报课意图": "高", "理由": "初中补课费用咨询"}}
    #     - "高考复读机构推荐" → {{"细分类": "复读相关", "报课意图": "高", "理由": "复读机构选择需求明确"}}
 
    #     ### 中意图
    #     - "猿辅导多少钱" → {{"细分类": "学段未明", "报课意图": "中", "理由": "K12品牌价格询问，但缺少明确报课动作"}}
    #     - "猿辅导怎么样" → {{"细分类": "学段未明", "报课意图": "中", "理由": "品牌泛评估，未指明学段或课程"}}
    #     - "孩子作文写不出来" → {{"细分类": "写作提分", "报课意图": "中", "理由": "学习问题求助，未明确报课"}}
    #     - "高一数学怎么补" → {{"细分类": "高中全科", "报课意图": "中", "理由": "高中学习需求明确，但未出现报课动作"}}
 
    #     ### 低意图
    #     - "体验课领取" → {{"细分类": "非K12", "报课意图": "低", "理由": "无K12教育上下文"}}
    #     - "怎么报名" → {{"细分类": "非K12", "报课意图": "低", "理由": "无K12教育上下文"}}
    #     - "鸡兔同笼问题讲解" → {{"细分类": "非K12", "报课意图": "低", "理由": "无明确学段，知识点查询"}}
    #     - "苹组词" → {{"细分类": "非K12", "报课意图": "低", "理由": "泛词语查询，无明确小学上下文"}}
    #     - "谒怎么读" → {{"细分类": "非K12", "报课意图": "低", "理由": "泛读音查询，无明确小学上下文"}}
    #     - "现代诗四年级摘抄" → {{"细分类": "小学全科", "报课意图": "低", "理由": "明确四年级学习资料查询"}}
    #     - "少儿编程培训" → {{"细分类": "非K12", "报课意图": "低", "理由": "编程不属于本任务K12学科报课范畴"}}
    #     - "成人英语培训" → {{"细分类": "非K12", "报课意图": "低", "理由": "成人教育不属于K12范畴"}}
 
    #     ## 输入数据
    #     只分析以下Query，不要生成新Query，不要续写示例，不要回答任何额外问题。
 
    #     <Query>
    #     {q}
    #     </Query>
 
 
    #     ## 输出要求（最高优先级）
    #     1. 必须且只能输出一个合法JSON对象，JSON之外不得包含任何字符。
    #     2. 不要包含任何额外的解释、说明、示例续写、注释或Markdown代码块标记（如 ```json ）
    #     3. 不要输出任何思考过程，不要编造，直接输出结果。
    #     {{
    #     "细分类": "判断类别",
    #     "报课意图": "高/中/低",
    #     "理由": "少于30字的简要理由"
    #     }}
    #     输出: 
    #     """.strip()
 
 
 
 
#     return f"""
# # 角色设定
# 你是一个资深的股票数据分析师和意图理解专家，熟悉各种股票和金融术语，擅长对用户的**搜索query**进行**股票语义分类**。
 
# # 任务目标
 
# 给定一条query，你的任务是输出该query对应的**股票语义类型**以及简短的**判断理由**（不超过20个字）。
 
# ## 股票语义类型定义
 
# 【股票语义类型集合】
# ["证券服务与交易类", "股票投资决策和咨询类", "股票行情与市场研判类", "公司基本面分析类", "金融衍生和跨市场股票类", "股票交易策略与技术学习类", "宏观经济政策分析类", "其他"]
 
# ### 证券服务与交易类
 
# #### 行为含义
# 涉及证券账户开立、股票交易、券商等，属于股票交易的直接相关行为。
 
# #### 覆盖范围和关键词
# - 股票账户与权限：
#   - 开户、销户、开户流程
#   - 融资融券、科创板开通、创业板权限、期权
#   - 银证转账、资金划转
# - 交易执行：
#   - 买入、卖出、撤单、建仓、清仓
#   - 打新、申购、配债、配股
#   - 条件单、止盈止损
# - 交易成本与规则：
#   - 手续费、佣金、印花税
#   - 交易时间、涨跌停规则
# - 券商与工具：
#   - 券商APP（东方财富、同花顺等）、券商客服
#   - 交易软件、开户链接
 
# ### 股票投资决策和咨询类
 
# #### 行为含义
# 围绕“买什么”进行决策，属于投资决策阶段，涉及对股票的分析和寻求咨询。
 
# #### 覆盖范围
# - 选股与推荐：
#   - 买什么股票、哪个股票好
#   - 股票收益排行榜、哪个板块收益高、xx方向的股票有哪些、龙头股、选股
#   - 不同股票之间的对比决策
# - 个股判断：
#   - XX股票能买吗，XX股票未来走势如何（带决策倾向）
#   - [股票名称/代码] + 目标价/能不能买/估值高低/阻力位（例如：“茅台现在能抄底吗”）
# - 组合与配置：
#   - 投资组合配置
#   - 仓位建议
# - 选股信息来源和求助推荐：
#   - 投顾、荐股、股吧、股票交流群、炒股人士带教, 例如"什么渠道能找到更靠谱的股票"
#   - 选股器、选股助手、雪球等股票推荐交流APP
#   - 不同股票推荐app、论坛、公众号、炒股达人之间的对比决策，例如"xx公众号推荐的股票靠谱吗", "雪球上怎么选股"
 
# ### 股票行情与市场研判类
 
# #### 行为含义
# 围绕市场价格走势、市场波动、板块轮动进行分析。
 
# #### 覆盖范围
# - 个股走势：
#   - 为什么涨/跌
#   - 单纯输入股票代码（如 600519）、股票简称（如 宁德时代）不涉及分析决策的
# - 大盘指数：
#   - 上证指数、创业板、纳斯达克
#   - 牛市/熊市判断
# - 板块热点：
#   - AI、半导体、军工等板块
# - 盘面数据
#   - 今日股价、涨跌幅、涨停板、龙虎榜、资金流向、主力净流入、盘口十档。
# - 股票事件驱动：
#   - [股票名称/代码] + 为什么大跌/涨停原因、利好/利空消息、停复牌公告、解禁。
 
# 注意：
# - 仅提到公司名称不算行情分析，需要提及具体的股票或者进行相关的分析才算，例如，"苹果"是"其他"类型，"苹果股价为什么涨"、"苹果股票"属于"股票行情与市场研判类"。
# - 具体股票代码或者[公司名+股票]也属于"股票行情与市场研判类"，因为股票代码和股票关键词代表了明确的股票信息。
 
# ### 公司基本面分析类
 
# #### 行为含义
# 围绕公司内在价值进行分析，包括财务、估值与业务情况。
 
# #### 覆盖范围
# 请注意，如果仅仅提及了公司名称，不属于公司基本面分析，需要提及公司，并对其进行资产和金融相关的分析和提问才算。包括不限于以下方面：
# - 财务分析：
#   - 营收、净利润、ROE、现金流
#   - 股价查询
# - 估值方法：
#   - 市盈率（PE）、市净率（PB）、净利润增长率、PEG、DCF、ROE。
#   - 成长性
# - 公司事件：
#   - IPO、并购、重组、财报、退市风险、资产注入
#   - 分红信息
# - 行业地位：
#   - 市占率、龙头地位
 
# ### 金融衍生和跨市场股票类
 
# #### 行为含义
# 关注中国A股以外的金融衍生资产，包括基金、港股、美股等，或与股票存在资金分流效应的其他金融衍生品及理财工具。
 
# #### 覆盖范围
# - 海外市场股票：
#   - 美股、港股、港股通、中概股
# - 大宗与衍生品：
#   - 黄金、期货、外汇、债券、原油、白银、股指期货、期权策略。
# - 投资方式：
#   - ETF、REITs、量化投资
# - 资产配置策略
#   - 投资配比
# - 稳健理财：
#   - 国债逆回购、货币基金、大额存单、银行理财产品。
 
# ### 股票交易策略与技术学习类
 
# #### 行为含义
# 学习股票交易方法、指标与策略体系。仅学习方法，不涉及具体股票或交易行为
 
# #### 覆盖范围
# - 技术指标：
#   - MACD、KDJ、RSI
# - 图形与结构：
#   - K线、量价关系
#   - MACD怎么看、KDJ金叉、K线图基础、波浪理论、头肩底形态
# - 策略体系：
#   - 买卖点、趋势策略
# - 风控方法：
#   - 止损、仓位管理
# - 机制与概念：
#   - 什么是做空、T+0机制、除权除息是什么意思。
# - 模拟演练：
#   - 模拟炒股APP、虚拟盘交易。
 
# ### 宏观经济政策分析类
 
# #### 行为含义
# 关注宏观经济政策变化对股票市场的影响，注意：需要判断是否是对股票市场有关的变化分析。
 
# #### 覆盖范围
# - 利率变化（降息/加息）
# - 通胀（CPI/PPI）
# - 财政政策
# - 产业政策
# - 国际经济/地缘政治
 
# ### 其他
 
# #### 行为含义
# 与股票无关，无任何投资理财语义。
 
# #### 覆盖范围
# - 日常生活问题
# - 娱乐、游戏、赌博等
# - 仅出现公司名但无投资语境
 
# ## 输出要求（必须严格遵守）
# 【格式】
# 输出格式必须严格如下：
# ```json
# {{ 
#    "股票语义类型": "",
#    "判断理由": ""
# }}
# ```
# 【规则】
# 1. 输出中的**股票语义类型**字段必须严格从标签列表中选择: ["证券服务与交易类", "股票投资决策和咨询类", "股票行情与市场研判类", "公司基本面分析类", "金融衍生和跨市场股票类", "股票交易策略与技术学习类", "宏观经济政策分析类", "其他"]。
# 2. 严禁生成标签列表外的**股票语义类型**。
# 3. 严禁修改标签列表中的名称（例如："宏观经济分析", "宏观经济"都是错的，"宏观经济政策分析类"才是正确的）。
# 4. 无论规则中出现多少分类或判定示例，你都只能基于**当前Query**输出**唯一**的判断结果，禁止输出多个JSON 或示例。
# 5. 判断理由尽量精简，不要超过15个字
 
# ---
# ## 当前Query
# query: {q}
# ---
# 不要输出任何思考过程，不要编造，直接输出结果：
# """.strip()
 
   #"股票语义类型": "证券服务与交易类" | "个股/组合投资决策类" | "股票行情与市场研判类" | "公司基本面与估值分析类" | "泛资产配置类" | "交易策略与技术学习类" | "股票资讯获取与信息查询类" | "宏观与政策驱动类" | "其他",
 
# ===========================
# 3. 解析模型输出 JSON
# ===========================
# ===========================
# 3. 解析模型输出 JSON
# ===========================
def analyze_prompt_token_lengths(data: List[Dict[str, Any]], model_path: str, sample_size: int = 1000):
    """分析 build_prompt_for_query 构建后 prompt 的 token 长度分布。"""
    if not data:
        print("[Prompt Token 分析] 无输入数据")
        return
 
    from transformers import AutoTokenizer
 
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    sample_data = data[:sample_size] if sample_size and sample_size > 0 else data
    token_lens = []
    query_token_lens = []
    
    for item in sample_data:
        prompt = build_prompt_for_query(item)
        query = str(item.get("query", ""))
        token_lens.append(len(tokenizer.encode(prompt, add_special_tokens=False)))
        query_token_lens.append(len(tokenizer.encode(query, add_special_tokens=False)))
 
    token_lens_sorted = sorted(token_lens)
 
    def percentile(values, ratio):
        if not values:
            return 0
        idx = min(int(len(values) * ratio), len(values) - 1)
        return values[idx]
 
    total = len(token_lens)
    avg_len = sum(token_lens) / total if total else 0
    avg_query_len = sum(query_token_lens) / len(query_token_lens) if query_token_lens else 0
 
    print("\n========== Prompt Token 长度分析 ==========")
    print(f"分析样本数           : {total}/{len(data)}")
    print(f"prompt token 最小值  : {min(token_lens_sorted)}")
    print(f"prompt token 最大值  : {max(token_lens_sorted)}")
    print(f"prompt token 平均值  : {avg_len:.2f}")
    print(f"prompt token P50     : {percentile(token_lens_sorted, 0.50)}")
    print(f"prompt token P90     : {percentile(token_lens_sorted, 0.90)}")
    print(f"prompt token P95     : {percentile(token_lens_sorted, 0.95)}")
    print(f"prompt token P99     : {percentile(token_lens_sorted, 0.99)}")
    print(f"query token 平均值   : {avg_query_len:.2f}")
    print("==========================================\n")
 
 
def normalize_prediction(parsed: Dict[str, Any]) -> Dict[str, str]:
    fine = str(parsed.get("细分类", "")).strip() if isinstance(parsed, dict) else ""
    intent = str(parsed.get("报课意图", "")).strip() if isinstance(parsed, dict) else ""
    if fine not in FINE_LABELS:
        fine = ""
    if intent not in INTENT_LABELS:
        intent = ""
    return {
        "细分类": fine,
        "报课意图": intent,
        "理由": str(parsed.get("理由", "")).strip()[:30] if isinstance(parsed, dict) else "",
    }


def is_valid_prediction(parsed: Dict[str, Any]) -> bool:
    normalized = normalize_prediction(parsed)
    return bool(normalized["细分类"] and normalized["报课意图"])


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
        gpu_memory_utilization=0.8,
        tensor_parallel_size=tensor_parallel_size,
        enable_prefix_caching=True,
        max_model_len=4096,
        enforce_eager=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
 
    # ✅ 统计：只统计“推理阶段”的耗时（不含模型加载）
    total_infer_time = 0.0
    total_infer_queries = 0
 
    results: List[Dict[str, Any]] = []
 
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = data[start:end]
 
        prompts = []
        for x in batch:
            user_prompt = build_prompt_for_query(x)
            try:
                prompts.append(tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ))
            except TypeError:
                prompts.append(user_prompt)
 
        t0 = time.time()
        texts = safe_generate_batch(
            llm,
            prompts,
            init_max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            max_limit=1024
        )
        retry_items = []
        retry_positions = []
        for pos, raw in enumerate(texts):
            if not is_valid_prediction(parse_model_json(raw)):
                retry_items.append(batch[pos])
                retry_positions.append(pos)
        if retry_items:
            retry_prompts = []
            for item in retry_items:
                user_prompt = build_prompt_for_query(item, format_retry=True)
                try:
                    retry_prompts.append(tokenizer.apply_chat_template(
                        [{"role": "user", "content": user_prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    ))
                except TypeError:
                    retry_prompts.append(user_prompt)
            retry_texts = safe_generate_batch(
                llm,
                retry_prompts,
                init_max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
                max_limit=1024
            )
            for pos, retry_raw in zip(retry_positions, retry_texts):
                if is_valid_prediction(parse_model_json(retry_raw)):
                    texts[pos] = retry_raw
        t1 = time.time()
 
        batch_time = t1 - t0
        batch_cnt = len(batch)
 
        # ✅ 累加到全局
        total_infer_time += batch_time
        total_infer_queries += batch_cnt
 
        for i, raw in enumerate(texts):
            parsed = parse_model_json(raw)
            normalized = normalize_prediction(parsed)
            x = batch[i]
            print("raw", raw, "parsed", parsed, "query", x.get("query", ""))
            out = {
                "query": x.get("query", ""),
                "query_type": x.get("query_type", ""),
                "prediction": normalized,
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
    parser.add_argument("--input", required=False, default="/ssd1/xujing52/data_modeling/match_proj/data/k12_zhiyun_offline_20260526/raw_data/union_valid_search_data/union_data.parquet", help="输入 JSON 或 csv文件：list[query]")
    parser.add_argument("--output", required=False, help="输出 JSON 文件：list[prediction]")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--analyze-prompt-tokens", action="store_true", help="仅分析构建后的 prompt token 长度，不执行推理")
    parser.add_argument("--analyze-sample-size", type=int, default=-1, help="prompt token 长度分析样本数，<=0 表示全量")
    return parser.parse_args()
 
 
def main():
    args = parse_args()
    if args.output:
      output_path = args.output
    else:
      output_path = derive_output_path(args.input)
 
    if args.input.endswith(".csv"):
        data = load_query_data_from_csv(args.input)
    elif args.input.endswith(".txt"):
        data = load_query_data_from_txt(args.input)
    elif args.input.endswith(".parquet"):
        data = load_query_data_from_parquet(args.input)
    elif args.input.endswith(".pkl"):
        data = load_pickle(args.input)
    else:
        data = load_query_data(args.input)  # 原 JSON 读取函数
 
    data = data[:]
 
    print(f"读取 {len(data)} 条 query")
 
    if args.analyze_prompt_tokens:
        analyze_prompt_token_lengths(data, args.model_path, args.analyze_sample_size)
        return
 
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
    cnt_0 = cnt_1 = cnt_2 = cnt_3 = cnt_4 = cnt_other = 0
 
    inten_map = dict()
    for r in results:
        inten = str(
            (r.get("prediction", {}) or {}).get("报课意图", "")
        ).strip()
        inten_map[inten] = inten_map.get(inten, 0) + 1
 
    def pct(x):
        return round(x * 100.0 / total, 4) if total else 0.0
   
    sumv = sum(inten_map.values())
    for k, v in inten_map.items():
        print(k, v / sumv)
 
    #print("\n========== 股票意向强度分布（query 粒度） ==========")
    #print(f"总 query 数        : {total}")
    #print(f"高强度(4) query 数 : {cnt_4}  | 占比 {pct(cnt_4)}%")
    #print(f"高强度(3) query 数 : {cnt_3}  | 占比 {pct(cnt_3)}%")
    #print(f"中强度(2) query 数 : {cnt_2}  | 占比 {pct(cnt_2)}%")
    #print(f"低强度(1) query 数 : {cnt_1}  | 占比 {pct(cnt_1)}%")
    #print(f"无意向(0) query 数 : {cnt_0}  | 占比 {pct(cnt_0)}%")
    #if cnt_other > 0:
    #    print(f"异常值(other)     : {cnt_other} | 占比 {pct(cnt_other)}%")
 
    with open(output_path, "w", encoding="utf-8") as f:
      json.dump(results, f, ensure_ascii=False, indent=4)
 
    print(f"单条 query 预测结果已写入：{output_path}")
 
 
 
if __name__ == "__main__":
    main()