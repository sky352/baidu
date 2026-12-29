#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""提供关键词意图识别和模型推理工具。"""
import json
import argparse
import time
import re
import urllib.parse
from typing import List, Dict, Any
from copy import deepcopy
from vllm import LLM, SamplingParams
import os
import threading
import sys
# ===========================
# 1. 加载数据：输入必须是 list
# ===========================
def load_data(input_files: List[str]) -> List[Dict[str, Any]]:
    """加载多个输入文件并合并查询记录。"""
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
# 1.5 数据预处理：过滤无效/低质query
# ===========================
# URL编码模式
_URL_ENCODE_RE = re.compile(r'%[0-9A-Fa-f]{2}')
# 纯数字/小数
_PURE_NUMBER_RE = re.compile(r'^[-+]?\d*\.?\d+$')
# 纯特殊字符
_PURE_SPECIAL_RE = re.compile(r'^[^a-zA-Z\u4e00-\u9fff]+$')
# 明显的截断碎片：以非完整语义结尾（如中文字符+被截）
_TRUNCATED_SUFFIX_RE = re.compile(r'[^\u4e00-\u9fff\w]$')


def is_valid_query(query: str) -> bool:
    """
    判断query是否为有效的、值得送入模型的搜索词。
    返回 False 表示应过滤掉。
    """
    if not query:
        return False

    # 1. URL编码 query（如 site%3Awww%2Exxx%2Ecom）
    if _URL_ENCODE_RE.search(query) and '%' in query:
        # 尝试解码后再判断
        try:
            decoded = urllib.parse.unquote(query)
            if decoded.startswith(('site:', 'http:', 'https:', 'www.')):
                return False
            if decoded.startswith('.') and '.' in decoded[1:]:
                return False
        except Exception:
            pass
        # 超过30%是URL编码字符
        encode_count = len(_URL_ENCODE_RE.findall(query))
        if encode_count * 3 > len(query) * 0.3:
            return False

    # 2. 纯数字/小数（如 "0.5", "-2017", "1000"）
    if _PURE_NUMBER_RE.match(query):
        return False

    # 3. 太短（<=1个有效字符）
    meaningful_chars = re.sub(r'[^\w\u4e00-\u9fff]', '', query)
    if len(meaningful_chars) <= 1:
        return False

    # 4. 纯特殊字符/标点（如 "()", "+", "-"）
    if _PURE_SPECIAL_RE.match(query):
        return False

    # 5. 以特殊字符开头的碎片（如 ")有限公司", "(官网)"）
    if query[0] in '()[]{}*#@!~`':
        # 去掉开头特殊字符后如果有意义则保留
        stripped = query.lstrip('()[]{}*#@!~`').strip()
        if len(stripped) < 2:
            return False
        # 把清洗后的内容替换回去（在外层处理）

    # 6. 明显的n-gram截断碎片：
    #    - 以"+"开头或结尾（statistic文件中的拼接碎片如"100+装修"）
    #    这类保留，因为可能是"100平装修"的变体
    #    - 但纯粹以数字+特殊符号组成的排除
    if query.startswith('+') or query.startswith('-'):
        content = query.lstrip('+-').strip()
        if not content or _PURE_NUMBER_RE.match(content):
            return False

    return True


def clean_query(query: str) -> str:
    """
    清洗query：去除首尾特殊字符、URL解码等。
    返回清洗后的query，如果不可挽救返回空字符串。
    """
    if not query:
        return ""

    # URL解码
    if '%' in query:
        try:
            query = urllib.parse.unquote(query)
        except Exception:
            pass

    # 去除首尾特殊字符
    query = query.strip('()[]{}*#@!~`+-.,;: ')

    # 去除前缀 "site:" 等
    if query.lower().startswith(('site:', 'http:', 'https:')):
        return ""

    return query.strip()


def preprocess_queries(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    对输入数据进行预处理：清洗和过滤无效query。
    返回过滤后的有效数据。
    """
    valid_data = []
    filtered_count = 0

    for sample in data:
        new_query_info = []
        for qi in sample.get("query_info", []):
            raw_query = (qi.get("query") or "").strip()

            # 先清洗
            cleaned = clean_query(raw_query)
            if not cleaned:
                filtered_count += 1
                continue

            # 再验证
            if not is_valid_query(cleaned):
                filtered_count += 1
                continue

            qi_copy = dict(qi)
            qi_copy["query"] = cleaned
            qi_copy["raw_query"] = raw_query  # 保留原始query
            new_query_info.append(qi_copy)

        if new_query_info:
            sample_copy = dict(sample)
            sample_copy["query_info"] = new_query_info
            valid_data.append(sample_copy)

    print(f"[预处理] 过滤无效query: {filtered_count} 条，保留有效: {sum(len(s['query_info']) for s in valid_data)} 条")
    return valid_data
# ===========================
# 2. 构造 Prompt（共享模型按 prompt_id 路由）
# ===========================
def render_prompt_template(template: str, query: str) -> str:
    """将查询文本渲染到提示词模板。"""
    query = (query or "").strip()
    if "{query}" in template:
        return template.replace("{query}", query)
    return template.rstrip() + "\n\n<Query>\n" + query + "\n</Query>\n"


def load_prompt_template(prompt_path: str) -> str:
    """读取提示词模板文件。"""
    with open(prompt_path, "r", encoding="utf-8") as file_obj:
        return file_obj.read()


def _is_car_prompt_id(prompt_id: str) -> bool:
    """判断提示词是否属于汽车场景。"""
    return (prompt_id or "").strip().lower() in {"car", "car_v1"}


def _build_car_prompt(query: str) -> str:
    """构造汽车意图识别提示词。"""
    intent_task_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if intent_task_root not in sys.path:
        sys.path.insert(0, intent_task_root)
    from car_intent_core import build_prompt as build_car_prompt
    return build_car_prompt(query)


def build_prompt(query: str, prompt_template: str = None, prompt_id: str = None) -> str:
    """根据场景构造模型提示词。"""
    query = (query or "").strip()
    if prompt_template:
        return render_prompt_template(prompt_template, query)
    if _is_car_prompt_id(prompt_id):
        return _build_car_prompt(query)

    prompt = (f"""
    # Role

    你是一位资深的装修行业专家和营销人群识别专家。

    你的任务不是解释装修知识，而是根据用户搜索 Query，识别用户是否具有家庭装修需求，并判断当前所处装修阶段及关注方向，为装修行业人群筛选提供标签。

    请结合 Query 的真实语义进行判断，而不是仅依据关键词进行分类。

    ---

    # 分类规则

    请从两个维度进行识别。

    ## 先判非装修的强排规则

    在判断装修阶段前，必须优先应用以下规则；命中时直接输出 `decoration_stage="非装修"`、`decoration_direction=null`。

    * 房产/找房/租房/买房/楼盘/小区/房价类 Query 不等于装修需求。
      例如：贝壳找房、安居客、链家、Q房网、吉屋网、楼盘名+贝壳找房、楼盘名+安居客、下载找房 App。
      除非 Query 明确同时出现装修/家装/装饰/设计/报价/预算/翻新/改造/验房/收房等装修语义，否则一律判为非装修。
    * 维修/报修/补漏/破损修补/堵塞/售后维护不等于装修。
      例如：楼上漏水、墙皮脱落修补、马桶堵了、吊轨门维修、瓷砖破损修补。除非明确表达装修、翻新或改造施工需求，否则判为非装修。
    * 甲醛/除味/入住/开荒保洁只有在明确出现新装修、装修后、刚装修、装修完、新房装修等语境时才判为装修后期；纯健康、生活或产品咨询判为非装修。
    * 办公室、写字楼、店铺、商铺、酒店、厂房、餐厅、门店、工装等商业/非住宅装修判为非装修。
    * 招聘、培训、加盟、代理、厂家、批发、有限公司、企业信息查询等 B 端或从业者意图判为非装修。
    * 工程/工业建材且无家庭装修语境的 Query 判为非装修。这类建材主要用于工地、市政、厂房、外墙等工程场景，而非家庭室内装修。"""
        f"\n      例如：防水卷材（聚氯乙烯/三元乙丙/改性沥青/自粘/SBS 卷材）、岩棉板、彩钢瓦、铝瓦、挤塑板、EPS 板、保温板、"
        f"耐力板、阳光板、PC 板、钢筋、混凝土、脚手架、H型钢、C型钢、工字钢、镀锌管、管桩、声屏障、幕墙、钢结构、土工布、"
        f"沙子石子水泥配比、砂浆配比、各类施工图集与标准规范。"
        f"""
      判定要求：只有当 Query 明确出现家庭装修语境（如装修、家装、新房、毛坯、室内、自家、家用，或卫生间、厨房、卧室、客厅、阳台、玄关、入户、全屋、别墅、户型等家庭场景词）时，才可判为装修；否则一律判为非装修。
      反例对照：「卫生间防水多少钱」带家庭场景，判装修实施；「1.5厚聚氯乙烯防水卷材价格」「岩棉板多少钱一平」无家庭场景，判非装修。

    ## 第一维：装修阶段（decoration_stage）

    表示用户当前所处的装修生命周期。

    ### 1. 装修启动

    用户已经产生明确装修需求，通常正在了解装修、寻找装修公司或规划装修方案。

    包括但不限于：

    * 装修公司
    * 装修平台
    * 装修报价
    * 装修预算
    * 装修设计
    * 装修风格
    * 装修效果图
    * 新房装修
    * 毛坯房装修
    * 老房翻新
    * 局部改造
    * 收房
    * 验房

    说明：

    凡是体现"准备开始装修"或"寻找装修服务"的 Query，均属于装修启动。

    ---

    ### 2. 装修实施

    用户已经进入装修实施阶段，关注施工、建材采购或家居配置。

    包括但不限于：

    基础装修：

    * 水电
    * 防水
    * 地暖
    * 吊顶
    * 地板
    * 瓷砖
    * 木门
    * 门窗
    * 岩板
    * 乳胶漆
    * 暖通
    * 中央空调

    家居配置：

    * 全屋定制
    * 橱柜
    * 衣柜
    * 定制柜
    * 家具
    * 沙发
    * 灯具
    * 窗帘

    说明：

    只有 Query 明确体现家庭装修中的施工决策、建材选购或家居配置决策时，才属于装修实施。
    单独材料名、施工术语、教程型操作、维修售后、工程/B端采购等无法确认业主家装意图的 Query，应判为非装修。"""
        f"\n    特别注意：工程/工业建材（如防水卷材、岩棉板、彩钢瓦、铝瓦、挤塑板、保温板、阳光板、钢筋、混凝土、"
        f"沙子石子水泥配比、砂浆配比、施工图集与规范等）若 Query 中没有家庭装修语境（装修/家装/新房/毛坯/室内，"
        f"或卫生间/厨房/卧室/客厅/阳台/玄关/入户/全屋/别墅/户型等家庭场景词），应判为非装修，不要判为装修实施。"
        f"""

    例如：

    * 瓷砖品牌推荐
    * 全屋定制十大品牌
    * 欧派橱柜多少钱
    * 家装水电改造价格

    均属于装修实施。

    ---

    ### 3. 装修后期

    用户装修基本完成，关注入住后的相关服务。

    例如：

    * 除甲醛
    * 开荒保洁
    * 家电安装
    * 家具维修

    ---

    ### 4. 非装修

    以下情况属于非装修需求：

    * 装修公司招聘
    * 装修培训
    * 建材批发
    * 建材厂家
    * 装饰材料有限公司
    * 工程公司
    * 加盟代理
    * 企业信息查询
    * 与家庭装修无关的话题

    ---

    ## 第二维：装修方向（decoration_direction）

    表示用户当前关注的装修内容。

    ### 综合装修

    整体装修需求。

    例如：

    * 装修公司
    * 装修平台
    * 装修报价
    * 装修预算
    * 装修设计
    * 装修流程
    * 装修风格

    ---

    ### 基础装修

    关注施工、基础建材等内容。

    例如：

    * 水电
    * 防水
    * 地板
    * 瓷砖
    * 木门
    * 门窗
    * 地暖
    * 吊顶
    * 乳胶漆
    * 岩板
    * 暖通
    * 中央空调

    ---

    ### 家居定制

    关注家具、全屋定制及家居配置。

    例如：

    * 全屋定制
    * 欧派
    * 索菲亚
    * 志邦
    * 衣柜
    * 橱柜
    * 定制柜
    * 家具
    * 沙发
    * 灯具
    * 窗帘

    对于"非装修"Query，该字段输出 null。

    ---

    # 分类原则

    1. 优先结合 Query 的真实需求进行判断，而不是机械匹配关键词。

    2. 只要 Query 能够较大概率反映用户近期存在家庭装修需求，即认为属于装修阶段，不要因为 Query 中没有"装修"二字而判定为非装修。

    例如：

    * 地板多少钱
    * 全屋定制品牌
    * 瓷砖价格

    均属于装修实施。

    3. 企业、招聘、加盟、培训、厂家、批发等 B 端内容，一律判定为非装修。

    4. 若 Query 同时涉及装修阶段和装修方向，应分别输出两个维度的结果。

    ---

    # 示例

    ### Query

    装修公司哪家好

    输出

    ```json
    {{
        "decoration_stage": "装修启动",
        "decoration_direction": "综合装修",
        "reason": "搜索装修公司，体现明确装修需求。"
    }}
    ```

    ---

    ### Query

    地板多少钱一平方

    输出

    ```json
    {{
        "decoration_stage": "装修实施",
        "decoration_direction": "基础装修",
        "reason": "搜索地板价格，属于建材采购需求。"
    }}
    ```

    ---

    ### Query

    全屋定制十大品牌

    输出

    ```json
    {{
        "decoration_stage": "装修实施",
        "decoration_direction": "家居定制",
        "reason": "搜索全屋定制品牌，关注家居配置。"
    }}
    ```

    ---

    ### Query

    欧派橱柜

    输出

    ```json
    {{
        "decoration_stage": "装修实施",
        "decoration_direction": "家居定制",
        "reason": "搜索定制品牌，关注家居配置。"
    }}
    ```

    ---

    ### Query

    某某装饰材料有限公司

    输出

    ```json
    {{
        "decoration_stage": "非装修",
        "decoration_direction": null,
        "reason": "搜索企业信息，不体现家庭装修需求。"
    }}
    ```
    ---

    ### Query

    贝壳找房app官网下载

    输出

    ```json
    {{
        "decoration_stage": "非装修",
        "decoration_direction": null,
        "reason": "找房平台下载，不是装修需求。"
    }}
    ```
    ---

    ### Query

    星河梧桐湾贝壳找房

    输出

    ```json
    {{
        "decoration_stage": "非装修",
        "decoration_direction": null,
        "reason": "楼盘找房信息，不含装修意图。"
    }}
    ```
    ---

    ### Query

    楼上漏水楼下怎么修补房顶

    输出

    ```json
    {{
        "decoration_stage": "非装修",
        "decoration_direction": null,
        "reason": "房屋维修诉求，不是装修需求。"
    }}
    ```
    ---

    ### Query

    除甲醛最好最快的方法

    输出

    ```json
    {{
        "decoration_stage": "非装修",
        "decoration_direction": null,
        "reason": "泛生活除醛咨询，缺少装修语境。"
    }}
    ```
    ---

    ### Query

    1.5厚聚氯乙烯防水卷材价格

    输出

    ```json
    {{
        "decoration_stage": "非装修",
        "decoration_direction": null,
        "reason": "工程防水卷材，无家庭装修语境。"
    }}
    ```
    ---

    ### Query

    岩棉板多少钱一平米

    输出

    ```json
    {{
        "decoration_stage": "非装修",
        "decoration_direction": null,
        "reason": "工业保温建材，非家庭装修用材。"
    }}
    ```
    ---

    ### Query

    卫生间防水多少钱一平米

    输出

    ```json
    {{
        "decoration_stage": "装修实施",
        "decoration_direction": "基础装修",
        "reason": "卫生间防水属家庭基础装修施工。"
    }}
    ```
    ---
    ## 输入数据
    只分析以下Query，不要生成新Query，不要续写示例，不要回答任何额外问题。

    <Query>
    {query}
    </Query>

    ---

    # 输出格式

    仅输出 JSON，不输出任何解释。

    ```json
    {{
        "decoration_stage": "",
        "decoration_direction": "",
        "reason": ""
    }}
    ```

    reason 要求：
    * 不超过30字。
    * 使用一句话说明分类依据。
    * 不重复输出分类结果。
    * 不进行额外分析。
    """)

    return prompt

def derive_output_path(input_path: str) -> str:
    """
    保留输入路径的完整目录结构，只修改文件名：
    hiyuIntersect-1223v12Num1250w/match/select_detail.json
    -> hiyuIntersect-1223v12Num1250w/match/output_select_detail.json
    """
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)

    out_dir_name = os.path.join(dir_name, "llm_result")
    if not os.path.exists(out_dir_name):
        os.mkdir(out_dir_name)
    return os.path.join(out_dir_name, base_name)

# ===========================
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str, prompt_id: str = None) -> Dict[str, Any]:
    """
    从模型输出中尽量提取 JSON；失败则返回空字段。
    同时处理可能的 ```json 代码块。
    """
    if not text:
        if _is_car_prompt_id(prompt_id):
            return {"intent": "", "reason": ""}
        return {"decoration_stage": "", "decoration_direction": None, "reason": ""}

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
            if _is_car_prompt_id(prompt_id):
                return {"intent": data.get("购买意向", ""), "reason": data.get("判断理由", "")}
            return {
                "decoration_stage": data.get("decoration_stage", ""),
                "decoration_direction": data.get("decoration_direction", None),
                "reason": data.get("reason", "")
            }
    except Exception:
        pass

    if _is_car_prompt_id(prompt_id):
        return {"intent": "", "reason": ""}
    return {"decoration_stage": "", "decoration_direction": None, "reason": ""}
# ===========================
# 4. 按query粒度预测：返回一个 list
# ===========================
def _is_cuda_oom(exc: Exception) -> bool:
    """判断异常是否为 CUDA 显存不足。"""
    text = str(exc).lower()
    return exc.__class__.__name__ == "OutOfMemoryError" or "out of memory" in text or "cuda oom" in text


def _clear_cuda_cache() -> None:
    """清理 CUDA 缓存。"""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


_RESIDENT_LLM = None
_RESIDENT_LLM_CONFIG = None
_RESIDENT_LLM_LOCK = threading.Lock()
# 常驻模型是进程内单例，多个任务并行调用 llm.generate 会让引擎把各自的请求合并成
# 同一个批次，返回时一个调用会收到别人的结果，导致 outputs 比 batch 长。推理必须串行。
_RESIDENT_INFER_LOCK = threading.Lock()

# 推理进度回调按线程注册：每个任务在自己的 executor 线程里跑 run_inference，
# 服务层据此判断任务是否还在推进（hang 检测）。
_PROGRESS_LOCAL = threading.local()


def set_progress_callback(callback) -> None:
    """设置推理进度回调。"""
    _PROGRESS_LOCAL.callback = callback


def _report_progress(processed: int, total: int) -> None:
    """报告当前推理进度。"""
    callback = getattr(_PROGRESS_LOCAL, "callback", None)
    if callback is None:
        return
    try:
        callback(processed, total)
    except Exception as exc:
        print(f"[WARN] progress callback failed: {exc}", flush=True)


def _resident_llm_config(
    model_path: str,
    tensor_parallel_size: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    max_num_seqs: int,
) -> Dict[str, Any]:
    """构造常驻模型配置。"""
    config = {
        "model": model_path,
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "gpu_memory_utilization": gpu_memory_utilization,
        "tensor_parallel_size": tensor_parallel_size,
        "max_model_len": max_model_len,
    }
    if max_num_seqs:
        config["max_num_seqs"] = max_num_seqs
    return config


def load_resident_model(
    model_path: str,
    tensor_parallel_size: int = 1,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.75,
    max_num_seqs: int = None,
):
    """Load the vLLM instance once and retain it for the service lifetime."""
    global _RESIDENT_LLM, _RESIDENT_LLM_CONFIG
    config = _resident_llm_config(
        model_path,
        tensor_parallel_size,
        max_model_len,
        gpu_memory_utilization,
        max_num_seqs,
    )
    with _RESIDENT_LLM_LOCK:
        if _RESIDENT_LLM is not None:
            if _RESIDENT_LLM_CONFIG != config:
                raise ValueError(
                    "resident model is already loaded with different config: %s" % _RESIDENT_LLM_CONFIG
                )
            return _RESIDENT_LLM
        print("[resident] loading model: %s" % model_path, flush=True)
        _RESIDENT_LLM = LLM(**config)
        _RESIDENT_LLM_CONFIG = config
        print("[resident] model loaded", flush=True)
        return _RESIDENT_LLM


def resident_model_status() -> Dict[str, Any]:
    """返回常驻模型状态。"""
    return {
        "model_loaded": _RESIDENT_LLM is not None,
        "model_config": dict(_RESIDENT_LLM_CONFIG) if _RESIDENT_LLM_CONFIG else None,
    }


QUERY_TOKEN_MARGIN = int(os.getenv("CAR_QUERY_TOKEN_MARGIN", "512"))
QUERY_FALLBACK_MAX_CHARS = int(os.getenv("CAR_QUERY_MAX_CHARS", "4096"))
QUERY_LOG_PREVIEW_CHARS = int(os.getenv("CAR_QUERY_LOG_PREVIEW_CHARS", "2000"))


def _query_for_log(query: str) -> str:
    """生成适合日志输出的查询预览。"""
    q = (query or "").replace("\n", "\\n").replace("\r", "\\r")
    if len(q) > QUERY_LOG_PREVIEW_CHARS:
        return q[:QUERY_LOG_PREVIEW_CHARS] + f"...<truncated log, chars={len(q)}>"
    return q


def _truncate_query_by_tokens(query: str, tokenizer, max_query_tokens: int) -> str:
    """按 token 上限截断查询。"""
    if tokenizer is None:
        return query[:QUERY_FALLBACK_MAX_CHARS]
    query_ids = tokenizer.encode(query, add_special_tokens=False)
    if len(query_ids) <= max_query_tokens:
        return query
    return tokenizer.decode(query_ids[:max_query_tokens], skip_special_tokens=True).strip()


def _prepare_batch_prompts(
    batch: List[Dict[str, Any]],
    tokenizer,
    max_seq_len: int,
    prompt_template: str = None,
    prompt_id: str = None,
) -> List[str]:
    """构造批量提示词并处理超长查询。"""
    def _build(q: str) -> str:
        """构造单条查询提示词。"""
        return build_prompt(q, prompt_template=prompt_template, prompt_id=prompt_id)

    prompts = [_build(x["query"]) for x in batch]
    if max_seq_len <= 0:
        return prompts

    if tokenizer is None:
        for i, x in enumerate(batch):
            q = x.get("query", "") or ""
            if len(q) > QUERY_FALLBACK_MAX_CHARS:
                truncated = q[:QUERY_FALLBACK_MAX_CHARS]
                x["_query_truncated"] = True
                x["_query_original_chars"] = len(q)
                x["_query_for_model"] = truncated
                prompts[i] = _build(truncated)
                print(
                    f"[ROW_WARN] query truncated by chars | batch_query_index={i} "
                    f"| original_chars={len(q)} | kept_chars={len(truncated)} "
                    f"| query={_query_for_log(q)}",
                    flush=True,
                )
        return prompts

    return _truncate_overlong_prompts(batch, prompts, tokenizer, max_seq_len, _build)


def _truncate_overlong_prompts(batch, prompts, tokenizer, max_seq_len, build_fn):
    """截断超出模型长度限制的提示词。"""
    enc = tokenizer(prompts, add_special_tokens=True, padding=False, truncation=False)
    token_lens = [len(ids) for ids in enc["input_ids"]]
    if not token_lens:
        return prompts

    empty_prompt_tokens = len(tokenizer.encode(build_fn(""), add_special_tokens=True))
    max_query_tokens = max(1, max_seq_len - empty_prompt_tokens - QUERY_TOKEN_MARGIN)

    for i, (x, tok_len) in enumerate(zip(batch, token_lens)):
        if tok_len <= max_seq_len - 1:
            continue
        q = x.get("query", "") or ""
        truncated = _truncate_query_by_tokens(q, tokenizer, max_query_tokens)
        x["_query_truncated"] = True
        x["_query_original_chars"] = len(q)
        x["_query_original_tokens"] = tok_len
        x["_query_for_model"] = truncated
        prompts[i] = build_fn(truncated)
        print(
            f"[ROW_WARN] query truncated by tokens | batch_query_index={i} "
            f"| prompt_tokens={tok_len} | max_seq_len={max_seq_len} "
            f"| kept_query_tokens<={max_query_tokens} | query={_query_for_log(q)}",
            flush=True,
        )
    return prompts


def run_inference(
    data: List[Dict[str, Any]],
    out_path: str,
    model_path: str,
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.75,
    max_num_seqs: int = None,
    prompt_path: str = None,
    prompt_id: str = None,
    prompt_template: str = None,
) -> List[Dict[str, Any]]:
    """执行批量模型推理。"""

    # 0) 预处理：过滤无效query
    data = preprocess_queries(data)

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

            query_samples.append({
                "query": query,
                "query_type": query_type,
            })

    num_samples = len(query_samples)
    if prompt_template is None and prompt_path:
        prompt_template = load_prompt_template(prompt_path)
    print(f"共 {num_samples} 条去重后的 query，batch={batch_size}")
    print(f"加载模型：{model_path}")
    if prompt_id:
        print(f"prompt_id：{prompt_id}")
    if prompt_path:
        print(f"prompt_path：{prompt_path}")

    llm = load_resident_model(
        model_path=model_path,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
    )

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    results: List[Dict[str, Any]] = []
    current_batch_size = max(1, int(batch_size))
    start_idx = 0

    try:
        tokenizer = llm.get_tokenizer()
    except Exception as exc:
        tokenizer = None
        print(f"[WARN] tokenizer 不可用，超长 query 退化为按字符兜底：{exc}", flush=True)

    prompt_budget = max(1, int(max_model_len) - max(0, int(max_tokens)))
    _report_progress(0, num_samples)

    while start_idx < num_samples:
        end_idx = min(start_idx + current_batch_size, num_samples)
        batch = query_samples[start_idx:end_idx]
        prompts = _prepare_batch_prompts(
            batch,
            tokenizer,
            prompt_budget,
            prompt_template=prompt_template,
            prompt_id=prompt_id,
        )

        try:
            with _RESIDENT_INFER_LOCK:
                outputs = llm.generate(prompts, sampling_params)
        except Exception as exc:
            if _is_cuda_oom(exc) and current_batch_size > 1:
                _clear_cuda_cache()
                current_batch_size = max(1, current_batch_size // 2)
                print(f"[OOM降级] batch 调整为 {current_batch_size} 后重试，start_idx={start_idx}")
                continue
            raise

        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            parsed = parse_model_json(raw, prompt_id=prompt_id)

            qi = batch[i]
            if _is_car_prompt_id(prompt_id):
                prediction = {"raw_output": raw, "购买意向": parsed.get("intent", ""), "判断理由": parsed.get("reason", "")}
            else:
                prediction = {
                    "raw_output": raw, "decoration_stage": parsed.get("decoration_stage", ""),
                    "decoration_direction": parsed.get("decoration_direction", None),
                    "reason": parsed.get("reason", "")
                }
            results.append({"query": qi["query"], "query_type": qi["query_type"], "prediction": prediction})

        start_idx = end_idx
        print(f"[进度] {start_idx}/{num_samples} | batch={current_batch_size}")
        _report_progress(start_idx, num_samples)

        if results and (len(results) // current_batch_size) % 10 == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
                print(f"end_idx:{start_idx}, 结果已写入：{out_path} | 条数={len(results)}")

    return results

# ===========================
# 5. CLI：读 JSON → 跑预测 → 输出 JSON（list）
# ===========================
def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", help="多个输入文件路径（json/csv/txt），用空格分隔")
    parser.add_argument("--outputs", nargs="+", required=False, help="多个输出文件路径（数量需与inputs一致）")
    parser.add_argument("--output", required=False, help="输出 JSON 文件路径，内容是 list，每个元素多一个 prediction 字段")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    return parser.parse_args()

def main():
    """执行命令行主流程。"""
    args = parse_args()
    if not args.inputs:
      raise ValueError("必须指定 --inputs")

    for in_path in args.inputs:
      input_files = expand_input_paths(in_path)

      for file_path in input_files:
        if not os.path.exists(file_path):
            print(f"file_path:{file_path}不存在，跳过处理....")
            continue
        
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
            out_path=out_path,
            model_path=args.model_path,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.tp_size,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
        )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"结果已写入：{out_path} | 条数={len(results)}")


if __name__ == "__main__":
    main()
