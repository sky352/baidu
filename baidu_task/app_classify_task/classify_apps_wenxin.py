#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用千帆 API 对 APP 进行分类（基于极光 iAudience V8 三级分类体系）
改造版：
1. 使用 ERNIE 4.5
2. 支持 web_search
3. 先输出两个 CSV，再汇总成一个 xlsx
4. 支持调试查看 web_search 内容：
   - 原始响应 JSON（可截断打印）
   - usage.prompt_tokens_details.search_tokens
   - search_results 明细（title / url / snippet）
   - 可选把搜索调试信息落盘为 jsonl
"""

import json
import argparse
import time
import re
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict
import os
import csv
import requests

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side


# ===========================
# 极光 iAudience V8 三级分类体系
# 一级标签固定为 "应用偏好"
# 二级标签 → [三级标签列表]（短名，不含"类app"后缀）
# ===========================
CATEGORY_TREE = {
    "游戏APP": ["手机游戏", "策略解谜", "动作格斗", "飞行射击", "即时战略", "角色扮演", "卡牌桌游", "模拟经营", "跑酷竞速", "扑克棋牌", "塔防守卫", "体育竞技", "消除游戏", "休闲益智", "音乐游戏", "游戏平台", "游戏助手"],
    "购物APP": ["移动购物", "B2B", "垂直电商", "二手电商", "购物分享", "跨境电商", "零售O2O", "卖家工具", "农村电商", "品牌电商", "社交电商", "生鲜电商", "优惠比价", "综合商城"],
    "电话通讯": ["电话通讯", "电子邮件", "通讯辅助", "通讯录", "网络电话", "网络短信"],
    "摄影图像": ["摄影图像", "截图动图", "拍摄美化", "图片分享", "相册图库"],
    "系统工具": ["系统工具", "ROOT工具", "WIFI网络", "安全管理", "备份恢复", "电池管理", "流量管理", "文件传输", "文件管理", "性能优化", "应用商店"],
    "新闻资讯": ["新闻资讯", "本地资讯", "财经新闻", "海外新闻", "行业新闻", "科技新闻", "体育新闻", "娱乐时尚", "综合新闻"],
    "休闲娱乐": ["休闲娱乐", "动画动漫", "二次元社区", "剧集曲艺", "休闲娃娃机", "娱乐票务"],
    "智能AI": ["智能AI", "物联网", "遥控远程", "智能穿戴", "智能家居", "智能配件", "智能汽车"],
    "女性亲子": ["女性亲子", "经期孕期", "美容美妆", "亲子育儿", "育儿工具", "育儿社区", "孕婴健康"],
    "汽车服务": ["汽车服务", "车险与违章", "充电桩服务", "互联网汽车", "驾考学车", "汽车交易", "汽车社区", "汽车养护", "汽车资讯", "停车服务", "用车服务", "租车代驾"],
    "社交网络": ["社交网络", "婚恋交友", "即时通讯", "论坛贴吧", "情侣互动", "社交辅助", "社区交友", "同性交友", "微博博客"],
    "生活服务": ["生活服务", "电子政务", "房产经纪人", "分类信息", "婚庆请柬", "家装家政", "快递物流", "买房租房", "美食菜谱", "求职招聘", "团购外卖", "心理法律服务", "运营商服务"],
    "实用工具": ["实用工具", "测量工具", "计算换算", "浏览器", "闹钟计时", "其它工具", "日历", "手电筒", "手机定位", "手机锁屏", "输入法", "搜索下载", "天气环境", "条码二维码", "星座占卜", "语音助手", "指南针", "桌面主题"],
    "视频直播": ["视频直播", "VR视频", "电视直播", "短视频", "聚合视频", "视频工具", "体育直播", "网络直播", "游戏直播", "在线视频"],
    "数字阅读": ["数字阅读", "百科问答", "轻阅读", "文化宗教", "有声阅读", "阅读工具", "在线阅读"],
    "办公商务": ["办公商务", "办公软件", "便签记事", "进销存管理", "考勤管理", "名片管理", "企业应用", "扫描打印", "云盘存储"],
    "厂商生态": ["厂商生态", "OPPO和VIVO", "锤子", "华硕", "华为", "魅族", "其他品牌", "三星", "小米"],
    "健康医疗": ["健康医疗", "导诊挂号", "减肥塑形", "健康工具", "健身运动", "就医咨询", "心理健康", "养生保健", "医学整形", "医药电商", "医药服务"],
    "教育学习": ["教育学习", "K12教育", "词典翻译", "高等教育", "教育工具", "教育平台", "学生助手", "语言学习", "早期教育", "职业教育", "专业知识"],
    "金融理财": ["金融理财", "彩票", "贷款计算器", "分期借贷", "供应链金融", "互联网保险", "汇率换算", "基金券商", "记账", "金融媒体社区", "区块链", "社保公积金", "手机银行", "投资理财", "信用与征信", "虚拟货币", "支付结算", "众筹", "赚钱软件"],
    "旅游出行": ["旅游出行", "城市出行", "导航地图", "攻略游记", "共享出行", "航空服务", "火车汽车", "酒店预订", "在线旅游"],
    "数字音乐": ["数字音乐", "乐理乐器", "移动K歌", "移动电台", "音乐编辑", "音乐播放器", "音乐识别", "在线音乐"],
}

# ---------- 自动构建索引 ----------
LEVEL3_TO_LEVEL2: Dict[str, str] = {}
ALL_LEVEL2 = set(CATEGORY_TREE.keys()) | {"其他"}
ALL_LEVEL3: set = set()

for _l2, _l3_list in CATEGORY_TREE.items():
    for _l3 in _l3_list:
        LEVEL3_TO_LEVEL2[_l3] = _l2
        LEVEL3_TO_LEVEL2[_l3 + "类app"] = _l2
        ALL_LEVEL3.add(_l3)
ALL_LEVEL3.add("其他")

LEVEL2_SYNONYMS: Dict[str, str] = {
    "游戏": "游戏APP", "手机游戏": "游戏APP",
    "购物": "购物APP", "电商": "购物APP",
    "通讯": "电话通讯", "邮件": "电话通讯",
    "摄影": "摄影图像", "图像": "摄影图像",
    "新闻": "新闻资讯", "资讯": "新闻资讯",
    "娱乐": "休闲娱乐",
    "智能": "智能AI",
    "亲子": "女性亲子", "女性": "女性亲子",
    "汽车": "汽车服务", "驾校": "汽车服务",
    "社交": "社交网络",
    "生活": "生活服务",
    "工具": "实用工具",
    "视频": "视频直播", "直播": "视频直播",
    "阅读": "数字阅读",
    "办公": "办公商务",
    "医疗": "健康医疗", "健康": "健康医疗", "养生": "健康医疗",
    "教育": "教育学习", "学习": "教育学习", "课程": "教育学习", "k12": "教育学习", "K12": "教育学习",
    "金融": "金融理财", "理财": "金融理财", "股票": "金融理财", "保险": "金融理财",
    "旅游": "旅游出行", "出行": "旅游出行", "导航": "旅游出行",
    "音乐": "数字音乐",
}

CATEGORY_DESC = {
    "游戏APP": "手机游戏及游戏相关服务，如游戏平台、游戏社区、游戏助手、加速器等",
    "购物APP": "电商购物与交易，如综合商城、生鲜电商、二手交易、跨境电商、优惠比价、卖家工具等",
    "电话通讯": "通讯类应用，如电子邮件、通讯录、网络电话、网络短信、通讯辅助等",
    "摄影图像": "图片与拍摄处理，如拍摄美化、图片编辑、截图动图、相册管理、图片分享等",
    "系统工具": "系统管理工具，如安全管理、备份恢复、性能优化、WiFi网络、文件管理、应用商店等",
    "新闻资讯": "新闻信息内容，如综合新闻、财经新闻、科技新闻、体育新闻、本地资讯、行业资讯等",
    "休闲娱乐": "非游戏娱乐内容，如动漫、追剧、二次元社区、娱乐票务等",
    "智能AI": "智能设备与物联网配套应用，如智能家居、智能穿戴、远程控制、智能汽车等",
    "女性亲子": "女性与母婴育儿相关应用，如经期管理、孕期管理、母婴育儿社区等",
    "汽车服务": "汽车相关服务，如汽车资讯、驾考学车、汽车交易、养护维修、违章车险、停车充电、用车服务等",
    "社交网络": "社交与社区应用，如即时通讯、社区交友、论坛贴吧、微博博客等",
    "生活服务": "本地生活服务，如外卖团购、快递物流、求职招聘、房屋租售、家政服务、政务服务、运营商服务等",
    "实用工具": "通用工具应用，如浏览器、搜索、输入法、天气、日历、计算换算、定位、桌面主题等",
    "视频直播": "视频内容与直播，如短视频、在线视频、网络直播、游戏直播、电视直播、视频工具等",
    "数字阅读": "阅读类应用，如在线阅读、有声阅读、问答百科、轻阅读、阅读工具等",
    "办公商务": "办公与企业应用，如文档编辑、便签记录、企业协作、考勤管理、云盘存储、扫描打印等",
    "厂商生态": "手机厂商生态应用，如品牌官方应用、厂商服务平台等",
    "健康医疗": "健康医疗服务，如问诊挂号、健康管理、健身运动、养生保健、心理健康、医药服务等",
    "教育学习": "学习教育应用，如K12教育、高等教育、职业教育、语言学习、词典翻译、教育工具等",
    "金融理财": "金融服务应用，如银行、支付结算、投资理财、基金券商、保险借贷、记账等",
    "旅游出行": "出行与旅游服务，如导航地图、打车出行、酒店预订、交通票务、旅游攻略、共享出行等",
    "数字音乐": "音乐音频应用，如音乐播放器、在线音乐、移动K歌、音乐编辑、电台等"
}

# ===========================
# 千帆 API 配置
# ===========================
QIANFAN_URL = "https://qianfan.baidubce.com/v2/chat/completions"


# ===========================
# 调试工具
# ===========================
def safe_json_dumps(data: Any, max_chars: int = 8000) -> str:
    try:
        text = json.dumps(data, ensure_ascii=False, indent=2)
    except Exception:
        text = str(data)
    if len(text) > max_chars:
        return text[:max_chars] + f"\n... [TRUNCATED {len(text) - max_chars} chars]"
    return text


def ensure_parent_dir(path: str):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def append_jsonl(path: str, obj: Dict[str, Any]):
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def extract_web_search_debug_info(resp_json: Dict[str, Any]) -> Dict[str, Any]:
    usage = resp_json.get("usage", {}) or {}
    prompt_tokens_details = usage.get("prompt_tokens_details", {}) or {}
    completion_tokens_details = usage.get("completion_tokens_details", {}) or {}

    search_results = resp_json.get("search_results") or []

    normalized_results = []
    for i, item in enumerate(search_results, 1):
        if not isinstance(item, dict):
            normalized_results.append({
                "idx": i,
                "raw": item,
            })
            continue

        normalized_results.append({
            "idx": i,
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "site_name": item.get("site_name", ""),
            "date": item.get("date", ""),
            "snippet": item.get("snippet", "") or item.get("content", "") or item.get("abstract", ""),
            "raw": item,
        })

    debug_info = {
        "id": resp_json.get("id"),
        "model": resp_json.get("model"),
        "created": resp_json.get("created"),
        "search_tokens": prompt_tokens_details.get("search_tokens", 0),
        "cached_tokens": prompt_tokens_details.get("cached_tokens", 0),
        "audio_tokens": prompt_tokens_details.get("audio_tokens", 0),
        "reasoning_tokens": completion_tokens_details.get("reasoning_tokens", 0),
        "search_results_count": len(search_results),
        "search_results": normalized_results,
        "raw_usage": usage,
    }
    return debug_info


def print_web_search_debug(
    debug_info: Dict[str, Any],
    print_raw_json: bool = False,
    raw_json_text: str = "",
):
    print("\n================ web_search 调试信息 ================")
    print(f"[DEBUG] model                : {debug_info.get('model')}")
    print(f"[DEBUG] id                   : {debug_info.get('id')}")
    print(f"[DEBUG] search_tokens        : {debug_info.get('search_tokens')}")
    print(f"[DEBUG] search_results_count : {debug_info.get('search_results_count')}")

    for item in debug_info.get("search_results", []):
        print(f"[SEARCH {item.get('idx')}] {item.get('title', '')}")
        if item.get("url"):
            print(f"  URL     : {item.get('url')}")
        if item.get("site_name"):
            print(f"  SITE    : {item.get('site_name')}")
        if item.get("date"):
            print(f"  DATE    : {item.get('date')}")
        snippet = str(item.get("snippet", "")).strip()
        if snippet:
            snippet = re.sub(r"\s+", " ", snippet)
            print(f"  SNIPPET : {snippet[:300]}")
        print("-" * 60)

    if print_raw_json and raw_json_text:
        print("\n================ 原始响应 JSON（截断） ================")
        print(raw_json_text)
        print("================ 原始响应结束 ================\n")


def request_qianfan(
    messages,
    model_name="ernie-4.5-21b-a3b",
    temperature=0.0,
    top_p=1.0,
    max_tokens=1024,
    web_search: Optional[Dict[str, Any]] = None,
    debug_web_search: bool = False,
    debug_raw_response: bool = False,
    debug_dump_path: Optional[str] = None,
    debug_request_meta: Optional[Dict[str, Any]] = None,
):
    """
    调用千帆 Chat Completions API
    环境变量中需要配置：
        export QIANFAN_BEARER_TOKEN='你的Bearer Token'
    """
    bearer_token = os.getenv("QIANFAN_BEARER_TOKEN", "").strip()
    if not bearer_token:
        raise ValueError("未设置环境变量 QIANFAN_BEARER_TOKEN")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {bearer_token}",
    }

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": False,
        "safety": {},
        "extra_parameters": {},
    }

    if web_search:
        payload["web_search"] = web_search

    resp = requests.post(QIANFAN_URL, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    try:
        msg = data["choices"][0]["message"]
        text = msg.get("content", "") or ""

        debug_info = extract_web_search_debug_info(data)
        raw_json_text = safe_json_dumps(data, max_chars=12000)

        if debug_web_search:
            print_web_search_debug(
                debug_info=debug_info,
                print_raw_json=debug_raw_response,
                raw_json_text=raw_json_text,
            )

        if debug_dump_path:
            dump_obj = {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "request_meta": debug_request_meta or {},
                "request": {
                    "model": model_name,
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                    "web_search": web_search,
                    "messages": messages,
                },
                "response_debug": debug_info,
                "response_raw": data,
                "response_text": text,
            }
            append_jsonl(debug_dump_path, dump_obj)

        return text, debug_info, data
    except Exception:
        raise ValueError(f"千帆返回格式异常: {json.dumps(data, ensure_ascii=False)}")


# ===========================
# Prompt 构建
# ===========================
def _build_taxonomy_prompt() -> str:
    lines = []
    for l2, l3_list in CATEGORY_TREE.items():
        desc = CATEGORY_DESC.get(l2, "")
        l3_str = "、".join(l3_list)
        lines.append(f"- {l2}: {desc}\n  三级标签: {l3_str}")
    lines.append("- 其他: 不属于以上任何类别的APP\n  三级标签: 其他")
    return "\n".join(lines)


SYSTEM_PROMPT = f"""你是一个APP分类专家。请根据APP名称判断其所属的二级标签和三级标签。

## 分类体系（二级标签及说明 → 三级标签）：
{_build_taxonomy_prompt()}

## 分类原则：
1. 优先根据APP名称本身判断。
2. 如果名称信息不足，可以结合常识或联网检索结果辅助判断。
3. 若仍无法可靠判断，输出“其他|其他,其他,其他”。
4. 不要因为搜索到无关网页而强行分类。

## 输出要求：
1. 每行格式：APP名称|二级标签|三级标签1,三级标签2,三级标签3
2. 二级标签必须严格使用上述分类体系中的值
3. 三级标签必须给出3个候选，按可能性从高到低排列，用英文逗号分隔，不能少于3个
4. 三级标签候选必须属于对应二级标签下的合法值；若无法确定，则可输出：其他,其他,其他
5. 尽量选择最具体的三级标签，避免使用与二级同名的通用三级标签
6. 不要输出任何解释

## 输出示例：
微信|社交网络|即时通讯,社区交友,微博博客
美团|生活服务|团购外卖,分类信息,快递物流
王者荣耀|游戏APP|即时战略,动作格斗,体育竞技
"""


def derive_output_path(input_path: str, prefix: str = "output_") -> str:
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    stem, _ = os.path.splitext(base_name)
    out_name = prefix + stem + ".xlsx"
    return os.path.join(dir_name, out_name)


def derive_csv_paths_from_xlsx(output_xlsx_path: str) -> Tuple[str, str]:
    stem, _ = os.path.splitext(output_xlsx_path)
    detail_csv = stem + ".csv"
    summary_csv = stem + "_summary.csv"
    return detail_csv, summary_csv


# ===========================
# 1. 加载数据
# ===========================
def load_data_from_json(data_obj) -> List[Dict[str, Any]]:
    if isinstance(data_obj, list):
        return data_obj
    elif isinstance(data_obj, dict):
        if "data" in data_obj:
            return data_obj["data"]
        elif "records" in data_obj:
            return data_obj["records"]
        else:
            return [data_obj]
    else:
        raise ValueError(f"不支持的数据类型: {type(data_obj)}")


def load_records_from_csv(csv_path: str) -> List[Dict[str, Any]]:
    records = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(dict(row))
    return records


# ===========================
# 2. 构造批量 Prompt
# ===========================
def build_batch_prompt(app_names: List[str]) -> str:
    apps_str = "\n".join([f"{i+1}. {name}" for i, name in enumerate(app_names)])
    return f"""请对以下{len(app_names)}个APP进行分类：

{apps_str}

请按顺序输出每个APP的分类结果，每行格式：APP名称|二级标签|三级标签1,三级标签2,三级标签3
注意：
1. 每个APP的三级标签必须给出3个候选，用英文逗号分隔
2. 如果确实无法判断，可输出：APP名称|其他|其他,其他,其他
3. 只输出结果，不要解释"""


# ===========================
# 3. 标签归一化 & 解析
# ===========================
def normalize_tag(tag: str) -> str:
    tag = str(tag).strip()
    for suffix in ("类app", "类APP", "类App"):
        if tag.endswith(suffix):
            tag = tag[:-len(suffix)]
            break
    return tag


def resolve_category(raw_l2: str, raw_l3: str) -> Tuple[str, str]:
    l2 = normalize_tag(raw_l2)
    l3 = normalize_tag(raw_l3)

    if l3 in LEVEL3_TO_LEVEL2:
        return LEVEL3_TO_LEVEL2[l3], l3
    if (l3 + "类app") in LEVEL3_TO_LEVEL2:
        return LEVEL3_TO_LEVEL2[l3 + "类app"], l3

    std_l2 = l2 if l2 in ALL_LEVEL2 else LEVEL2_SYNONYMS.get(l2)
    if std_l2 and std_l2 in CATEGORY_TREE:
        return std_l2, CATEGORY_TREE[std_l2][0]

    std_l2_from_l3 = LEVEL2_SYNONYMS.get(l3) or (l3 if l3 in ALL_LEVEL2 else None)
    if std_l2_from_l3 and std_l2_from_l3 in CATEGORY_TREE:
        return std_l2_from_l3, CATEGORY_TREE[std_l2_from_l3][0]

    return "其他", "其他"


def select_best_level3(raw_l2: str, raw_l3_candidates: str) -> Tuple[str, str, str]:
    l2 = normalize_tag(raw_l2)
    std_l2 = l2 if l2 in ALL_LEVEL2 else LEVEL2_SYNONYMS.get(l2)

    candidates = re.split(r'[,，、/]', str(raw_l3_candidates))
    candidates = [normalize_tag(c.strip()) for c in candidates if c.strip()]
    top3_str = ",".join(candidates) if candidates else ""

    if not candidates:
        rl2, rl3 = resolve_category(raw_l2, "")
        return rl2, rl3, top3_str

    if std_l2 and std_l2 in CATEGORY_TREE:
        valid_l3_set = set(CATEGORY_TREE[std_l2])
        for c in candidates:
            if c in valid_l3_set and c != std_l2:
                return std_l2, c, top3_str
        return std_l2, CATEGORY_TREE[std_l2][0], top3_str

    rl2, rl3 = resolve_category(raw_l2, candidates[0])
    return rl2, rl3, top3_str


def parse_classification_result(output: str, app_names: List[str]) -> Dict[str, Tuple[str, str, str]]:
    results: Dict[str, Tuple[str, str, str]] = {}

    output = re.sub(r'<think>.*?</think>', '', output, flags=re.DOTALL)
    if '<think>' in output:
        output = output.split('</think>')[-1] if '</think>' in output else ''

    lines = output.strip().split('\n')
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue

        if '|' in line:
            parts = [p.strip() for p in line.split('|')]
            name = re.sub(r'^\d+[\.\)]\s*', '', parts[0])
            if len(parts) >= 3:
                l2, l3, top3 = select_best_level3(parts[1], parts[2])
                results[name] = (l2, l3, top3)
                continue
            elif len(parts) == 2:
                tag = normalize_tag(parts[1])
                if tag in LEVEL3_TO_LEVEL2:
                    results[name] = (LEVEL3_TO_LEVEL2[tag], tag, tag)
                else:
                    l2, l3 = resolve_category(tag, tag)
                    results[name] = (l2, l3, tag)
                continue

        match = re.match(r'^\d+[\.\)]\s*(.+?)[:：]\s*(.+)$', line)
        if match:
            name = match.group(1).strip()
            rest = match.group(2).strip()
            if '|' in rest:
                parts = rest.split('|')
                l2, l3, top3 = select_best_level3(parts[0].strip(), parts[-1].strip())
            elif '/' in rest:
                parts = rest.split('/')
                l2, l3 = resolve_category(parts[0].strip(), parts[-1].strip())
                top3 = parts[-1].strip()
            else:
                l2, l3 = resolve_category(rest, rest)
                top3 = rest
            results[name] = (l2, l3, top3)

    for name in app_names:
        if name not in results:
            results[name] = ("其他", "其他", "其他,其他,其他")

    return results


# ===========================
# 4. 主推理函数
# ===========================
def build_web_search_config(
    enable_web_search: bool,
    enable_citation: bool = False,
    enable_trace: bool = False,
    enable_status: bool = False,
    search_number: int = 6,
    reference_number: int = 4,
) -> Optional[Dict[str, Any]]:
    if not enable_web_search:
        return None

    search_number = max(1, min(int(search_number), 28))
    reference_number = max(1, min(int(reference_number), 28))
    if reference_number > search_number:
        reference_number = search_number

    return {
        "enable": True,
        "enable_citation": bool(enable_citation),
        "enable_trace": bool(enable_trace),
        "enable_status": bool(enable_status),
        "search_number": search_number,
        "reference_number": reference_number,
    }


def run_inference(
    records: List[Dict[str, Any]],
    model_name: str = "ernie-4.5-21b-a3b",
    batch_size: int = 256,
    sub_batch_size: int = 32,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    enable_web_search: bool = False,
    enable_citation: bool = False,
    enable_trace: bool = False,
    enable_status: bool = False,
    search_number: int = 6,
    reference_number: int = 4,
    debug_web_search: bool = False,
    debug_raw_response: bool = False,
    debug_dump_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    用千帆 API 推理
    tensor_parallel_size 保留只是为了兼容旧 CLI
    """
    web_search_cfg = build_web_search_config(
        enable_web_search=enable_web_search,
        enable_citation=enable_citation,
        enable_trace=enable_trace,
        enable_status=enable_status,
        search_number=search_number,
        reference_number=reference_number,
    )

    apps_to_classify = []
    apps_indices = []
    for i, app in enumerate(records):
        name = str(app.get('name', '')).strip()
        if not name:
            continue
        if not app.get('level2') and not app.get('level3'):
            apps_to_classify.append(name)
            apps_indices.append(i)

    num_samples = len(apps_to_classify)
    print(f"共 {len(records)} 条记录，需要分类: {num_samples} 条")
    print(f"model_name={model_name}")
    print(f"batch_size={batch_size}（每轮提交的APP数），sub_batch_size={sub_batch_size}（每条prompt的APP数）")
    print(f"web_search={'ON' if enable_web_search else 'OFF'}")

    if web_search_cfg:
        print(f"web_search配置: {json.dumps(web_search_cfg, ensure_ascii=False)}")

    if debug_web_search:
        print(f"debug_web_search=ON | debug_raw_response={'ON' if debug_raw_response else 'OFF'}")
        if debug_dump_path:
            print(f"调试落盘文件: {debug_dump_path}")

    if num_samples == 0:
        print("所有APP都已分类完成")
        return records

    total_infer_time = 0.0
    total_infer_reqs = 0
    total_batches = (num_samples + batch_size - 1) // batch_size
    total_search_triggered = 0
    total_search_results = 0
    print(f"总批次: {total_batches}")

    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, num_samples)

        batch_names = apps_to_classify[start_idx:end_idx]
        batch_indices = apps_indices[start_idx:end_idx]
        bs = len(batch_names)

        n_subs = 0
        batch_t0 = time.time()

        for sub_start in range(0, bs, sub_batch_size):
            sub_end = min(sub_start + sub_batch_size, bs)
            sub_names = batch_names[sub_start:sub_end]
            sub_indices = batch_indices[sub_start:sub_end]
            n_subs += 1

            user_prompt = build_batch_prompt(sub_names)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ]

            try:
                result_text, debug_info, raw_resp = request_qianfan(
                    messages=messages,
                    model_name=model_name,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    web_search=web_search_cfg,
                    debug_web_search=debug_web_search,
                    debug_raw_response=debug_raw_response,
                    debug_dump_path=debug_dump_path,
                    debug_request_meta={
                        "batch_idx": batch_idx,
                        "sub_batch_idx": n_subs,
                        "sub_start": sub_start,
                        "sub_end": sub_end,
                        "app_count": len(sub_names),
                        "app_names": sub_names,
                    },
                )
                if int(debug_info.get("search_tokens", 0)) > 0:
                    total_search_triggered += 1
                total_search_results += int(debug_info.get("search_results_count", 0))
            except Exception as e:
                print(f"[ERROR] batch={batch_idx} sub_batch={n_subs} 调用千帆失败: {e}")
                result_text = ""

            if batch_idx == 0 and n_subs <= 2:
                print(f"\n[DEBUG] sub_batch {n_subs} 原始输出 ↓\n{result_text[:2000]}\n[DEBUG] 原始输出结束 ↑")

            classifications = parse_classification_result(result_text, sub_names)
            for idx, name in zip(sub_indices, sub_names):
                l2, l3, top3 = classifications.get(name, ("其他", "其他", "其他,其他,其他"))
                records[idx]["level2"] = l2
                records[idx]["level3"] = l3
                records[idx]["level3_top3"] = top3

        batch_t1 = time.time()
        batch_time = batch_t1 - batch_t0
        qps = bs / batch_time if batch_time > 0 else 0.0
        total_infer_time += batch_time
        total_infer_reqs += bs

        print(f"[进度] {end_idx}/{num_samples} | apps={bs} | sub_prompts={n_subs} | {batch_time:.2f}s | {qps:.2f} app/s")

    print("\n========== 推理性能汇总（千帆 API） ==========")
    if total_infer_reqs > 0 and total_infer_time > 0:
        avg_qps = total_infer_reqs / total_infer_time
        avg_sec = total_infer_time / total_infer_reqs
        print(f"推理总请求数      : {total_infer_reqs}")
        print(f"推理总耗时        : {total_infer_time:.2f}s")
        print(f"平均 QPS          : {avg_qps:.2f} app/s")
        print(f"平均耗时(秒/条)   : {avg_sec:.6f}s")
        if enable_web_search:
            print(f"触发搜索的子请求数: {total_search_triggered}")
            print(f"累计搜索结果条数  : {total_search_results}")
    else:
        print("[WARN] 无推理数据或耗时为 0，无法统计。")

    return records


# ===========================
# 5. 保存为 CSV
# ===========================
def fmt_level3(l3: str) -> str:
    if not l3 or l3 == "其他":
        return l3
    if l3.endswith("类app"):
        return l3
    return l3 + "类app"


def _safe_csv_value(val):
    if val is None:
        return ""
    val = str(val)
    val = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', val)
    return val


def save_results_to_csv(records: List[Dict[str, Any]], output_csv_path: str) -> str:
    headers1 = ["序号", "APP名称", "安装量", "一级标签", "二级标签", "三级标签", "三级标签TOP3"]
    with open(output_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers1)
        for idx, rec in enumerate(records, 1):
            count = rec.get("count", 0)
            row = [
                idx,
                _safe_csv_value(rec.get("name", "")),
                int(count) if str(count).isdigit() else _safe_csv_value(count),
                "应用偏好",
                rec.get("level2", "其他"),
                fmt_level3(rec.get("level3", "其他")),
                _safe_csv_value(rec.get("level3_top3", "")),
            ]
            writer.writerow(row)

    print(f"明细CSV已保存：{output_csv_path}（{len(records)} 行）")

    stem, ext = os.path.splitext(output_csv_path)
    summary_csv_path = stem + "_summary" + ext

    group: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for rec in records:
        l2 = rec.get("level2", "其他")
        l3 = rec.get("level3", "其他")
        group[(l2, l3)].append(rec)

    ordered_keys = []
    for l2 in CATEGORY_TREE:
        for l3 in CATEGORY_TREE[l2]:
            key = (l2, l3)
            if key in group:
                ordered_keys.append(key)
    for key in group:
        if key not in ordered_keys:
            ordered_keys.append(key)

    headers2 = ["序号", "一级标签", "二级标签", "三级标签", "APP数量", "安装量合计", "TOP APP示例"]
    with open(summary_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers2)
        for seq, (l2, l3) in enumerate(ordered_keys, 1):
            apps = group[(l2, l3)]
            total_count = sum(
                int(a.get("count", 0)) for a in apps
                if str(a.get("count", 0)).isdigit()
            )
            sorted_apps = sorted(
                apps,
                key=lambda x: int(x.get("count", 0)) if str(x.get("count", 0)).isdigit() else 0,
                reverse=True
            )
            top_names = "，".join(_safe_csv_value(a.get("name", "")) for a in sorted_apps[:10])

            row = [
                seq,
                "应用偏好",
                l2,
                fmt_level3(l3),
                len(apps),
                total_count,
                top_names,
            ]
            writer.writerow(row)

    print(f"汇总CSV已保存：{summary_csv_path}（{len(ordered_keys)} 个分类组合）")
    return summary_csv_path


# ===========================
# 6. 从两个 CSV 生成一个 xlsx
# ===========================
def csvs_to_xlsx(detail_csv_path: str, summary_csv_path: str, output_xlsx_path: str):
    wb = Workbook()

    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(name="微软雅黑", bold=True, size=11, color="FFFFFF")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell_align = Alignment(vertical="center", wrap_text=True)
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )

    def write_csv_to_sheet(ws, csv_path, sheet_name, widths=None):
        ws.title = sheet_name
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            for r_idx, row in enumerate(reader, 1):
                for c_idx, val in enumerate(row, 1):
                    cell = ws.cell(row=r_idx, column=c_idx, value=val)
                    cell.border = thin_border
                    if r_idx == 1:
                        cell.font = header_font
                        cell.fill = header_fill
                        cell.alignment = header_align
                    else:
                        cell.alignment = cell_align

        ws.freeze_panes = "A2"

        if widths:
            for col_letter, width in widths.items():
                ws.column_dimensions[col_letter].width = width

    ws1 = wb.active
    write_csv_to_sheet(
        ws1,
        detail_csv_path,
        "APP分类明细",
        widths={
            "A": 8,
            "B": 35,
            "C": 15,
            "D": 12,
            "E": 14,
            "F": 20,
            "G": 35,
        }
    )

    ws2 = wb.create_sheet("分类汇总")
    write_csv_to_sheet(
        ws2,
        summary_csv_path,
        "分类汇总",
        widths={
            "A": 8,
            "B": 12,
            "C": 14,
            "D": 20,
            "E": 12,
            "F": 16,
            "G": 80,
        }
    )

    wb.save(output_xlsx_path)
    print(f"xlsx已保存：{output_xlsx_path}")


# ===========================
# 7. CLI
# ===========================
def parse_args():
    parser = argparse.ArgumentParser(description="APP分类工具（ERNIE 4.5 + web_search + 调试）")
    parser.add_argument("--inputs", nargs="+", help="输入文件路径（json/csv），用空格分隔")
    parser.add_argument("--outputs", nargs="+", required=False, help="输出文件路径（数量需与inputs一致）")

    parser.add_argument("--model-name", default="ernie-4.5-21b-a3b", help="千帆模型名")
    parser.add_argument("--batch-size", type=int, default=256, help="每轮提交的APP总数")
    parser.add_argument("--sub-batch-size", type=int, default=32, help="每条prompt包含的APP数")
    parser.add_argument("--max-tokens", type=int, default=1024, help="每条prompt的最大生成token数")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=2, help="兼容旧参数，API模式下无实际作用")
    parser.add_argument("--limit", type=int, default=0, help="只处理前N条记录（0=全部），用于测试")

    # web_search 相关
    parser.add_argument("--enable-web-search", action="store_true", help="开启千帆 web_search")
    parser.add_argument("--enable-citation", action="store_true", help="web_search 开启角标")
    parser.add_argument("--enable-trace", action="store_true", help="web_search 返回 search_results")
    parser.add_argument("--enable-status", action="store_true", help="web_search 返回搜索状态信号")
    parser.add_argument("--search-number", type=int, default=6, help="web_search 检索文献数量 [1,28]")
    parser.add_argument("--reference-number", type=int, default=4, help="web_search 总结文献数量 [1,28]，且 <= search_number")

    # 调试相关
    parser.add_argument("--debug-web-search", action="store_true", help="打印 web_search 调试信息")
    parser.add_argument("--debug-raw-response", action="store_true", help="打印原始响应 JSON（截断）")
    parser.add_argument("--debug-dump-path", default="", help="把每次请求/响应调试信息落盘到 jsonl 文件")

    return parser.parse_args()


def main():
    args = parse_args()
    if not args.inputs:
        raise ValueError("必须指定 --inputs")

    if args.outputs is None:
        outputs = [derive_output_path(p, prefix="output_") for p in args.inputs]
    else:
        if len(args.inputs) != len(args.outputs):
            raise ValueError(f"--inputs 数量({len(args.inputs)}) 必须等于 --outputs 数量({len(args.outputs)})")
        outputs = args.outputs

    for in_path, out_path in zip(args.inputs, outputs):
        print("=" * 80)
        print(f"输入：{in_path}")
        print(f"输出：{out_path}")

        lower = in_path.lower()
        records: List[Dict[str, Any]] = []

        if lower.endswith(".json"):
            with open(in_path, "r", encoding="utf-8") as f:
                data_obj = json.load(f)
            records = load_data_from_json(data_obj)
        elif lower.endswith(".csv"):
            records = load_records_from_csv(in_path)
        else:
            raise ValueError(f"不支持的文件类型: {in_path}")

        if args.limit > 0:
            records = records[:args.limit]
            print(f"[--limit={args.limit}] 截取前 {len(records)} 条进行测试")

        print(f"加载数据: {len(records)} 条")

        results = run_inference(
            records=records,
            model_name=args.model_name,
            batch_size=args.batch_size,
            sub_batch_size=args.sub_batch_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.tp_size,
            enable_web_search=args.enable_web_search,
            enable_citation=args.enable_citation,
            enable_trace=args.enable_trace,
            enable_status=args.enable_status,
            search_number=args.search_number,
            reference_number=args.reference_number,
            debug_web_search=args.debug_web_search,
            debug_raw_response=args.debug_raw_response,
            debug_dump_path=args.debug_dump_path.strip() or None,
        )

        if out_path.lower().endswith(".xlsx"):
            detail_csv_path, _ = derive_csv_paths_from_xlsx(out_path)
            summary_csv_path = save_results_to_csv(results, detail_csv_path)
            csvs_to_xlsx(detail_csv_path, summary_csv_path, out_path)
            print(f"最终输出文件：{detail_csv_path}")
            print(f"最终输出文件：{summary_csv_path}")
            print(f"最终输出文件：{out_path}")
        elif out_path.lower().endswith(".csv"):
            summary_csv_path = save_results_to_csv(results, out_path)
            print(f"最终输出文件：{out_path}")
            print(f"最终输出文件：{summary_csv_path}")
        else:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=4)
            print(f"结果已写入：{out_path} | 条数={len(results)}")


if __name__ == "__main__":
    main()