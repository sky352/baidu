#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用vLLM离线推理对APP进行分类（基于极光iAudience V8 三级分类体系）

输出流程：
1. 先生成两个 CSV：
   - output_xxx.csv               -> APP分类明细
   - output_xxx_summary.csv       -> 分类汇总
2. 再从这两个 CSV 读回去生成一个 xlsx：
   - Sheet1 = APP分类明细
   - Sheet2 = 分类汇总
"""

import json
import argparse
import time
import re
from typing import List, Dict, Any, Tuple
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


# ===========================
# 二级标签描述
# ===========================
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


def request_qianfan(messages, model_name="deepseek-v3.2", temperature=0.0, top_p=1.0, max_tokens=4096):
    """
    调用千帆 Chat Completions API（v2版，兼容思考模型）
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
        "thinking": {"type": "disabled"},
        "web_search": {},
        "safety": {},
        "extra_parameters": {},
    }

    resp = requests.post(QIANFAN_URL, headers=headers, json=payload, timeout=180)
    resp.raise_for_status()

    data = resp.json()
    try:
        msg = data["choices"][0]["message"]
        text = msg.get("content", "") or ""
        reasoning = msg.get("reasoning_content", "") or ""

        # 如果 content 正常有内容，直接返回
        if text.strip():
            return text

        # content 为空，尝试从 reasoning_content 尾部提取结构化输出
        if reasoning.strip():
            print(f"[WARN] content为空, reasoning长度={len(reasoning)}, 尝试从reasoning提取结构化输出")
            # 尝试从 reasoning 中找 "APP名称|二级标签|三级标签" 格式的行
            lines = reasoning.strip().split("\n")
            structured_lines = [l for l in lines if "|" in l and not l.strip().startswith("根据") and not l.strip().startswith("需要")]
            if structured_lines:
                print(f"[INFO] 从reasoning中提取到 {len(structured_lines)} 行结构化输出")
                return "\n".join(structured_lines)
            else:
                print(f"[WARN] reasoning中无结构化输出，返回空")
                return ""

        return ""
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

## 输出要求：
1. 每行格式：APP名称|二级标签|三级标签1,三级标签2,三级标签3
2. 二级标签必须严格使用上述分类体系中的值
3. 三级标签必须给出3个候选，按可能性从高到低排列，用英文逗号分隔，不能少于3个
4. 三级标签候选必须属于对应二级标签下的合法值
5. 尽量选择最具体的三级标签，避免使用与二级同名的通用三级标签
6. 不要输出任何解释

## 输出示例：
微信|社交网络|即时通讯,社区交友,微博博客
美团|生活服务|团购外卖,分类信息,快递物流
王者荣耀|游戏APP|即时战略,动作格斗,体育竞技
"""


def derive_output_path(input_path: str, prefix: str = "output_") -> str:
    """默认输出 xlsx 路径"""
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    stem, _ = os.path.splitext(base_name)
    out_name = prefix + stem + ".xlsx"
    return os.path.join(dir_name, out_name)


def derive_csv_paths_from_xlsx(output_xlsx_path: str) -> Tuple[str, str]:
    """
    根据 xlsx 输出路径派生两个 csv 路径
    例如：
      /a/output_xxx.xlsx
      -> /a/output_xxx.csv
      -> /a/output_xxx_summary.csv
    """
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
注意：每个APP的三级标签必须给出3个候选，用英文逗号分隔。"""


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
            results[name] = ("其他", "其他", "")

    return results


# ===========================
# 4. 主推理函数
# ===========================
def run_inference(
    records: List[Dict[str, Any]],
    model_path: str = "",
    batch_size: int = 256,
    sub_batch_size: int = 32,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
) -> List[Dict[str, Any]]:
    """
    用千帆 API 替代本地 vLLM 推理
    model_path 参数保留只是为了兼容原 CLI，可忽略
    """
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
    print(f"batch_size={batch_size}（每轮提交的APP数），sub_batch_size={sub_batch_size}（每条prompt的APP数）")

    if num_samples == 0:
        print("所有APP都已分类完成")
        return records

    total_infer_time = 0.0
    total_infer_reqs = 0
    total_batches = (num_samples + batch_size - 1) // batch_size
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
                result_text = request_qianfan(
                    messages=messages,
                    model_name="ernie-5.0",
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                )
            except Exception as e:
                print(f"[ERROR] batch={batch_idx} sub_batch={n_subs} 调用千帆失败: {e}")
                result_text = ""

            if batch_idx == 0 and n_subs <= 2:
                print(f"\n[DEBUG] sub_batch {n_subs} 原始输出 ↓\n{result_text[:2000]}\n[DEBUG] 原始输出结束 ↑")

            classifications = parse_classification_result(result_text, sub_names)
            for idx, name in zip(sub_indices, sub_names):
                l2, l3, top3 = classifications.get(name, ("其他", "其他", ""))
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
    """
    保存结果为两个 CSV 文件：
    1. 明细: output_xxx.csv
    2. 汇总: output_xxx_summary.csv

    返回 summary_csv_path
    """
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
    parser = argparse.ArgumentParser(description="APP分类工具（极光iAudience V8 三级分类体系）")
    parser.add_argument("--inputs", nargs="+", help="输入文件路径（json/csv），用空格分隔")
    parser.add_argument("--outputs", nargs="+", required=False, help="输出文件路径（数量需与inputs一致）")
    parser.add_argument("--model-name", default="ernie-5.0", help="千帆模型名")
    parser.add_argument("--batch-size", type=int, default=256, help="每轮提交的APP总数")
    parser.add_argument("--sub-batch-size", type=int, default=32, help="每条prompt包含的APP数（拆成多条并行推理）")
    parser.add_argument("--max-tokens", type=int, default=1024, help="每条prompt的最大生成token数")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=2, help="tensor parallel size")
    parser.add_argument("--limit", type=int, default=0, help="只处理前N条记录（0=全部），用于测试")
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
        model_path=args.model_name,
        batch_size=args.batch_size,
        sub_batch_size=args.sub_batch_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tp_size,
       )

        # 统一按：先 CSV，再 XLSX
        if out_path.lower().endswith(".xlsx"):
            detail_csv_path, _ = derive_csv_paths_from_xlsx(out_path)
            summary_csv_path = save_results_to_csv(results, detail_csv_path)
            csvs_to_xlsx(detail_csv_path, summary_csv_path, out_path)
            print(f"最终输出文件：{detail_csv_path}")
            print(f"最终输出文件：{summary_csv_path}")
            print(f"最终输出文件：{out_path}")
        elif out_path.lower().endswith(".csv"):
            # 如果用户强行指定 csv，则按该 csv 为明细，再额外生成 summary csv
            summary_csv_path = save_results_to_csv(results, out_path)
            print(f"最终输出文件：{out_path}")
            print(f"最终输出文件：{summary_csv_path}")
        else:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=4)
            print(f"结果已写入：{out_path} | 条数={len(results)}")


if __name__ == "__main__":
    main()