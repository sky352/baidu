#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
百家号作者行业分类器 - 从 bjh/ 目录读取作者主页数据 + Qwen3.5 推理

功能：
1. 从 bjh/ 目录下的 JSON 文件解析作者信息（百度主页抓取数据）
2. 可选加载标题缓存（由 bjh_title_crawler.py 生成）
3. 使用 Qwen3.5 模型（vLLM 离线批量推理）进行行业分类标签打标

使用示例：
CUDA_VISIBLE_DEVICES=2,3 python3 bjh_industry_infer_qwen35.py \
  --bjh-dir bjh \
  --titles-cache bjh_titles_cache.json bjh_dir_titles_cache.json \
  --output bjh_result_from_dir.json \
  --model-path /ssd3/qianxiyu/models/Qwen3.5-35B-A3B \
  --tp-size 2 \
  --debug-first 50 \
  --debug-out qwen35_debug_dir.jsonl
"""

import json
import os
import re
import time
import atexit
from typing import List, Dict, Any, Optional, Tuple
import argparse


# ============ 配置 ============
MODEL_PATH = "/ssd3/qianxiyu/models/Qwen3.5-35B-A3B"
OFFLINE_BATCH_SIZE = 256
TP_SIZE = 2

TARGET_INDUSTRIES = [
    "股票",
    "K12教育",
    "汽车",
    "保险",
    "养生",
    "视频剪辑课程",
    "成人教育"
]

# ============ 标题清洗 ============
TITLE_NOISE_PATTERNS = [
    r"#\S+",
    r"[\[\(（【].{0,12}(合集|直播|回放|链接|置顶|评论|关注|转发|点赞|收藏|上集|下集).{0,12}[\]\)）】]",
    r"(点击|戳|关注|转发|点赞|收藏|评论|私信|扫码).{0,12}",
]


def clean_title(t: str) -> str:
    if not t:
        return ""
    t = t.strip()
    t = re.sub(r"\s+", " ", t)
    for p in TITLE_NOISE_PATTERNS:
        t = re.sub(p, "", t, flags=re.IGNORECASE)
    t = re.sub(r"[|｜•·]+", " ", t).strip()
    if len(t) < 4:
        return ""
    if len(t) > 80:
        t = t[:80]
    return t.strip()


def clean_titles(titles: List[str], max_keep: int = 10) -> List[str]:
    seen = set()
    out = []
    for t in titles or []:
        ct = clean_title(t)
        if not ct:
            continue
        if ct in seen:
            continue
        seen.add(ct)
        out.append(ct)
        if len(out) >= max_keep:
            break
    return out


# ============ JSON 解析容错 ============
def _strip_code_fences(s: str) -> str:
    if not s:
        return ""
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _extract_json_object(s: str) -> Optional[str]:
    """从可能包含 Thinking Process 的输出中提取第一段有效 JSON 对象"""
    if not s:
        return None
    s = _strip_code_fences(s)
    # 如果模型输出了 Thinking Process，先尝试找 ```json 包裹的 JSON
    json_block = re.search(r'```json\s*(\{.*?\})\s*```', s, re.DOTALL)
    if json_block:
        return json_block.group(1)
    # 用大括号匹配，收集所有完整的 JSON 对象
    candidates = []
    brace = 0
    start = -1
    for i, ch in enumerate(s):
        if ch == "{":
            if brace == 0:
                start = i
            brace += 1
        elif ch == "}":
            if brace > 0:
                brace -= 1
                if brace == 0 and start >= 0:
                    candidates.append(s[start:i + 1])
                    start = -1
    # 优先返回包含 matched_industries 的对象（跳过 thinking 中的其他 JSON）
    for c in candidates:
        if "matched_industries" in c:
            return c
    # 没有的话返回第一个
    if candidates:
        return candidates[0]
    # 最后尝试：如果有 { 但被 max_tokens 截断，尝试补全
    idx = s.find("{")
    if idx >= 0:
        fragment = s[idx:].rstrip()
        if not fragment.endswith("}"):
            fragment += ']}}'
        return fragment
    return None
    s = _strip_code_fences(s)
    # 如果模型输出了 Thinking Process，跳过到第一个 { 开始提取
    # 先尝试找 "```json" 包裹的 JSON
    json_block = re.search(r'```json\s*(\{.*?\})\s*```', s, re.DOTALL)
    if json_block:
        return json_block.group(1)
    # 否则用大括号匹配
    brace = 0
    start = -1
    for i, ch in enumerate(s):
        if ch == "{":
            if brace == 0:
                start = i
            brace += 1
        elif ch == "}":
            if brace > 0:
                brace -= 1
                if brace == 0 and start >= 0:
                    candidate = s[start:i + 1]
                    # 验证提取到的是否包含关键字段
                    if "matched_industries" in candidate or "author_name" in candidate:
                        return candidate
                    # 如果不包含关键字段，可能是 thinking 中的 JSON 片段，继续找
                    # 但如果没找到更好的，就用这个
                    if start == -1:  # 不会执行到这，保留逻辑
                        return candidate
                    # 记住第一个完整对象作为备选
                    first_candidate = candidate if 'first_candidate' not in dir() else first_candidate
                    start = -1  # 重置，继续搜索
    # 如果有备选就返回
    if 'first_candidate' in dir():
        return first_candidate
    # 最后尝试：如果有不完整的（被 max_tokens 截断），尝试补全
    idx = s.find("{")
    if idx >= 0:
        fragment = s[idx:]
        # 尝试补全截断的 JSON
        fragment = fragment.rstrip()
        if not fragment.endswith("}"):
            fragment += ']}}'
        return fragment
    return None


def _json_soft_fix(s: str) -> str:
    s = s.replace("\u201c", "\"").replace("\u201d", "\"").replace("\u2018", "'").replace("\u2019", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def parse_classification_result(raw_output: str) -> Dict[str, Any]:
    if not raw_output:
        return {"author_name": "", "matched_industries": []}

    json_str = _extract_json_object(raw_output)
    if not json_str:
        return {"author_name": "", "matched_industries": []}

    json_str = _json_soft_fix(json_str)

    try:
        result = json.loads(json_str)
    except Exception:
        return {"author_name": "", "matched_industries": []}

    inds = result.get("matched_industries", [])
    if isinstance(inds, list) and inds:
        if isinstance(inds[0], str):
            result["matched_industries"] = [{"industry": x, "confidence": "中", "reason": ""} for x in inds]
        elif isinstance(inds[0], dict):
            fixed = []
            for it in inds:
                if not isinstance(it, dict):
                    continue
                fixed.append({
                    "industry": it.get("industry", ""),
                    "confidence": it.get("confidence", "中"),
                    "reason": it.get("reason", "")
                })
            result["matched_industries"] = fixed
    else:
        result["matched_industries"] = []

    if "author_name" not in result:
        result["author_name"] = result.get("name", "")

    return result


# ============ 从 bjh/ 目录解析作者数据 ============
def parse_bjh_dir(bjh_dir: str) -> List[Dict[str, Any]]:
    """
    从 bjh/ 目录下的 JSON 文件解析作者信息，
    转换为与 bjh_infos.json 兼容的结构。
    """
    authors = []
    files = [f for f in os.listdir(bjh_dir) if f.endswith('.json')]
    print(f"[解析] 扫描到 {len(files)} 个 JSON 文件")

    for fname in files:
        fpath = os.path.join(bjh_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        user = data.get("user", {})
        if not user:
            continue

        # 解析 ext_info
        ext_info_raw = user.get("ext_info", "{}")
        try:
            ext_info = json.loads(ext_info_raw) if isinstance(ext_info_raw, str) else (ext_info_raw or {})
        except Exception:
            ext_info = {}

        # 解析 bjh_basic
        bjh_basic_raw = user.get("bjh_basic", "{}")
        try:
            bjh_basic = json.loads(bjh_basic_raw) if isinstance(bjh_basic_raw, str) else (bjh_basic_raw or {})
        except Exception:
            bjh_basic = {}

        # 提取关键字段，构建与 bjh_infos.json 兼容的记录
        nickname = user.get("nickname") or user.get("display_name") or ""
        third_id = user.get("third_id") or user.get("bjh_id") or ""
        domain = ext_info.get("complex_all_domain_sum_v4") or user.get("domain") or ""
        fans_num = user.get("fans_num") or "0"
        content_num = user.get("content_num") or "0"
        sign = user.get("sign") or ""
        v_sign = bjh_basic.get("v_sign") or ""  # 认证标签，如"优质汽车领域创作者"
        auth_describe = user.get("auth_describe") or ""  # 认证描述

        source_bid = fname.replace(".json", "")
        author_record = {
            "name": nickname,
            "bid": third_id,
            "source_bid": source_bid,
            "complexAllDomainSumV4": domain,
            "megTrade1Name": "",  # bjh 主页数据中没有此字段
            "fansNum": str(fans_num),
            "nidCount": int(content_num) if str(content_num).isdigit() else 0,
            "sign": sign,
            "v_sign": v_sign,
            "auth_describe": auth_describe,
            "source_file": fname,
        }
        authors.append(author_record)

    print(f"[解析] 成功解析 {len(authors)} 个作者记录")
    return authors


# ============ domain 直判规则 ============
EDU_DOMAIN_BLOCK_KWS = [
    "教育", "学校", "k12", "小学", "初中", "高中", "中考", "高考", "升学", "中小学", "课外辅导", "学生辅导"
]


def _is_edu_domain(domain: str) -> bool:
    d = (domain or "").lower()
    return any(k.lower() in d for k in EDU_DOMAIN_BLOCK_KWS)


def domain_hard_map(domain: str) -> Optional[str]:
    d = (domain or "").lower()
    if not d:
        return None

    if _is_edu_domain(d):
        return None

    if any(x in d for x in ["健康养生", "养生", "中医", "保健", "健康"]):
        return "养生"
    if "汽车" in d:
        return "汽车"
    if any(x in d for x in ["股票", "证券", "基金"]):
        return "股票"
    if any(x in d for x in ["保险", "社保", "理赔"]):
        return "保险"
    if any(x in d for x in ["剪辑", "剪映", "视频制作", "视频教程", "pr教程", "premiere", "ae教程", "短视频教学"]):
        return "视频剪辑课程"
    if any(x in d for x in ["朗诵", "口才", "配音", "声音", "播音", "主持", "演讲", "成人培训", "职业培训", "技能培训"]):
        return "成人教育"

    return None


# ============ 候选行业规则 ============
def _score_from_keywords(text: str, kws: List[str]) -> int:
    if not text:
        return 0
    s = 0
    for kw in kws:
        if kw in text:
            s += 1
    return s


def rule_candidates_title_first(author: Dict[str, Any], titles: List[str]) -> List[Dict[str, Any]]:
    titles = clean_titles(titles or [], max_keep=15)
    title_text = " ".join(titles).lower()

    domain = (author.get("complexAllDomainSumV4") or "").lower()

    # 将 sign/v_sign/auth_describe 也纳入辅助文本
    sign = (author.get("sign") or "").lower()
    v_sign = (author.get("v_sign") or "").lower()
    auth_describe = (author.get("auth_describe") or "").lower()
    aux_text = f"{sign} {v_sign} {auth_describe}".strip()

    RULES = {
        "股票": {
            "title_kws": ['股票','股市','基金','理财','投资','证券','a股','港股','美股','财报','研报','行情','复盘','龙虎榜'],
            "domain_kws": ['股票','证券','基金','金融','财经'],
        },
        "K12教育": {
            "title_kws": ['小学','初中','高中','中考','高考','期中','期末','语文','数学','英语','作文','奥数','课堂','作业','辅导','提分','试卷'],
            "domain_kws": ['教育','k12','中小学','学校','升学','辅导'],
        },
        "汽车": {
            "title_kws": ['买车','选车','落地价','配置','试驾','二手车','新车','车型','对比','测评','评测','推荐','避坑','保养','油耗','续航','充电'],
            "domain_kws": ['汽车','车','新能源'],
        },
        "保险": {
            "title_kws": ['保险','保单','理赔','社保','医保','重疾','寿险','年金','投保','拒赔','续保','保障'],
            "domain_kws": ['保险','社保','理赔'],
        },
        "养生": {
            "title_kws": ['养生','中医','食疗','调理','穴位','滋补','中药','体质','三高','控糖','睡眠','脾胃','湿气','肝火','气血','减脂','康复'],
            "domain_kws": ['养生','健康','中医','保健'],
        },
        "视频剪辑课程": {
            "title_kws": ['剪辑','剪映','pr','premiere','ae','调色','特效','转场','字幕'],
            "domain_kws": ['剪辑','视频制作','视频教程'],
        },
        "成人教育": {
            "title_kws": ['朗诵','口才','配音','声音课','演讲','主持','播音'],
            "domain_kws": ['口才','配音','播音','主持','朗诵','成人培训','职业培训'],
        },
    }

    cands = []
    for ind, cfg in RULES.items():
        title_hit = _score_from_keywords(title_text, cfg["title_kws"]) >= 1
        domain_hit = _score_from_keywords(domain, cfg["domain_kws"]) >= 1
        # aux_text 同时匹配 title_kws 和 domain_kws（认证信息可能用域名级词汇如"汽车领域创作者"）
        aux_hit = (_score_from_keywords(aux_text, cfg["title_kws"]) >= 1 or
                   _score_from_keywords(aux_text, cfg["domain_kws"]) >= 1)

        if domain_hit and (title_hit or aux_hit):
            trigger_source = "domain+title"
            priority = 1
        elif domain_hit:
            trigger_source = "domain"
            priority = 2
        elif title_hit:
            trigger_source = "title"
            priority = 3
        elif aux_hit:
            trigger_source = "sign/auth"
            priority = 4
        else:
            continue

        cands.append({
            "industry": ind,
            "trigger_source": trigger_source,
            "priority": priority,
        })

    cands.sort(key=lambda x: x["priority"])
    return cands[:3]


# ============ Prompt 构建 ============
def build_classification_prompt(author: Dict[str, Any], video_titles: List[str] = None) -> str:
    name = author.get("name", "未知")
    domain = author.get("complexAllDomainSumV4", "")
    trade = author.get("megTrade1Name", "")

    titles = clean_titles(video_titles or [], max_keep=10)
    cands = rule_candidates_title_first(author, titles)

    sign = author.get("sign", "")
    v_sign = author.get("v_sign", "")
    auth_describe = author.get("auth_describe", "")

    info_parts = []
    if domain:
        info_parts.append(f"【主要依据】领域标签：{domain}")
    info_parts.append(f"【重要参考】作者名称：{name}")
    if v_sign:
        info_parts.append(f"【重要参考】认证标签：{v_sign}")
    if auth_describe and auth_describe != v_sign:
        info_parts.append(f"【重要参考】认证描述：{auth_describe}")
    if sign:
        info_parts.append(f"【辅助参考】作者签名：{sign}")
    if titles:
        info_parts.append(f"【重要参考】内容标题：{'; '.join(titles[:6])}")
    if trade:
        info_parts.append(f"【辅助参考】行业标签：{trade}")

    if cands:
        cand_str = "; ".join([f"{x['industry']}(来源:{x['trigger_source']})" for x in cands])
        info_parts.append(f"【候选行业】{cand_str}")

    author_info = "\n".join(info_parts)

    prompt = f"""你是一个内容行业分类专家。请根据作者信息判断其"核心创作方向"涉及哪些目标行业。
【重要判断原则】
1. 领域标签（domain）是主要依据，如果明确命中目标行业，置信度为"高"。

2. 内容标题是辅助参考：
   - 标题能直接反映作者的创作方向和内容主题
   - 多个标题呈现一致的行业方向时，可作为判断的重要依据
   - 标题与领域标签一致时，增强判断置信度

3. 行业标签作为辅助参考。

4. 综合类作者谨慎判断：对于新闻媒体、综合资讯类作者，如果没有明确的垂直领域标签和一致的内容标题，不要轻易归类。

5. 如果给出了【候选行业】，这是预筛选的可能方向，需要结合实际信息核验：
   - 若领域标签和标题都支持该候选，可以选择
   - 若证据不足或明显不符，允许不选择候选，也允许输出 []
   - 不要为了凑结果强行选择候选

6. matched_industries 只能从目标行业列表中选择（不要输出其它行业）。

【目标行业列表】
1. 股票：股票投资、股市分析、基金理财等（需要长期金融方向）
2. K12教育：中小学教育、升学考试、学科学习等
3. 汽车：买车/选车、新车二手车等，数码与汽车不相关，自行车这类只要不是汽车的与汽车也无关
4. 保险：保险产品、理赔、社保/商保知识等，保险柜与保险无关
5. 养生：健康养生、中医调理、食疗保健、慢病管理、常见病日常调护、穴位/中药调理等；医生进行健康调护/中医类科普也属于养生
6. 视频剪辑课程：剪辑软件教程、短视频制作教学、课程培训
7. 成人教育：声音课、朗诵、口才、配音等成人技能培训课程

【作者信息】
{author_info}

【输出要求】
只输出严格JSON（不要markdown/解释），格式如下：
{{
  "author_name": "{name}",
  "matched_industries": [
    {{"industry": "行业名称", "confidence": "高/中/低", "reason": "理由"}}
  ]
}}

置信度：
- 高：领域标签明确命中该行业
- 中：标题/内容明显相关，但领域标签不够明确，注意就算标题强相关也是中等置信度
- 低：只有少量标题弱相关

如果与7个行业都不相关，matched_industries 输出 []。"""
    return prompt


# ============ 离线批量推理 ============
_offline_llm = None
_offline_tokenizer = None


def cleanup_offline_llm():
    global _offline_llm, _offline_tokenizer
    if _offline_llm is None:
        return
    try:
        del _offline_llm
        _offline_llm = None
        _offline_tokenizer = None

        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
        print("[清理] vLLM 资源已释放")
    except Exception as e:
        print(f"[清理] 释放资源时出错: {e}")


atexit.register(cleanup_offline_llm)


def init_offline_llm(model_path: str, tp_size: int):
    global _offline_llm, _offline_tokenizer
    if _offline_llm is not None:
        return _offline_llm

    print(f"[模型加载] 开始加载模型: {model_path}")
    print(f"[模型加载] 张量并行: {tp_size} GPU")

    from transformers import AutoTokenizer
    _offline_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    from vllm import LLM
    _offline_llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=tp_size,
        max_model_len=8192,
    )
    print("[模型加载] 完成")
    return _offline_llm


def _safe_jsonl_append(path: str, obj: Dict[str, Any]):
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _why_empty(parsed: Dict[str, Any], filtered: List[Dict[str, Any]], raw_text: str) -> str:
    if filtered:
        return ""
    if not raw_text:
        return "raw_text为空（模型无输出或被截断）"
    json_str = _extract_json_object(raw_text)
    if not json_str:
        return "未提取到JSON对象（模型未按JSON输出/前缀噪声导致提取失败）"
    try:
        _ = json.loads(_json_soft_fix(json_str))
    except Exception:
        return "提取到JSON但json.loads失败（格式不严格/引号等问题）"
    if parsed.get("matched_industries") == []:
        return "模型输出 matched_industries 为空（可能过度保守）"
    if parsed.get("matched_industries"):
        return "模型输出了行业，但 industry 不在 TARGET_INDUSTRIES（被过滤掉）"
    return "未知原因（请查看raw_text与parsed）"


def classify_offline_batch(
    authors: List[Dict[str, Any]],
    video_titles_map: Dict[str, List[str]] = None,
    model_path: str = MODEL_PATH,
    tp_size: int = TP_SIZE,
    debug_first: int = 0,
    debug_out: str = "llm_debug.jsonl",
    debug_print_prompt_prefix: int = 0,
) -> List[Dict[str, Any]]:
    from vllm import SamplingParams

    llm = init_offline_llm(model_path, tp_size)
    global _offline_tokenizer

    results: List[Optional[Dict[str, Any]]] = [None] * len(authors)
    llm_inputs: List[Tuple[int, Dict[str, Any], List[str], str, List[Dict[str, Any]]]] = []

    # 1) domain 直判
    for idx, author in enumerate(authors):
        bid = author.get("bid", "")
        titles = video_titles_map.get(bid, []) if video_titles_map else []
        if not titles and video_titles_map:
            titles = video_titles_map.get(author.get("source_bid", ""), [])
        titles = clean_titles(titles, max_keep=15)

        mapped = domain_hard_map(author.get("complexAllDomainSumV4", ""))
        if mapped:
            results[idx] = {
                "bid": bid,
                "name": author.get("name", ""),
                "domain": author.get("complexAllDomainSumV4", ""),
                "trade": author.get("megTrade1Name", ""),
                "sign": author.get("sign", ""),
                "v_sign": author.get("v_sign", ""),
                "auth_describe": author.get("auth_describe", ""),
                "matched_industries": [{
                    "industry": mapped,
                    "confidence": "高",
                    "reason": "领域标签明确命中目标行业（domain_hard_map 直判）"
                }],
                "video_titles": titles,
            }
            continue

        cands = rule_candidates_title_first(author, titles)
        prompt = build_classification_prompt(author, titles if titles else None)
        llm_inputs.append((idx, author, titles, prompt, cands))

    # 2) 剩余样本走 LLM
    if llm_inputs:
        prompts = []
        indices = []
        debugs_meta = []

        system_msg = (
            "你是一个内容行业分类专家。"
            "你必须只输出严格JSON，且输出必须以 { 开头，以 } 结尾。"
            "不要输出 Thinking Process/Analysis/解释/多余文本。"
            "必须包含键 author_name 与 matched_industries。"
            "matched_industries 只能从：股票、K12教育、汽车、保险、养生、视频剪辑课程、成人教育 中选择。"
            "如果证据不足，matched_industries 输出 []。不要为了凑结果硬选。"
        )

        for idx, author, titles, prompt, cands in llm_inputs:
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ]
            # 关键：enable_thinking=False 必须作为关键字参数直接传递给 apply_chat_template
            # 不能放在 chat_template_kwargs 里，否则 Jinja2 模板中的
            # "enable_thinking is defined" 判断收不到这个变量，thinking 不会被关闭
            # 正确传参后模板会生成 <think>\n\n</think>\n\n 预填充，跳过 thinking 阶段
            full_prompt = _offline_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(full_prompt)
            indices.append(idx)
            debugs_meta.append({
                "bid": author.get("bid", ""),
                "name": author.get("name", ""),
                "domain": author.get("complexAllDomainSumV4", ""),
                "trade": author.get("megTrade1Name", ""),
                "titles": titles[:10],
                "candidates": cands,
                "full_prompt_prefix": full_prompt[:400],
            })

        if debug_print_prompt_prefix and prompts:
            print("\n[DEBUG] prompt 前缀示例（第1条）:")
            print(prompts[0][:400])
            print("------\n")

        sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=300,
            stop=["<|im_end|>", "</s>"],
            skip_special_tokens=True,
        )

        print(f"[批量推理] 需要LLM处理 {len(prompts)}/{len(authors)} 条记录...")
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()
        qps = len(prompts) / (t1 - t0) if (t1 - t0) > 0 else 0
        print(f"[批量推理] LLM部分完成，耗时: {t1 - t0:.2f}s, QPS: {qps:.2f}")

        debug_budget = max(0, int(debug_first))

        for rank, (out, idx) in enumerate(zip(outputs, indices)):
            raw_text = out.outputs[0].text
            parsed = parse_classification_result(raw_text)

            filtered = []
            for it in parsed.get("matched_industries", []):
                if isinstance(it, dict) and it.get("industry") in TARGET_INDUSTRIES:
                    filtered.append({
                        "industry": it.get("industry"),
                        "confidence": it.get("confidence", "中"),
                        "reason": it.get("reason", ""),
                    })

            author = authors[idx]
            bid = author.get("bid", "")
            titles = video_titles_map.get(bid, []) if video_titles_map else []
            if not titles and video_titles_map:
                titles = video_titles_map.get(author.get("source_bid", ""), [])
            titles = clean_titles(titles, max_keep=15)

            results[idx] = {
                "bid": bid,
                "name": author.get("name", ""),
                "domain": author.get("complexAllDomainSumV4", ""),
                "trade": author.get("megTrade1Name", ""),
                "sign": author.get("sign", ""),
                "v_sign": author.get("v_sign", ""),
                "auth_describe": author.get("auth_describe", ""),
                "matched_industries": filtered,
                "video_titles": titles,
            }

            if debug_budget > 0 and rank < debug_budget:
                meta = debugs_meta[rank]
                dbg = {
                    **meta,
                    "raw_text": raw_text,
                    "parsed": parsed,
                    "filtered": filtered,
                    "why_empty": _why_empty(parsed, filtered, raw_text),
                }
                _safe_jsonl_append(debug_out, dbg)

    return [r for r in results if r is not None]


# ============ 标题缓存加载 ============
def load_titles_cache(file_path: str) -> Dict[str, List[str]]:
    titles_map = {}
    with open(file_path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        if first_char == '{':
            # JSONL：每行 {"bid":..., "titles":[...]}
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    titles_map[record["bid"]] = record.get("titles", [])
        elif first_char == '[':
            data = json.load(f)
            if isinstance(data, dict):
                titles_map = data
            elif isinstance(data, list):
                for record in data:
                    if isinstance(record, dict) and "bid" in record:
                        titles_map[record["bid"]] = record.get("titles", [])
        else:
            try:
                f.seek(0)
                titles_map = json.load(f)
            except Exception:
                f.seek(0)
                for line in f:
                    line = line.strip()
                    if line:
                        record = json.loads(line)
                        titles_map[record["bid"]] = record.get("titles", [])

    return titles_map


# ============ 统计 ============
def print_statistics(all_results: List[Dict[str, Any]]):
    print("\n========== 分类统计 ==========")
    industry_counts = {ind: 0 for ind in TARGET_INDUSTRIES}
    confidence_counts = {ind: {"高": 0, "中": 0, "低": 0} for ind in TARGET_INDUSTRIES}
    matched_count = 0
    direct_judge_count = 0
    llm_judge_count = 0
    industry_judge_method = {ind: {"直接判别": 0, "大模型判断": 0} for ind in TARGET_INDUSTRIES}

    for r in all_results:
        industries = r.get("matched_industries", [])
        if industries:
            matched_count += 1

            is_direct_judge = False
            for item in industries:
                if isinstance(item, dict):
                    reason = item.get("reason", "")
                    if "domain_hard_map 直判" in reason or "领域标签明确命中目标行业" in reason:
                        is_direct_judge = True
                        break

            if is_direct_judge:
                direct_judge_count += 1
            else:
                llm_judge_count += 1

            for item in industries:
                if isinstance(item, dict):
                    ind = item.get("industry", "")
                    conf = item.get("confidence", "中")
                    reason = item.get("reason", "")

                    if conf not in ["高", "中", "低"]:
                        conf = "中"
                    if ind in industry_counts:
                        industry_counts[ind] += 1
                        confidence_counts[ind][conf] += 1

                        if "domain_hard_map 直判" in reason or "领域标签明确命中目标行业" in reason:
                            industry_judge_method[ind]["直接判别"] += 1
                        else:
                            industry_judge_method[ind]["大模型判断"] += 1

    total = len(all_results)
    print(f"总记录数: {total}")
    print(f"匹配到目标行业的记录: {matched_count}")

    if total > 0:
        print(f"\n判别方式统计:")
        print(f"  直接判别（domain_hard_map）: {direct_judge_count} ({direct_judge_count/total*100:.2f}%)")
        print(f"  大模型判断（LLM）: {llm_judge_count} ({llm_judge_count/total*100:.2f}%)")
        print(f"  未匹配: {total - matched_count} ({(total-matched_count)/total*100:.2f}%)")

    print("\n各行业分布（含置信度与判别方式）:")
    for ind, count in sorted(industry_counts.items(), key=lambda x: -x[1]):
        conf = confidence_counts[ind]
        judge_method = industry_judge_method[ind]
        print(
            f"  {ind}: {count} (高:{conf['高']}, 中:{conf['中']}, 低:{conf['低']}) | "
            f"直接判别:{judge_method['直接判别']}, 大模型判断:{judge_method['大模型判断']}"
        )


# ============ 主流程 ============
def main():
    parser = argparse.ArgumentParser(
        description="百家号作者行业分类器 - 从 bjh/ 目录读取 + Qwen3.5 推理"
    )
    parser.add_argument("--bjh-dir", type=str, default="bjh",
                        help="bjh 作者主页 JSON 文件目录")
    parser.add_argument("--input", type=str, default="",
                        help="输入文件（bjh_infos.json 格式），若指定则优先使用，忽略 --bjh-dir")
    parser.add_argument("--titles-cache", type=str, nargs="+", default=[],
                        help="标题缓存文件，可指定多个（由 bjh_title_crawler.py 生成）")
    parser.add_argument("--output", type=str, default="bjh_result_from_dir.json",
                        help="输出文件")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH,
                        help="Qwen3.5 模型路径")
    parser.add_argument("--batch-size", type=int, default=OFFLINE_BATCH_SIZE,
                        help="批处理大小")
    parser.add_argument("--tp-size", type=int, default=2,
                        help="张量并行GPU数量")
    parser.add_argument("--limit", type=int, default=0,
                        help="限制处理数量，0=全部")
    parser.add_argument("--start", type=int, default=0,
                        help="起始位置")

    # 调试参数
    parser.add_argument("--debug-first", type=int, default=0,
                        help="调试：仅对前 N 条需要LLM的样本输出调试信息（0=关闭）")
    parser.add_argument("--debug-out", type=str, default="llm_debug.jsonl",
                        help="调试输出文件（JSONL）")
    parser.add_argument("--debug-print-prompt-prefix", type=int, default=0,
                        help="调试：是否在控制台打印 prompt 前缀（0/1）")

    args = parser.parse_args()

    # 加载作者数据
    if args.input:
        print(f"加载数据（bjh_infos.json 格式）: {args.input}")
        with open(args.input, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        print(f"从 bjh 目录解析作者数据: {args.bjh_dir}")
        data = parse_bjh_dir(args.bjh_dir)

    if args.limit > 0:
        data = data[args.start:args.start + args.limit]
    elif args.start > 0:
        data = data[args.start:]

    print(f"待处理记录数: {len(data)}")

    # 加载标题缓存（支持多个文件，后加载的有标题记录覆盖先加载的同 bid）
    video_titles_map: Dict[str, List[str]] = {}
    if args.titles_cache:
        for cache_file in args.titles_cache:
            print(f"加载标题缓存: {cache_file}")
            partial = load_titles_cache(cache_file)
            for bid, titles in partial.items():
                if titles or bid not in video_titles_map:
                    video_titles_map[bid] = titles
            has_titles = sum(1 for v in partial.values() if v)
            print(f"  -> {len(partial)} 条记录，有标题: {has_titles}")
        total_has = sum(1 for v in video_titles_map.values() if v)
        print(f"标题缓存合并后共 {len(video_titles_map)} 条记录，有标题: {total_has}")

    # 开启调试则清空文件
    if args.debug_first and args.debug_out:
        with open(args.debug_out, "w", encoding="utf-8") as f:
            f.write("")
        print(f"[DEBUG] 调试输出将写入: {args.debug_out}（已清空）")

    # 批量推理
    print("\n========== 开始批量 Qwen3.5 推理 ==========")
    all_results: List[Dict[str, Any]] = []

    for i in range(0, len(data), args.batch_size):
        batch = data[i:i + args.batch_size]
        batch_num = i // args.batch_size + 1
        total_batches = (len(data) + args.batch_size - 1) // args.batch_size
        print(f"\n[批次 {batch_num}/{total_batches}] 处理 {len(batch)} 条记录...")

        batch_results = classify_offline_batch(
            batch,
            video_titles_map if video_titles_map else None,
            model_path=args.model_path,
            tp_size=args.tp_size,
            debug_first=args.debug_first,
            debug_out=args.debug_out,
            debug_print_prompt_prefix=args.debug_print_prompt_prefix,
        )
        all_results.extend(batch_results)

        # 保存中间结果
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

        print(f"[进度] 已完成: {len(all_results)}/{len(data)}")

    cleanup_offline_llm()
    print_statistics(all_results)
    print(f"\n结果已保存到: {args.output}")
    if args.debug_first:
        print(f"[DEBUG] 你可以重点查看调试文件: {args.debug_out}")


if __name__ == "__main__":
    main()
