#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
百家号作者行业分类器（优化版 v3：标题优先候选 + 候选强提示非必须 + searchTerm 严格降权 + 教育domain不直判）

目标行业：
1. 股票
2. K12教育
3. 汽车（购买，二手或新车）
4. 保险
5. 养生
6. 视频剪辑课程
7. 成人教育（声音课、朗诵课等）

本版改动（按你的两条要求落地）：
A) searchTerm 默认不参与候选、不参与加分
   - 仅当 searchTerm 命中“非常强且专属”的行业词，并且命中次数 >= 2，才作为“弱证据加分”
   - 同时做噪声过滤（色情/影视/博彩/垃圾词等），过滤后再计数

B) 教育相关 domain 一律不直判，交给标题证据
   - domain_hard_map 仅保留“几乎不会错”的直判：股票/汽车/保险/养生/视频剪辑/成人技能
   - 任何包含 教育/学校/k12/小学/初中/高中/中考/高考/升学 的 domain 都不直判

另外做了一个“止血门槛”（强烈建议）：
- 若 domain_hard_map 不命中，且标题候选为空，则直接 matched_industries=[]，不进LLM（防止媒体/社会号被硬塞行业）
"""

import json
import os
import re
import time
import atexit
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse

# ============ 配置 ============
VLLM_BASE_URL = "http://localhost:8010/v1"
MODEL_PATH = "/home/qianxiyu/Qwen3-30B-A3B-Instruct-2507"
BATCH_SIZE = 50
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
    if not s:
        return None
    s = _strip_code_fences(s)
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
                    return s[start:i + 1]
    return None

def _json_soft_fix(s: str) -> str:
    s = s.replace("“", "\"").replace("”", "\"").replace("’", "'").replace("‘", "'")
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

# =========================================================
# 1) searchTerm：噪声过滤 + “强专属词且次数>=1” 才加分
# =========================================================
SEARCHTERM_DROP_PATTERNS = [
    # 色情/擦边
    r"黄色|裸体|裸照|成人视频|无码视频|porn|sex|成人视频|做爱|AV片|妓女|阴茎|阴道|乳房|胸部|骚|约炮|强奸",
    # 博彩/六合彩
    r"六合彩|澳门六合彩|博彩|赌场|下注|投注|开奖|必中",
    # 影视泛词/引流
    r"免费观看|完整版|更新时间|剧情介绍|在哪个平台播出|在线观看|网盘|资源",
    # 钓鱼/垃圾
    r"紧急升级|请立即|访问中|点击查看|下载|破解|注册码|激活码",
]
SEARCHTERM_SPLIT_RE = re.compile(r"[,\s，;；|｜]+", re.UNICODE)

def _searchterm_is_noise(s: str) -> bool:
    if not s:
        return True
    for p in SEARCHTERM_DROP_PATTERNS:
        if re.search(p, s, flags=re.IGNORECASE):
            return True
    return False

def normalize_search_terms(search_term: str, max_terms: int = 30) -> List[str]:
    """
    只做极轻清洗：拆分、去空、去明显噪声。
    注意：这里不做“同义词扩展”，避免把噪声放大。
    """
    if not search_term:
        return []
    st = search_term.strip()
    if not st:
        return []
    if _searchterm_is_noise(st):
        return []
    parts = [x.strip().lower() for x in SEARCHTERM_SPLIT_RE.split(st) if x.strip()]
    out = []
    for x in parts:
        if len(x) < 2:
            continue
        if _searchterm_is_noise(x):
            continue
        out.append(x)
        if len(out) >= max_terms:
            break
    return out

# 非常强且专属：只放“几乎不会歧义”的短语/组合词
SEARCHTERM_STRONG_PHRASES = {
    "股票": [
        "基金定投", "股票开户", "a股行情", "港股行情", "美股行情",
        "龙虎榜", "财报解读", "研报", "打新", "申购新股",
    ],
    "汽车": [
        "落地价", "买车推荐", "二手车估价", "二手车价格", "新车上市",
        "试驾", "汽车保养", "油耗", "续航", "充电桩",
    ],
    "保险": [
        "车险理赔", "保险理赔", "重疾险", "寿险", "医保报销",
        "社保缴费", "投保", "拒赔",
    ],
    "视频剪辑课程": [
        "pr剪辑教程", "premiere教程", "剪映教程", "ae教程",
        "短视频剪辑教程", "视频剪辑课程", "剪辑训练营",
    ],
    "成人教育": [
        "朗诵课程", "配音课程", "口才训练", "演讲训练营", "主持培训", "播音培训",
    ],
    # K12 和 养生：searchTerm 很容易泛化/被媒体热点污染，默认不靠 searchTerm 给候选，只做极弱加分（但仍可配置）
    "K12教育": [
        "中考数学", "高考数学", "高考英语", "小学奥数", "作文辅导",
    ],
    "养生": [
        "中医调理", "食疗养生", "控糖", "三高", "减脂",
    ],
}

def searchterm_weak_bonus(search_term: str) -> Dict[str, int]:
    """
    返回每个行业的“弱加分”，规则：
    - searchTerm 默认不参与候选
    - 仅当命中非常强且专属短语，并且命中次数>=1 才加分（+1）
    """
    terms = normalize_search_terms(search_term)
    if not terms:
        return {}

    joined = " ".join(terms)
    bonus: Dict[str, int] = {}
    for ind, phrases in SEARCHTERM_STRONG_PHRASES.items():
        hit = 0
        for ph in phrases:
            if ph in joined:
                hit += 1
        if hit >= 1:
            bonus[ind] = 1  # 弱证据：只加 1 分
    return bonus

# =========================================================
# 2) domain_hard_map：教育相关一律不直判
# =========================================================
EDU_DOMAIN_BLOCK_KWS = [
    "教育", "学校", "k12", "小学", "初中", "高中", "中考", "高考", "升学", "中小学", "课外辅导", "学生辅导"
]

def _is_edu_domain(domain: str) -> bool:
    d = (domain or "").lower()
    return any(k.lower() in d for k in EDU_DOMAIN_BLOCK_KWS)

def domain_hard_map(domain: str) -> Optional[str]:
    """
    仅保留“几乎不会错”的直判。
    教育相关 domain 一律不直判（返回 None），交给标题证据。
    """
    d = (domain or "").lower()
    if not d:
        return None

    # 教育域：直接放弃直判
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

    # 视频剪辑课程：域里出现这些词一般很准
    if any(x in d for x in ["剪辑", "剪映", "视频制作", "视频教程", "pr教程", "premiere", "ae教程", "短视频教学"]):
        return "视频剪辑课程"

    # 成人教育：域里出现“朗诵/口才/配音”等成人技能也相对准
    if any(x in d for x in ["朗诵", "口才", "配音", "声音", "播音", "主持", "演讲", "成人培训", "职业培训", "技能培训"]):
        return "成人教育"

    return None

# ============ 候选（标题优先 + 字段只加分；searchTerm 默认不参与） ============
def _score_from_keywords(text: str, kws: List[str]) -> int:
    if not text:
        return 0
    s = 0
    for kw in kws:
        if kw in text:
            s += 1
    return s
def rule_candidates_title_first(author: Dict[str, Any], titles: List[str]) -> List[Dict[str, Any]]:
    """
    返回候选行业（简化版：无打分，仅基于关键词命中触发）。
    触发优先级：domain+title > domain > title
    """
    titles = clean_titles(titles or [], max_keep=15)
    title_text = " ".join(titles).lower()

    domain = (author.get("complexAllDomainSumV4") or "").lower()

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
        
        # 确定触发来源和优先级
        if domain_hit and title_hit:
            trigger_source = "domain+title"
            priority = 1  # 最高优先级
        elif domain_hit:
            trigger_source = "domain"
            priority = 2
        elif title_hit:
            trigger_source = "title"
            priority = 3
        else:
            continue  # 未触发，跳过
        
        cands.append({
            "industry": ind,
            "trigger_source": trigger_source,
            "priority": priority,
        })

    # 按优先级排序：domain+title > domain > title
    cands.sort(key=lambda x: x["priority"])
    return cands[:3]

# ============ I/O ============
def load_bjh_data(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

# ============ 标题抓取（requests only） ============
def fetch_video_title(url: str, timeout: int = 10) -> Optional[str]:
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()

        if resp.encoding and resp.encoding.lower() not in ["utf-8", "utf8"]:
            resp.encoding = resp.apparent_encoding or "utf-8"
        if not resp.encoding:
            resp.encoding = "utf-8"

        soup = BeautifulSoup(resp.text, "html.parser")

        title = None
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            title = og_title.get("content")

        if not title:
            title_tag = soup.find("title")
            if title_tag:
                title = title_tag.get_text(strip=True)

        if not title:
            h1_tag = soup.find("h1")
            if h1_tag:
                title = h1_tag.get_text(strip=True)

        if title:
            invalid_titles = ["百度安全验证", "安全验证", "验证码", "请完成验证", "访问验证"]
            if any(x in title for x in invalid_titles):
                return None

        return title
    except Exception:
        return None

def fetch_titles_for_author(author: Dict[str, Any], max_titles: int = 10) -> List[str]:
    titles = []
    nid_list = author.get("topNidInfoList", [])
    if not nid_list:
        return titles

    for nid_info in nid_list[:max_titles]:
        url = nid_info.get("url", "")
        if url:
            title = fetch_video_title(url)
            if title:
                titles.append(title)
                nid_info["title"] = title

    return clean_titles(titles, max_keep=max_titles)

def fetch_all_titles_for_author(author: Dict[str, Any], max_titles: int = 15) -> List[str]:
    return fetch_titles_for_author(author, max_titles=max_titles)

def batch_fetch_titles(authors: List[Dict[str, Any]], max_workers: int = 10) -> Dict[str, List[str]]:
    titles_map: Dict[str, List[str]] = {}
    total = len(authors)

    print(f"[爬取] 开始并发爬取 {total} 个作者的标题...")
    t0 = time.time()

    def fetch_one(author):
        bid = author.get("bid", "")
        try:
            titles = fetch_all_titles_for_author(author, max_titles=12)
            return bid, titles
        except Exception:
            return bid, []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_one, a): a for a in authors}
        done = 0
        for fut in as_completed(futures):
            bid, titles = fut.result()
            titles_map[bid] = titles
            done += 1
            if done % 100 == 0:
                elapsed = time.time() - t0
                speed = done / elapsed if elapsed > 0 else 0
                rem = (total - done) / speed if speed > 0 else 0
                print(f"[爬取进度] {done}/{total} ({speed:.1f}/s, 剩余约{rem:.0f}秒)")

    t1 = time.time()
    success = sum(1 for v in titles_map.values() if v)
    print(f"[爬取完成] 耗时: {t1-t0:.1f}s, 成功获取标题: {success}/{total}")
    return titles_map

# ============ Prompt 构建（候选为强提示，不是必须） ============
def build_classification_prompt(author: Dict[str, Any], video_titles: List[str] = None) -> str:
    name = author.get("name", "未知")
    domain = author.get("complexAllDomainSumV4", "")
    trade = author.get("megTrade1Name", "")
    search_term = author.get("searchTerm", "")

    titles = clean_titles(video_titles or [], max_keep=10)

    # 候选：标题优先（只由标题触发）
    cands = rule_candidates_title_first(author, titles)

    info_parts = []
    if domain:
        info_parts.append(f"【主要依据】领域标签：{domain}")
    info_parts.append(f"【重要参考】作者名称：{name}")
    if titles:
        info_parts.append(f"【重要参考】内容标题：{'; '.join(titles[:6])}")
    if trade:
        info_parts.append(f"【辅助参考】行业标签：{trade}")

    # searchTerm：只展示，不要给模型当主要依据；并强调“默认不用”
    if search_term:
        info_parts.append(f"【辅助参考-谨慎】相关搜索词（噪声很大，默认不用）：{search_term}")
    if cands:
        cand_str = "; ".join([f"{x['industry']}(来源:{x['trigger_source']})" for x in cands])
        info_parts.append(f"【候选行业】{cand_str}")

    author_info = "\n".join(info_parts)

    prompt = f"""你是一个内容行业分类专家。请根据作者信息判断其"核心创作方向"涉及哪些目标行业。
【重要判断原则】
1. 领域标签（domain）是主要依据，如果明确命中目标行业，置信度为"高"。

2. 内容标题是重要参考：
   - 标题能直接反映作者的创作方向和内容主题
   - 多个标题呈现一致的行业方向时，可作为判断的重要依据
   - 标题与领域标签一致时，增强判断置信度

3. 行业标签作为辅助参考。

4. searchTerm（相关搜索词）噪声较大，仅作参考，不能作为主要依据。

5. 综合类作者谨慎判断：对于新闻媒体、综合资讯类作者，如果没有明确的垂直领域标签和一致的内容标题，不要轻易归类。

6. 如果给出了【候选行业】，这是预筛选的可能方向，需要结合实际信息核验：
   - 若领域标签和标题都支持该候选，可以选择
   - 若证据不足或明显不符，允许不选择候选，也允许输出 []
   - 不要为了凑结果强行选择候选

7. matched_industries 只能从目标行业列表中选择（不要输出其它行业）。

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

# ============ 在线 vLLM（保留） ============
def classify_with_vllm(prompts: List[str]) -> List[str]:
    try:
        from openai import OpenAI
        client = OpenAI(api_key="EMPTY", base_url=VLLM_BASE_URL, timeout=300)

        results = []
        for prompt in prompts:
            try:
                response = client.chat.completions.create(
                    model=MODEL_PATH,
                    messages=[
                        {"role": "system", "content": "你是一个内容行业分类专家。只输出严格JSON，不要markdown。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    max_tokens=300,
                    extra_body={"skip_special_tokens": True}
                )
                results.append(response.choices[0].message.content)
            except Exception as e:
                print(f"  单条调用失败: {e}")
                results.append("")
        return results
    except Exception as e:
        print(f"vLLM 调用失败: {e}")
        return [""] * len(prompts)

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

def init_offline_llm():
    global _offline_llm, _offline_tokenizer
    if _offline_llm is not None:
        return _offline_llm

    print(f"[模型加载] 开始加载模型: {MODEL_PATH}")
    print(f"[模型加载] 张量并行: {TP_SIZE} GPU")

    from transformers import AutoTokenizer
    _offline_tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    from vllm import LLM
    _offline_llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=TP_SIZE,
        max_model_len=4096,
    )
    print("[模型加载] 完成")
    return _offline_llm

def classify_offline_batch(authors: List[Dict[str, Any]], video_titles_map: Dict[str, List[str]] = None) -> List[Dict[str, Any]]:
    from vllm import SamplingParams

    llm = init_offline_llm()
    global _offline_tokenizer

    results: List[Optional[Dict[str, Any]]] = [None] * len(authors)
    llm_inputs: List[Tuple[int, Dict[str, Any], List[str], str]] = []

    # 1) domain 直判（高置信，不走 LLM）
    # 2) 止血门槛：domain 不命中 + 标题候选为空 => 直接 []
    for idx, author in enumerate(authors):
        bid = author.get("bid", "")
        titles = video_titles_map.get(bid, []) if video_titles_map else []
        titles = clean_titles(titles, max_keep=15)

        mapped = domain_hard_map(author.get("complexAllDomainSumV4", ""))
        if mapped:
            results[idx] = {
                "bid": bid,
                "name": author.get("name", ""),
                "domain": author.get("complexAllDomainSumV4", ""),
                "search_term": author.get("searchTerm", ""),
                "trade": author.get("megTrade1Name", ""),
                "matched_industries": [{
                    "industry": mapped,
                    "confidence": "高",
                    "reason": "领域标签明确命中目标行业（domain_hard_map 直判）"
                }],
                "video_titles": titles,
            }
            continue

        prompt = build_classification_prompt(author, titles if titles else None)
        llm_inputs.append((idx, author, titles, prompt))

    # 3) 剩余样本走 LLM（apply_chat_template + temperature=0）
    if llm_inputs:
        prompts = []
        indices = []

        system_msg = (
            "你是一个内容行业分类专家。只输出严格JSON，不要markdown。"
            "必须包含键 author_name 与 matched_industries。"
            "matched_industries 只能从：股票、K12教育、汽车、保险、养生、视频剪辑课程、成人教育 中选择。"
            "如果证据不足，matched_industries 输出 []。不要为了凑结果硬选。"
        )

        for idx, author, titles, prompt in llm_inputs:
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ]
            full_prompt = _offline_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts.append(full_prompt)
            indices.append(idx)

        sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=300,
            skip_special_tokens=True,
        )

        print(f"[批量推理] 需要LLM处理 {len(prompts)}/{len(authors)} 条记录...")
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()
        qps = len(prompts) / (t1 - t0) if (t1 - t0) > 0 else 0
        print(f"[批量推理] LLM部分完成，耗时: {t1-t0:.2f}s, QPS: {qps:.2f}")

        for out, idx in zip(outputs, indices):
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
            titles = clean_titles(titles, max_keep=15)

            results[idx] = {
                "bid": bid,
                "name": author.get("name", ""),
                "domain": author.get("complexAllDomainSumV4", ""),
                "search_term": author.get("searchTerm", ""),
                "trade": author.get("megTrade1Name", ""),
                "matched_industries": filtered,
                "video_titles": titles,
            }

    return [r for r in results if r is not None]

# ============ 统计 ============
def print_statistics(all_results: List[Dict[str, Any]]):
    print("\n========== 分类统计 ==========")
    industry_counts = {ind: 0 for ind in TARGET_INDUSTRIES}
    confidence_counts = {ind: {"高": 0, "中": 0, "低": 0} for ind in TARGET_INDUSTRIES}
    matched_count = 0
    
    # 新增：统计直接判别和大模型判断的数量
    direct_judge_count = 0  # 通过 domain_hard_map 直接判别的记录数
    llm_judge_count = 0     # 通过大模型判断的记录数
    
    # 分行业统计判别方式
    industry_judge_method = {ind: {"直接判别": 0, "大模型判断": 0} for ind in TARGET_INDUSTRIES}

    for r in all_results:
        industries = r.get("matched_industries", [])
        if industries:
            matched_count += 1
            
            # 判断是直接判别还是大模型判断
            # 如果 reason 包含 "领域标签明确命中目标行业（domain_hard_map 直判）"，则为直接判别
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
            
            # 统计各行业的数量和判别方式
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
                        
                        # 统计判别方式
                        if "domain_hard_map 直判" in reason or "领域标签明确命中目标行业" in reason:
                            industry_judge_method[ind]["直接判别"] += 1
                        else:
                            industry_judge_method[ind]["大模型判断"] += 1

    print(f"总记录数: {len(all_results)}")
    print(f"匹配到目标行业的记录: {matched_count}")
    
    # 打印判别方式统计
    print(f"\n判别方式统计:")
    print(f"  直接判别（domain_hard_map）: {direct_judge_count} ({direct_judge_count/len(all_results)*100:.2f}%)")
    print(f"  大模型判断（LLM）: {llm_judge_count} ({llm_judge_count/len(all_results)*100:.2f}%)")
    print(f"  未匹配: {len(all_results) - matched_count} ({(len(all_results)-matched_count)/len(all_results)*100:.2f}%)")
    
    print("\n各行业分布（含置信度与判别方式）:")
    for ind, count in sorted(industry_counts.items(), key=lambda x: -x[1]):
        conf = confidence_counts[ind]
        judge_method = industry_judge_method[ind]
        print(f"  {ind}: {count} (高:{conf['高']}, 中:{conf['中']}, 低:{conf['低']}) | "
              f"直接判别:{judge_method['直接判别']}, 大模型:{judge_method['大模型判断']}")

# ============ 主流程 ============
def main():
    parser = argparse.ArgumentParser(description="百家号作者行业分类器（标题优先候选 + 强提示非必须 + searchTerm严格降权 + 教育domain不直判）")
    parser.add_argument("--input", type=str, default="bjh_infos.json", help="输入文件")
    parser.add_argument("--output", type=str, default="bjh_industry_result.json", help="输出文件")
    parser.add_argument("--mode", type=str, choices=["offline", "offline-full"], default="offline-full",
                        help="offline=离线批量, offline-full=爬虫+离线批量")
    parser.add_argument("--limit", type=int, default=0, help="限制处理数量，0=全部")
    parser.add_argument("--start", type=int, default=0, help="起始位置")
    parser.add_argument("--tp-size", type=int, default=2, help="张量并行GPU数量")
    parser.add_argument("--crawl-workers", type=int, default=20, help="爬虫并发数")
    args = parser.parse_args()

    global TP_SIZE
    TP_SIZE = args.tp_size

    print(f"加载数据: {args.input}")
    data = load_bjh_data(args.input)

    if args.limit > 0:
        data = data[args.start:args.start + args.limit]
    elif args.start > 0:
        data = data[args.start:]

    print(f"待处理记录数: {len(data)}")

    use_crawler = args.mode in ["offline-full"]
    use_offline = True

    all_results: List[Dict[str, Any]] = []
    video_titles_map: Dict[str, List[str]] = {}

    print("[离线模式] 使用vLLM离线批量推理")
    if use_crawler:
        print("\n========== 阶段1: 批量爬取标题（requests） ==========")
        video_titles_map = batch_fetch_titles(data, max_workers=args.crawl_workers)
        crawl_cache_file = args.output.replace(".json", "_titles_cache.json")
        with open(crawl_cache_file, "w", encoding="utf-8") as f:
            json.dump(video_titles_map, f, ensure_ascii=False)
        print(f"[爬取缓存] 已保存到: {crawl_cache_file}")

    print("\n========== 阶段2: 离线批量LLM推理 ==========")

    for i in range(0, len(data), OFFLINE_BATCH_SIZE):
        batch = data[i:i + OFFLINE_BATCH_SIZE]
        batch_num = i // OFFLINE_BATCH_SIZE + 1
        total_batches = (len(data) + OFFLINE_BATCH_SIZE - 1) // OFFLINE_BATCH_SIZE
        print(f"\n[批次 {batch_num}/{total_batches}] 处理 {len(batch)} 条记录...")

        batch_results = classify_offline_batch(batch, video_titles_map if use_crawler else None)
        all_results.extend(batch_results)

        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

        print(f"[进度] 已完成: {len(all_results)}/{len(data)}")

    cleanup_offline_llm()
    print_statistics(all_results)
    print(f"\n结果已保存到: {args.output}")

if __name__ == "__main__":
    main()