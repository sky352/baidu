#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
百家号作者“股票相关”二分类脚本

输入：
- 一个目录，目录下每个 json 表示一个作者
- 当前适配的数据结构：
  {
    "author_c_id": "...",
    "display_name": "...",
    "articles": [{"title": "...", ...}, ...],
    "zhibo": [{"title": "...", ...}, ...]
  }

目标：
- 判断作者是否和“股票/证券/股市投资”明显相关
- 只使用：
  1. 作者名字
  2. 最近文章标题（截断一定数量）
  3. 最近直播标题（截断一定数量）

输出：
- 全量结果 json
- 仅正类作者 json
"""

import atexit
import json
import os
import re
import time
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import argparse
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed


MODEL_PATH = "/home/qianxiyu/Qwen3-30B-A3B-Instruct-2507"
TP_SIZE = 2
BATCH_SIZE = 64
GPU_MEMORY_UTILIZATION = 0.82
MAX_MODEL_LEN = 4096
MAX_ARTICLE_TITLES = 12
MAX_LIVE_TITLES = 5

TARGET_LABEL_KEY = "是否股票相关作者"
TARGET_REASON_KEY = "判断理由"

TITLE_NOISE_PATTERNS = [
    r"#\S+",
    r"[\[\(（【].{0,12}(合集|直播|回放|链接|置顶|评论|关注|转发|点赞|收藏|上集|下集).{0,12}[\]\)）】]",
    r"(点击|戳|关注|转发|点赞|收藏|评论|私信|扫码).{0,12}",
]

STOCK_SIGNAL_PATTERNS = [
    re.compile(r"(股票|股市|a股|港股|美股|证券|券商|投顾|荐股|基金|etf|可转债|打新|ipo|财报|研报|复盘|行情|大盘|k线|均线|换手|量比|龙头股|目标价)"),
]

STRONG_STOCK_TITLE_PATTERNS = [
    re.compile(r"(股票|股市|a股|港股|美股|石油股|军工逻辑|炒股|选股|复盘|龙虎榜|大盘|股吧|龙头股|目标价|券商|投顾|荐股|基金|etf|财报|研报|打新)"),
]

_offline_llm = None
_offline_tokenizer = None
_thread_local = threading.local()

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Connection": "keep-alive",
}

MAX_READ_BYTES = 256 * 1024
REQ_TIMEOUT = (3, 8)

INVALID_FETCH_TITLES = {
    "百度安全验证",
    "安全验证",
    "验证码",
    "请完成验证",
    "访问验证",
    "百度直播",
    "百家号直播",
    "直播",
}


def clean_title(title: str) -> str:
    if not title:
        return ""
    text = str(title).strip()
    text = re.sub(r"\s+", " ", text)
    for p in TITLE_NOISE_PATTERNS:
        text = re.sub(p, "", text, flags=re.IGNORECASE)
    text = re.sub(r"[|｜•·]+", " ", text).strip()
    if len(text) < 2:
        return ""
    if len(text) > 120:
        text = text[:120]
    return text.strip()


def looks_like_mojibake(text: str) -> bool:
    if not text:
        return False
    # 常见 UTF-8 被 latin1/gbk 错解后的特征
    bad_markers = ["ç", "å", "é", "è", "ã", "æ", "â", "\x99", "\x9b", "\x92"]
    hit = sum(1 for m in bad_markers if m in text)
    return hit >= 2


def is_invalid_fetched_title(title: str) -> bool:
    if not title:
        return True
    cleaned = clean_title(title)
    if not cleaned:
        return True
    if cleaned in INVALID_FETCH_TITLES:
        return True
    if "百度安全验证" in cleaned or "百度直播" in cleaned:
        return True
    if looks_like_mojibake(cleaned):
        return True
    return False


def decode_response_content(content: bytes, resp: requests.Response) -> str:
    # 优先 UTF-8，避免把中文误判成 latin1 后出现乱码
    candidates = [
        "utf-8",
        resp.encoding,
        resp.apparent_encoding,
        "gb18030",
    ]
    tried = set()
    for enc in candidates:
        if not enc:
            continue
        enc = enc.lower()
        if enc in tried:
            continue
        tried.add(enc)
        try:
            text = content.decode(enc, errors="ignore")
        except Exception:
            continue
        # 若已经能正常解析出中文常见页面词，优先返回
        if any(x in text for x in ["百度", "百家号", "<title", "<html", "安全验证", "直播"]):
            return text
    return content.decode("utf-8", errors="ignore")


def dedup_titles(titles: Sequence[str], max_keep: int) -> List[str]:
    out: List[str] = []
    seen = set()
    for title in titles or []:
        cleaned = clean_title(title)
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if len(out) >= max_keep:
            break
    return out


def load_authors_from_dir(input_dir: str) -> List[Dict[str, Any]]:
    authors: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(input_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(input_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception as e:
            print(f"[跳过] 读取失败 {fpath}: {e}")
            continue

        if not isinstance(obj, dict):
            continue

        article_items = [
            {
                "title": x.get("title", ""),
                "url": x.get("url", ""),
            }
            for x in (obj.get("articles") or [])
            if isinstance(x, dict)
        ]
        live_items = [
            {
                "title": x.get("title", ""),
                "url": x.get("url", ""),
            }
            for x in (obj.get("zhibo") or [])
            if isinstance(x, dict)
        ]

        article_titles = [x["title"] for x in article_items]
        live_titles = [x["title"] for x in live_items]

        authors.append(
            {
                "author_c_id": str(obj.get("author_c_id") or fname.replace(".json", "")),
                "display_name": str(obj.get("display_name") or ""),
                "article_titles": dedup_titles(article_titles, max_keep=MAX_ARTICLE_TITLES),
                "live_titles": dedup_titles(live_titles, max_keep=MAX_LIVE_TITLES),
                "article_items": article_items,
                "live_items": live_items,
                "source_file": fname,
            }
        )

    print(f"[解析] 成功解析 {len(authors)} 个作者文件")
    return authors


def has_stock_signal(author: Dict[str, Any]) -> bool:
    fields = [author.get("display_name", "")]
    fields.extend(author.get("article_titles", []))
    fields.extend(author.get("live_titles", []))
    joined = " ".join(str(x) for x in fields if x)
    return any(p.search(joined.lower()) for p in STOCK_SIGNAL_PATTERNS)


def get_session() -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is not None:
        return s
    s = requests.Session()
    s.headers.update(DEFAULT_HEADERS)
    _thread_local.session = s
    return s


def fetch_page_title(url: str) -> Optional[str]:
    if not url:
        return None
    try:
        s = get_session()
        resp = s.get(url, timeout=REQ_TIMEOUT, stream=True, allow_redirects=True)
        resp.raise_for_status()

        chunks = []
        size = 0
        for chunk in resp.iter_content(chunk_size=8192):
            if not chunk:
                continue
            chunks.append(chunk)
            size += len(chunk)
            if size >= MAX_READ_BYTES:
                break
        content = b"".join(chunks)

        text = decode_response_content(content, resp)
        soup = BeautifulSoup(text, "html.parser")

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

        if is_invalid_fetched_title(title or ""):
            return None
        return clean_title(title)
    except Exception:
        return None


def recrawl_titles_for_author(author: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    article_titles: List[str] = []
    live_titles: List[str] = []

    for item in (author.get("article_items") or [])[:MAX_ARTICLE_TITLES]:
        crawled = fetch_page_title(item.get("url", ""))
        article_titles.append(crawled or item.get("title", ""))

    for item in (author.get("live_items") or [])[:MAX_LIVE_TITLES]:
        crawled = fetch_page_title(item.get("url", ""))
        live_titles.append(crawled or item.get("title", ""))

    return (
        dedup_titles(article_titles, max_keep=MAX_ARTICLE_TITLES),
        dedup_titles(live_titles, max_keep=MAX_LIVE_TITLES),
    )


def batch_recrawl_titles(authors: List[Dict[str, Any]], max_workers: int = 20) -> None:
    total = len(authors)
    print(f"[爬取] 开始刷新 {total} 个作者的文章/直播标题, workers={max_workers}")
    t0 = time.time()

    def fetch_one(author: Dict[str, Any]):
        article_titles, live_titles = recrawl_titles_for_author(author)
        return author["author_c_id"], article_titles, live_titles

    id_to_author = {x["author_c_id"]: x for x in authors}
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(fetch_one, author) for author in authors]
        for fut in as_completed(futures):
            author_id, article_titles, live_titles = fut.result()
            author = id_to_author[author_id]
            if article_titles:
                author["article_titles"] = article_titles
            if live_titles:
                author["live_titles"] = live_titles
            done += 1
            if done % 100 == 0 or done == total:
                elapsed = time.time() - t0
                speed = done / elapsed if elapsed > 0 else 0.0
                print(f"[爬取进度] {done}/{total} | {speed:.2f} author/s")

    print(f"[爬取] 完成，耗时: {time.time()-t0:.2f}s")


def count_stock_focus_hits(titles: Sequence[str]) -> int:
    count = 0
    for title in titles or []:
        text = str(title or "").lower()
        if any(p.search(text) for p in STRONG_STOCK_TITLE_PATTERNS):
            count += 1
    return count


def build_prompt(author: Dict[str, Any]) -> str:
    name = author.get("display_name", "未知")
    article_titles = author.get("article_titles", [])
    live_titles = author.get("live_titles", [])

    article_block = "；".join(article_titles[:MAX_ARTICLE_TITLES]) if article_titles else "无"
    live_block = "；".join(live_titles[:MAX_LIVE_TITLES]) if live_titles else "无"

    return f"""任务：判断这个百家号作者是否属于“股票相关作者”。

这里的“股票相关作者”指：作者最近内容明显长期围绕股票、证券、A股/港股/美股、基金ETF、投资分析、股市行情、选股、复盘、财报、研报、投资决策等展开。

不要只看单条标题，要做作者级综合判断，重点看最近文章标题和最近直播标题的整体主题是否持续稳定地和股票投资相关。
但如果数据非常稀疏，只有 1 条直播标题，也可以结合作者名和标题语气直接判断，不要求一定出现多条证据。

判定优先级（从强到弱）：
- 作者名本身是否像股票讲盘号、荐股号、投顾号、证券投资咨询机构号
- 标题是否直接出现股票/股市/A股/大盘/选股/股民/抢筹/复盘等显式股票词
- 标题是否出现 A 股直播间常见黑话：如“盘后突发”“所有股民请注意”“绿了4299家”“今天选明天干，5200只选3只”“资金合力抢筹”“跨年主线”“节后主攻方向”
- 行业/主题词本身中性，但若和“看谁/盯紧它/就看它/这个方向/主线/机会在哪/接下来重点”一起出现，通常是在做 A 股板块轮动或个股推荐
- “布林/量价/多空/指标/交易系统”这类纯技术教学默认只是弱证据；但如果作者名明显像股票号/投顾机构号，或同时伴随股民、盘后、抢筹、主线等盘面黑话，也可以判 1
- 对直播型技术分析号，如果近期内容几乎都在讲量价、布林、多空、交易系统，而标题里又没有明确出现期货/外汇/黄金/原油/数字货币/商品等非股票资产，也不要机械判 0，可偏向判 1

判 1：
- 最近内容多次出现股票/股市/A股/港股/美股/证券/券商/基金/ETF/投顾/荐股/复盘/财报/研报/行情/大盘/选股等
- 虽然不一定每条都出现“股票”字样，但明显持续输出投资市场、证券投资、股票分析相关内容
- 直播标题也明显围绕股票、市场分析、投资策略、财富课、股市解读
- 即使标题经常从宏观经济、地缘政治、黄金、油价切入，只要最终经常落到“A股怎么走、石油股怎么布局、股市如何操作、投资者如何应对”这类股票投资语义，也判 1
- 下列隐含股票语境也算强信号：如“盘后突发”“所有股民请注意”“绿了4299家”“今天选明天干，5200只选3只”“资金合力抢筹”“跨年主线”“主攻方向”
- 用“某方向/某赛道/商业航天/机器人/固态电池/并购整合”等板块主题，配合“盯紧它/看谁/就看它/他是谁”做个股或板块推荐，通常也判 1
- 作者名若带“大A/金股/擒牛/点盘/投顾/投研/证券投资咨询/财经顾问/赵老哥/提升营”等明显股票品牌词或投顾机构词，即使只有 1 条直播标题，只要标题像讲盘、选股、板块轮动，也可判 1
- 标题是“量价交易”“布林三板斧”“多空教学”等技术内容时，如果作者名明显是股票讲盘号或投顾机构号，也可判 1
- 对直播型技术分析作者，如果最近标题长期都是布林、量价、多空、交易系统等讲盘教学，且没有明确指向期货/外汇/原油等非股票资产，也可偏向判 1

判 0：
- 只是宏观财经、国际经济、黄金/原油/汇率等泛财经内容，没有明显股票主线
- 只是社会热点、时政、商业评论、泛投资、理财常识、银行保险，但没有稳定股票内容
- 只是偶尔带一两条股票标题，整体并不是股票作者
- 只是期货/外汇/黄金/原油/数字货币/商品交易
- 只是纯交易技巧或指标教学，如“布林三板斧”“多空教学”“量价交易真经”，并且同时明确指向期货/外汇/黄金/原油/数字货币/商品等非股票资产

特别注意：
- “黄金、原油、汇率、宏观经济”默认不算股票作者，除非同时大量讨论股市/股票投资
- “财经评论员”不等于“股票作者”，必须有持续股票内容
- “赛道/方向/风口/主线/看谁/盯紧它”这类词本身不够，只有当它们明显在指向A股个股、板块轮动、股民操作时才算股票语境
- 如果唯一证据只有“布林/量价/多空/交易系统”等泛化技术教学，且作者名也不像股票号/投顾机构，优先判 0
- 如果作者名很像股票号或投顾机构号，不要因为标题里没出现“股票”两个字就机械判 0
- 如果最近文章和直播里股票相关内容占比明显较高，判 1
- 如果不确定，优先判 0

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

作者名称：
{name}

最近文章标题：
{article_block}

最近直播标题：
{live_block}"""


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


def _coerce_label(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return 1 if value else 0
    text = str(value or "").strip().lower()
    if text in {"1", "true", "是"}:
        return 1
    if text in {"0", "false", "否"}:
        return 0
    return None


def _clean_reason_text(text: str) -> str:
    reason = str(text or "")
    reason = reason.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    reason = reason.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    reason = reason.replace('\\"', '"')
    reason = re.sub(r"\s+", " ", reason).strip(" ,，:：;；")
    reason = re.sub(r"^(判断结果|分析|结论)[：:]\s*", "", reason)
    return reason[:18]


def _fallback_extract_fields(raw_output: str) -> Tuple[Optional[int], str]:
    text = _strip_code_fences(raw_output or "")
    if not text:
        return None, ""

    label = None
    label_patterns = [
        re.compile(rf'"{re.escape(TARGET_LABEL_KEY)}"\s*:\s*"?(?P<label>[01])"?'),
        re.compile(r'"stock_related"\s*:\s*"?(?P<label>[01])"?'),
        re.compile(r'"label"\s*:\s*"?(?P<label>[01])"?'),
    ]
    for pattern in label_patterns:
        match = pattern.search(text)
        if not match:
            continue
        label = _coerce_label(match.group("label"))
        if label is not None:
            break

    reason = ""
    reason_patterns = [
        re.compile(rf'"{re.escape(TARGET_REASON_KEY)}"\s*:\s*"(?P<reason>(?:\\.|[^"])*)"'),
        re.compile(r'"判断标准"\s*:\s*"(?P<reason>(?:\\.|[^"])*)"'),
        re.compile(r'"reason"\s*:\s*"(?P<reason>(?:\\.|[^"])*)"'),
    ]
    for pattern in reason_patterns:
        match = pattern.search(text)
        if not match:
            continue
        reason = _clean_reason_text(match.group("reason"))
        if reason:
            break

    return label, reason


def parse_result(raw_output: str, author_name: str) -> Dict[str, Any]:
    json_str = _extract_json_object(raw_output or "")
    obj = None
    if json_str:
        try:
            obj = json.loads(json_str)
        except Exception:
            obj = None

    if obj is None:
        label, reason = _fallback_extract_fields(raw_output or "")
        if label is None:
            label = 0
        reason = reason or ("股票内容集中" if label == 1 else "解析失败默认否")
        return {
            TARGET_LABEL_KEY: label,
            TARGET_REASON_KEY: reason,
            "author_name": author_name,
        }

    label = obj.get(TARGET_LABEL_KEY, obj.get("stock_related", obj.get("label")))
    if label is None:
        label = obj.get("是否股票相关")
    label = _coerce_label(label)
    if label is None:
        label = 0

    reason = obj.get(TARGET_REASON_KEY, obj.get("判断标准", obj.get("reason", "")))
    reason = _clean_reason_text(reason) or ("股票内容集中" if label == 1 else "股票相关不足")
    return {
        TARGET_LABEL_KEY: label,
        TARGET_REASON_KEY: reason,
        "author_name": author_name,
    }


def cleanup_offline_llm():
    global _offline_llm, _offline_tokenizer
    try:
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


def init_offline_llm(model_path: str, tp_size: int, gpu_memory_utilization: float, max_model_len: int):
    global _offline_llm, _offline_tokenizer
    if _offline_llm is not None:
        return _offline_llm

    print(f"[模型加载] 开始加载模型: {model_path}")
    print(f"[模型加载] 张量并行: {tp_size} GPU")

    from transformers import AutoTokenizer
    from vllm import LLM

    _offline_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    _offline_llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tp_size,
        max_model_len=max_model_len,
    )
    print("[模型加载] 完成")
    return _offline_llm


def classify_authors_offline(
    authors: List[Dict[str, Any]],
    model_path: str,
    tp_size: int,
    batch_size: int,
    gpu_memory_utilization: float,
    max_model_len: int,
) -> List[Dict[str, Any]]:
    results: List[Optional[Dict[str, Any]]] = [None] * len(authors)
    llm_jobs: List[Tuple[int, Dict[str, Any], str]] = []

    for idx, author in enumerate(authors):
        llm_jobs.append((idx, author, build_prompt(author)))

    if llm_jobs:
        from vllm import SamplingParams

        llm = init_offline_llm(
            model_path=model_path,
            tp_size=tp_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
        )
        global _offline_tokenizer

        prompts = []
        indices = []
        system_msg = (
            "你是一个内容作者分类专家。"
            "只输出一个单行 JSON，不要 markdown，不要分析，不要额外文字。"
            f"JSON 必须且只能包含键 {TARGET_LABEL_KEY} 与 {TARGET_REASON_KEY}。"
            f"{TARGET_LABEL_KEY} 必须是整数 0 或 1。"
            f"{TARGET_REASON_KEY} 必须是 18 个字以内的短语。"
        )

        for idx, author, prompt in llm_jobs:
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
            max_tokens=120,
            skip_special_tokens=True,
        )

        print(f"[批量推理] 需要LLM处理 {len(prompts)}/{len(authors)} 条作者记录...")
        t0 = time.time()
        outputs = []
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start:start + batch_size]
            outputs.extend(llm.generate(batch_prompts, sampling_params))
        t1 = time.time()
        qps = len(prompts) / (t1 - t0) if (t1 - t0) > 0 else 0.0
        print(f"[批量推理] 完成，耗时: {t1-t0:.2f}s, QPS: {qps:.2f}")

        for out, idx in zip(outputs, indices):
            author = authors[idx]
            raw_text = out.outputs[0].text if out.outputs else ""
            parsed = parse_result(raw_text, author["display_name"])
            results[idx] = {
                "author_c_id": author["author_c_id"],
                "display_name": author["display_name"],
                "stock_related": parsed[TARGET_LABEL_KEY],
                "reason": parsed[TARGET_REASON_KEY],
                "recent_article_titles": author["article_titles"],
                "recent_live_titles": author["live_titles"],
                "judge_source": "llm",
                "source_file": author["source_file"],
                "raw_output": raw_text,
            }

    return [x for x in results if x is not None]


def print_statistics(results: List[Dict[str, Any]]) -> None:
    total = len(results)
    pos = sum(1 for x in results if x.get("stock_related") == 1)
    neg = total - pos
    rule_neg = sum(1 for x in results if x.get("judge_source") == "rule_no_signal")
    llm_cnt = sum(1 for x in results if x.get("judge_source") == "llm")

    print("\n========== 统计 ==========")
    print(f"总作者数: {total}")
    print(f"股票相关作者: {pos}")
    print(f"非股票相关作者: {neg}")
    print(f"规则直判负类: {rule_neg}")
    print(f"LLM判别数: {llm_cnt}")


def main():
    parser = argparse.ArgumentParser(description="百家号股票相关作者分类脚本")
    parser.add_argument("--input-dir", type=str, required=True, help="作者json目录")
    parser.add_argument("--output", type=str, required=True, help="全量结果输出路径")
    parser.add_argument("--positive-output", type=str, default="", help="仅正类输出路径")
    parser.add_argument("--limit", type=int, default=0, help="仅处理前N个作者，0表示全部")
    parser.add_argument("--recrawl-titles", action="store_true", help="根据文章/直播URL重新爬取标题，失败回退本地标题")
    parser.add_argument("--crawl-workers", type=int, default=20, help="标题爬取并发数")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--tp-size", type=int, default=TP_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--gpu-memory-utilization", type=float, default=GPU_MEMORY_UTILIZATION)
    parser.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    args = parser.parse_args()

    authors = load_authors_from_dir(args.input_dir)
    if args.limit > 0:
        authors = authors[:args.limit]

    if args.recrawl_titles:
        batch_recrawl_titles(authors, max_workers=args.crawl_workers)

    results = classify_authors_offline(
        authors=authors,
        model_path=args.model_path,
        tp_size=args.tp_size,
        batch_size=args.batch_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True) if os.path.dirname(args.output) else None
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    positive_results = [x for x in results if x.get("stock_related") == 1]
    positive_output = args.positive_output or args.output.replace(".json", "_positive.json")
    os.makedirs(os.path.dirname(positive_output), exist_ok=True) if os.path.dirname(positive_output) else None
    with open(positive_output, "w", encoding="utf-8") as f:
        json.dump(positive_results, f, ensure_ascii=False, indent=2)

    print_statistics(results)
    print(f"\n全量结果已保存到: {args.output}")
    print(f"正类结果已保存到: {positive_output}")


if __name__ == "__main__":
    main()
