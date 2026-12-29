#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
百家号作者行业分类器 - 推理模块（Qwen3.5 适配版 + 调试验证）

修复点（针对你贴出来的 Qwen3.5 输出 Thinking Process 不出 JSON）：
1) system_msg 强制：只输出 JSON，且必须以 { 开头、以 } 结尾
2) SamplingParams 增加 stop tokens：遇到 <|im_end|> / </s> 就停，减少“长篇思考过程”
3) 保留 debug 能力：--debug-first / --debug-out / --debug-print-prompt-prefix

使用示例：
CUDA_VISIBLE_DEVICES=2,3 python3 bjh_industry_infer.py \
  --input bjh_infos.json \
  --titles-cache bjh_titles_cache.json \
  --output bjh_result.json \
  --tp-size 2 \
  --debug-first 100 \
  --debug-out qwen35_debug.jsonl \
  --debug-print-prompt-prefix 1
"""

import json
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
    """提取第一段完整 { ... } JSON 对象"""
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
    # 把常见中文引号替换一下，去掉结尾多余逗号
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


# ============ domain 直判规则 ============
EDU_DOMAIN_BLOCK_KWS = [
    "教育", "学校", "k12", "小学", "初中", "高中", "中考", "高考", "升学", "中小学", "课外辅导", "学生辅导"
]


def _is_edu_domain(domain: str) -> bool:
    d = (domain or "").lower()
    return any(k.lower() in d for k in EDU_DOMAIN_BLOCK_KWS)


def domain_hard_map(domain: str) -> Optional[str]:
    """仅保留"几乎不会错"的直判，教育相关 domain 一律不直判"""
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
    """返回候选行业（简化版：无打分，仅基于关键词命中触发）"""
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

        if domain_hit and title_hit:
            trigger_source = "domain+title"
            priority = 1
        elif domain_hit:
            trigger_source = "domain"
            priority = 2
        elif title_hit:
            trigger_source = "title"
            priority = 3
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

    info_parts = []
    if domain:
        info_parts.append(f"【主要依据】领域标签：{domain}")
    info_parts.append(f"【重要参考】作者名称：{name}")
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

    # 1) domain 直判（高置信，不走 LLM）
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
                "trade": author.get("megTrade1Name", ""),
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

        # === 你要求的 system_msg（已结合代码）===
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

        # === 核心修复：加 stop tokens，尽量阻止模型一直输出“思考过程” ===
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

            # 写回 results
            author = authors[idx]
            bid = author.get("bid", "")
            titles = video_titles_map.get(bid, []) if video_titles_map else []
            titles = clean_titles(titles, max_keep=15)

            results[idx] = {
                "bid": bid,
                "name": author.get("name", ""),
                "domain": author.get("complexAllDomainSumV4", ""),
                "trade": author.get("megTrade1Name", ""),
                "matched_industries": filtered,
                "video_titles": titles,
            }

            # debug 输出（只输出前 N 条）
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


# ============ I/O ============
def load_bjh_data(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_titles_cache(file_path: str) -> Dict[str, List[str]]:
    """加载标题缓存（支持 JSONL 和 JSON 两种格式）"""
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

    print(f"总记录数: {len(all_results)}")
    print(f"匹配到目标行业的记录: {matched_count}")

    print(f"\n判别方式统计:")
    print(f"  直接判别（domain_hard_map）: {direct_judge_count} ({direct_judge_count/len(all_results)*100:.2f}%)")
    print(f"  大模型判断（LLM）: {llm_judge_count} ({llm_judge_count/len(all_results)*100:.2f}%)")
    print(f"  未匹配: {len(all_results) - matched_count} ({(len(all_results)-matched_count)/len(all_results)*100:.2f}%)")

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
    parser = argparse.ArgumentParser(description="百家号作者行业分类器 - 推理模块（Qwen3.5 适配版 + 调试验证）")
    parser.add_argument("--input", type=str, default="bjh_infos.json", help="输入文件（作者数据）")
    parser.add_argument("--titles-cache", type=str, default="", help="标题缓存文件（由 bjh_title_crawler.py 生成）")
    parser.add_argument("--output", type=str, default="bjh_industry_result.json", help="输出文件")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH, help="模型路径")
    parser.add_argument("--batch-size", type=int, default=OFFLINE_BATCH_SIZE, help="批处理大小")
    parser.add_argument("--tp-size", type=int, default=2, help="张量并行GPU数量")
    parser.add_argument("--limit", type=int, default=0, help="限制处理数量，0=全部")
    parser.add_argument("--start", type=int, default=0, help="起始位置")

    # 调试参数
    parser.add_argument("--debug-first", type=int, default=0,
                        help="调试：仅对前 N 条需要LLM的样本输出调试信息（0=关闭）")
    parser.add_argument("--debug-out", type=str, default="llm_debug.jsonl",
                        help="调试输出文件（JSONL）")
    parser.add_argument("--debug-print-prompt-prefix", type=int, default=0,
                        help="调试：是否在控制台打印 prompt 前缀（0/1）")

    args = parser.parse_args()

    print(f"加载数据: {args.input}")
    data = load_bjh_data(args.input)

    if args.limit > 0:
        data = data[args.start:args.start + args.limit]
    elif args.start > 0:
        data = data[args.start:]

    print(f"待处理记录数: {len(data)}")

    # 加载标题缓存
    video_titles_map: Dict[str, List[str]] = {}
    if args.titles_cache:
        print(f"加载标题缓存: {args.titles_cache}")
        video_titles_map = load_titles_cache(args.titles_cache)
        print(f"标题缓存包含 {len(video_titles_map)} 条记录")

    # 开启调试则清空文件
    if args.debug_first and args.debug_out:
        with open(args.debug_out, "w", encoding="utf-8") as f:
            f.write("")
        print(f"[DEBUG] 调试输出将写入: {args.debug_out}（已清空）")

    # 批量推理
    print("\n========== 开始批量LLM推理 ==========")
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