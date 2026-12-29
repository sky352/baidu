#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
股票推荐需求判断（二分类）评估脚本。

输入为用户级检索记录 JSON。脚本支持两种模式：
1. llm: 使用 vLLM + 本地模型判断用户是否需要股票推荐
2. rule: 使用规则基线快速评估

核心目标不是判断“有没有股票意图”，而是判断“是否在寻求股票推荐/选股建议/买入建议”。
"""

import argparse
import json
import re
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple


TARGET_LABEL_KEY = "是否需要股票推荐"
TARGET_REASON_KEY = "判断理由"


# ===========================================================
# 1. 数据加载
# ===========================================================
def load_data(input_path: str) -> List[Dict[str, Any]]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    users: List[Dict[str, Any]] = []
    for item in data:
        users.append(
            {
                "user_info": item.get("user_info", {}),
                "query_info": item.get("query_info", []) or [],
                "label": item.get("label", 0),
            }
        )
    return users


# ===========================================================
# 2. 数据预处理
# ===========================================================
def parse_query_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    digits = re.sub(r"\D", "", text)
    for fmt, size in (
        ("%Y%m%d%H%M%S", 14),
        ("%Y%m%d%H%M", 12),
        ("%Y%m%d", 8),
    ):
        if len(digits) >= size:
            try:
                return datetime.strptime(digits[:size], fmt)
            except ValueError:
                continue
    return None


def normalize_query_text(text: Any) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"\s+", "", text)
    return text


def extract_finance_subtype(query_type: Any) -> str:
    parts = [x for x in str(query_type or "").split("|") if x]
    return parts[1] if len(parts) >= 2 else ""


def build_dedup_key(query: Dict[str, Any], dedup_key: str) -> str:
    text = normalize_query_text(query.get("query", ""))
    subtype = normalize_query_text(extract_finance_subtype(query.get("query_type", "")))
    if dedup_key == "query_type_query":
        return f"{subtype}\t{text}"
    return text


def preprocess_queries(
    query_info: List[Dict[str, Any]],
    top_n: int = 15,
    top_days: int = 30,
    dedup_key: str = "query",
    equity_only: bool = False,
    log_source_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    1. 过滤 du < 0
    2. 只保留 query_type 一级类目为“金融”
    3. 按时间倒序
    4. 保留最近 top_days 天
    5. 按去重键保留最新一条
    6. 截断为 top_n
    """
    finance: List[Dict[str, Any]] = []
    for q in query_info:
        du = q.get("du", -1)
        if not isinstance(du, (int, float)) or du < 0:
            continue

        if log_source_filter:
            if str(q.get("log_source") or "").strip() != log_source_filter:
                continue

        query_type = (q.get("query_type") or "").strip()
        top_category = query_type.split("|")[0] if query_type else ""
        if top_category != "金融":
            continue

        if equity_only and not is_equity_related(q):
            continue

        item = dict(q)
        item["_parsed_dt"] = parse_query_datetime(item.get("date"))
        finance.append(item)

    finance.sort(key=lambda x: x.get("_parsed_dt") or datetime.min, reverse=True)

    if top_days > 0:
        newest_dt = next((q["_parsed_dt"] for q in finance if q.get("_parsed_dt")), None)
        if newest_dt is not None:
            cutoff = newest_dt - timedelta(days=top_days)
            finance = [q for q in finance if q.get("_parsed_dt") and q["_parsed_dt"] >= cutoff]

    deduped: List[Dict[str, Any]] = []
    seen = set()
    for q in finance:
        text = normalize_query_text(q.get("query", ""))
        if not text:
            continue
        key = build_dedup_key(q, dedup_key=dedup_key)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(q)
        if len(deduped) >= top_n:
            break

    for q in deduped:
        q.pop("_parsed_dt", None)
    return deduped


# ===========================================================
# 3. 规则基线
# ===========================================================
STRONG_RECOMMEND_PATTERNS = [
    re.compile(r"(推荐|荐股|投顾|股票池|选股)"),
    re.compile(r"(值得买|值得入手|能买吗|能不能买|可以买|买入时机|买什么|买哪(只|个|些)|哪只基金|哪个基金)"),
    re.compile(r"(龙头股|牛股|黑马股|潜力股|暴涨股|翻倍股|妖股)"),
    re.compile(r"(目标价|能涨到\d+|涨到\d+元|看到\d+元)"),
    re.compile(r"(排行|排名|排行榜|一览表).*(股|股票|基金|etf)"),
]

INFO_ONLY_PATTERNS = [
    re.compile(r"(股吧|代码|行情|走势|为什么涨|为什么跌|公告|停牌|最新消息)"),
    re.compile(r"(均线|k线|做t|量比|净流入|换手率|市盈率|融券|融资|开盘时间)"),
]

EQUITY_HINT_PATTERN = re.compile(
    r"(股|股票|a股|港股|美股|基金|etf|科创板|证券|券商|打新|ipo|指数|龙头股|目标价|股吧|仓位|量比|均线|k线)"
)


def is_equity_related(query: Dict[str, Any]) -> bool:
    text = normalize_query_text(query.get("query", ""))
    subtype = normalize_query_text(extract_finance_subtype(query.get("query_type", "")))
    if subtype in {"证券业"}:
        return True
    return bool(EQUITY_HINT_PATTERN.search(text))


def rule_based_predict(queries: Sequence[Dict[str, Any]]) -> Tuple[int, str]:
    if not queries:
        return 0, "无有效金融记录"

    equity_queries = [q for q in queries if is_equity_related(q)]
    if not equity_queries:
        return 0, "无股票相关检索"

    for q in equity_queries:
        text = normalize_query_text(q.get("query", ""))
        if any(pattern.search(text) for pattern in STRONG_RECOMMEND_PATTERNS):
            return 1, "含推荐或买入诉求"

    if all(any(pattern.search(normalize_query_text(q.get("query", ""))) for pattern in INFO_ONLY_PATTERNS) for q in equity_queries):
        return 0, "以资讯术语查询为主"

    return 0, "未见明确荐股诉求"


def run_rule_inference(
    users: List[Dict[str, Any]],
    top_n: int,
    top_days: int,
    dedup_key: str,
    equity_only: bool,
    log_source_filter: Optional[str],
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for user in users:
        processed = preprocess_queries(
            user["query_info"],
            top_n=top_n,
            top_days=top_days,
            dedup_key=dedup_key,
            equity_only=equity_only,
            log_source_filter=log_source_filter,
        )
        pred, reason = rule_based_predict(processed)
        output_json = {TARGET_LABEL_KEY: pred, TARGET_REASON_KEY: reason}
        results.append(
            {
                "user_id": user["user_info"].get("user_id", ""),
                "label": user["label"],
                "prediction": pred,
                "reason": reason,
                "finance_query_count": len(processed),
                "finance_queries": [
                    {
                        "query": q.get("query", ""),
                        "query_type": q.get("query_type", ""),
                        "date": q.get("date", ""),
                    }
                    for q in processed[:10]
                ],
                "model_json": output_json,
                "raw_output": json.dumps(output_json, ensure_ascii=False),
            }
        )
    return results


# ===========================================================
# 4. Prompt 构建
# ===========================================================
def build_query_block(queries: Sequence[Dict[str, Any]]) -> str:
    if not queries:
        return "（该用户无有效金融检索记录）"

    lines = []
    for idx, q in enumerate(queries, start=1):
        date = str(q.get("date") or "").strip()
        date = re.sub(r"\D", "", date)[:8] or "unknown"
        query = str(q.get("query") or "").strip()
        subtype = extract_finance_subtype(q.get("query_type", ""))
        repeat = q.get("merge_times") or q.get("num") or 1
        extras = []
        if subtype:
            extras.append(subtype)
        if isinstance(repeat, (int, float)) and int(repeat) > 1:
            extras.append(f"x{int(repeat)}")
        suffix = f" | {' | '.join(extras)}" if extras else ""
        lines.append(f"[Q{idx}] {date} | {query}{suffix}")
    return "\n".join(lines)


def build_prompt(queries: Sequence[Dict[str, Any]], prompt_mode: str = "recommend") -> str:
    query_block = build_query_block(queries)
    if prompt_mode == "service_balanced":
        query_block = build_query_block(list(reversed(list(queries))))
        return f"""任务：给定同一个用户的一组检索记录，判断该用户最终是否需要“股票推荐服务/投顾服务/荐股服务”。

注意：这里的“需要股票推荐服务”既包括显式搜索投顾/荐股服务，也包括较强的“求推荐、求选股、求买入决策”。
但不要把泛资讯、泛研究、泛板块扫描误判成服务需求。

请严格按以下原则判断：

1. 必须做用户级综合判断，不要只盯某一条 query。
2. 必须按时间顺序理解用户行为演进。下面记录已经按时间从早到晚排列，Q1 最早，最后一条最新。
3. 优先看后半段和最后阶段，判断用户最终是否已进入“需要推荐/需要选股帮助/需要决策支持”的状态。

判 1 的情况：
- 明确搜索投顾/荐股/股票推荐服务/股票老师/投资顾问/投顾公司/收费/投诉/骗局/资质/哪个好
- 明确在问“推荐什么股票、买什么股票、哪只更好、哪个股比较好、哪只值得买、能买吗、可以买入吗”
- 连续多条 query 明确围绕“买/选/推荐/比较/持有决策”展开，例如：
  “买什么、选哪只、哪个好、哪个板块买哪只、该不该买、能不能持有、值不值得买”
- 先有亏损/不会选股/求助，后面又出现明确的选股求助或服务搜索

判 0 的情况：
- 只是看资讯、公告、股价、财报、代码、股吧、最新消息
- 只是看龙头股、潜力股、概念股、一览表、目标价、排名、受益股、上市公司名单，但没有明确“买/选/推荐/比较”动作
- 只是单个公司名、单个股票代码、单条新闻式查询
- 只是券商开户、证券账户、官网开户、app下载、手续费、证券公司地址等交易通道问题
- 只是基金/ETF/黄金/白银/汇率/国债逆回购等泛投资内容，且没有明确股票推荐服务语义
- 只是品牌词/官网/直播间/平台名/公司名，且没有体现用户自己在求推荐或求决策
- 记录为空

特别注意：
- “龙头股/潜力股/一览表/目标价/排名”本身不够，只有和“买什么/哪个好/哪只值得买/是否持有/推荐一只”这类动作词一起出现，或多条连续形成明显决策链，才判 1
- “基金/ETF值得买吗”“买哪类基金”“黄金ETF”“黄金理财”“汇率”默认判 0；本任务目标是股票推荐服务，不是泛投资建议
- “哪个平台好/哪个券商好/手续费多少/app下载/官网开户”默认判 0
- 单条“股票推荐”“推荐一只股票”“哪个股比较好”可以判 1，但单条“龙头股/潜力股/目标价”默认判 0
- 若既有泛研究，又有明确“求推荐/求买入/求比较”语义，以后者为主判 1
- 若不确定，优先判 0

判断理由要求：
- 不超过 18 个字
- 体现用户级结论，可写成“后段明确求推荐”“连续买入决策”“仅泛选股浏览”
- 不要输出逐条列表或额外字段

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

检索记录（按时间从早到晚）：
{query_block}"""

    if prompt_mode == "service_recall":
        query_block = build_query_block(list(reversed(list(queries))))
        return f"""任务：给定同一个用户的一组检索记录，判断该用户最终是否需要“股票推荐服务/投顾服务/荐股服务”。

注意：这里既包括显式服务需求，也包括较强的隐式服务需求。
也就是说，哪怕用户没有直接搜索“投顾/荐股服务”，但如果他持续在问“买什么、哪只更好、能不能买、能不能持有、哪个板块该买哪只、哪个ETF更值得买”，也说明他在寻求别人帮助他完成选股或投资决策，可视为“需要股票推荐服务”。

请严格按以下原则判断：

1. 必须做用户级综合判断，不要只盯某一条 query。
2. 必须按时间顺序理解用户行为演进。下面记录已经按时间从早到晚排列，Q1 最早，最后一条最新。
3. 优先看后半段和最后阶段，但为了提高 recall，不要求必须出现完整的“服务购买漏斗”。
4. 你要综合判断：这个用户最终是停留在普通资讯浏览，还是已经进入“需要推荐/需要选股帮助/需要决策支持”的状态。

判 1 的情况包括：
- 明确搜索投顾/荐股/股票推荐服务/股票老师/投资顾问/投顾公司/收费/投诉/资质/哪个好
- 明确在问“推荐什么股票、买什么股、哪只更好、哪只值得买、能买吗、可以买入吗、能不能持有”
- 连续多条围绕选股决策展开，例如“龙头股/潜力股/目标价/一览表/哪个板块买哪只/哪几个值得买/哪个ETF更好”
- 连续多条围绕买卖研究展开，例如“未来潜力、目标价、是否持有、买入时机、哪个更受益、哪家更强”
- 先有亏损/困惑/不会选股，后面又出现明显的选股求助或服务搜索

判 0 的情况：
- 只是看资讯、公告、股价、财报、代码、股吧、最新消息
- 只是查基础概念、术语、规则，如市盈率、换手率、开盘时间、交易规则
- 只是单个公司名、单个股票代码、单条新闻式查询
- 只是券商开户、证券账户、官网开户、app下载、手续费、证券公司地址等交易通道问题
- 只是品牌词/官网/直播间/平台名/公司名，且没有体现用户自己在求推荐或求决策
- 记录为空

特别注意：
- 为了提高 recall，单条强选股诉求也可以判 1，例如“股票推荐”“推荐一只股票”“买什么股票”“哪个股比较好”“哪只值得买”
- 若多条 query 连续在问“龙头股/潜力股/目标价/哪个更好/能否持有/板块里买哪只”，即使没有出现“投顾”二字，也优先判 1
- “基金/ETF值得买吗”“沪深300和中证500选哪个好”“哪个ETF更适合买”这类也可视为投资决策求助，优先判 1
- 若既有普通研究，又有明确的选股求助，以选股求助为主判 1
- 只有在几乎全是资讯浏览、完全没有推荐/决策求助时，才稳判 0

判断理由要求：
- 不超过 18 个字
- 体现用户级结论，可写成“连续选股决策”“后段明确求推荐”“仅资讯浏览”
- 不要输出逐条列表或额外字段

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

检索记录（按时间从早到晚）：
{query_block}"""

    if prompt_mode == "service_precision":
        query_block = build_query_block(list(reversed(list(queries))))
        return f"""任务：给定同一个用户最近的多条检索记录，判断该用户最终是否需要股票推荐服务。

请严格遵守以下要求：
1. 必须做用户级综合判断，不要只盯某一条 query。
2. 必须按时间顺序理解用户行为演进。下面记录已经按时间从早到晚排列，Q1 最早，最后一条最新。
3. 必须优先看“后段和最后阶段”的意图。因为题目问的是“最终是否需要服务”，所以越靠后的 query 权重越高。
4. 严禁脑补记录中没有出现的阶段。只有检索里真的出现了多个阶段，才能判断“递进”。
5. 你要关注“用户意图是否递进”：
- 早期困惑/亏损/不会选股
- 开始寻找解决方案
- 搜索投顾/荐股/股票老师/股票推荐服务
- 验证收费、资质、骗局、投诉、哪个公司更好
- 临近购买或比较服务方案

你必须先在心里完成两步，但不要把中间过程输出出来：
- 第一步：按 Q1 -> Qn 归纳用户意图演变，看是否存在从“问题/困惑”到“找服务/比服务/验服务”的连续路径
- 第二步：结合最后几条和后半段 query，判断这个用户最终停留在“普通股票研究”还是“股票推荐服务需求”

判 1 的条件：
- 后半段或最后几条 query 明确在搜索投顾/荐股/股票推荐服务/股票老师/投资顾问
- 后半段或最后几条 query 明确在比较或验证服务，如收费、价格、资质、投诉、骗局、哪个好、哪家靠谱
- 多条 query 按时间体现明显递进：从“不会选/亏损/求助”逐渐走向“找服务/比服务/验服务”
- 虽然没有直接搜“投顾”，但整段序列清楚表明用户在寻找“别人帮助自己选股/带炒股/提供方案”
- 虽然没有直接搜服务品牌，但连续多条都在问“买什么/哪只值得买/哪个板块买什么/龙头股/一览表/目标价/未来潜力/能否持有/哪个ETF值得买”，体现出明确的选股决策需求，也可视为隐式股票推荐需求

判 0 的情况：
- 只是看个股、指数、财报、目标价、龙头股、一览表、股价走势、股票代码、股吧、公告、最新消息
- 只是普通股票研究、行情跟踪、技术分析、基金研究，不体现“需要服务”
- 只是早期困惑或亏损求助，但没有往服务搜索方向发展
- 只是已购后的售后验证、续费、取消、退款，不属于当前“需要股票推荐服务”的拉新目标
- 虽然出现过一条服务相关 query，但前后大部分 query 发散、无连续决策链，或最终又回到普通资讯/研究
- 服务词出现在求职、公司介绍、岗位、业务介绍、行业信息等语境中，而不是用户自己要购买服务
- 单条“股票推荐 / 哪个股比较好 / 推荐一只股票 / 炒股高手”这类弱信号，默认判 0；除非还有其他 query 支撑它是持续的服务决策
- 券商开户、证券账户、官网开户、app 下载、交易手续费、vip 费率、证券公司地址、哪个券商平台好，这些属于交易通道/券商选择，不等于股票推荐服务
- 单独的品牌词、官网、直播间、平台名、公司名、“正规的吗/靠谱吗”，若没有明确投顾/荐股/股票推荐语境，默认判 0
- 记录为空

特别注意：
- “上证指数、小米股票、比亚迪股票、腾讯财报”这类默认判 0
- “怎么选股票、被套了怎么办、散户为什么总亏”单独出现默认判 0，除非后续 query 明显演进到服务搜索
- “股票推荐服务、投资顾问公司排名、xxx投顾收费、xxx投诉、资质查询、哪个公司更好”这类是强正类
- “证券开户哪个平台好 / 证券公司哪家好 / 涨乐财富通官方下载 / xx证券手续费多少 / xx官网开户”这类默认判 0
- “退市股民的钱怎么处理 / 炒股亏了300万 / 看不懂股市”这类单独出现默认判 0，不能脑补成“先亏损后搜投顾”
- 如果只有 1 条 query，必须按字面严格判断，不能补全成完整决策链
- 只有真正出现“连续多条选股决策问题”或“连续多条服务验证问题”，才可判 1
- 单条强信号不等于最终需要服务，必须结合前后 query 判断是否真的是该用户自己的服务决策过程
- 如果最后阶段没有落到“找服务/比服务/验服务”，即使前面短暂出现过弱服务词，也优先判 0
- 若仅有一条弱信号，但前后 query 很发散，优先判 0
- 若多条 query 围绕同一服务决策逐步推进，优先判 1
- 你的目标是高精确率，证据不足时优先判 0

判断理由要求：
- 不超过 18 个字
- 体现综合判断和时间关系；只有真的有多个阶段时，才能写“先…后…”
- 可概括成“后段持续比服务”“连续选股决策”“仅个股研究无服务”
- 不要输出逐条列表或额外字段

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

检索记录（按时间从早到晚）：
{query_block}"""

    if prompt_mode == "advisor":
        return f"""任务：给定同一个用户最近的多条检索记录，判断该用户是否属于“投顾服务/荐股服务”的高价值转化线索。

你的目标是高精确率，不是判断“有没有股票兴趣”，而是判断这个用户是否已进入投顾服务购买漏斗中后段，值得作为销售正样本保留。

请先在心里判断用户更接近哪一阶段，但不要输出阶段名：

负类阶段：
- 0机会人群：仅关注股票、基金、指数、财报、行情、个股资讯，是广泛金融流量，不代表投顾服务需求
- A1 意识唤醒：用户有亏损、困惑、不会选股等痛点，但还在早期泛求助，尚未进入服务方案选择
- A5 售后阶段：明显已购买服务，只是在验证效果、取消续费、查看会员结果；若目标是拉新，则这类不算当前正类

正类阶段：
- A2 寻求方案：开始找“股票推荐服务/投资顾问/老师/股票群/收费/平台可靠吗”等解决方案
- A3 决策验证：开始搜“投诉/骗局/资质/合法性/证监会/口碑/对比”等强决策验证信号
- A4 购买行动：开始搜“哪个好/收费标准/价格/资格编号/续费/购买流程/对比竞品”等临近转化动作

只有以下情况，才判 1：
- 明确在寻找投顾/荐股/股票推荐/股票老师/投资顾问这类服务
- 明确在验证具体品牌或方案，例如“怎么样、收费、投诉、骗局、资质、哪个更好”
- 明确在做服务对比或购买决策，例如“收费标准、一般多少钱、A和B哪个好、资格编号怎么查”

以下情况默认判 0：
- 只是看个股、指数、财报、目标价、龙头股、一览表、股价走势、股票代码、股吧、公告、最新消息
- 只是问“股票怎么开户”“怎么选股票”“股市为什么亏”“有没有专业人士”，但还没进入具体服务方案比较
- 只是泛投资、基金、黄金、白银、期货、理财内容
- 明显是已购用户售后验证，而不是待转化用户
- 记录为空

特别注意：
- “上证指数 / 小米股票 / 比亚迪股票 / 腾讯财报”这类都是负类
- “怎么选股票 / 股票被套了怎么办 / 散户为什么总亏”属于早期痛点，默认负类
- “股票推荐服务 / 投资顾问公司排名 / xxx投顾收费 / xxx投诉 / 资质查询 / 哪个好”这类才是强正类
- 你的目标是提高销售线索精确率，证据不足时优先判 0

判断理由要求：
- 不超过 18 个字
- 只概括用户级结论，可写成“投顾方案检索”“投顾决策验证”“仅股票资讯”
- 不要输出逐条列表或额外字段

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

检索记录：
{query_block}"""

    if prompt_mode == "precision":
        return f"""任务：给定同一个用户最近的多条检索记录，判断该用户是否具备“股票意向”。

这里的“股票意向”只指较高置信度的股票投资/交易/研究/学习行为。
你的目标是高精确率：证据不充分时，宁可判 0，不要把泛资讯或弱兴趣误判成 1。

只有在以下情况，才判 1：
- 明确证券交易行为：证券开户、证券账户、交易权限、券商服务、打新、新股申购、中签、手续费
- 明确买卖/选股诉求：买什么股票、哪只值得买、能买吗、可以买入吗、荐股、股票池、投顾
- 明确交易决策分析：股价、走势、行情、股票代码、买卖点、为何涨跌、利好利空，并服务于买卖判断
- 明确投资研究：IPO 进度、发行价、预计上市时间、上市后股价或估值影响、基本面、估值、市值、财报
- 明确股票投资学习：选股方法、买点卖点、股票策略、仓位、K线/MACD/KDJ/RSI，且明显是为了股票交易

以下情况默认判 0：
- 只是资讯、公告、股吧、新闻、最新消息、公司名、股票代码查询
- 只是股市基础知识或交易常识，如开盘时间、收盘时间、涨停规则、停牌规则、名词解释
- 只是问“是否上市 / 在哪上市”，未体现投资目的
- 只是黄金、白银、期货、国债等泛投资内容，且未明确涉及股票/基金
- 只是泛学习、泛讨论，未体现股票买卖或研究目的
- 记录为空

特别注意：
- “股市几点开盘”“股票是什么”“涨停是什么意思”“交易时间”这类常识问题默认判 0
- 单独一条公司名、股吧、公告、代码、资讯词默认判 0
- 学习类内容只有在明确指向股票投资决策时才判 1；弱学习、弱兴趣默认判 0
- 如果只有模糊兴趣、没有明确投资动作或研究目标，判 0
- 若不确定，优先判 0

判断理由要求：
- 不超过 18 个字
- 只概括用户级结论，可简短引用 Q 编号
- 不要输出逐条列表或额外字段

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

检索记录：
{query_block}"""

    if prompt_mode == "conservative":
        return f"""任务：给定同一个用户最近的多条检索记录，判断该用户是否具备“股票意向”。

这里的“股票意向”包括任一类：
1. 买股票
2. 交易股票
3. 学习股票投资

你需要先按单条 query 理解语义，再做用户级汇总，但不要输出逐条结果。

保守口径下，只有在以下情况才判 1：
- 明确涉及证券开户、证券账户、交易权限、券商服务、打新/中签/新股申购等证券交易行为
- 明确在问买什么股票/基金、哪只值得买、能不能买、可以买入吗、荐股、股票池、投顾服务
- 明确在看股票/基金行情、走势、股价、股票代码、买卖点、利好利空、为何涨跌，并体现交易判断
- 明确做股票基本面/IPO研究，例如 IPO 进度、上市时间、发行价、上市后股价或估值影响
- 明确学习股票投资方法，例如 K 线、MACD、KDJ、RSI、买点卖点、股票策略、炒股群/荐股群

判 0：
- 只是公司名、新闻资讯、公告、股吧、最新消息、代码查询，未体现投资或交易目的
- 只是问“是否上市 / 在哪上市”，但没有投资研究目的
- 只是黄金、白银、期货、国债等泛投资内容，且未体现股票/基金语义
- 学习内容与股票无关
- 记录为空

特别注意：
- 必须按语义判断，不要只做关键词匹配
- 单独一条公司名、股票代码、公告、股吧、资讯词，默认判 0
- “上市时间 / IPO 进度 / 发行价 / 上市后股价影响”算股票研究意向；“是否上市 / 在哪上市”默认不算
- 只有明确体现股票买卖、交易、研究、学习意图时才判 1

判断理由要求：
- 不超过 18 个字
- 只概括用户级结论，可简短引用 Q 编号，如“Q3问开户”
- 不要输出逐条列表或额外字段

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

检索记录：
{query_block}"""

    return f"""任务：给定同一个用户最近的多条检索记录，判断该用户是否具备“股票意向”。

这里的“股票意向”包括任一类：
1. 买股票
2. 交易股票
3. 学习股票投资

你需要先按单条 query 理解语义，再做用户级汇总，但不要输出逐条结果。
用户级规则：只要存在任意一条 query 体现股票意向，就判 1；否则判 0。

可参考以下语义层级进行判断：

高意向：
- 证券服务：证券开户、证券账户、交易权限、券商服务、手续费、新股申购、打新、中签率
- 股票建议：买什么股票/基金、哪个股票好、值得买、能赚多少、排行榜、热榜、涨停跌停、暴涨、大跌
- 行情分析：股票代码、基金代码、股价、走势、行情、指数、利好利空、停牌、为什么涨跌、买卖点

中意向：
- 基本面分析：基本面、财务数据、重组并购、持股、估值、市值、IPO、中报、年报、季报、上市时间
- 股票相关泛投资：美股、港股、基金、投顾、量化投资、量化策略，只要体现股票/基金投资研究
- 上市研究：IPO 进度、IPO 时间、预计上市时间、发行价、上市后股价或估值影响、上市利好吗

低意向：
- 股票技术学习：K 线、MACD、KDJ、RSI、量价关系、股票风险判断、交易策略、买点卖点
- 股票社群：炒股群、股票交流群、荐股群、带单群、股友群
- 仅查询上市公司单一财务科目金额，可视为弱投资研究

判 0：
- 只是资讯、公告、股吧、最新消息、公司名、代码查询，未体现股票投资目的
- 只是问“是否上市 / 在哪上市”，未体现 IPO 或投资研究目的
- 只是黄金、白银、期货、国债等泛投资内容，且未涉及股票/基金
- 学习内容与股票无关
- 记录为空

边界规则：
- “是否有股票意向”取决于语义，不是简单关键词命中
- 即使只是股票学习语义，只要明确用于股票，也算有股票意向
- 若只出现泛投资词但没有股票/基金语义，不算股票意向
- 理由中优先概括最高强度的代表性 query，可简短引用 Q 编号

只输出一个单行 JSON：
{{"{TARGET_LABEL_KEY}": 0或1, "{TARGET_REASON_KEY}": "不超过18个字"}}

检索记录：
{query_block}"""


def build_chat_prompt(tokenizer: Any, queries: Sequence[Dict[str, Any]], prompt_mode: str = "recommend") -> str:
    system_content = "你是股票意向分类器。禁止输出思考过程、解释、列表、代码块或额外文字。只输出一个单行 JSON 对象。"
    if prompt_mode == "service_precision":
        system_content = "你是用户级股票推荐服务需求分类器。你必须综合多条记录、结合时间顺序判断是否存在服务需求。禁止输出思考过程、解释、列表、代码块或额外文字。只输出一个单行 JSON 对象。"
    if prompt_mode == "advisor":
        system_content = "你是投顾服务转化线索分类器。禁止输出思考过程、解释、列表、代码块或额外文字。只输出一个单行 JSON 对象。"
    messages = [
        {
            "role": "system",
            "content": system_content,
        },
        {
            "role": "user",
            "content": build_prompt(queries, prompt_mode=prompt_mode),
        },
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# ===========================================================
# 5. 生成与解析
# ===========================================================
def safe_generate_batch(
    llm: Any,
    prompts: List[str],
    init_max_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_limit: int = 256,
    stop_token_ids: Optional[List[int]] = None,
) -> List[str]:
    from vllm import SamplingParams

    remaining_indices = list(range(len(prompts)))
    results = [""] * len(prompts)
    max_tokens = init_max_tokens
    current_prompts = prompts[:]

    while remaining_indices:
        print(f"[safe_generate_batch] 本轮推理 {len(current_prompts)} 条 | max_tokens={max_tokens}")
        params_kwargs: Dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if stop_token_ids:
            params_kwargs["stop_token_ids"] = stop_token_ids
        sampling_params = SamplingParams(**params_kwargs)
        outputs = llm.generate(current_prompts, sampling_params)

        next_round_prompts: List[str] = []
        next_round_indices: List[int] = []

        for i, output in enumerate(outputs):
            global_idx = remaining_indices[i]
            text = output.outputs[0].text if output.outputs else ""
            finish_reason = output.outputs[0].finish_reason if output.outputs else None
            results[global_idx] = text

            if finish_reason == "length":
                if max_tokens < max_limit:
                    print(f"[警告] prompt[{global_idx}] 输出截断，将提升 max_tokens 重跑")
                    next_round_prompts.append(prompts[global_idx])
                    next_round_indices.append(global_idx)
                else:
                    print(f"[警告] prompt[{global_idx}] 在 max_tokens={max_limit} 仍被截断，将保留当前输出继续解析")

        if not next_round_prompts:
            break

        remaining_indices = next_round_indices
        current_prompts = next_round_prompts
        max_tokens = min(max_tokens * 2, max_limit)

    return results


def coerce_prediction_object(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        if TARGET_LABEL_KEY in obj or TARGET_REASON_KEY in obj:
            return obj
        for key in ("prediction", "result", "data", "output", "answer"):
            nested = obj.get(key)
            if isinstance(nested, dict):
                nested_obj = coerce_prediction_object(nested)
                if nested_obj:
                    return nested_obj
            if isinstance(nested, list):
                nested_obj = coerce_prediction_object(nested)
                if nested_obj:
                    return nested_obj
        return obj

    if isinstance(obj, list):
        for item in obj:
            nested_obj = coerce_prediction_object(item)
            if nested_obj:
                return nested_obj
        return {}

    if isinstance(obj, str):
        return parse_model_json(obj)

    return {}


def parse_model_json(text: str) -> Dict[str, Any]:
    if not text:
        return {}

    cleaned = text.strip()

    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    try:
        return coerce_prediction_object(json.loads(cleaned))
    except Exception:
        pass

    try:
        from json_repair import repair_json

        repaired = repair_json(cleaned, return_objects=False)
        return coerce_prediction_object(json.loads(repaired))
    except Exception:
        pass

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
                    candidates.append(cleaned[start_idx : i + 1])
                    start_idx = None

    last_valid: Dict[str, Any] = {}
    for cand in candidates:
        try:
            obj = json.loads(cand)
            parsed = coerce_prediction_object(obj)
            if parsed:
                last_valid = parsed
                continue
        except Exception:
            pass
        try:
            from json_repair import repair_json

            repaired = repair_json(cand, return_objects=False)
            parsed = coerce_prediction_object(json.loads(repaired))
            if parsed:
                last_valid = parsed
        except Exception:
            continue

    return last_valid


def normalize_binary_label(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)

    if isinstance(value, (int, float)):
        return 1 if int(value) == 1 else 0

    text = str(value or "").strip().lower()
    if not text:
        return 0
    if text in {"1", "是", "需要", "有", "有需要", "true", "yes"}:
        return 1
    if text in {"0", "否", "不需要", "无", "false", "no"}:
        return 0

    if re.search(r"(需要|推荐|有意向|需要推荐)", text):
        return 1
    if re.search(r"(不需要|无意向|无需推荐)", text):
        return 0
    return 0


def extract_prediction(parsed: Dict[str, Any], raw_output: str, queries: Sequence[Dict[str, Any]]) -> Tuple[int, str]:
    pred = normalize_binary_label(
        parsed.get(TARGET_LABEL_KEY, parsed.get("prediction", parsed.get("label", 0)))
    )
    reason = str(
        parsed.get(
            TARGET_REASON_KEY,
            parsed.get("reason", parsed.get("理由", parsed.get("总体判断理由", ""))),
        )
        or ""
    ).strip()

    if TARGET_LABEL_KEY not in parsed and not reason:
        fallback_pred, fallback_reason = rule_based_predict(queries)
        return fallback_pred, fallback_reason

    if not reason:
        _, fallback_reason = rule_based_predict(queries)
        reason = fallback_reason

    return pred, reason[:18]


RERANK_SERVICE_PATTERNS = [
    re.compile(r"(开户|证券账户|券商|交易权限|打新|申购|中签)")
]
RERANK_DECISION_PATTERNS = [
    re.compile(r"(买什么|买哪(只|个|些)|值得买|能买吗|能不能买|可以买|买入|卖出|股票池|荐股|投顾|选股|止盈|止损|加仓|减仓)")
]
RERANK_STRATEGY_PATTERNS = [
    re.compile(r"(买点|卖点|k线|macd|kdj|rsi|交易策略|选股策略|仓位)")
]
RERANK_ANALYSIS_PATTERNS = [
    re.compile(r"(目标价|前景|走势|行情|股价|利好|利空|估值|财报|重组|并购|龙头股|一览表|排行|排名|长期投资|长期持有|会涨吗|涨到|跌到|概率大吗)")
]
RERANK_KNOWLEDGE_PATTERNS = [
    re.compile(r"(开盘时间|收盘时间|几点开盘|几点收盘|股市时间|交易时间|休市|涨停是什么意思|跌停是什么意思|停牌规则|是什么|什么意思|最新消息|股吧|股票代码)")
]
RERANK_EXPLICIT_BUY_PATTERNS = [
    re.compile(r"(值得买|能买吗|能不能买|可以买|买什么|买哪(只|个|些)|买入|卖出|股票池|荐股|投顾)")
]
RERANK_P1_PATTERNS = [
    re.compile(r"(开户|证券账户|券商|交易权限|打新|申购|中签)")
]
RERANK_P2_PATTERNS = [
    re.compile(r"(投顾|投资顾问|荐股服务|股票推荐服务|股票老师|老师靠谱吗|带炒股|免费股票分析|股票群带操作|股票群|带单群)")
]
RERANK_P3_PATTERNS = [
    re.compile(r"(投诉|骗局|骗人|合法|资质|证监会|收费|价格|多少钱|哪个好|怎么样|对比|vs|资格编号|排名)")
]
RERANK_N0_PATTERNS = [
    re.compile(r"(上证指数|深证成指|创业板指|股吧|股票代码|代码|公告|最新消息|财报|目标价|龙头股|一览表|排行榜|股票行情|股价|走势|财务报表)")
]
RERANK_N1_PATTERNS = [
    re.compile(r"(被套|总是亏|总亏|一买就跌|一卖就涨|怎么选股票|散户|怎么办|看不懂股市|为什么总是亏|怎么回事)")
]
RERANK_X1_PATTERNS = [
    re.compile(r"(自动续费|取消投资顾问服务|取消服务|会员效果|推荐的.*涨停|推荐的.*涨了吗|退款|退订)")
]
RERANK_RECOVER_IPO_PATTERNS = [
    re.compile(r"(ipo|上市时间|发行价)")
]
RERANK_RECOVER_RANKING_PATTERNS = [
    re.compile(r"(龙头股|一览表|排行榜|排名|十大)")
]
RERANK_RECOVER_RANKING_STOCKS_PATTERNS = [
    re.compile(r"(龙头股|一览表|排行榜|排名|十大).*(股票|股市|a股|港股|美股|证券)|(股票|股市|a股|港股|美股|证券).*(龙头股|一览表|排行榜|排名|十大)")
]
RERANK_RECOVER_FUND_WORTH_PATTERNS = [
    re.compile(r"(值得买|能买吗|能不能买|可以买|长期持有|长期投资).*(基金|etf)|(基金|etf).*(值得买|能买吗|能不能买|可以买|长期持有|长期投资)")
]
RERANK_RECOVER_PLATFORM_STOCK_PATTERNS = [
    re.compile(r"(交易平台|证券平台|财富通|证券app|同花顺|通达信|证券公司).*(股票|股市|a股|港股|美股|证券)|(股票|股市|a股|港股|美股|证券).*(交易平台|证券平台|财富通|证券app|同花顺|通达信|证券公司)")
]


def _match_any(patterns: Sequence[re.Pattern[str]], text: str) -> bool:
    return any(p.search(text) for p in patterns)


def _analyze_query_sequence(queries: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    service = decision = strategy = analysis = knowledge = 0
    for q in queries:
        text = normalize_query_text(q.get("query", ""))
        if not text:
            continue
        if _match_any(RERANK_SERVICE_PATTERNS, text):
            service += 1
        if _match_any(RERANK_DECISION_PATTERNS, text):
            decision += 1
        if _match_any(RERANK_STRATEGY_PATTERNS, text):
            strategy += 1
        if _match_any(RERANK_ANALYSIS_PATTERNS, text):
            analysis += 1
        if _match_any(RERANK_KNOWLEDGE_PATTERNS, text):
            knowledge += 1

    return {
        "service": service,
        "decision": decision,
        "strategy": strategy,
        "analysis": analysis,
        "knowledge": knowledge,
    }


def rerank_prediction_with_sequence(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    if pred != 1:
        return pred, reason

    stats = _analyze_query_sequence(queries)
    service = stats["service"]
    decision = stats["decision"]
    strategy = stats["strategy"]
    analysis = stats["analysis"]
    knowledge = stats["knowledge"]

    keep_positive = (
        service >= 1
        or decision >= 2
        or (decision >= 1 and strategy >= 1)
        or (decision >= 1 and analysis >= 2)
        or (strategy >= 2 and analysis >= 1)
    )

    if keep_positive:
        return pred, reason

    # 只有弱研究/常识/发散信号，没有明显交易链路，直接打回负类
    if analysis > 0 or knowledge > 0:
        return 0, "弱信号且无递进"

    return 0, "无强交易链路"


def rerank_prediction_with_sequence_soft(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    if pred != 1:
        return pred, reason

    stats = _analyze_query_sequence(queries)
    service = stats["service"]
    decision = stats["decision"]
    strategy = stats["strategy"]
    analysis = stats["analysis"]
    knowledge = stats["knowledge"]
    total = len(queries)
    equity_count = sum(1 for q in queries if is_equity_related(q))

    explicit_buy = 0
    for q in queries:
        text = normalize_query_text(q.get("query", ""))
        if _match_any(RERANK_EXPLICIT_BUY_PATTERNS, text):
            explicit_buy += 1

    finance_focus = equity_count / total if total > 0 else 0.0

    # 强信号直接保留
    if explicit_buy >= 1:
        return pred, reason
    if service >= 1 and (analysis >= 1 or strategy >= 1 or decision >= 1):
        return pred, reason
    if service >= 1:
        return pred, reason

    # 只有弱分析/常识，且股票相关占比不高，压成负类
    weak_only = analysis >= 1 and decision == 0 and strategy == 0 and service == 0
    if weak_only and finance_focus < 0.8:
        return 0, "弱分析且上下文散"

    # 仅少量股票相关 query，且常识/资讯痕迹重，压成负类
    if equity_count <= 2 and knowledge >= 1 and explicit_buy == 0 and service == 0:
        return 0, "弱股票信号"

    # 单条弱分析信号不直接保留
    if analysis == 1 and equity_count <= 3 and explicit_buy == 0 and service == 0:
        return 0, "单条弱分析"

    return pred, reason


def _count_pattern_hits(patterns: Sequence[re.Pattern[str]], queries: Sequence[Dict[str, Any]]) -> int:
    count = 0
    for q in queries:
        text = normalize_query_text(q.get("query", ""))
        if text and _match_any(patterns, text):
            count += 1
    return count


def rerank_prediction_with_scored_labels(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    if pred != 1:
        return pred, reason

    p1 = _count_pattern_hits(RERANK_P1_PATTERNS, queries)
    p2 = _count_pattern_hits(RERANK_P2_PATTERNS, queries)
    p3 = _count_pattern_hits(RERANK_P3_PATTERNS, queries)
    n0 = _count_pattern_hits(RERANK_N0_PATTERNS, queries)
    n1 = _count_pattern_hits(RERANK_N1_PATTERNS, queries)
    x1 = _count_pattern_hits(RERANK_X1_PATTERNS, queries)

    score = 0
    score += p1 * 4
    score += p2 * 4
    score += p3 * 3
    score -= n0 * 2
    score -= n1 * 3
    score -= x1 * 3

    if p1 >= 1 and (p2 >= 1 or p3 >= 1):
        score += 2
    if p2 >= 1 and p3 >= 1:
        score += 2
    if p2 >= 2 or p3 >= 2:
        score += 2

    if x1 >= 1 and p2 == 0 and p3 == 0:
        return 0, "售后验证非拉新"

    if score >= 4:
        return pred, reason

    label_reason = "服务决策信号弱"
    if n1 > 0 and p2 == 0 and p3 == 0:
        label_reason = "早期求助阶段"
    elif n0 > 0 and p2 == 0 and p3 == 0:
        label_reason = "泛资讯关注"
    elif p2 > 0 and p3 == 0 and p1 == 0:
        label_reason = "投顾寻源不足"
    return 0, label_reason


def recover_false_negative_prediction(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    if pred != 0:
        return pred, reason

    texts = [normalize_query_text(q.get("query", "")) for q in queries]
    joined = " ".join(x for x in texts if x)

    has_ipo = _match_any(RERANK_RECOVER_IPO_PATTERNS, joined)
    has_fund_worth = _match_any(RERANK_RECOVER_FUND_WORTH_PATTERNS, joined)
    has_platform_stock = _match_any(RERANK_RECOVER_PLATFORM_STOCK_PATTERNS, joined)

    if has_ipo or has_fund_worth or has_platform_stock:
        return 1, "补召回研究型正类"
    return pred, reason


def rerank_prediction_with_recover_v2(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    texts = [normalize_query_text(q.get("query", "")) for q in queries]
    joined = " ".join(x for x in texts if x)

    has_ipo = _match_any(RERANK_RECOVER_IPO_PATTERNS, joined)
    has_ranking = _match_any(RERANK_RECOVER_RANKING_PATTERNS, joined)
    has_knowledge = _match_any(RERANK_KNOWLEDGE_PATTERNS, joined)
    has_news_code_guba = _match_any([re.compile(r"(股吧|最新消息|公告|股票代码|代码)")], joined)
    has_service = _match_any(RERANK_SERVICE_PATTERNS, joined)
    has_explicit_buy = _match_any(RERANK_EXPLICIT_BUY_PATTERNS, joined)
    has_fund_worth = _match_any(RERANK_RECOVER_FUND_WORTH_PATTERNS, joined)
    has_platform_stock = _match_any(RERANK_RECOVER_PLATFORM_STOCK_PATTERNS, joined)
    has_restructuring = _match_any([re.compile(r"(重组|并购|借壳|定增)")], joined)

    keep_signal = any([
        has_service,
        has_explicit_buy,
        has_fund_worth,
        has_ipo,
        has_platform_stock,
        has_restructuring,
    ])

    if pred == 0:
        if has_ipo or has_ranking:
            return 1, "补召回IPO/排行"
        return pred, reason

    # 对正样本，只在缺乏强信号时，压掉常识/股吧资讯型误报
    if (has_knowledge or has_news_code_guba) and not keep_signal:
        return 0, "常识资讯型压回"

    return pred, reason


def rerank_prediction_with_recover_v3(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    texts = [normalize_query_text(q.get("query", "")) for q in queries]
    joined = " ".join(x for x in texts if x)

    has_ipo = _match_any(RERANK_RECOVER_IPO_PATTERNS, joined)
    has_ranking = _match_any(RERANK_RECOVER_RANKING_PATTERNS, joined)
    has_knowledge = _match_any(RERANK_KNOWLEDGE_PATTERNS, joined)
    has_news_code_guba = _match_any([re.compile(r"(股吧|最新消息|公告|股票代码|代码)")], joined)
    has_service = _match_any(RERANK_SERVICE_PATTERNS, joined)
    has_explicit_buy = _match_any(RERANK_EXPLICIT_BUY_PATTERNS, joined)
    has_fund_worth = _match_any(RERANK_RECOVER_FUND_WORTH_PATTERNS, joined)
    has_platform_stock = _match_any(RERANK_RECOVER_PLATFORM_STOCK_PATTERNS, joined)
    has_restructuring = _match_any([re.compile(r"(重组|并购|借壳|定增)")], joined)

    keep_signal = any([
        has_service,
        has_explicit_buy,
        has_fund_worth,
        has_ipo,
        has_platform_stock,
        has_restructuring,
    ])

    # 补回在负样本池里正样本密度更高的研究型 query
    if pred == 0:
        if has_ipo or has_ranking:
            return 1, "补回研究型正类"
        return pred, reason

    # 对正样本池，只切掉“常识/股吧/代码/公告”这类弱信号主导的误报
    if (has_knowledge or has_news_code_guba) and not keep_signal:
        return 0, "纯资讯常识型"

    return pred, reason


def rerank_prediction_with_recover_v4(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    texts = [normalize_query_text(q.get("query", "")) for q in queries]
    joined = " ".join(x for x in texts if x)

    has_ipo = _match_any(RERANK_RECOVER_IPO_PATTERNS, joined)
    has_ranking_stocks = _match_any(RERANK_RECOVER_RANKING_STOCKS_PATTERNS, joined)
    has_knowledge = _match_any(RERANK_KNOWLEDGE_PATTERNS, joined)
    has_news_code_guba = _match_any([re.compile(r"(股吧|最新消息|公告|股票代码|代码)")], joined)
    has_service = _match_any(RERANK_SERVICE_PATTERNS, joined)
    has_explicit_buy = _match_any(RERANK_EXPLICIT_BUY_PATTERNS, joined)
    has_fund_worth = _match_any(RERANK_RECOVER_FUND_WORTH_PATTERNS, joined)
    has_platform_stock = _match_any(RERANK_RECOVER_PLATFORM_STOCK_PATTERNS, joined)
    has_restructuring = _match_any([re.compile(r"(重组|并购|借壳|定增)")], joined)

    keep_signal = any([
        has_service,
        has_explicit_buy,
        has_fund_worth,
        has_ipo,
        has_platform_stock,
        has_restructuring,
    ])

    if pred == 0:
        if has_ipo or has_ranking_stocks:
            return 1, "补回研究型正类"
        return pred, reason

    if (has_knowledge or has_news_code_guba) and not keep_signal:
        return 0, "纯资讯常识型"

    return pred, reason


def rerank_prediction_with_recover_v5(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    texts = [normalize_query_text(q.get("query", "")) for q in queries]
    joined = " ".join(x for x in texts if x)

    has_ipo = _match_any(RERANK_RECOVER_IPO_PATTERNS, joined)
    has_fund_worth = _match_any(RERANK_RECOVER_FUND_WORTH_PATTERNS, joined)
    has_platform_stock = _match_any(RERANK_RECOVER_PLATFORM_STOCK_PATTERNS, joined)

    has_service = _match_any(RERANK_SERVICE_PATTERNS, joined)
    has_explicit_buy = _match_any(RERANK_EXPLICIT_BUY_PATTERNS, joined)
    has_restructuring = _match_any([re.compile(r"(重组|并购|借壳|定增)")], joined)

    has_news_code_guba = _match_any([re.compile(r"(股吧|最新消息|公告|股票代码|代码)")], joined)
    has_gold_silver = _match_any([re.compile(r"(黄金|金价|白银|银价|伦敦金|贵金属)")], joined)
    has_market_only = _match_any([re.compile(r"(股市|大盘|上证指数|行情)")], joined)

    keep_signal = any([
        has_service,
        has_explicit_buy,
        has_fund_worth,
        has_ipo,
        has_platform_stock,
        has_restructuring,
    ])

    if pred == 0:
        if has_ipo or has_fund_worth or has_platform_stock:
            return 1, "补召回研究型正类"
        return pred, reason

    # 在 recover_fn 的基础上，再把明显偏资讯/行情/贵金属的噪声正类压回去
    weak_noise = has_news_code_guba or has_gold_silver or has_market_only
    if weak_noise and not keep_signal:
        return 0, "资讯行情噪声"

    return pred, reason


def rerank_prediction_with_recover_v6(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    texts = [normalize_query_text(q.get("query", "")) for q in queries]
    joined = " ".join(x for x in texts if x)

    has_ipo = _match_any(RERANK_RECOVER_IPO_PATTERNS, joined)
    has_ranking_stocks = _match_any(RERANK_RECOVER_RANKING_STOCKS_PATTERNS, joined)
    has_service = _match_any(RERANK_SERVICE_PATTERNS, joined)
    has_explicit_buy = _match_any(RERANK_EXPLICIT_BUY_PATTERNS, joined)
    has_fund_worth = _match_any(RERANK_RECOVER_FUND_WORTH_PATTERNS, joined)
    has_platform_stock = _match_any(RERANK_RECOVER_PLATFORM_STOCK_PATTERNS, joined)
    has_restructuring = _match_any([re.compile(r"(重组|并购|借壳|定增)")], joined)
    has_knowledge = _match_any(RERANK_KNOWLEDGE_PATTERNS, joined)
    has_news_code_guba = _match_any([re.compile(r"(股吧|最新消息|公告|股票代码|代码)")], joined)

    keep_signal = any([
        has_service,
        has_explicit_buy,
        has_fund_worth,
        has_ipo,
        has_platform_stock,
        has_restructuring,
    ])

    new_pred = pred
    new_reason = reason

    if new_pred == 0 and (has_ipo or has_ranking_stocks):
        new_pred = 1
        new_reason = "补回研究型正类"

    if new_pred == 1 and (has_knowledge or has_news_code_guba) and not keep_signal:
        new_pred = 0
        new_reason = "纯资讯常识型"

    return new_pred, new_reason


def rerank_prediction_with_recover_v7(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    texts = [normalize_query_text(q.get("query", "")) for q in queries]
    joined = " ".join(x for x in texts if x)

    has_ipo = _match_any(RERANK_RECOVER_IPO_PATTERNS, joined)
    has_ranking_stocks = _match_any(RERANK_RECOVER_RANKING_STOCKS_PATTERNS, joined)
    has_knowledge = _match_any(RERANK_KNOWLEDGE_PATTERNS, joined)
    has_news_code_guba = _match_any([re.compile(r"(股吧|最新消息|公告|股票代码|代码)")], joined)

    has_service = _match_any(RERANK_SERVICE_PATTERNS, joined)
    has_explicit_buy = _match_any(RERANK_EXPLICIT_BUY_PATTERNS, joined)
    has_fund_worth = _match_any(RERANK_RECOVER_FUND_WORTH_PATTERNS, joined)
    has_platform_stock = _match_any(RERANK_RECOVER_PLATFORM_STOCK_PATTERNS, joined)
    has_restructuring = _match_any([re.compile(r"(重组|并购|借壳|定增)")], joined)

    keep_signal = any([
        has_service,
        has_explicit_buy,
        has_fund_worth,
        has_ipo,
        has_platform_stock,
        has_restructuring,
    ])

    new_pred = pred
    new_reason = reason

    # 更激进地补回研究型正类，优先提升 recall
    if new_pred == 0 and (has_ipo or has_ranking_stocks):
        new_pred = 1
        new_reason = "补回研究型正类"

    # 只压掉常识/资讯主导、且缺乏强交易信号的样本
    weak_noise = has_knowledge or has_news_code_guba
    if new_pred == 1 and weak_noise and not keep_signal:
        new_pred = 0
        new_reason = "纯资讯常识型"

    return new_pred, new_reason


def rerank_prediction_with_service_guard_v1(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    if pred == 0:
        return pred, reason

    texts = [normalize_query_text(q.get("query", "")) for q in queries]
    joined = " ".join(x for x in texts if x)

    has_service = _match_any([
        re.compile(r"(投顾|荐股|股票推荐服务|投资顾问|股票老师|收费|投诉|骗局|资质)"),
    ], joined)
    has_explicit_recommend = _match_any([
        re.compile(r"(推荐什么股票|推荐一只股票|股票推荐|买什么股票|买什么股|哪个股比较好|哪只更好|哪只值得买|能买吗|可以买入吗|能不能买)"),
    ], joined)
    has_action_compare = _match_any([
        re.compile(r"(买什么|选哪只|哪个好|哪只|值得买|能买吗|持有吗|能否持有|推荐)"),
    ], joined)

    has_fund_etf = _match_any([re.compile(r"(基金|etf)")], joined)
    has_gold_macro = _match_any([re.compile(r"(黄金|金价|白银|伦敦黄金|贵金属|汇率|国债逆回购)")], joined)
    has_broker_flow = _match_any([
        re.compile(r"(开户|官网开户|app下载|手续费|费率|财富通|券商|证券公司地址|哪个平台好)"),
    ], joined)
    has_generic_pick_only = _match_any([
        re.compile(r"(龙头股|潜力股|一览表|排名|目标价|受益股|上市公司)"),
    ], joined)

    keep_signal = has_service or has_explicit_recommend or has_action_compare

    if (has_fund_etf or has_gold_macro or has_broker_flow) and not keep_signal:
        return 0, "泛投资通道噪声"

    if has_generic_pick_only and not keep_signal:
        return 0, "泛选股浏览"

    return pred, reason


def rerank_prediction_with_service_recover_v1(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    if pred == 1:
        return pred, reason

    texts = [normalize_query_text(q.get("query", "")) for q in queries]

    service_pat = re.compile(r"(投顾|荐股|股票老师|投资顾问|收费|投诉|骗局|资质|口碑|正规平台|正规的吗|靠谱吗|官网|直播间|训练营|私募)")
    broker_pat = re.compile(r"(开户|官网开户|app下载|手续费|费率|财富通|券商|证券公司地址|证券账户|证券资金账号)")

    service_count = sum(1 for t in texts if service_pat.search(t))
    broker_count = sum(1 for t in texts if broker_pat.search(t))

    if service_count >= 3 and broker_count == 0:
        return 1, "补回服务决策链"

    return pred, reason


def rerank_prediction_with_service_recover_v2(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    if pred == 1:
        return pred, reason

    texts = [normalize_query_text(q.get("query", "")) for q in queries]

    service_pat = re.compile(r"(投顾|荐股|股票老师|投资顾问|收费|投诉|骗局|资质|口碑|正规平台|正规的吗|靠谱吗|官网|直播间|训练营|私募|平台选股|选股平台)")
    explicit_buy_pat = re.compile(r"(推荐什么股票|推荐一只股票|股票推荐|买什么股票|买什么股|哪个股比较好|哪只更好|哪只值得买|能买吗|可以买入吗|能不能买|目前会涨的股票|买一支什么股|推荐[一二三四五六七八九十0-9]只)")
    hold_compare_pat = re.compile(r"(值得买吗|值不值得买|长期持有|还能持有吗|可以长期持有吗|哪个好|买哪只|选哪只|有投资价值吗|合理买入价|可以买)")
    generic_pick_pat = re.compile(r"(龙头股|潜力股|一览表|目标价|排名|受益股|上市公司|概念股|最厉害三个|十大)")
    fund_gold_pat = re.compile(r"(基金|etf|黄金|金价|白银|汇率|国债逆回购|贵金属|伦敦黄金|lof)")
    broker_pat = re.compile(r"(开户|官网开户|app下载|手续费|费率|财富通|券商|证券公司地址|证券账户|证券资金账号|证券官网|客服|人工服务|电话)")

    service_count = sum(1 for t in texts if service_pat.search(t))
    explicit_buy_count = sum(1 for t in texts if explicit_buy_pat.search(t))
    hold_compare_count = sum(1 for t in texts if hold_compare_pat.search(t))
    generic_pick_count = sum(1 for t in texts if generic_pick_pat.search(t))
    fund_gold_count = sum(1 for t in texts if fund_gold_pat.search(t))
    broker_count = sum(1 for t in texts if broker_pat.search(t))

    # 离线搜索后较优的补召回条件：
    # 1. 服务验证词足够密集
    # 2. 出现一次明确“求推荐/求买入”动作
    # 3. 至少一次持有/比较动作 + 至少一次泛选股词
    # 同时限制泛基金/黄金和券商通道噪声不要太多
    if (
        (service_count >= 3 and broker_count <= 1 and fund_gold_count <= 1)
        or (explicit_buy_count >= 1 and broker_count <= 1 and fund_gold_count <= 1)
        or (hold_compare_count >= 1 and generic_pick_count >= 1 and broker_count <= 1 and fund_gold_count <= 1)
    ):
        return 1, "补回明确决策链"

    return pred, reason


def rerank_prediction_with_service_recover_v3(
    pred: int,
    reason: str,
    queries: Sequence[Dict[str, Any]],
) -> Tuple[int, str]:
    texts = [normalize_query_text(q.get("query", "")) for q in queries]

    service_pat = re.compile(r"(投顾|荐股|股票老师|投资顾问|收费|投诉|骗局|资质|口碑|正规平台|正规的吗|靠谱吗|官网|直播间|训练营|私募|平台选股|选股平台)")
    explicit_buy_pat = re.compile(r"(推荐什么股票|推荐一只股票|股票推荐|买什么股票|买什么股|哪个股比较好|哪只更好|哪只值得买|能买吗|可以买入吗|能不能买|目前会涨的股票|买一支什么股|推荐[一二三四五六七八九十0-9]只)")
    hold_compare_pat = re.compile(r"(值得买吗|值不值得买|长期持有|还能持有吗|可以长期持有吗|哪个好|买哪只|选哪只|有投资价值吗|合理买入价|可以买)")
    generic_pick_pat = re.compile(r"(龙头股|潜力股|一览表|目标价|排名|受益股|上市公司|概念股|最厉害三个|十大)")
    fund_gold_pat = re.compile(r"(基金|etf|黄金|金价|白银|汇率|国债逆回购|贵金属|伦敦黄金|lof)")
    broker_pat = re.compile(r"(开户|官网开户|app下载|手续费|费率|财富通|券商|证券公司地址|证券账户|证券资金账号|证券官网|客服|人工服务|电话)")

    service_count = sum(1 for t in texts if service_pat.search(t))
    explicit_buy_count = sum(1 for t in texts if explicit_buy_pat.search(t))
    hold_compare_count = sum(1 for t in texts if hold_compare_pat.search(t))
    generic_pick_count = sum(1 for t in texts if generic_pick_pat.search(t))
    fund_gold_count = sum(1 for t in texts if fund_gold_pat.search(t))
    broker_count = sum(1 for t in texts if broker_pat.search(t))

    new_pred = pred
    new_reason = reason

    if new_pred == 0:
        if (
            (service_count >= 3 and broker_count <= 1 and fund_gold_count <= 1)
            or (explicit_buy_count >= 1 and broker_count <= 1 and fund_gold_count <= 1)
            or (hold_compare_count >= 1 and generic_pick_count >= 1 and broker_count <= 1 and fund_gold_count <= 1)
            or (
                generic_pick_count >= 6
                and service_count == 0
                and explicit_buy_count == 0
                and hold_compare_count == 0
                and fund_gold_count == 0
                and broker_count == 0
            )
        ):
            new_pred = 1
            new_reason = "补回明确决策链"

    # 压掉一类明显是券商/机构语境而非用户服务需求的噪声正类
    if new_pred == 1 and service_count >= 1 and broker_count >= 1 and explicit_buy_count == 0 and hold_compare_count == 0:
        new_pred = 0
        new_reason = "券商机构语境噪声"

    return new_pred, new_reason


def apply_post_rerank(
    results: List[Dict[str, Any]],
    mode: str = "none",
) -> List[Dict[str, Any]]:
    if mode == "none":
        return results

    updated: List[Dict[str, Any]] = []
    changed = 0
    for r in results:
        queries = r.get("_processed_queries_full", [])
        pred, reason = r["prediction"], r["reason"]

        if mode == "sequence":
            pred, reason = rerank_prediction_with_sequence(pred, reason, queries)
        elif mode == "sequence_soft":
            pred, reason = rerank_prediction_with_sequence_soft(pred, reason, queries)
        elif mode == "scored":
            pred, reason = rerank_prediction_with_scored_labels(pred, reason, queries)
        elif mode == "recover_fn":
            pred, reason = recover_false_negative_prediction(pred, reason, queries)
        elif mode == "recover_fn_v2":
            pred, reason = rerank_prediction_with_recover_v2(pred, reason, queries)
        elif mode == "recover_fn_v3":
            pred, reason = rerank_prediction_with_recover_v3(pred, reason, queries)
        elif mode == "recover_fn_v5":
            pred, reason = rerank_prediction_with_recover_v5(pred, reason, queries)
        elif mode == "recover_fn_v4":
            pred, reason = rerank_prediction_with_recover_v4(pred, reason, queries)
        elif mode == "recover_fn_v6":
            pred, reason = rerank_prediction_with_recover_v6(pred, reason, queries)
        elif mode == "recover_fn_v7":
            pred, reason = rerank_prediction_with_recover_v7(pred, reason, queries)
        elif mode == "service_guard_v1":
            pred, reason = rerank_prediction_with_service_guard_v1(pred, reason, queries)
        elif mode == "service_recover_v1":
            pred, reason = rerank_prediction_with_service_recover_v1(pred, reason, queries)
        elif mode == "service_recover_v2":
            pred, reason = rerank_prediction_with_service_recover_v2(pred, reason, queries)
        elif mode == "service_recover_v3":
            pred, reason = rerank_prediction_with_service_recover_v3(pred, reason, queries)

        new_r = dict(r)
        if pred != r["prediction"]:
            changed += 1
        new_r["prediction"] = pred
        new_r["reason"] = reason
        updated.append(new_r)

    print(f"[post_rerank] mode={mode} | changed={changed}")
    return updated


# ===========================================================
# 6. LLM 推理主流程
# ===========================================================
def run_inference(
    users: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 64,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
    top_n: int = 15,
    top_days: int = 30,
    dedup_key: str = "query",
    max_model_len: int = 8192,
    equity_only: bool = False,
    prompt_mode: str = "recommend",
    log_source_filter: Optional[str] = None,
    gpu_memory_utilization: float = 0.9,
) -> List[Dict[str, Any]]:
    from transformers import AutoTokenizer
    from vllm import LLM

    num_users = len(users)
    print(f"共 {num_users} 个用户，batch_size={batch_size}, top_n={top_n}, top_days={top_days}")
    print(f"加载模型：{model_path}")

    t_global0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_token_ids = [im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else None

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        enable_prefix_caching=True,
        max_model_len=max_model_len,
        max_num_seqs=batch_size,
    )

    total_infer_time = 0.0
    results: List[Dict[str, Any]] = []

    for start in range(0, num_users, batch_size):
        end = min(start + batch_size, num_users)
        batch = users[start:end]

        batch_queries: List[List[Dict[str, Any]]] = []
        prompts: List[str] = []
        for user in batch:
            processed = preprocess_queries(
                user["query_info"],
                top_n=top_n,
                top_days=top_days,
                dedup_key=dedup_key,
                equity_only=equity_only,
                log_source_filter=log_source_filter,
            )
            batch_queries.append(processed)
            prompts.append(build_chat_prompt(tokenizer, processed, prompt_mode=prompt_mode))

        t0 = time.time()
        texts = safe_generate_batch(
            llm,
            prompts,
            init_max_tokens=96,
            temperature=temperature,
            top_p=top_p,
            max_limit=256,
            stop_token_ids=stop_token_ids,
        )
        t1 = time.time()
        total_infer_time += t1 - t0

        for i, raw in enumerate(texts):
            parsed = parse_model_json(raw)
            pred, reason = extract_prediction(parsed, raw, batch_queries[i])
            user = batch[i]
            user_info = user["user_info"]

            results.append(
                {
                    "user_id": user_info.get("user_id", ""),
                    "label": user["label"],
                    "prediction": pred,
                    "reason": reason,
                    "finance_query_count": len(batch_queries[i]),
                    "finance_queries": [
                        {
                            "query": q.get("query", ""),
                            "query_type": q.get("query_type", ""),
                            "date": q.get("date", ""),
                        }
                        for q in batch_queries[i][:10]
                    ],
                    "model_json": parsed,
                    "raw_output": raw.strip(),
                    "_processed_queries_full": batch_queries[i],
                }
            )

        print(
            f"[进度] {end}/{num_users} 用户 | batch={len(batch)} | "
            f"耗时 {t1 - t0:.2f}s | 单用户 {(t1 - t0) / len(batch):.3f}s"
        )

    t_global1 = time.time()
    print(f"\n推理总耗时（不含加载）：{total_infer_time:.2f}s")
    print(f"总耗时（含加载）：{t_global1 - t_global0:.2f}s")
    if num_users > 0:
        print(f"平均每用户（纯推理）：{total_infer_time / num_users:.4f}s")

    return results


# ===========================================================
# 7. 评估
# ===========================================================
def evaluate(results: List[Dict[str, Any]], output_path: str):
    total = len(results)
    tp = fp = fn = tn = 0

    fp_samples = []
    fn_samples = []

    for r in results:
        label = r["label"]
        pred = r["prediction"]

        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
            fp_samples.append(r)
        elif label == 1 and pred == 0:
            fn += 1
            fn_samples.append(r)
        else:
            tn += 1

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\n" + "=" * 50)
    print("           评估结果")
    print("=" * 50)
    print(f"总样本数       : {total}")
    print(f"正样本(label=1): {tp + fn}")
    print(f"负样本(label=0): {fp + tn}")
    print()
    print(f"Accuracy       : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision      : {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Recall         : {recall:.4f} ({recall * 100:.2f}%)")
    print(f"F1             : {f1:.4f} ({f1 * 100:.2f}%)")
    print()
    print("混淆矩阵:")
    print(f"  TP={tp}  FP={fp}")
    print(f"  FN={fn}  TN={tn}")
    print("=" * 50)

    output = {
        "metrics": {
            "total": total,
            "positive_count": tp + fn,
            "negative_count": fp + tn,
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "confusion_matrix": {
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
            },
        },
        "error_analysis": {
            "FP_count": len(fp_samples),
            "FN_count": len(fn_samples),
            "FP_samples": [
                {
                    "user_id": s["user_id"],
                    "prediction": s["prediction"],
                    "reason": s["reason"],
                    "finance_query_count": s["finance_query_count"],
                    "finance_queries": s["finance_queries"],
                }
                for s in fp_samples
            ],
            "FN_samples": [
                {
                    "user_id": s["user_id"],
                    "prediction": s["prediction"],
                    "reason": s["reason"],
                    "finance_query_count": s["finance_query_count"],
                    "finance_queries": s["finance_queries"],
                }
                for s in fn_samples
            ],
        },
        "all_results": [
            {
                "user_id": r["user_id"],
                "label": r["label"],
                "prediction": r["prediction"],
                "reason": r["reason"],
                "finance_query_count": r["finance_query_count"],
            }
            for r in results
        ],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n评估结果已写入：{output_path}")


# ===========================================================
# 8. CLI
# ===========================================================
def parse_args():
    parser = argparse.ArgumentParser(description="股票推荐需求判断（二分类）评估")
    parser.add_argument("--input", required=True, help="输入 JSON 文件路径")
    parser.add_argument(
        "--output",
        default="task/Finance_task/output_stock_recommend.json",
        help="输出评估结果 JSON 文件路径",
    )
    parser.add_argument(
        "--backend",
        default="llm",
        choices=["llm", "rule"],
        help="llm: 使用 vLLM；rule: 使用规则基线",
    )
    parser.add_argument(
        "--model-path",
        default="/ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507",
        help="vLLM 模型路径",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1, help="tensor parallel size")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="vLLM GPU 显存占用比例")
    parser.add_argument("--top-n", type=int, default=15, help="每用户保留的最近金融 query 数")
    parser.add_argument("--top-days", type=int, default=30, help="只保留最近 N 天金融 query")
    parser.add_argument("--max-model-len", type=int, default=8192, help="vLLM 最大上下文长度")
    parser.add_argument("--equity-only", action="store_true", help="预处理后只保留股票/基金/证券相关 query")
    parser.add_argument(
        "--prompt-mode",
        default="recommend",
        choices=["recommend", "conservative", "precision", "advisor", "service_precision", "service_recall", "service_balanced"],
        help="prompt 模式",
    )
    parser.add_argument(
        "--dedup-key",
        default="query",
        choices=["query", "query_type_query"],
        help="去重键",
    )
    parser.add_argument(
        "--log-source",
        default=None,
        help="仅保留指定 log_source 的 query，例如 se",
    )
    parser.add_argument(
        "--post-rerank-mode",
        default="none",
        choices=["none", "sequence", "sequence_soft", "scored", "recover_fn", "recover_fn_v2", "recover_fn_v3", "recover_fn_v4", "recover_fn_v5", "recover_fn_v6", "recover_fn_v7", "service_guard_v1", "service_recover_v1", "service_recover_v2", "service_recover_v3"],
        help="推理后用户级后处理模式",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    users = load_data(args.input)
    print(f"读取 {len(users)} 个用户")

    pos = sum(1 for u in users if u["label"] == 1)
    neg = len(users) - pos
    print(f"正样本: {pos}, 负样本: {neg}")

    if args.backend == "rule":
        results = run_rule_inference(
            users=users,
            top_n=args.top_n,
            top_days=args.top_days,
            dedup_key=args.dedup_key,
            equity_only=args.equity_only,
            log_source_filter=args.log_source,
        )
    else:
        results = run_inference(
            users=users,
            model_path=args.model_path,
            batch_size=args.batch_size,
            temperature=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.tp_size,
            top_n=args.top_n,
            top_days=args.top_days,
            dedup_key=args.dedup_key,
            max_model_len=args.max_model_len,
            equity_only=args.equity_only,
            prompt_mode=args.prompt_mode,
            log_source_filter=args.log_source,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )

    results = apply_post_rerank(results, mode=args.post_rerank_mode)
    evaluate(results, args.output)


if __name__ == "__main__":
    main()
