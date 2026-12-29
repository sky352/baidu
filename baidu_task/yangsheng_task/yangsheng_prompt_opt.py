#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
中医养生意图识别：rules_text 自监督闭环优化增强版 v5
（vLLM, memory-bank + anchor + regression + acceptance同时考察三级/二级准确率 + L2二级分类联合优化）

v5 新增优化点：
1. L1+L2 联合优化：同时优化一级标签和二级标签
2. 输出格式改为 {"一级":"...","二级":"..."}
3. DEFAULT_RULES_TEXT 扩展为 7 个 section（4个L1 + 3个L2）
4. evaluate() 新增 L2 准确率、per_l2_class_metrics
5. score_metrics() 加入 L2 权重 (ALPHA=0.35, BETA=0.20, GAMMA=0.45)
6. accept_candidate() 新增 L2 主导接受路径 + L1 硬防护
7. pred_map 改为 Dict[str, Dict[str, str]]，同时追踪 L1 和 L2 预测

推荐用法：
CUDA_VISIBLE_DEVICES=2,3 python3 yangsheng_prompt_opt.py \
  --input /ssd3/qianxiyu/task/yangsheng_task/中医养生_多标签_intention_dataset.json \
  --prior-errors /home/qianxiyu/task/yangsheng_task/output_mtk_yangsheng_intention_dataset.json \
  --model-path /ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
  --rounds 5 \
  --batch-size 128 \
  --tp-size 2 \
  --out-dir ./yangsheng_prompt_opt_out_v5 \
  --valid-ratio 0.3 \
  --n-candidates 6 \
  --debug
"""

import os
import json
import time
import math
import argparse
import random
import hashlib
import re
from collections import defaultdict, Counter
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from vllm import LLM


DEFAULT_INPUT_PATH = "/ssd3/qianxiyu/task/yangsheng_task/中医养生_多标签_intention_dataset.json"
DEFAULT_PRIOR_ERRORS_PATH = "/home/qianxiyu/task/yangsheng_task/output_mtk_yangsheng_intention_dataset.json"

VALID_LABELS = {"养生", "泛健康", "非养生"}

VALID_LABELS_L2_YANGSHENG = {
    "中成药/方剂咨询", "中医体质调理", "药食同源/食疗",
    "经络穴位/典籍", "四季时令养生", "养生动作/方法", "品牌评价",
}

VALID_LABELS_L2_FANJIANKANG = {
    "医美/注射类", "抗衰保健品(非传统)", "疾病管理/治疗",
    "医疗检查/手术相关", "医疗机构/商业信息", "药品相关",
}

VALID_LABELS_L2 = VALID_LABELS_L2_YANGSHENG | VALID_LABELS_L2_FANJIANKANG

L1_TO_L2 = {
    "养生": VALID_LABELS_L2_YANGSHENG,
    "泛健康": VALID_LABELS_L2_FANJIANKANG,
    "非养生": set(),
}

# 原注释和数值冲突，这里统一成"最多到原来的 210%"
MAX_RULE_EXPAND_RATIO = 2.1

# anchor 自动抽样
ANCHOR_PER_LABEL = 24

# 历史 memory bank 保存上限
MAX_MEMORY_BANK_SIZE = 300

# prescreen 小集合上限
MAX_PRESCREEN_SAMPLES = 160

# Step A / B 输入 badcase 上限
MAX_BADCASES_FOR_LLM = 48

# 错误簇定向修复：每轮最多抽取多少个高价值错误簇
MAX_ERROR_CLUSTERS = 8

# 规则复杂度轻微惩罚系数（只作为并列时的小修正）
COMPLEXITY_PENALTY_ALPHA = 0.003

# 非养生被误判为正类（fp）时的额外惩罚，鼓励先收紧"养生过泛"
FALSE_POSITIVE_PENALTY_ALPHA = 0.012

# 回归容忍阈值
MAX_REGRESSION_ABS = 6
MAX_REGRESSION_RATIO = 0.08

# anchor 退化容忍阈值
MAX_ANCHOR_DROP = 1

# acceptance 综合权重
# 最终候选得分 = 三级准确率 * ALPHA + 二级准确率 * BETA + L2准确率 * GAMMA
ACCEPT_SCORE_ALPHA = 0.35
ACCEPT_SCORE_BETA = 0.20
ACCEPT_SCORE_GAMMA = 0.45

# 先宽后窄 beam search 参数
BEAM_EXPLORE_TEMP = 0.7     # 阶段1探索高温
BEAM_REFINE_TEMP = 0.2      # 阶段2精炼低温

# 如果三级准确率持平，至少要求二级准确率提高这个阈值才算更优
BINARY_ACC_MIN_IMPROVE_ON_TIE = 1e-4

# 允许三分类最多回退多少个样本（绝对数），换取二分类显著提升
# 当 binary 提升 >= BINARY_GAIN_FOR_THREE_SLACK 时，三分类允许回退 THREE_CLS_SLACK_SAMPLES 个
BINARY_GAIN_FOR_THREE_SLACK = 0.005   # 二分类至少提升 0.5%
THREE_CLS_SLACK_SAMPLES = 2           # 三分类允许回退最多 2 个样本


# =========================================================
# 1) 主任务 Prompt
# =========================================================
PROMPT_TEMPLATE = r"""
# 角色设定
你是一个资深的中医养生意图分析师，擅长从用户的搜索文本中精准判断其意图类别。

# 任务目标
根据用户的搜索 query，同时判断一级标签（养生、泛健康、非养生）和二级标签。

[RULES]
{rules_text}
[/RULES]

# 输入数据
用户查询：{query}

# 输出要求
- 你必须只输出一个合法 JSON 对象，不要输出任何多余文字。
- 不要使用 ```json 或 ``` 包裹，不要输出代码块。
- 一级标签必须从以下选项中选择：养生、泛健康、非养生
- 二级标签必须严格从以下选项中选择（不要自创标签名称）：
  - 一级为"养生"时，二级从以下选择：中成药/方剂咨询、中医体质调理、药食同源/食疗、经络穴位/典籍、四季时令养生、养生动作/方法、品牌评价
  - 一级为"泛健康"时，二级从以下选择：医美/注射类、抗衰保健品(非传统)、疾病管理/治疗、医疗检查/手术相关、医疗机构/商业信息、药品相关
  - 一级为"非养生"时，二级留空
- JSON 结构如下：
{{"一级":"养生 或 泛健康 或 非养生","二级":"上述二级标签之一"}}

请直接给出上述 JSON。
""".strip()


DEFAULT_RULES_TEXT = r"""
【一级标签定义】

1. 【养生】
   包含以下内容：
   - 中成药/方剂咨询（六味地黄丸、归脾丸、逍遥丸、四物汤等）
   - 中医体质调理（肾阳虚/阴虚、气血虚、脾肾阳虚、湿热/寒湿等）
   - 药食同源/食疗（当归、黄芪、山药、枸杞等食材功效与搭配）
   - 经络穴位/中医典籍（穴位位置、功效、典籍出处）
   - 四季时令养生、养生动作（八段锦、五禽戏、站桩、艾灸、拔罐）
   - 品牌评价（同仁堂、东阿阿胶、广誉远等中医老字号品牌评价/真假/排名）
   - 医美/注射后的中医养生咨询（打完水光针/玻尿酸后喝中药）→ 养生
   - 养生馆/中医馆/经络馆/调理中心地址/电话 → 养生
   - 保健品/祛斑/抗衰老（含中医/天然成分）→ 养生

2. 【泛健康】
   包含以下内容：
   - 医美/注射类（玻尿酸、肉毒素、水光针、升白针、除皱针等）
   - 抗衰保健品（羊胎素、玻色因、AKG、胶原蛋白肽等非传统保健品）
   - 疾病管理/治疗（荨麻疹、皮炎、糖尿病等具体疾病治疗）
   - 西药治疗、手术咨询
   - 医疗检查（血糖测量时间、宫腔镜手术等）
   - 医疗机构/医生/商业信息（医院、诊所、采购、招标等）
   - 药品相关（西药/外用药膏药水/现代制剂的用法/副作用/搭配；中西药联用）
   - 非传统抗衰保健品（羊胎素/玻色因/AKG/胶原蛋白肽/溶斑膏/祛斑膏等现代制剂）→ 泛健康

3. 【非养生】
   不属于中医养生，也不属于医疗/健康管理的内容
   - 职业/学业/商业采购（即使涉及中医）→ 非养生
   - 仅描述症状无中医辨证语义 → 非养生
   - 中医学校/考试/就业/文化艺术 → 非养生

4. 【不确定时的默认规则】
   不确定时不轻易判非养生；中医调理/辨证/方剂/功效优先养生。

5. 【养生二级标签定义】
   5.1 中医体质调理：核心问体质/症状/辨证（阴虚阳虚/气血虚/湿热寒湿/肝火脾肾等），含体质词（XX虚/XX火/XX湿）的查询优先归此类，即使同时提到中成药名或食材
   5.2 药食同源/食疗：以药食同源食材（当归/黄芪/枸杞/山药/茯苓/白术/陈皮/熟地/杜仲/人参/阿胶/石斛/麦冬/丹参等）为主体问功效/搭配；多味药材的散方配伍列表→归此类，不归中成药
   5.3 中成药/方剂咨询：核心问已命名中成药/经典方剂（六味地黄丸/归脾丸/逍遥丸/柴胡舒肝丸/参苓白术散/四物汤等）本身的功效/区别/能否同服；有方剂名（XX丸/XX散/XX汤/XX片）→归此类；无方剂名的多味药材列表→归药食同源
   5.4 经络穴位/典籍：经络/穴位/针灸位置功效/中医典籍
   5.5 养生动作/方法：八段锦/站桩/艾灸/拔罐/泡脚/五禽戏等传统养生法
   5.6 四季时令养生：四季/节气/时辰养生
   5.7 品牌评价：中医老字号品牌（同仁堂/东阿阿胶/广誉远/云南本草等）评价/真假/排名

6. 【泛健康二级标签定义】
   6.1 医疗机构/商业信息：医院/医生/诊所/中医馆/采购/招标/费用/挂号/大学附属医院/医生推荐
   6.2 医美/注射类：玻尿酸/水光针/除皱针/升白针/CGF生发针等注射医美及术后护理
   6.3 抗衰保健品(非传统)：羊胎素/玻色因/AKG/胶原蛋白肽等非传统现代抗衰产品
   6.4 疾病管理/治疗：具体疾病（荨麻疹/皮炎/糖尿病/高血压等）的治疗/用药/护理
   6.5 药品相关：西药/外用药膏药水/现代制剂（布洛芬/多西环素/积雪草苷霜等）的用法/副作用/搭配；中西药联用；排除传统中成药（XX丸/XX散/XX汤）归养生
   6.6 医疗检查/手术相关：血糖测量/宫腔镜/拔牙等医疗检查或手术

7. 【二级冲突消歧规则】
   - 含体质词（XX虚/XX火/XX湿）同时提到中成药名→优先归"中医体质调理"
   - 多味药材列表（无方剂名）→归"药食同源/食疗"，不归"中成药/方剂咨询"
   - 有方剂名（XX丸/XX散/XX汤/XX片）→归"中成药/方剂咨询"
   - 问"XX中药方子/中草药有哪些/中草药配方"→归"中成药/方剂咨询"
   - 非养生时二级留空
""".strip()


# =========================================================
# 2) 数据读取 / 划分
# =========================================================
def load_data(input_path: str) -> List[Dict[str, Any]]:
    # 标签值映射：兼容 "泛健康非养生" -> "泛健康"
    _LABEL_ALIAS = {"泛健康非养生": "泛健康"}

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{input_path} 内容不是 list")

    out = []
    for x in data:
        if not isinstance(x, dict):
            continue
        q = str(x.get("query", "")).strip()
        gt = str(x.get("人工确认", "") or x.get("人工确认一级", "")).strip()
        gt = _LABEL_ALIAS.get(gt, gt)
        gt_l2 = str(x.get("人工确认二级", "") or "").strip()
        if not q:
            continue
        out.append({"query": q, "人工确认": gt, "人工确认二级": gt_l2})
    return out


def load_prior_errors(prior_errors_path: str) -> List[Dict[str, Any]]:
    """从已有的模型输出文件中加载错误样本，用于初始化 memory bank。"""
    if not prior_errors_path or not os.path.exists(prior_errors_path):
        return []
    try:
        with open(prior_errors_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[警告] 加载 prior_errors 失败: {e}")
        return []

    errors_list = data.get("errors", []) if isinstance(data, dict) else []
    out = []
    for x in errors_list:
        if not isinstance(x, dict):
            continue
        q = str(x.get("query", "")).strip()
        gt = str(x.get("gt", "")).strip()
        pred = str(x.get("pred", "")).strip()
        if not q or not gt or not pred or gt == pred:
            continue
        out.append({
            "query": q,
            "gold": gt,
            "pred": pred,
            "type": "历史错误",
            "trigger_tags": [],
            "raw_snippet": str(x.get("raw_output", ""))[:240],
        })
    print(f"[prior_errors] 加载历史错误 {len(out)} 条")
    return out


def split_train_valid(
    data: List[Dict[str, Any]],
    valid_ratio: float = 0.3,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    labeled = [x for x in data if (x.get("人工确认") or "").strip()]
    unlabeled = [x for x in data if not (x.get("人工确认") or "").strip()]

    rnd = random.Random(seed)

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "养生": [],
        "泛健康": [],
        "非养生": [],
        "其他": [],
    }
    for x in labeled:
        gt = str(x.get("人工确认", "")).strip()
        if gt in buckets:
            buckets[gt].append(x)
        else:
            buckets["其他"].append(x)

    train: List[Dict[str, Any]] = []
    valid: List[Dict[str, Any]] = []

    for _, arr in buckets.items():
        rnd.shuffle(arr)
        n_valid = int(len(arr) * valid_ratio)
        if len(arr) > 0 and n_valid == 0 and valid_ratio > 0:
            n_valid = 1 if len(arr) >= 4 else 0
        valid.extend(arr[:n_valid])
        train.extend(arr[n_valid:])

    rnd.shuffle(train)
    rnd.shuffle(valid)

    if unlabeled:
        print(f"[提示] 发现无标注样本 {len(unlabeled)} 条，这些样本不会参与 train/valid 评估闭环。")

    return train, valid


# =========================================================
# 3) Prompt 构造
# =========================================================
def build_prompt(query: str, rules_text: str) -> str:
    return PROMPT_TEMPLATE.format(query=(query or "").strip(), rules_text=rules_text)


# =========================================================
# 4) JSON 解析
# =========================================================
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
        return json.loads(cleaned)
    except Exception:
        pass

    try:
        from json_repair import repair_json  # type: ignore
        repaired = repair_json(cleaned, return_objects=False)
        return json.loads(repaired)
    except Exception:
        pass

    candidates: List[str] = []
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
                    candidates.append(cleaned[start_idx:i + 1])
                    start_idx = None

    last_valid = None
    for cand in candidates:
        try:
            last_valid = json.loads(cand)
            continue
        except Exception:
            pass
        try:
            from json_repair import repair_json  # type: ignore
            repaired = repair_json(cand, return_objects=False)
            last_valid = json.loads(repaired)
        except Exception:
            continue

    return last_valid or {}


def extract_json_string_field(text: str, field: str) -> str:
    if not text or not field:
        return ""
    m = re.search(r'"' + re.escape(field) + r'"\s*:\s*"', text)
    if not m:
        return ""
    i = m.end()
    out = []
    esc = False
    while i < len(text):
        ch = text[i]
        if esc:
            out.append(ch)
            esc = False
        else:
            if ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                return "".join(out)
            else:
                out.append(ch)
        i += 1
    return ""


def normalize_label(label: str) -> str:
    value = (label or "").strip()
    if value in VALID_LABELS:
        return value

    value = value.replace(" ", "")
    aliases = {
        "泛健康非养生": "泛健康",
        "泛健康类": "泛健康",
        "非养生类": "非养生",
        "养生类": "养生",
    }
    return aliases.get(value, "")


def normalize_label_l2(label: str, l1: str) -> str:
    value = (label or "").strip()
    if not value:
        return ""
    valid_set = L1_TO_L2.get(l1, set())
    if value in valid_set:
        return value
    value_clean = value.replace(" ", "")
    for v in valid_set:
        if v.replace(" ", "") == value_clean:
            return v
    return value if value in VALID_LABELS_L2 else ""


# =========================================================
# 5) 简单 query pattern / trigger
# =========================================================
def detect_query_triggers(query: str) -> List[str]:
    q = (query or "").strip()
    tags = []

    if re.search(r"中医|中药|中成药|方剂|药材|食疗|针灸|经络|穴位|体质|阴虚|阳虚|气血|痰湿|血瘀|肝火|脾肾", q):
        tags.append("中医信号")
    if re.search(r"医院|医生|挂号|门诊|看什么科|国医馆|官网|研究所|排名|推荐|附近", q):
        tags.append("就医机构")
    if re.search(r"价格|费用|多少钱|购买|品牌|哪里买|哪个牌子|官网价", q):
        tags.append("商业购买")
    if re.search(r"副作用|能不能一起吃|同服|联用|搭配|一起用|联合用药", q):
        tags.append("联用副作用")
    if re.search(r"治疗|怎么治|治不治|疗程|药|用药|吃什么药", q):
        tags.append("治疗决策")
    if re.search(r"医美|注射|玻尿酸|胶原蛋白|减肥药|升白针|羊胎素", q):
        tags.append("医美注射")
    if re.search(r"食物|做法|烹饪|营养|招标|采购|职业|学业|考试|简历|面试", q):
        tags.append("普通生活")
    if re.search(r"辨证|证型|归类", q):
        tags.append("辨证归类")
    if re.search(r"功效|作用|适合|体质|调理|养护|保养|药膳|食疗", q):
        tags.append("功效调理")

    if not tags:
        tags.append("其他")
    return tags


# =========================================================
# 6) vLLM 批量生成
# =========================================================
def safe_generate_batch(
    llm: "LLM",
    prompts: List[str],
    init_max_tokens: int,
    temperature: float,
    top_p: float,
    max_limit: int = 2048,
    stop: Optional[List[str]] = None,
) -> List[str]:
    from vllm import SamplingParams

    remaining_indices = list(range(len(prompts)))
    results = [""] * len(prompts)
    max_tokens = init_max_tokens
    current_prompts = prompts[:]

    while remaining_indices:
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        outputs = llm.generate(current_prompts, sampling_params)

        next_prompts: List[str] = []
        next_indices: List[int] = []

        for i, output in enumerate(outputs):
            global_idx = remaining_indices[i]
            raw = output.outputs[0].text if output.outputs else ""
            finish_reason = output.outputs[0].finish_reason if output.outputs else None

            if finish_reason == "length" and max_tokens < max_limit:
                next_prompts.append(prompts[global_idx])
                next_indices.append(global_idx)
            else:
                results[global_idx] = raw

        if not next_prompts:
            break

        current_prompts = next_prompts
        remaining_indices = next_indices
        max_tokens = min(max_tokens * 2, max_limit)

    return results


# =========================================================
# 7) 缓存
# =========================================================
PRED_CACHE: Dict[str, Dict[str, Any]] = {}


def rules_hash(text: str) -> str:
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()


def pred_cache_key(query: str, rules_text: str) -> str:
    s = f"{rules_hash(rules_text)}\t{query}"
    return hashlib.md5(s.encode("utf-8")).hexdigest()


# =========================================================
# 8) 推理 / 评估
# =========================================================
def infer_batch(
    llm: "LLM",
    batch: List[Dict[str, Any]],
    rules_text: str,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> List[Dict[str, Any]]:
    tokenizer = llm.get_tokenizer()

    prompts: List[str] = []
    miss_indices: List[int] = []
    out: List[Optional[Dict[str, Any]]] = [None] * len(batch)

    for i, item in enumerate(batch):
        q = item.get("query", "")
        ck = pred_cache_key(q, rules_text)
        if ck in PRED_CACHE:
            cached = dict(PRED_CACHE[ck])
            cached["query"] = q
            cached["人工确认"] = item.get("人工确认", "")
            cached["人工确认二级"] = item.get("人工确认二级", "")
            out[i] = cached
            continue

        messages = [{"role": "user", "content": build_prompt(q, rules_text)}]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(prompt_text)
        miss_indices.append(i)

    if prompts:
        texts = safe_generate_batch(
            llm=llm,
            prompts=prompts,
            init_max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            max_limit=512,
            stop=None,
        )

        fixed_texts: List[str] = []
        for t in texts:
            tt = (t or "").strip()
            if tt.count("{") > tt.count("}"):
                tt += "}"
            fixed_texts.append(tt)

        for idx, raw in zip(miss_indices, fixed_texts):
            parsed = parse_model_json(raw)
            # L1: 兼容 "一级" 和旧格式 "label"
            pred_l1 = normalize_label(str(parsed.get("一级", "") or parsed.get("label", "")))
            # L2: 从 "二级" 字段提取
            pred_l2_raw = str(parsed.get("二级", "") or "").strip()
            pred_l2 = normalize_label_l2(pred_l2_raw, pred_l1)
            item = batch[idx]
            result = {
                "query": item.get("query", ""),
                "人工确认": item.get("人工确认", ""),
                "人工确认二级": item.get("人工确认二级", ""),
                "prediction": pred_l1,
                "prediction_l2": pred_l2,
                "raw_output": raw,
            }
            out[idx] = result
            ck = pred_cache_key(item.get("query", ""), rules_text)
            PRED_CACHE[ck] = {
                "prediction": pred_l1,
                "prediction_l2": pred_l2,
                "raw_output": raw,
            }

    return [x for x in out if x is not None]


def is_positive_label(label: str) -> bool:
    return (label or "").strip() in ("养生", "泛健康")


def run_eval_collect_badcases(
    llm: "LLM",
    dataset: List[Dict[str, Any]],
    rules_text: str,
    batch_size: int = 128,
    max_tokens: int = 128,
    return_pred_map: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Dict[str, str]]]]:
    all_results: List[Dict[str, Any]] = []

    for start in range(0, len(dataset), batch_size):
        batch = dataset[start:start + batch_size]
        all_results.extend(
            infer_batch(
                llm=llm,
                batch=batch,
                rules_text=rules_text,
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
            )
        )

    metrics, errors = evaluate(all_results)

    pred_map = None
    if return_pred_map:
        pred_map = {}
        for r in all_results:
            q = r.get("query", "")
            pred_map[q] = {
                "l1": r.get("prediction", ""),
                "l2": r.get("prediction_l2", ""),
            }

    return metrics, errors, all_results, pred_map


def evaluate(results: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    tp = fp = fn = tn = 0
    exact_match = 0
    total = 0
    errors: List[Dict[str, Any]] = []
    _error_sigs: set = set()   # 用于 O(1) 去重，避免 O(n²) any() 扫描

    pred_dist = {"养生": 0, "泛健康": 0, "非养生": 0, "其他": 0}
    gt_dist = {"养生": 0, "泛健康": 0, "非养生": 0, "其他": 0}
    confusion: Dict[str, int] = defaultdict(int)

    binary_correct = 0
    binary_confusion: Dict[str, int] = defaultdict(int)

    cls_labels = ["养生", "泛健康", "非养生"]
    per_cls = {
        label: {"tp": 0, "fp": 0, "fn": 0}
        for label in cls_labels
    }

    # L2 评估
    l2_total = 0
    l2_exact_match = 0
    l2_per_cls: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for r in results:
        gt = (r.get("人工确认") or "").strip()
        pred = (r.get("prediction") or "").strip()
        if not gt:
            continue

        total += 1

        if gt in gt_dist:
            gt_dist[gt] += 1
        else:
            gt_dist["其他"] += 1

        if pred in pred_dist:
            pred_dist[pred] += 1
        else:
            pred_dist["其他"] += 1

        if gt == pred:
            exact_match += 1
        else:
            confusion[f"{gt} -> {pred}"] += 1

        gt_positive = is_positive_label(gt)
        pred_positive = is_positive_label(pred)

        gt_bin = "正类" if gt_positive else "负类"
        pred_bin = "正类" if pred_positive else "负类"
        if gt_bin == pred_bin:
            binary_correct += 1
        else:
            binary_confusion[f"{gt_bin} -> {pred_bin}"] += 1

        trigger_tags = detect_query_triggers(r.get("query", ""))

        q_str = r.get("query", "")
        _raw_snip = (r.get("raw_output") or "")[:240]
        gt_l2 = (r.get("人工确认二级") or "").strip()
        pred_l2 = (r.get("prediction_l2") or "").strip()

        def _append_error(err_type: str, gold_l2: str = "", pred_l2_val: str = "") -> None:
            sig = (q_str, gt, pred, gt_l2, pred_l2, err_type)
            if sig not in _error_sigs:
                _error_sigs.add(sig)
                err_item = {
                    "query": q_str,
                    "gold": gt,
                    "pred": pred,
                    "type": err_type,
                    "trigger_tags": trigger_tags,
                    "raw_snippet": _raw_snip,
                }
                if gold_l2:
                    err_item["gold_l2"] = gold_l2
                if pred_l2_val:
                    err_item["pred_l2"] = pred_l2_val
                errors.append(err_item)

        if gt_positive and pred_positive:
            tp += 1
            if gt != pred:
                _append_error("正类内部混淆")
        elif gt_positive and not pred_positive:
            fn += 1
            _append_error("漏判(正→负)")
        elif not gt_positive and pred_positive:
            fp += 1
            _append_error("误判(负→正)")
        else:
            tn += 1

        # 三分类错分（去重用 O(1) set，不走 any()）
        if gt != pred:
            _append_error("三分类错分")

        for label in cls_labels:
            if gt == label and pred == label:
                per_cls[label]["tp"] += 1
            elif gt != label and pred == label:
                per_cls[label]["fp"] += 1
            elif gt == label and pred != label:
                per_cls[label]["fn"] += 1

        # L2 评估
        if gt_l2:
            l2_total += 1
            if pred_l2 == gt_l2:
                l2_exact_match += 1
            else:
                _append_error("L2错分", gold_l2=gt_l2, pred_l2_val=pred_l2)

            # per L2 class metrics
            for l2_label in VALID_LABELS_L2:
                if gt_l2 == l2_label and pred_l2 == l2_label:
                    l2_per_cls[l2_label]["tp"] += 1
                elif gt_l2 != l2_label and pred_l2 == l2_label:
                    l2_per_cls[l2_label]["fp"] += 1
                elif gt_l2 == l2_label and pred_l2 != l2_label:
                    l2_per_cls[l2_label]["fn"] += 1

    accuracy_binary = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy_3cls = exact_match / total if total else 0.0

    binary_accuracy_direct = binary_correct / total if total else 0.0

    per_class_metrics = {}
    macro_f1 = 0.0
    for label in cls_labels:
        ctp = per_cls[label]["tp"]
        cfp = per_cls[label]["fp"]
        cfn = per_cls[label]["fn"]

        cprec = ctp / (ctp + cfp) if (ctp + cfp) else 0.0
        crec = ctp / (ctp + cfn) if (ctp + cfn) else 0.0
        cf1 = 2 * cprec * crec / (cprec + crec) if (cprec + crec) else 0.0

        per_class_metrics[label] = {
            "precision": round(cprec, 4),
            "recall": round(crec, 4),
            "f1": round(cf1, 4),
        }
        macro_f1 += cf1

    macro_f1 /= len(cls_labels) if cls_labels else 1

    # L2 per-class metrics
    l2_accuracy = l2_exact_match / l2_total if l2_total else 0.0
    per_l2_class_metrics = {}
    for l2_label in sorted(VALID_LABELS_L2):
        ctp = l2_per_cls[l2_label]["tp"]
        cfp = l2_per_cls[l2_label]["fp"]
        cfn = l2_per_cls[l2_label]["fn"]
        if ctp + cfp + cfn == 0:
            continue
        cprec = ctp / (ctp + cfp) if (ctp + cfp) else 0.0
        crec = ctp / (ctp + cfn) if (ctp + cfn) else 0.0
        cf1 = 2 * cprec * crec / (cprec + crec) if (cprec + crec) else 0.0
        per_l2_class_metrics[l2_label] = {
            "precision": round(cprec, 4),
            "recall": round(crec, 4),
            "f1": round(cf1, 4),
        }

    metrics = {
        "total": total,

        "binary_accuracy": round(accuracy_binary, 4),
        "binary_accuracy_direct": round(binary_accuracy_direct, 4),
        "binary_precision": round(precision, 4),
        "binary_recall": round(recall, 4),
        "binary_f1": round(f1, 4),

        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,

        "三分类精确匹配准确率": round(accuracy_3cls, 4),
        "exact_match": exact_match,

        "macro_f1_3cls": round(macro_f1, 4),
        "per_class_metrics": per_class_metrics,

        "gt_distribution": gt_dist,
        "pred_distribution": pred_dist,
        "confusion_top": dict(sorted(confusion.items(), key=lambda kv: kv[1], reverse=True)[:10]),
        "binary_confusion_top": dict(sorted(binary_confusion.items(), key=lambda kv: kv[1], reverse=True)[:10]),

        "l2_accuracy": round(l2_accuracy, 4),
        "l2_exact_match": l2_exact_match,
        "l2_total": l2_total,
        "per_l2_class_metrics": per_l2_class_metrics,
    }
    return metrics, errors


def build_metrics_summary(metrics: Dict[str, Any]) -> str:
    return json.dumps(
        {
            "three_class_accuracy": metrics.get("三分类精确匹配准确率"),
            "binary_accuracy": metrics.get("binary_accuracy"),
            "binary_f1": metrics.get("binary_f1"),
            "binary_precision": metrics.get("binary_precision"),
            "binary_recall": metrics.get("binary_recall"),
            "macro_f1_3cls": metrics.get("macro_f1_3cls"),
            "per_class_metrics": metrics.get("per_class_metrics"),
            "gt_distribution": metrics.get("gt_distribution"),
            "pred_distribution": metrics.get("pred_distribution"),
            "confusion_top": metrics.get("confusion_top"),
            "binary_confusion_top": metrics.get("binary_confusion_top"),
            "l2_accuracy": metrics.get("l2_accuracy"),
            "l2_total": metrics.get("l2_total"),
            "per_l2_class_metrics": metrics.get("per_l2_class_metrics"),
        },
        ensure_ascii=False,
    )


def score_metrics(metrics: Dict[str, Any]) -> float:
    """
    综合分：
    - 三级标签精确匹配准确率：主目标 (ALPHA)
    - 二级标签准确率：辅助目标 (BETA)
    - L2 准确率：二级分类目标 (GAMMA)
    当 l2_total=0 时，GAMMA 权重重分配给 ALPHA/BETA
    """
    three_acc = float(metrics.get("三分类精确匹配准确率", 0.0))
    binary_acc = float(metrics.get("binary_accuracy", 0.0))
    l2_acc = float(metrics.get("l2_accuracy", 0.0))
    l2_total = int(metrics.get("l2_total", 0))
    if l2_total == 0:
        # 无 L2 GT，重分配 GAMMA 给 ALPHA/BETA
        alpha = ACCEPT_SCORE_ALPHA + ACCEPT_SCORE_GAMMA * ACCEPT_SCORE_ALPHA / (ACCEPT_SCORE_ALPHA + ACCEPT_SCORE_BETA)
        beta = ACCEPT_SCORE_BETA + ACCEPT_SCORE_GAMMA * ACCEPT_SCORE_BETA / (ACCEPT_SCORE_ALPHA + ACCEPT_SCORE_BETA)
        return alpha * three_acc + beta * binary_acc
    return ACCEPT_SCORE_ALPHA * three_acc + ACCEPT_SCORE_BETA * binary_acc + ACCEPT_SCORE_GAMMA * l2_acc


# =========================================================
# 9) 复杂度 / 风险 / memory bank
# =========================================================
def analyze_rules_complexity(rules_text: str) -> Dict[str, Any]:
    text = (rules_text or "").strip()
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    n_chars = len(text)
    n_lines = len(lines)

    keyword_counts = {
        "判养生": text.count("判【养生】"),
        "判泛健康": text.count("判【泛健康】"),
        "判非养生": text.count("判【非养生】"),
        "默认": text.count("默认"),
        "优先": text.count("优先"),
        "只有": text.count("只有"),
        "不确定": text.count("不确定"),
        "通常": text.count("通常"),
    }

    repeat_terms = [
        "医院", "医生", "挂号", "价格", "购买", "副作用", "同服", "联用", "体质", "功效", "调理",
        "中医", "中药", "方剂", "辨证", "医美", "注射",
    ]
    repeated = 0
    for t in repeat_terms:
        c = text.count(t)
        if c > 2:
            repeated += (c - 2)

    score = (
        n_chars / 1000.0
        + n_lines / 40.0
        + repeated / 20.0
        + (keyword_counts["默认"] + keyword_counts["优先"] + keyword_counts["只有"]) / 30.0
    )

    return {
        "n_chars": n_chars,
        "n_lines": n_lines,
        "repeated_terms_overuse": repeated,
        "keyword_counts": keyword_counts,
        "complexity_score": round(score, 4),
    }


def complexity_penalty(metrics: Dict[str, Any], rules_text: str, base_rules_text: str) -> float:
    cand = analyze_rules_complexity(rules_text)
    base = analyze_rules_complexity(base_rules_text)
    delta = max(0.0, cand["complexity_score"] - base["complexity_score"])
    return round(delta * COMPLEXITY_PENALTY_ALPHA, 6)


def make_error_signature(x: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    return (
        str(x.get("query", "")).strip(),
        str(x.get("gold", "")).strip(),
        str(x.get("pred", "")).strip(),
        str(x.get("gold_l2", "")).strip(),
        str(x.get("pred_l2", "")).strip(),
    )


class MemoryBank:
    def __init__(self, max_size: int = MAX_MEMORY_BANK_SIZE):
        self.max_size = max_size
        self.seen_rounds: Dict[Tuple[str, str, str, str, str], int] = {}
        self.items: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}
        self.counts: Dict[Tuple[str, str, str, str, str], int] = defaultdict(int)

    def update(self, badcases: List[Dict[str, Any]], round_idx: int) -> None:
        for x in badcases:
            sig = make_error_signature(x)
            item = dict(x)
            item["last_seen_round"] = round_idx
            item["seen_count"] = self.counts[sig] + 1
            self.items[sig] = item
            self.seen_rounds[sig] = round_idx
            self.counts[sig] += 1

        if len(self.items) > self.max_size:
            items = list(self.items.items())
            items.sort(
                key=lambda kv: (
                    -self.counts[kv[0]],
                    -int(kv[1].get("last_seen_round", -1)),
                )
            )
            kept = dict(items[: self.max_size])
            self.items = kept
            self.counts = defaultdict(int, {k: self.counts[k] for k in kept})
            self.seen_rounds = {k: self.seen_rounds[k] for k in kept}

    def get_persistent(self, min_seen: int = 2) -> List[Dict[str, Any]]:
        out = []
        for sig, item in self.items.items():
            if self.counts.get(sig, 0) >= min_seen:
                x = dict(item)
                x["memory_seen_count"] = self.counts.get(sig, 0)
                out.append(x)
        out.sort(key=lambda z: z.get("memory_seen_count", 0), reverse=True)
        return out


def build_regression_badcases(
    prev_pred_map: Dict[str, Dict[str, str]],
    curr_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    regressions = []
    for r in curr_results:
        q = r.get("query", "")
        gt = (r.get("人工确认") or "").strip()
        gt_l2 = (r.get("人工确认二级") or "").strip()
        curr_pred = (r.get("prediction") or "").strip()
        curr_pred_l2 = (r.get("prediction_l2") or "").strip()
        prev_info = prev_pred_map.get(q, {})
        prev_pred = (prev_info.get("l1", "") if isinstance(prev_info, dict) else str(prev_info)).strip()
        prev_pred_l2 = (prev_info.get("l2", "") if isinstance(prev_info, dict) else "").strip()
        if not gt:
            continue
        # L1 回归
        prev_l1_correct = (prev_pred == gt)
        curr_l1_wrong = (curr_pred != gt)
        if prev_l1_correct and curr_l1_wrong:
            regressions.append(
                {
                    "query": q,
                    "gold": gt,
                    "pred": curr_pred,
                    "gold_l2": gt_l2,
                    "pred_l2": curr_pred_l2,
                    "prev_pred": prev_pred,
                    "type": "回归错误",
                    "trigger_tags": detect_query_triggers(q),
                    "raw_snippet": (r.get("raw_output") or "")[:240],
                }
            )
        # L2 回归
        if gt_l2 and prev_pred_l2 == gt_l2 and curr_pred_l2 != gt_l2:
            regressions.append(
                {
                    "query": q,
                    "gold": gt,
                    "pred": curr_pred,
                    "gold_l2": gt_l2,
                    "pred_l2": curr_pred_l2,
                    "prev_pred": prev_pred,
                    "type": "L2回归错误",
                    "trigger_tags": detect_query_triggers(q),
                    "raw_snippet": (r.get("raw_output") or "")[:240],
                }
            )
    return regressions


def dedup_errors(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    seen = set()
    for x in items:
        sig = make_error_signature(x)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(x)
    return out


# =========================================================
# 10) anchor set
# =========================================================
def build_anchor_set(train_set: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    rnd = random.Random(seed)
    buckets = {"养生": [], "泛健康": [], "非养生": []}
    for x in train_set:
        gt = (x.get("人工确认") or "").strip()
        if gt in buckets:
            buckets[gt].append(x)

    anchors = []
    for label, arr in buckets.items():
        arr2 = arr[:]
        rnd.shuffle(arr2)

        arr2.sort(
            key=lambda z: (
                -len(detect_query_triggers(z.get("query", ""))),
                -len(z.get("query", "")),
            )
        )
        take = arr2[:ANCHOR_PER_LABEL]
        for x in take:
            anchors.append(
                {
                    "query": x.get("query", ""),
                    "人工确认": x.get("人工确认", ""),
                    "人工确认二级": x.get("人工确认二级", ""),
                    "anchor_tag": ",".join(detect_query_triggers(x.get("query", ""))),
                }
            )

    rnd.shuffle(anchors)
    return anchors


def eval_anchor_set(
    llm: "LLM",
    anchor_set: List[Dict[str, Any]],
    rules_text: str,
    batch_size: int = 128,
) -> Dict[str, Any]:
    metrics, badcases, results, pred_map = run_eval_collect_badcases(
        llm=llm,
        dataset=anchor_set,
        rules_text=rules_text,
        batch_size=batch_size,
        return_pred_map=True,
    )
    return {
        "metrics": metrics,
        "badcases": badcases,
        "results": results,
        "pred_map": pred_map or {},
    }


# =========================================================
# 11) badcase 混合采样
# =========================================================
def weighted_sample_by_buckets(
    items: List[Dict[str, Any]],
    max_n: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    if len(items) <= max_n:
        return dedup_errors(items)

    rnd = random.Random(seed)
    buckets: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)

    for x in items:
        gold = str(x.get("gold", "")).strip()
        pred = str(x.get("pred", "")).strip()
        tags = x.get("trigger_tags") or ["其他"]
        tag = tags[0] if isinstance(tags, list) and tags else "其他"
        buckets[(gold, pred, tag)].append(x)

    total = len(items)
    picked = []

    sorted_items = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
    for _, arr in sorted_items:
        arr2 = arr[:]
        rnd.shuffle(arr2)
        take = max(1, round(max_n * len(arr2) / total))
        picked.extend(arr2[:take])

    picked = dedup_errors(picked)
    if len(picked) > max_n:
        rnd.shuffle(picked)
        picked = picked[:max_n]
    return picked


def _split_binary_errors(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """将 badcase 分成二分类错误（漏判/误判）和其他（三分类内部混淆）。"""
    binary_errs = [x for x in items if x.get("type", "") in ("漏判(正→负)", "误判(负→正)")]
    other_errs  = [x for x in items if x.get("type", "") not in ("漏判(正→负)", "误判(负→正)")]
    return binary_errs, other_errs


def build_mixed_badcases_for_llm(
    recent_badcases: List[Dict[str, Any]],
    persistent_badcases: List[Dict[str, Any]],
    regression_badcases: List[Dict[str, Any]],
    anchor_badcases: List[Dict[str, Any]],
    max_badcases: int = MAX_BADCASES_FOR_LLM,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rnd = random.Random(seed)

    # 二分类错误单独提取，保证在 mixed set 中有足够代表性（占 ~40%）
    recent_bin, recent_other   = _split_binary_errors(recent_badcases)
    persist_bin, persist_other = _split_binary_errors(persistent_badcases)
    regress_bin, regress_other = _split_binary_errors(regression_badcases)

    binary_pool = recent_bin + persist_bin + regress_bin
    other_pool  = recent_other + persist_other + regress_other

    binary_quota = max(1, int(max_badcases * 0.40))
    other_quota  = max_badcases - binary_quota

    binary_pick = weighted_sample_by_buckets(binary_pool, binary_quota, seed=seed + 10)

    # other_pool 内部再按来源比例分配
    recent_other_pick    = weighted_sample_by_buckets(recent_other,    max(1, int(other_quota * 0.40)), seed=seed + 1)
    persistent_other_pick = weighted_sample_by_buckets(persist_other,  max(1, int(other_quota * 0.25)), seed=seed + 2)
    regression_other_pick = weighted_sample_by_buckets(regress_other,  max(1, int(other_quota * 0.20)), seed=seed + 3)
    anchor_pick           = weighted_sample_by_buckets(anchor_badcases, max(1, int(other_quota * 0.15)), seed=seed + 4)

    merged = binary_pick + recent_other_pick + persistent_other_pick + regression_other_pick + anchor_pick
    merged = dedup_errors(merged)

    if len(merged) > max_badcases:
        rnd.shuffle(merged)
        merged = merged[:max_badcases]

    return merged


# =========================================================
# 12) prescreen
# =========================================================
def build_prescreen_set(
    recent_badcases: List[Dict[str, Any]],
    persistent_badcases: List[Dict[str, Any]],
    regression_badcases: List[Dict[str, Any]],
    anchor_set: List[Dict[str, Any]],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rnd = random.Random(seed)

    def to_sample(items: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
        if len(items) <= n:
            return items[:]
        arr = items[:]
        rnd.shuffle(arr)
        return arr[:n]

    merged: List[Dict[str, Any]] = []
    merged.extend(to_sample(recent_badcases, 50))
    merged.extend(to_sample(persistent_badcases, 40))
    merged.extend(to_sample(regression_badcases, 40))
    merged.extend(to_sample(anchor_set, 40))

    norm = []
    seen = set()
    for x in merged:
        q = x.get("query", "")
        gt = x.get("人工确认", x.get("gold", ""))
        sig = (q, gt)
        if sig in seen:
            continue
        seen.add(sig)
        gt_l2 = x.get("人工确认二级", x.get("gold_l2", ""))
        norm.append({"query": q, "人工确认": gt, "人工确认二级": gt_l2})

    if len(norm) > MAX_PRESCREEN_SAMPLES:
        rnd.shuffle(norm)
        norm = norm[:MAX_PRESCREEN_SAMPLES]
    return norm


# =========================================================
# 12.1) 错误簇定向修复
# =========================================================
def _cluster_signature(err: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    tags = err.get("trigger_tags") or ["其他"]
    tag = tags[0] if isinstance(tags, list) and tags else "其他"
    gold_l2 = str(err.get("gold_l2", "")).strip()
    return (
        str(err.get("type", "")).strip(),
        str(err.get("gold", err.get("人工确认", ""))).strip(),
        str(err.get("pred", "")).strip(),
        str(tag).strip(),
        gold_l2,
    )


def build_error_clusters(
    recent_badcases: List[Dict[str, Any]],
    recent_valid_badcases: List[Dict[str, Any]],
    persistent_badcases: List[Dict[str, Any]],
    regression_badcases: List[Dict[str, Any]],
    max_clusters: int = MAX_ERROR_CLUSTERS,
) -> List[Dict[str, Any]]:
    source_weight = {
        "recent_train": 1.0,
        "recent_valid": 1.6,
        "persistent": 1.3,
        "regression": 1.8,
    }
    grouped: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}

    def _ingest(items: List[Dict[str, Any]], source_name: str) -> None:
        for x in dedup_errors(items):
            sig = _cluster_signature(x)
            err_type = sig[0]
            pred = sig[2]
            priority_boost = 1.0
            if err_type == "L2错分" or err_type == "L2回归错误":
                priority_boost = 1.3
            elif err_type == "误判(负→正)":
                priority_boost = 1.75 if pred == "养生" else 1.45
            elif err_type == "漏判(正→负)":
                priority_boost = 1.15
            bucket = grouped.setdefault(
                sig,
                {
                    "type": sig[0],
                    "gold": sig[1],
                    "pred": sig[2],
                    "trigger_tag": sig[3],
                    "gold_l2": sig[4],
                    "weighted_score": 0.0,
                    "count": 0,
                    "sources": Counter(),
                    "sample_queries": [],
                },
            )
            bucket["weighted_score"] += source_weight[source_name] * priority_boost
            bucket["count"] += 1
            bucket["sources"][source_name] += 1
            q = str(x.get("query", "")).strip()
            if q and q not in bucket["sample_queries"] and len(bucket["sample_queries"]) < 4:
                bucket["sample_queries"].append(q)

    _ingest(recent_badcases, "recent_train")
    _ingest(recent_valid_badcases, "recent_valid")
    _ingest(persistent_badcases, "persistent")
    _ingest(regression_badcases, "regression")

    clusters = list(grouped.values())
    clusters.sort(
        key=lambda z: (
            -float(z.get("weighted_score", 0.0)),
            -int(z.get("count", 0)),
            z.get("type", ""),
        )
    )
    return clusters[:max_clusters]


def cluster_to_goal(cluster: Dict[str, Any]) -> str:
    err_type = str(cluster.get("type", "")).strip()
    gold = str(cluster.get("gold", "")).strip()
    pred = str(cluster.get("pred", "")).strip()
    tag = str(cluster.get("trigger_tag", "其他")).strip() or "其他"
    gold_l2 = str(cluster.get("gold_l2", "")).strip()
    examples = cluster.get("sample_queries") or []
    ex_text = "；".join([x[:28] for x in examples[:2]]) if examples else "无"

    prefix = (
        f"【错误簇定向修复】重点修复错误簇：{gold} -> {pred} / {err_type} / 触发标签={tag}。"
        f"代表 query：{ex_text}。"
    )

    if err_type == "L2错分":
        return (
            prefix
            + f"目标：修复二级分类错误，正确的二级标签应为【{gold_l2}】。"
            + "检查二级标签定义边界，补充区分规则，不要影响一级分类准确率。"
        )
    if err_type == "L2回归错误":
        return (
            prefix
            + f"目标：修复L2回归错误，正确的二级标签应为【{gold_l2}】。"
            + "恢复之前正确的二级分类，检查是否某条规则改动导致了回归。"
        )
    if err_type == "漏判(正→负)":
        return (
            prefix
            + "目标：凡是存在明确中医/养生信号的查询，不要再落入【非养生】；"
            + "优先补充正类触发条件，但不要放宽无中医信号的普通生活/采购/职业类边界。"
        )
    if err_type == "误判(负→正)":
        if pred == "养生":
            return (
                prefix
                + "目标：优先收紧【养生】触发条件，明确无中医信号、纯普通生活、商业采购、职业学业、学校专业、"
                + "普通食物营养类查询应归【非养生】；不要误伤真正有中医调理/辨证/方剂语义的查询。"
            )
        return (
            prefix
            + "目标：收紧正类触发条件，明确无中医信号、纯普通生活、商业采购、职业学业类查询应归【非养生】；"
            + "不要误伤真正有中医调理语义的查询。"
        )
    if gold == "养生" and pred == "泛健康":
        return (
            prefix
            + "目标：把中医调理、方剂功效、体质辨析、药膳食疗、医美后中医养护等查询稳住在【养生】；"
            + "只有明确挂号/价格/副作用/治疗决策/手术医美时才归【泛健康】。"
        )
    if gold == "泛健康" and pred == "养生":
        return (
            prefix
            + "目标：保护【泛健康】边界，尤其是医院/医生/挂号/价格购买/副作用/联用/治疗决策类；"
            + "避免被'中医''功效'等词表面吸引误判成【养生】。"
        )
    if gold == "非养生" and pred in ("养生", "泛健康"):
        return (
            prefix
            + "目标：强化【非养生】边界，明确普通食物营养、无中医语义的症状问法、学校专业、职业考试、商业采购等不属于养生意图。"
        )
    return (
        prefix
        + "目标：围绕该错误簇做局部修补，只修这一类高频边界，不要顺手改动无关标签定义。"
    )


def build_cluster_targeted_goals(
    recent_badcases: List[Dict[str, Any]],
    recent_valid_badcases: List[Dict[str, Any]],
    persistent_badcases: List[Dict[str, Any]],
    regression_badcases: List[Dict[str, Any]],
    max_goals: int = MAX_ERROR_CLUSTERS,
) -> List[str]:
    clusters = build_error_clusters(
        recent_badcases=recent_badcases,
        recent_valid_badcases=recent_valid_badcases,
        persistent_badcases=persistent_badcases,
        regression_badcases=regression_badcases,
        max_clusters=max_goals,
    )
    return [cluster_to_goal(x) for x in clusters]


# =========================================================
# 13) Step A：错误归因
# =========================================================
def llm_error_analysis(
    llm: "LLM",
    current_rules_text: str,
    current_metrics_summary: str,
    mixed_badcases: List[Dict[str, Any]],
    candidate_goal: str,
    temperature: float = 0.2,
    max_tokens: int = 3200,
    debug: bool = False,
) -> Dict[str, Any]:
    badcases_json = json.dumps(
        [
            {
                "query": x.get("query", ""),
                "gold": x.get("gold", x.get("人工确认", "")),
                "pred": x.get("pred", ""),
                "gold_l2": x.get("gold_l2", ""),
                "pred_l2": x.get("pred_l2", ""),
                "type": x.get("type", ""),
                "trigger_tags": x.get("trigger_tags", []),
            }
            for x in mixed_badcases
        ],
        ensure_ascii=False,
    )

    prompt = r"""
你是"中医养生意图规则诊断工程师"。
任务：阅读 CURRENT_RULES、CURRENT_METRICS、TARGET_GOAL 和 MIXED_BADCASES，做"错误类型归因总结"，不允许直接改写规则全文。
MIXED_BADCASES 中包含 gold_l2/pred_l2 字段，请同时分析二级分类错误。

硬约束：
1) 你必须输出【唯一一个】JSON 对象，JSON 之外不得有任何字符
2) JSON 必须可被 json.loads 解析
3) 字段必须且只能包含：
   - error_buckets
   - top_conflicts
   - textual_gradient
   - must_not_change
   - priority_summary
   - risk_summary
4) error_buckets 是数组，每个元素必须包含：
   - name
   - pattern
   - fix_hint
   - priority
5) textual_gradient 是对象，必须包含：
   - over_general_rules: 哪些规则过宽导致误判
   - under_covered_cases: 哪些样本模式覆盖不足导致漏判
   - conflict_rules: 哪些规则边界互相冲突
   - l2_boundary_errors: 哪些二级标签边界需要修正
   - edit_direction: 本轮应该朝哪个方向做最小编辑
6) priority 只能是 high / medium / low
7) pattern 用关键词模式、触发表达、边界类型描述，不要写很长
8) fix_hint 只写"应该怎么补规则"，不要直接给完整新规则
9) top_conflicts 列出最常见的类别混淆
10) must_not_change 列出当前规则中必须保持不变的边界
11) priority_summary 简述本轮最该优先修的 1~2 个问题
12) risk_summary 简述本轮最容易修坏的边界
13) 请结合 CURRENT_METRICS 和 TARGET_GOAL 判断本轮重点，不要平均用力
14) 若 TARGET_GOAL 含"二分类优先"，error_buckets 中必须包含至少一个专门针对
    "漏判(正→负)"或"误判(负→正)"的桶，priority 设为 high
15) 二分类错误（漏判/误判）比三分类内部混淆更优先，除非 TARGET_GOAL 明确只要求三分类
16) textual_gradient.edit_direction 必须具体到 1~2 个规则边界，不要写泛泛的"提升准确率"

[CURRENT_METRICS]
{current_metrics}
[/CURRENT_METRICS]

[TARGET_GOAL]
{candidate_goal}
[/TARGET_GOAL]

[CURRENT_RULES]
{current_rules}
[/CURRENT_RULES]

[MIXED_BADCASES]
{badcases}
[/MIXED_BADCASES]

只输出 JSON，例如：
{{
  "error_buckets":[
    {{
      "name":"中成药体质适配 vs 药品联用混淆",
      "pattern":"能不能一起吃|搭配吃|联合用药",
      "fix_hint":"区分体质适配咨询与明确联用/副作用咨询",
      "priority":"high"
    }}
  ],
  "top_conflicts":[
    "养生 vs 泛健康: 中成药属性咨询 vs 联用/治病咨询"
  ],
  "textual_gradient":{{
    "over_general_rules":["把所有中医馆/调理中心一律归养生可能导致商业机构误判"],
    "under_covered_cases":["术后中医调理类 query 覆盖不足"],
    "conflict_rules":["医美术后护理同时出现在养生和泛健康边界"],
    "l2_boundary_errors":["中医体质调理 与 中成药/方剂咨询 的优先级需要更明确"],
    "edit_direction":"只收紧医美/机构商业信息边界，同时补充术后中医调理的归属条件"
  }},
  "must_not_change":[
    "三大标签含义不变",
    "找医院/挂号仍归泛健康",
    "完全无关话题仍归非养生"
  ],
  "priority_summary":"优先降低养生与泛健康的内部混淆",
  "risk_summary":"不要为了减少泛健康预测而误伤明确挂号/医院/价格/副作用类查询"
}}
""".strip()

    final_prompt = prompt.format(
        current_metrics=current_metrics_summary,
        current_rules=current_rules_text,
        badcases=badcases_json,
        candidate_goal=candidate_goal,
    )

    texts = safe_generate_batch(
        llm=llm,
        prompts=[final_prompt],
        init_max_tokens=max_tokens,
        temperature=temperature,
        top_p=1.0,
        max_limit=4096,
        stop=None,
    )

    raw = (texts[0] if texts else "").strip()
    parsed = parse_model_json(raw)

    if debug:
        print("\n[debug] STEP_A_RAW_HEAD:\n", raw[:1200])
        print("[debug] STEP_A_PARSED_KEYS:", list(parsed.keys()) if isinstance(parsed, dict) else type(parsed))

    if not isinstance(parsed, dict):
        return {}

    required = {"error_buckets", "top_conflicts", "textual_gradient", "must_not_change", "priority_summary", "risk_summary"}
    if not required.issubset(set(parsed.keys())):
        return {}

    if not isinstance(parsed.get("error_buckets"), list) or len(parsed.get("error_buckets")) == 0:
        return {}

    textual_gradient = parsed.get("textual_gradient")
    gradient_required = {
        "over_general_rules",
        "under_covered_cases",
        "conflict_rules",
        "l2_boundary_errors",
        "edit_direction",
    }
    if not isinstance(textual_gradient, dict) or not gradient_required.issubset(set(textual_gradient.keys())):
        return {}

    return parsed


# =========================================================
# 14) Step B：最小改写 rules_text
# =========================================================
def split_rules_text_sections(rules_text: str) -> Tuple[str, Dict[str, str], List[str]]:
    text = (rules_text or "").strip()
    if not text:
        return "", {}, []

    lines = text.splitlines()
    header_lines: List[str] = []
    sections: Dict[str, List[str]] = {}
    order: List[str] = []
    current_key: Optional[str] = None

    for line in lines:
        m = re.match(r"^\s*(\d+)\.\s*", line)
        if m:
            current_key = m.group(1)
            if current_key not in sections:
                sections[current_key] = []
                order.append(current_key)
            sections[current_key].append(line)
            continue

        if current_key is None:
            header_lines.append(line)
        else:
            sections[current_key].append(line)

    return (
        "\n".join(header_lines).strip(),
        {k: "\n".join(v).strip() for k, v in sections.items()},
        order,
    )


def merge_rules_text_sections(
    header: str,
    sections: Dict[str, str],
    order: List[str],
) -> str:
    parts: List[str] = []
    if header.strip():
        parts.append(header.strip())
    for key in order:
        value = (sections.get(key) or "").strip()
        if value:
            parts.append(value)
    return "\n\n".join(parts).strip()


def apply_section_updates_to_rules(
    current_rules_text: str,
    updated_sections: Dict[str, str],
) -> str:
    header, sections, order = split_rules_text_sections(current_rules_text)
    merged = dict(sections)

    for key, value in updated_sections.items():
        k = str(key).strip()
        v = (value or "").strip()
        if k not in merged or not v:
            continue
        if not re.match(rf"^\s*{re.escape(k)}\.\s*", v):
            continue
        merged[k] = v

    return merge_rules_text_sections(header, merged, order)


def llm_rewrite_rules_by_sections(
    llm: "LLM",
    current_rules_text: str,
    current_metrics_summary: str,
    analysis: Dict[str, Any],
    mixed_badcases: List[Dict[str, Any]],
    candidate_goal: str,
    temperature: float = 0.2,
    max_tokens: int = 2200,
    debug: bool = False,
) -> str:
    _, current_sections, section_order = split_rules_text_sections(current_rules_text)
    if not current_sections or not section_order:
        return ""

    badcases_json = json.dumps(
        [
            {
                "query": x.get("query", ""),
                "gold": x.get("gold", x.get("人工确认", "")),
                "pred": x.get("pred", ""),
                "gold_l2": x.get("gold_l2", ""),
                "pred_l2": x.get("pred_l2", ""),
                "type": x.get("type", ""),
                "trigger_tags": x.get("trigger_tags", []),
            }
            for x in mixed_badcases
        ],
        ensure_ascii=False,
    )
    analysis_json = json.dumps(analysis, ensure_ascii=False)
    textual_gradient_summary = build_textual_gradient_summary(analysis)
    sections_json = json.dumps(current_sections, ensure_ascii=False)

    # 计算每个 section 的当前长度，告诉模型严格遵守
    section_len_hint = "、".join(f"section {k} 约 {len(v)} 字" for k, v in current_sections.items())

    prompt = r"""你是"中医养生意图规则工程师"。
任务：只对 CURRENT_RULES 中最相关的 1~2 个章节做局部改写，其他章节保持原样。
请优先依据 STEP_A_ANALYSIS.textual_gradient.edit_direction 修改；over_general_rules 用于收紧过宽规则，under_covered_cases 用于补充漏判边界，conflict_rules 和 l2_boundary_errors 用于澄清一级/二级冲突。

硬约束：
1) 直接输出一个 JSON 对象，不要输出任何其他文字、说明、代码块标记
2) JSON 格式：{{"updated_sections":{{"章节编号":"章节完整文本"}}}}
3) key 只能是 "1"/"2"/"3"/"4"/"5"/"6"/"7"，最多更新 3 个 section
4) value 必须是该章节的完整文本，首行以对应编号开头如 "2. ..."
5) 换行写成 "\n"
6) 严禁添加子编号(如2.1/2.2)、示例查询、输出格式说明、分类体系树状图
7) 每个 section 的长度必须与原 section 相近（{section_len_hint}），严禁超过原长度的 1.5 倍
8) 只做最小改动：增删改几个关键词/短句即可，保留原句结构
9) 三类标签不能改变：养生 / 泛健康 / 非养生
10) 只允许围绕 textual_gradient.edit_direction 指定的边界改写，不要顺手优化无关章节
11) 若 textual_gradient.l2_boundary_errors 非空，必须优先澄清对应二级标签边界

[CURRENT_METRICS]
{current_metrics}
[/CURRENT_METRICS]

[TARGET_GOAL]
{candidate_goal}
[/TARGET_GOAL]

[TEXTUAL_GRADIENT]
{textual_gradient}
[/TEXTUAL_GRADIENT]

[STEP_A_ANALYSIS]
{analysis}
[/STEP_A_ANALYSIS]

[CURRENT_RULE_SECTIONS]
{sections}
[/CURRENT_RULE_SECTIONS]

[REPRESENTATIVE_BADCASES]
{badcases}
[/REPRESENTATIVE_BADCASES]

直接输出 JSON（你的输出第一个字符必须是左花括号，不要有任何前缀文字）：""".strip()

    final_prompt = prompt.format(
        current_metrics=current_metrics_summary,
        candidate_goal=candidate_goal,
        analysis=analysis_json,
        textual_gradient=textual_gradient_summary,
        sections=sections_json,
        badcases=badcases_json,
        section_len_hint=section_len_hint,
    )

    texts = safe_generate_batch(
        llm=llm,
        prompts=[final_prompt],
        init_max_tokens=min(max_tokens, 1600),
        temperature=temperature,
        top_p=1.0,
        max_limit=2400,
        stop=None,
    )

    raw = (texts[0] if texts else "").strip()
    parsed = parse_model_json(raw)

    if debug:
        print("\n[debug] STEP_B_SECTION_RAW_HEAD:\n", raw[:1200])

    if not isinstance(parsed, dict):
        return ""

    updated_sections = parsed.get("updated_sections")
    if not isinstance(updated_sections, dict):
        return ""
    if len(updated_sections) == 0 or len(updated_sections) > 3:
        return ""

    normalized_updates: Dict[str, str] = {}
    for key, value in updated_sections.items():
        k = str(key).strip()
        v = str(value or "").strip()
        if k not in current_sections or not v:
            return ""
        if "\\n" in v:
            v = v.replace("\\n", "\n")
        if not re.match(rf"^\s*{re.escape(k)}\.\s*", v):
            return ""
        # 拒绝超过原 section 1.5 倍长度的输出
        orig_len = len(current_sections[k])
        if orig_len > 0 and len(v) > orig_len * 1.5:
            if debug:
                print(f"[debug] section {k} too long: {len(v)} > {orig_len}*1.5={int(orig_len*1.5)}")
            return ""
        normalized_updates[k] = v

    merged_rules = apply_section_updates_to_rules(current_rules_text, normalized_updates)
    if merged_rules.strip() == current_rules_text.strip():
        return ""

    _, merged_sections, merged_order = split_rules_text_sections(merged_rules)
    if merged_order != section_order:
        return ""
    if set(merged_sections.keys()) != set(current_sections.keys()):
        return ""

    return merged_rules


def build_textual_gradient_summary(analysis: Dict[str, Any]) -> str:
    """Build a compact textual-gradient summary for rule rewriting prompts."""
    gradient = analysis.get("textual_gradient", {}) if isinstance(analysis, dict) else {}
    if not isinstance(gradient, dict):
        return ""
    return json.dumps(
        {
            "edit_direction": gradient.get("edit_direction", ""),
            "over_general_rules": gradient.get("over_general_rules", []),
            "under_covered_cases": gradient.get("under_covered_cases", []),
            "conflict_rules": gradient.get("conflict_rules", []),
            "l2_boundary_errors": gradient.get("l2_boundary_errors", []),
        },
        ensure_ascii=False,
    )


def llm_rewrite_rules_minimal(
    llm: "LLM",
    current_rules_text: str,
    current_metrics_summary: str,
    analysis: Dict[str, Any],
    mixed_badcases: List[Dict[str, Any]],
    candidate_goal: str,
    temperature: float = 0.2,
    max_tokens: int = 2600,
    debug: bool = False,
) -> str:
    badcases_json = json.dumps(
        [
            {
                "query": x.get("query", ""),
                "gold": x.get("gold", x.get("人工确认", "")),
                "pred": x.get("pred", ""),
                "gold_l2": x.get("gold_l2", ""),
                "pred_l2": x.get("pred_l2", ""),
                "type": x.get("type", ""),
                "trigger_tags": x.get("trigger_tags", []),
            }
            for x in mixed_badcases
        ],
        ensure_ascii=False,
    )
    analysis_json = json.dumps(analysis, ensure_ascii=False)
    textual_gradient_summary = build_textual_gradient_summary(analysis)
    max_allowed_len = int(len(current_rules_text) * MAX_RULE_EXPAND_RATIO)

    prompt = r"""你是"中医养生意图规则工程师"。基于 STEP_A_ANALYSIS 对 CURRENT_RULES 做最小改动。

硬约束：
1) 直接输出一个 JSON 对象，前后不要有任何文字或代码块标记
2) JSON 只有一个字段 new_rules_text，值是完整规则文本
3) 换行写成 "\n"
4) 只能在 CURRENT_RULES 基础上增删改几个短句/关键词，严禁重写整个规则
5) 必须保持 CURRENT_RULES 的精确结构：以"【一级标签定义】"开头，包含 1. 2. 3. 4. 5. 6. 7. 共七个一级章节
6) 严禁使用子编号（1.1/1.2/2.1/2.2等）、判别示例表格、典型查询列表、输出格式说明、分类体系树状图
7) 新规则总长度不超过 {max_allowed_len} 字符（当前 CURRENT_RULES 约 {current_rules_len} 字符）
8) 必须优先依据 TEXTUAL_GRADIENT.edit_direction 修改；不要平均改写所有规则
9) over_general_rules 用于收紧过宽规则，under_covered_cases 用于补漏，conflict_rules 和 l2_boundary_errors 用于澄清一级/二级边界

[CURRENT_METRICS]
{current_metrics}
[/CURRENT_METRICS]

[TARGET_GOAL]
{candidate_goal}
[/TARGET_GOAL]

[TEXTUAL_GRADIENT]
{textual_gradient}
[/TEXTUAL_GRADIENT]

[STEP_A_ANALYSIS]
{analysis}
[/STEP_A_ANALYSIS]

[CURRENT_RULES]
{current_rules}
[/CURRENT_RULES]

[REPRESENTATIVE_BADCASES]
{badcases}
[/REPRESENTATIVE_BADCASES]

直接输出 JSON（你的输出第一个字符必须是左花括号）：""".strip()

    final_prompt = prompt.format(
        current_metrics=current_metrics_summary,
        analysis=analysis_json,
        textual_gradient=textual_gradient_summary,
        current_rules=current_rules_text,
        badcases=badcases_json,
        max_allowed_len=max_allowed_len,
        candidate_goal=candidate_goal,
        current_rules_len=len(current_rules_text),
    )

    texts = safe_generate_batch(
        llm=llm,
        prompts=[final_prompt],
        init_max_tokens=min(max_tokens, 1800),
        temperature=temperature,
        top_p=1.0,
        max_limit=2600,
        stop=None,
    )

    raw = (texts[0] if texts else "").strip()
    parsed = parse_model_json(raw)

    if isinstance(parsed, dict):
        new_rules_escaped = (parsed.get("new_rules_text") or "").strip()
    else:
        new_rules_escaped = ""

    if not new_rules_escaped:
        new_rules_escaped = extract_json_string_field(raw, "new_rules_text").strip()

    if debug:
        print("\n[debug] STEP_B_RAW_HEAD:\n", raw[:1200])
        print("[debug] STEP_B_NEW_RULES_ESCAPED_HEAD:\n", new_rules_escaped[:500])

    if not new_rules_escaped or len(new_rules_escaped) < 80:
        return ""

    if "\\n" in new_rules_escaped:
        new_rules = new_rules_escaped.replace("\\n", "\n")
    else:
        new_rules = new_rules_escaped

    if len(new_rules) > max_allowed_len:
        if debug:
            print(f"[debug] StepB output too long: {len(new_rules)} > {max_allowed_len}")
        return ""

    if new_rules.strip() == current_rules_text.strip():
        return ""

    return new_rules


# =========================================================
# 14.1) 候选规则结构校验
# =========================================================
def validate_rules_text_candidate(new_rules: str, current_rules_text: str) -> Tuple[bool, str]:
    text = (new_rules or "").strip()
    if not text:
        return False, "empty"

    required_markers = [
        "1.", "2.", "3.", "4.", "5.", "6.", "7.",
        "养生", "泛健康", "非养生",
        "中医体质调理", "药食同源", "中成药",
    ]
    for marker in required_markers:
        if marker not in text:
            return False, f"missing_marker:{marker}"

    # 开头必须是 "规则：" 或 "【一级标签定义】" 之一
    if not (text.startswith("规则") or text.startswith("【")):
        return False, "missing_header"

    lines = [x.rstrip() for x in text.splitlines() if x.strip()]
    if len(lines) < 10:
        return False, "too_few_lines"

    last_char = text[-1]
    if last_char in "，、：:（(【[":
        return False, f"bad_tail:{last_char}"

    dangling_header = re.search(r"\n\s*\d+\.\s*[^\n]{0,30}[：:]\s*\Z", "\n" + text)
    if dangling_header:
        return False, "dangling_header_at_end"

    if abs(len(lines) - len([x for x in current_rules_text.splitlines() if x.strip()])) > 20:
        return False, "line_count_shift_too_large"

    return True, "ok"


# =========================================================
# 15) 两步法候选生成
# =========================================================
def get_candidate_goal(candidate_idx: int) -> str:
    goals = [
        # ---- 先收紧"养生过泛" ----
        "优先保护 非养生 边界，避免把普通食物/营养/生活/职业学业类话题误判成健康正类。",
        "【保守收敛】优先修复 非养生 -> 养生 的误判，先收紧养生触发条件，再考虑泛健康边界。",
        "优先降低 非养生 -> 泛健康 的误判，尤其是无明确中医语义的普通生活/商业/职业类查询。",
        # ---- 三分类方向 ----
        "优先降低 养生 -> 泛健康 的内部混淆，同时尽量不影响非养生边界。",
        "优先降低 正类 -> 非养生 的漏判，尤其是带中医/方剂/调理/功效信号的查询。",
        "优先保护 泛健康 边界，确保医院/挂号/价格/副作用/联用/医美类仍稳定归泛健康。",
        "只允许做很小补充，重点修高频冲突，不要扩写太多规则。",
        "优先处理 persistent errors 和 regression errors，不要只盯 recent errors。",
        # ---- 二分类专项方向（重点） ----
        "【二分类优先】集中消除误判(负->正)：凡是无中医信号/纯普通生活/职业/采购类查询被判为正类，"
        "须收紧规则使其归入非养生，不要误伤有中医信号的查询。",
        "【二分类优先】同时降低漏判和误判：梳理正类/负类分界条件，在不引入回归的前提下，"
        "最大化二级准确率，三分类允许微小波动。",
        "【二分类优先】集中消除漏判(正->负)：凡是含中医/养生信号的查询被误判为非养生，"
        "须补充规则使其回到正类（养生或泛健康），不要影响非中医类边界。",
        # ---- 具体 badcase 修复 ----
        "重点修复：医美/注射后的中医养生咨询（如打完水光针/玻尿酸后喝中药）应判【养生】，而非泛健康。",
        "重点修复：养生馆/中医馆/经络馆/调理中心的地址/电话/服务咨询应判【养生】，不要因为有'附近'等词误判为泛健康。",
        "重点修复：职业/学业/就业/专业选择（即使涉及中医相关专业）应判【非养生】，不要误判为养生。",
        "重点修复：保健品/祛斑/抗衰老/美容（含中医/天然成分）应判【养生】，不要因为有'保健品'词误判为泛健康。",
        # ---- L2 二级分类专项方向 ----
        "【L2优先】重点提升养生二级分类准确率：区分中医体质调理 vs 药食同源/食疗 vs 中成药/方剂咨询，"
        "含体质词优先归中医体质调理，多味散方归药食同源，有方剂名归中成药。",
        "【L2优先】重点提升泛健康二级分类准确率：区分疾病管理/治疗 vs 药品相关 vs 医疗机构/商业信息，"
        "明确西药/外用药归药品相关，具体疾病归疾病管理，医院/采购归医疗机构。",
        "【L2优先】修复中医体质调理与中成药/方剂咨询的混淆：含体质词（XX虚/XX火/XX湿）优先归中医体质调理，"
        "即使同时提到中成药名；只问方剂功效/区别才归中成药。",
        "【L2优先】修复药食同源/食疗与中成药/方剂咨询的混淆：无方剂名的多味药材列表归药食同源，"
        "有方剂名（XX丸/XX散/XX汤/XX片）归中成药。",
        "【L2优先】修复养生动作/方法与经络穴位/典籍的混淆：艾灸/拔罐/泡脚归养生动作，"
        "穴位位置/针灸归经络穴位。",
        "【L2优先】综合提升L2准确率，在不损失L1准确率的前提下，优化二级标签定义中的边界描述。",
    ]
    return goals[candidate_idx % len(goals)]


def choose_candidate_goal(
    candidate_idx: int,
    cluster_goals: List[str],
) -> str:
    if candidate_idx < len(cluster_goals):
        return cluster_goals[candidate_idx]
    return get_candidate_goal(candidate_idx - len(cluster_goals))


def llm_propose_new_rules_text_2step(
    llm: "LLM",
    current_rules_text: str,
    metrics_summary: str,
    mixed_badcases: List[Dict[str, Any]],
    candidate_goal: str,
    temperature_a: float = 0.2,
    temperature_b: float = 0.2,
    max_tokens_a: int = 4000,
    max_tokens_b: int = 3200,
    debug: bool = False,
) -> str:
    analysis = llm_error_analysis(
        llm=llm,
        current_rules_text=current_rules_text,
        current_metrics_summary=metrics_summary,
        mixed_badcases=mixed_badcases,
        candidate_goal=candidate_goal,
        temperature=temperature_a,
        max_tokens=max_tokens_a,
        debug=debug,
    )
    if not analysis:
        if debug:
            print("[debug] StepA failed, skip this candidate")
        return ""

    section_patched_rules = llm_rewrite_rules_by_sections(
        llm=llm,
        current_rules_text=current_rules_text,
        current_metrics_summary=metrics_summary,
        analysis=analysis,
        mixed_badcases=mixed_badcases,
        candidate_goal=candidate_goal,
        temperature=temperature_b,
        max_tokens=min(max_tokens_b, 2200),
        debug=debug,
    )
    if section_patched_rules:
        return section_patched_rules

    new_rules = llm_rewrite_rules_minimal(
        llm=llm,
        current_rules_text=current_rules_text,
        current_metrics_summary=metrics_summary,
        analysis=analysis,
        mixed_badcases=mixed_badcases,
        candidate_goal=candidate_goal,
        temperature=temperature_b,
        max_tokens=max_tokens_b,
        debug=debug,
    )
    return new_rules


# =========================================================
# 16) 结果比较 / 接受条件
# =========================================================
def count_correct_from_pred_map(dataset: List[Dict[str, Any]], pred_map: Dict[str, Dict[str, str]]) -> int:
    c = 0
    for x in dataset:
        q = x.get("query", "")
        gt = (x.get("人工确认") or "").strip()
        gt_l2 = (x.get("人工确认二级") or "").strip()
        info = pred_map.get(q, {})
        pred_l1 = info.get("l1", "") if isinstance(info, dict) else str(info)
        pred_l2 = info.get("l2", "") if isinstance(info, dict) else ""
        if pred_l1 == gt:
            # L1 correct; also check L2 if available
            if gt_l2 and pred_l2 == gt_l2:
                c += 1
            elif not gt_l2:
                c += 1
    return c


def compare_anchor_drop(
    anchor_set: List[Dict[str, Any]],
    prev_pred_map: Dict[str, Dict[str, str]],
    curr_pred_map: Dict[str, Dict[str, str]],
) -> int:
    prev_correct = count_correct_from_pred_map(anchor_set, prev_pred_map)
    curr_correct = count_correct_from_pred_map(anchor_set, curr_pred_map)
    return prev_correct - curr_correct


def regression_ratio(regression_count: int, reference_size: int) -> float:
    if reference_size <= 0:
        return 0.0
    return regression_count / reference_size


def accept_candidate(
    curr_valid_metrics: Dict[str, Any],
    cand_valid_metrics: Dict[str, Any],
    curr_anchor_correct: int,
    cand_anchor_correct: int,
    regression_count: int,
    valid_size: int,
    cand_rules: str,
    current_rules: str,
    debug: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    curr_valid_3 = float(curr_valid_metrics.get("三分类精确匹配准确率", 0.0))
    cand_valid_3 = float(cand_valid_metrics.get("三分类精确匹配准确率", 0.0))

    curr_binary_acc = float(curr_valid_metrics.get("binary_accuracy", 0.0))
    cand_binary_acc = float(cand_valid_metrics.get("binary_accuracy", 0.0))
    curr_fp = int(curr_valid_metrics.get("fp", 0))
    cand_fp = int(cand_valid_metrics.get("fp", 0))

    # L2 准确率
    curr_l2_acc = float(curr_valid_metrics.get("l2_accuracy", 0.0))
    cand_l2_acc = float(cand_valid_metrics.get("l2_accuracy", 0.0))

    curr_combined_score = score_metrics(curr_valid_metrics)
    cand_combined_score = score_metrics(cand_valid_metrics)

    # 接受逻辑：
    # 1) 基础路径：二级不下降 且 (三级提升 或 三级近似持平+二级提升)
    # 2) 二分类优先路径：二级显著提升(>=BINARY_GAIN_FOR_THREE_SLACK)，
    #    且三级仅轻微回退(<=THREE_CLS_SLACK_SAMPLES个样本)，允许接受
    # 3) L2 主导路径：L2 显著提升(>=0.5%) + L1 最多退 2 样本 → 接受
    # 4) 回归和 anchor 通过
    binary_not_worse = cand_binary_acc >= curr_binary_acc
    l2_not_worse = cand_l2_acc >= curr_l2_acc - 1e-6
    three_better = cand_valid_3 > curr_valid_3
    # 放宽 tie 判断：允许三分类在 1/valid_size 以内的浮点误差
    three_approx_tie = abs(cand_valid_3 - curr_valid_3) <= (1.5 / max(valid_size, 1))
    three_tie_binary_better = three_approx_tie and (
        cand_binary_acc > curr_binary_acc + BINARY_ACC_MIN_IMPROVE_ON_TIE
    )

    # 二分类优先路径：二级大幅提升时，允许三级小幅回退
    binary_gain = cand_binary_acc - curr_binary_acc
    three_slack_samples = round((curr_valid_3 - cand_valid_3) * valid_size)
    binary_led_accept = (
        binary_gain >= BINARY_GAIN_FOR_THREE_SLACK
        and three_slack_samples <= THREE_CLS_SLACK_SAMPLES
        and binary_not_worse is False  # 只有 binary 真正提升时才走这条路
    )
    # 注意：binary_led_accept 时 binary_not_worse 可能为 True，统一用 binary_gain 判断
    binary_led_accept = (
        binary_gain >= BINARY_GAIN_FOR_THREE_SLACK
        and three_slack_samples <= THREE_CLS_SLACK_SAMPLES
    )

    # L2 主导路径：L2 显著提升(>=0.5%) + L1 三分类最多退 2 样本
    l2_gain = cand_l2_acc - curr_l2_acc
    l2_led_accept = (
        l2_gain >= 0.005
        and three_slack_samples <= THREE_CLS_SLACK_SAMPLES
    )

    # L1 硬防护：L1 三分类退超过 3 样本 → 无条件拒绝
    l1_hard_reject = three_slack_samples > 3

    reasons = {
        "three_class_improved": three_better,
        "three_class_tie_binary_improved": three_tie_binary_better,
        "binary_led_accept": binary_led_accept,
        "l2_led_accept": l2_led_accept,
        "binary_not_worse": binary_not_worse,
        "l2_not_worse": l2_not_worse,
        "fp_not_worse": cand_fp <= curr_fp,
        "regression_ok": (regression_count <= MAX_REGRESSION_ABS)
        and (regression_ratio(regression_count, valid_size) <= MAX_REGRESSION_RATIO),
        "anchor_ok": (curr_anchor_correct - cand_anchor_correct) <= MAX_ANCHOR_DROP,
        "l1_hard_reject": l1_hard_reject,
    }

    penalty = complexity_penalty(cand_valid_metrics, cand_rules, current_rules)
    fp_penalty = max(0, cand_fp - curr_fp) * FALSE_POSITIVE_PENALTY_ALPHA / max(valid_size, 1)
    margin = cand_combined_score - curr_combined_score - penalty - fp_penalty

    if debug:
        print(
            "[debug] accept_candidate reasons:",
            reasons,
            "curr_valid_3=", curr_valid_3,
            "cand_valid_3=", cand_valid_3,
            "curr_binary_acc=", curr_binary_acc,
            "cand_binary_acc=", cand_binary_acc,
            "curr_l2_acc=", curr_l2_acc,
            "cand_l2_acc=", cand_l2_acc,
            "curr_fp=", curr_fp,
            "cand_fp=", cand_fp,
            "binary_gain=", round(binary_gain, 6),
            "l2_gain=", round(l2_gain, 6),
            "three_slack_samples=", three_slack_samples,
            "curr_combined_score=", curr_combined_score,
            "cand_combined_score=", cand_combined_score,
            "penalty=", penalty,
            "fp_penalty=", fp_penalty,
            "margin=", margin,
        )

    if l1_hard_reject:
        ok = False
    else:
        # 基础路径：二级不下降 且 三级有改善（精确匹配或近似持平+二级提升）
        base_ok = (
            binary_not_worse
            and (three_better or three_tie_binary_better)
            and reasons["regression_ok"]
            and reasons["anchor_ok"]
            and (margin > 0)
        )
        # 二分类优先路径：二级大幅提升，三级仅轻微回退，综合分仍为正
        binary_led_ok = (
            binary_led_accept
            and reasons["regression_ok"]
            and reasons["anchor_ok"]
            and (margin > 0)
        )
        # L2 主导路径：L2 显著提升，L1 最多退 2 样本
        l2_led_ok = (
            l2_led_accept
            and reasons["regression_ok"]
            and reasons["anchor_ok"]
            and (margin > 0)
        )
        ok = base_ok or binary_led_ok or l2_led_ok

    info = {
        "curr_valid_score": round(curr_combined_score, 6),
        "cand_valid_score": round(cand_combined_score, 6),
        "curr_valid_3cls_acc": round(curr_valid_3, 6),
        "cand_valid_3cls_acc": round(cand_valid_3, 6),
        "curr_valid_binary_acc": round(curr_binary_acc, 6),
        "cand_valid_binary_acc": round(cand_binary_acc, 6),
        "curr_valid_l2_acc": round(curr_l2_acc, 6),
        "cand_valid_l2_acc": round(cand_l2_acc, 6),
        "curr_valid_fp": curr_fp,
        "cand_valid_fp": cand_fp,
        "fp_delta": cand_fp - curr_fp,
        "binary_gain": round(binary_gain, 6),
        "l2_gain": round(l2_gain, 6),
        "three_slack_samples": three_slack_samples,
        "accept_path": "l2_led" if (l2_led_accept and not (binary_led_accept or three_better)) else ("binary_led" if (binary_led_accept and not three_better) else "base"),
        "regression_count": regression_count,
        "anchor_drop": curr_anchor_correct - cand_anchor_correct,
        "complexity_penalty": penalty,
        "false_positive_penalty": round(fp_penalty, 6),
        "effective_margin": round(margin, 6),
        "reasons": reasons,
    }
    return ok, info


# =========================================================
# 17) 单轮优化
# =========================================================
def improve_rules_one_round(
    llm: "LLM",
    train_set: List[Dict[str, Any]],
    valid_set: List[Dict[str, Any]],
    anchor_set: List[Dict[str, Any]],
    current_rules: str,
    batch_size: int,
    n_candidates: int,
    recent_badcases: List[Dict[str, Any]],
    recent_valid_badcases: List[Dict[str, Any]],
    persistent_badcases: List[Dict[str, Any]],
    regression_badcases: List[Dict[str, Any]],
    current_valid_pred_map: Dict[str, Dict[str, str]],
    debug: bool = False,
    seed: int = 42,
) -> Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, str]], Dict[str, Any]]:
    eval_set = valid_set if valid_set else train_set

    base_train_metrics, _, _, _ = run_eval_collect_badcases(
        llm, train_set, current_rules, batch_size=batch_size, return_pred_map=False
    )
    base_valid_metrics, _, _, base_valid_pred_map = run_eval_collect_badcases(
        llm, eval_set, current_rules, batch_size=batch_size, return_pred_map=True
    )
    base_anchor_eval = eval_anchor_set(llm, anchor_set, current_rules, batch_size=batch_size)
    base_anchor_correct = base_anchor_eval["metrics"]["exact_match"]

    best_rules = current_rules
    best_train_metrics = base_train_metrics
    best_valid_metrics = base_valid_metrics
    best_valid_pred_map = base_valid_pred_map or {}
    best_anchor_correct = base_anchor_correct
    best_accept_info = {}

    recent_focus_badcases = dedup_errors(recent_badcases + recent_valid_badcases)
    anchor_badcases = base_anchor_eval["badcases"]
    metrics_summary = build_metrics_summary(base_valid_metrics)
    mixed_badcases = build_mixed_badcases_for_llm(
        recent_badcases=recent_focus_badcases,
        persistent_badcases=persistent_badcases,
        regression_badcases=regression_badcases,
        anchor_badcases=anchor_badcases,
        max_badcases=MAX_BADCASES_FOR_LLM,
        seed=seed,
    )
    cluster_goals = build_cluster_targeted_goals(
        recent_badcases=recent_badcases,
        recent_valid_badcases=recent_valid_badcases,
        persistent_badcases=persistent_badcases,
        regression_badcases=regression_badcases,
        max_goals=max(n_candidates, MAX_ERROR_CLUSTERS),
    )
    prescreen_set = build_prescreen_set(
        recent_badcases=recent_focus_badcases,
        persistent_badcases=persistent_badcases,
        regression_badcases=regression_badcases,
        anchor_set=anchor_set,
        seed=seed,
    )

    n_explore = n_candidates
    n_refine = max(2, n_candidates // 3)

    # 用于 prescreen 基准（只算一次）
    base_pre_metrics, _, _, _ = run_eval_collect_badcases(
        llm=llm,
        dataset=prescreen_set,
        rules_text=current_rules,
        batch_size=batch_size,
        return_pred_map=False,
    )
    base_pre_score = score_metrics(base_pre_metrics)

    def _eval_and_accept(
        cand_rules: str,
        phase_label: str,
        k: int,
        total: int,
        candidate_goal: str,
    ) -> bool:
        """对候选规则做 prescreen + 完整评估 + acceptance，更新 best_* 变量。返回是否通过。"""
        nonlocal best_rules, best_train_metrics, best_valid_metrics, best_valid_pred_map
        nonlocal best_anchor_correct, best_accept_info

        is_valid_rules, invalid_reason = validate_rules_text_candidate(cand_rules, current_rules)
        if not is_valid_rules:
            print(
                f"    [{phase_label} {k+1}/{total}] invalid_rules {invalid_reason} | skip"
            )
            return False

        pre_metrics, _, _, _ = run_eval_collect_badcases(
            llm=llm,
            dataset=prescreen_set,
            rules_text=cand_rules,
            batch_size=batch_size,
            return_pred_map=False,
        )
        if score_metrics(pre_metrics) + 1e-9 < base_pre_score - 0.01:
            print(
                f"    [{phase_label} {k+1}/{total}] prescreen worse "
                f"{base_pre_score:.4f} -> {score_metrics(pre_metrics):.4f} | skip"
            )
            return False

        cand_train_metrics, _, _, _ = run_eval_collect_badcases(
            llm, train_set, cand_rules, batch_size=batch_size, return_pred_map=False
        )
        cand_valid_metrics, _, cand_valid_results, cand_valid_pred_map = run_eval_collect_badcases(
            llm, eval_set, cand_rules, batch_size=batch_size, return_pred_map=True
        )
        cand_anchor_eval = eval_anchor_set(llm, anchor_set, cand_rules, batch_size=batch_size)
        cand_anchor_correct = cand_anchor_eval["metrics"]["exact_match"]

        regressions = build_regression_badcases(current_valid_pred_map, cand_valid_results)
        regression_count = len(regressions)

        ok, accept_info = accept_candidate(
            curr_valid_metrics=base_valid_metrics,
            cand_valid_metrics=cand_valid_metrics,
            curr_anchor_correct=base_anchor_correct,
            cand_anchor_correct=cand_anchor_correct,
            regression_count=regression_count,
            valid_size=len(eval_set),
            cand_rules=cand_rules,
            current_rules=current_rules,
            debug=debug,
        )

        candidate_goal_short = candidate_goal[:22]
        print(
            f"    [{phase_label} {k+1}/{total}] "
            f"goal={candidate_goal_short}... | "
            f"train_3cls={cand_train_metrics['三分类精确匹配准确率']:.4f} "
            f"valid_3cls={cand_valid_metrics['三分类精确匹配准确率']:.4f} "
            f"valid_2cls={cand_valid_metrics['binary_accuracy']:.4f} "
            f"valid_l2={cand_valid_metrics.get('l2_accuracy', 0.0):.4f} "
            f"anchor={cand_anchor_correct}/{len(anchor_set)} "
            f"reg={regression_count} "
            f"accept={ok}"
        )

        if ok:
            cand_effective_score = score_metrics(cand_valid_metrics) - complexity_penalty(
                cand_valid_metrics, cand_rules, current_rules
            )
            best_effective_score = score_metrics(best_valid_metrics) - complexity_penalty(
                best_valid_metrics, best_rules, current_rules
            )
            if (cand_effective_score > best_effective_score) or (
                abs(cand_effective_score - best_effective_score) < 1e-9
                and cand_anchor_correct > best_anchor_correct
            ):
                best_rules = cand_rules
                best_train_metrics = cand_train_metrics
                best_valid_metrics = cand_valid_metrics
                best_valid_pred_map = cand_valid_pred_map or {}
                best_anchor_correct = cand_anchor_correct
                best_accept_info = accept_info
        return ok

    # ---- 阶段1：探索（高温，多样性） ----
    print(f"  [beam phase-1 explore] n={n_explore}, temp={BEAM_EXPLORE_TEMP}")
    best_explore_rules = current_rules
    best_explore_score = score_metrics(base_valid_metrics)

    for k in range(n_explore):
        candidate_goal = choose_candidate_goal(k, cluster_goals)
        mixed_k = build_mixed_badcases_for_llm(
            recent_badcases=recent_focus_badcases,
            persistent_badcases=persistent_badcases,
            regression_badcases=regression_badcases,
            anchor_badcases=anchor_badcases,
            max_badcases=MAX_BADCASES_FOR_LLM,
            seed=seed + k * 17,
        )
        cand_rules = llm_propose_new_rules_text_2step(
            llm=llm,
            current_rules_text=current_rules,
            metrics_summary=metrics_summary,
            mixed_badcases=mixed_k,
            candidate_goal=candidate_goal,
            temperature_a=0.2,
            temperature_b=BEAM_EXPLORE_TEMP,
            max_tokens_a=3200,
            max_tokens_b=2600,
            debug=debug,
        )
        if not cand_rules:
            print(f"    [explore {k+1}/{n_explore}] empty/parse_failed/no_diff -> skip")
            continue

        accepted = _eval_and_accept(cand_rules, "explore", k, n_explore, candidate_goal)

        # 记录阶段1最优（用于阶段2起点），不要求通过 acceptance，只要 valid score 更高
        if accepted:
            cand_score = score_metrics(best_valid_metrics)  # best_* 已被更新
            if cand_score > best_explore_score:
                best_explore_rules = best_rules
                best_explore_score = cand_score

    # ---- 阶段2：精炼（低温，基于阶段1最优） ----
    refine_base = best_explore_rules  # 若阶段1无改善则等于 current_rules
    refine_label = "refine(from explore)" if refine_base != current_rules else "refine(from base)"
    print(f"  [beam phase-2 refine] n={n_refine}, temp={BEAM_REFINE_TEMP}, base={refine_label}")

    for k in range(n_refine):
        candidate_goal = choose_candidate_goal(n_explore + k, cluster_goals)
        cand_rules = llm_propose_new_rules_text_2step(
            llm=llm,
            current_rules_text=refine_base,
            metrics_summary=metrics_summary,
            mixed_badcases=mixed_badcases,
            candidate_goal=candidate_goal,
            temperature_a=0.2,
            temperature_b=BEAM_REFINE_TEMP,
            max_tokens_a=3200,
            max_tokens_b=2600,
            debug=debug,
        )
        if not cand_rules:
            print(f"    [refine {k+1}/{n_refine}] empty/parse_failed/no_diff -> skip")
            continue

        _eval_and_accept(cand_rules, "refine", k, n_refine, candidate_goal)

    if cluster_goals and not best_accept_info:
        best_accept_info = {"cluster_goals": cluster_goals[: min(len(cluster_goals), n_explore + n_refine)]}
    elif cluster_goals and best_accept_info:
        best_accept_info["cluster_goals"] = cluster_goals[: min(len(cluster_goals), n_explore + n_refine)]

    return best_rules, best_train_metrics, best_valid_metrics, best_valid_pred_map, best_accept_info


# =========================================================
# 18) 主优化循环
# =========================================================
def optimize_rules(
    llm: "LLM",
    train_set: List[Dict[str, Any]],
    valid_set: List[Dict[str, Any]],
    init_rules: str,
    rounds: int = 5,
    batch_size: int = 128,
    out_dir: str = ".",
    n_candidates: int = 4,
    debug: bool = False,
    seed: int = 42,
    prior_errors: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    os.makedirs(out_dir, exist_ok=True)

    best_rules = init_rules
    eval_set = valid_set if valid_set else train_set
    anchor_set = build_anchor_set(train_set, seed=seed)

    memory_bank = MemoryBank(max_size=MAX_MEMORY_BANK_SIZE)

    # 用历史错误预热 memory bank，让第一轮就能利用已知错误模式
    if prior_errors:
        memory_bank.update(prior_errors, round_idx=-1)
        print(f"[memory_bank] 已用 {len(prior_errors)} 条历史错误预热")

    base_train_metrics, base_train_bad, _, _ = run_eval_collect_badcases(
        llm, train_set, best_rules, batch_size=batch_size, return_pred_map=False
    )
    base_valid_metrics, base_valid_bad, _, base_valid_pred_map = run_eval_collect_badcases(
        llm, eval_set, best_rules, batch_size=batch_size, return_pred_map=True
    )
    base_anchor_eval = eval_anchor_set(llm, anchor_set, best_rules, batch_size=batch_size)

    memory_bank.update(base_train_bad, round_idx=0)

    print(
        f"[baseline] "
        f"train_3cls={base_train_metrics['三分类精确匹配准确率']:.4f}, "
        f"train_2cls={base_train_metrics['binary_accuracy']:.4f}, "
        f"train_l2={base_train_metrics.get('l2_accuracy', 0.0):.4f}, "
        f"train_bad={len(base_train_bad)} | "
        f"valid_3cls={base_valid_metrics['三分类精确匹配准确率']:.4f}, "
        f"valid_2cls={base_valid_metrics['binary_accuracy']:.4f}, "
        f"valid_l2={base_valid_metrics.get('l2_accuracy', 0.0):.4f}, "
        f"valid_bad={len(base_valid_bad)} | "
        f"anchor={base_anchor_eval['metrics']['exact_match']}/{len(anchor_set)}"
    )

    with open(os.path.join(out_dir, "rules_round_0.txt"), "w", encoding="utf-8") as f:
        f.write(best_rules)
    with open(os.path.join(out_dir, "best_rules.txt"), "w", encoding="utf-8") as f:
        f.write(best_rules)

    best_train_metrics = base_train_metrics
    best_valid_metrics = base_valid_metrics

    prev_valid_pred_map = base_valid_pred_map or {}

    history_log: List[Dict[str, Any]] = []
    history_log.append(
        {
            "round": 0,
            "train_metrics": base_train_metrics,
            "valid_metrics": base_valid_metrics,
            "anchor_metrics": base_anchor_eval["metrics"],
            "train_bad_count": len(base_train_bad),
            "valid_bad_count": len(base_valid_bad),
        }
    )

    for r in range(1, rounds + 1):
        curr_train_metrics, curr_train_bad, _, _ = run_eval_collect_badcases(
            llm, train_set, best_rules, batch_size=batch_size, return_pred_map=False
        )
        curr_valid_metrics, curr_valid_bad, curr_valid_results, curr_valid_pred_map = run_eval_collect_badcases(
            llm, eval_set, best_rules, batch_size=batch_size, return_pred_map=True
        )
        curr_anchor_eval = eval_anchor_set(llm, anchor_set, best_rules, batch_size=batch_size)

        memory_bank.update(curr_train_bad, round_idx=r)
        persistent_badcases = memory_bank.get_persistent(min_seen=2)
        regression_badcases = build_regression_badcases(prev_valid_pred_map, curr_valid_results)

        print(
            f"[round {r}] "
            f"current train_3cls={curr_train_metrics['三分类精确匹配准确率']:.4f} "
            f"train_2cls={curr_train_metrics['binary_accuracy']:.4f} "
            f"train_l2={curr_train_metrics.get('l2_accuracy', 0.0):.4f} "
            f"bad={len(curr_train_bad)} | "
            f"valid_3cls={curr_valid_metrics['三分类精确匹配准确率']:.4f} "
            f"valid_2cls={curr_valid_metrics['binary_accuracy']:.4f} "
            f"valid_l2={curr_valid_metrics.get('l2_accuracy', 0.0):.4f} "
            f"bad={len(curr_valid_bad)} | "
            f"anchor={curr_anchor_eval['metrics']['exact_match']}/{len(anchor_set)} | "
            f"persistent={len(persistent_badcases)} | regression={len(regression_badcases)}"
        )

        if not curr_train_bad:
            print("[stop] train 上没有 badcase，提前停止。")
            break

        cand_rules, cand_train_metrics, cand_valid_metrics, cand_valid_pred_map, accept_info = improve_rules_one_round(
            llm=llm,
            train_set=train_set,
            valid_set=valid_set,
            anchor_set=anchor_set,
            current_rules=best_rules,
            batch_size=batch_size,
            n_candidates=n_candidates,
            recent_badcases=curr_train_bad,
            recent_valid_badcases=curr_valid_bad,
            persistent_badcases=persistent_badcases,
            regression_badcases=regression_badcases,
            current_valid_pred_map=curr_valid_pred_map or {},
            debug=debug,
            seed=seed + r * 1000,
        )

        with open(os.path.join(out_dir, f"rules_round_{r}.txt"), "w", encoding="utf-8") as f:
            f.write(cand_rules if cand_rules else best_rules)

        # accept_info 非空说明 improve_rules_one_round 内部已通过 accept_candidate 验证
        # 直接信任其结果，避免与外层重复检查产生不一致
        accept_final = bool(cand_rules and cand_rules.strip() != best_rules.strip() and accept_info)

        curr_valid_3 = float(curr_valid_metrics["三分类精确匹配准确率"])
        curr_valid_2 = float(curr_valid_metrics["binary_accuracy"])
        cand_valid_3 = float(cand_valid_metrics["三分类精确匹配准确率"])
        cand_valid_2 = float(cand_valid_metrics["binary_accuracy"])

        curr_valid_l2 = float(curr_valid_metrics.get("l2_accuracy", 0.0))
        cand_valid_l2 = float(cand_valid_metrics.get("l2_accuracy", 0.0))

        if accept_final:
            print(
                f"[round {r}] ✅ accepted: "
                f"valid_3cls {curr_valid_3:.4f} -> {cand_valid_3:.4f} | "
                f"valid_2cls {curr_valid_2:.4f} -> {cand_valid_2:.4f} | "
                f"valid_l2 {curr_valid_l2:.4f} -> {cand_valid_l2:.4f} | "
                f"train_3cls {curr_train_metrics['三分类精确匹配准确率']:.4f} -> "
                f"{cand_train_metrics['三分类精确匹配准确率']:.4f} | "
                f"train_2cls {curr_train_metrics['binary_accuracy']:.4f} -> "
                f"{cand_train_metrics['binary_accuracy']:.4f} | "
                f"accept_info={json.dumps(accept_info, ensure_ascii=False)}"
            )
            best_rules = cand_rules
            best_train_metrics = cand_train_metrics
            best_valid_metrics = cand_valid_metrics
            prev_valid_pred_map = cand_valid_pred_map or prev_valid_pred_map

            with open(os.path.join(out_dir, "best_rules.txt"), "w", encoding="utf-8") as f:
                f.write(best_rules)
        else:
            print(f"[round {r}] ❌ 候选未通过 acceptance，保持当前规则。")
            prev_valid_pred_map = curr_valid_pred_map or prev_valid_pred_map

        history_log.append(
            {
                "round": r,
                "train_metrics": curr_train_metrics,
                "valid_metrics": curr_valid_metrics,
                "anchor_metrics": curr_anchor_eval["metrics"],
                "train_bad_count": len(curr_train_bad),
                "valid_bad_count": len(curr_valid_bad),
                "persistent_bad_count": len(persistent_badcases),
                "regression_bad_count": len(regression_badcases),
                "accepted": accept_final,
                "candidate_valid_metrics": cand_valid_metrics,
                "candidate_train_metrics": cand_train_metrics,
                "accept_info": accept_info,
            }
        )

        with open(os.path.join(out_dir, "history_log.json"), "w", encoding="utf-8") as f:
            json.dump(history_log, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "best_rules.txt"), "w", encoding="utf-8") as f:
        f.write(best_rules)

    with open(os.path.join(out_dir, "anchor_set.json"), "w", encoding="utf-8") as f:
        json.dump(anchor_set, f, ensure_ascii=False, indent=2)

    return best_rules, best_train_metrics, best_valid_metrics


# =========================================================
# 19) 输出路径
# =========================================================
def derive_output_path(input_path: str, prefix: str = "output_") -> str:
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    stem, _ = os.path.splitext(base_name)
    out_name = prefix + stem + ".json"
    return os.path.join(dir_name, out_name)


# =========================================================
# 20) CLI
# =========================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="中医养生意图识别 rules_text 自监督优化增强版 v3（acceptance联合考察三级/二级准确率）"
    )
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="输入 JSON 文件路径")
    parser.add_argument("--model-path", required=True, help="模型路径")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--gpu-mem", type=float, default=0.85)
    parser.add_argument("--valid-ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-candidates", type=int, default=6)
    parser.add_argument("--out-dir", type=str, default="./yangsheng_prompt_opt_out_v5")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--prior-errors",
        type=str,
        default=DEFAULT_PRIOR_ERRORS_PATH,
        help="已有模型输出文件路径（含 errors 字段），用于预热 memory bank",
    )
    return parser.parse_args()


# =========================================================
# 21) main
# =========================================================
def main() -> None:
    from vllm import LLM

    args = parse_args()

    data = load_data(args.input)
    labeled_count = sum(1 for x in data if (x.get("人工确认") or "").strip())
    print(f"加载数据: {len(data)} 条，其中有标注 {labeled_count} 条")

    train_set, valid_set = split_train_valid(
        data=data,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
    )
    print(f"切分完成: train={len(train_set)} valid={len(valid_set)}")

    if len(train_set) == 0:
        raise ValueError("训练集为空，请检查数据或 valid_ratio。")
    if len(valid_set) == 0:
        print("[警告] valid 为空，将退化为只在 train 上挑规则，容易过拟合。")

    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        tensor_parallel_size=args.tp_size,
        enable_prefix_caching=True,
        max_model_len=args.max_model_len,
    )

    t0 = time.time()
    prior_errors = load_prior_errors(args.prior_errors) if args.prior_errors else []
    # 优先使用已有 best_rules.txt 作为初始规则（结构更简洁，与验证器兼容）
    init_rules_path = os.path.join(args.out_dir, "best_rules.txt")
    if not os.path.exists(init_rules_path):
        # 尝试 v5 的输出
        init_rules_path = os.path.join(
            os.path.dirname(args.out_dir), "yangsheng_prompt_opt_out_v5", "best_rules.txt"
        )
    if not os.path.exists(init_rules_path):
        # 尝试 v4 的输出
        init_rules_path = os.path.join(
            os.path.dirname(args.out_dir), "yangsheng_prompt_opt_out_v4", "best_rules.txt"
        )
    if os.path.exists(init_rules_path):
        with open(init_rules_path, "r", encoding="utf-8") as f:
            init_rules = f.read().strip()
        print(f"使用已有规则作为起点: {init_rules_path} ({len(init_rules)} chars)")
    else:
        init_rules = DEFAULT_RULES_TEXT
        print(f"使用 DEFAULT_RULES_TEXT 作为起点 ({len(init_rules)} chars)")

    best_rules, best_train_metrics, best_valid_metrics = optimize_rules(
        llm=llm,
        train_set=train_set,
        valid_set=valid_set,
        init_rules=init_rules,
        rounds=args.rounds,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
        n_candidates=args.n_candidates,
        debug=args.debug,
        seed=args.seed,
        prior_errors=prior_errors,
    )
    t1 = time.time()

    final_summary = {
        "best_train_metrics": best_train_metrics,
        "best_valid_metrics": best_valid_metrics,
        "best_rules_path": os.path.join(args.out_dir, "best_rules.txt"),
        "elapsed_sec": round(t1 - t0, 2),
        "train_size": len(train_set),
        "valid_size": len(valid_set),
        "best_valid_exact_3cls": round(float(best_valid_metrics.get("三分类精确匹配准确率", 0.0)), 4),
        "best_valid_binary_acc": round(float(best_valid_metrics.get("binary_accuracy", 0.0)), 4),
        "best_valid_l2_acc": round(float(best_valid_metrics.get("l2_accuracy", 0.0)), 4),
        "best_valid_combined_score": round(score_metrics(best_valid_metrics), 4),
        "max_rule_expand_ratio": MAX_RULE_EXPAND_RATIO,
        "best_rules_complexity": analyze_rules_complexity(best_rules),
    }

    with open(os.path.join(args.out_dir, "final_summary.json"), "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=2)

    print("\n========== DONE ==========")
    print(f"best_train_3cls = {best_train_metrics['三分类精确匹配准确率']:.4f}")
    print(f"best_train_2cls = {best_train_metrics['binary_accuracy']:.4f}")
    print(f"best_train_l2   = {best_train_metrics.get('l2_accuracy', 0.0):.4f}")
    print(f"best_valid_3cls = {best_valid_metrics['三分类精确匹配准确率']:.4f}")
    print(f"best_valid_2cls = {best_valid_metrics['binary_accuracy']:.4f}")
    print(f"best_valid_l2   = {best_valid_metrics.get('l2_accuracy', 0.0):.4f}")
    print(f"best_valid_combined_score = {score_metrics(best_valid_metrics):.4f}")
    print(f"best_rules saved to: {os.path.join(args.out_dir, 'best_rules.txt')}")
    print(f"max_rule_expand_ratio = {MAX_RULE_EXPAND_RATIO}")
    print(f"elapsed: {t1 - t0:.2f}s")

    preview = best_rules.splitlines()[:20]
    print("\n[best_rules preview]")
    print("\n".join(preview))


if __name__ == "__main__":
    main()
