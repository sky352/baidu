# -*- coding: utf-8 -*-
"""
SmartCS 情绪感知模块
基于关键词 + 规则的快速情绪检测
检测用户情绪，决定是否提升优先级或触发升级流程
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass
class EmotionResult:
    """情绪检测结果"""
    emotion: str          # angry / frustrated / anxious / neutral / positive
    intensity: str        # high / medium / low
    confidence: float     # 0.0 ~ 1.0
    keywords_matched: List[str] = field(default_factory=list)
    priority_boost: int = 0   # 优先级提升量 (0/1/2)
    should_escalate: bool = False  # 是否建议升级到人工
    display: str = ""     # 显示用的情绪标签


# 情绪关键词字典
EMOTION_KEYWORDS = {
    "angry": {
        "high": [
            "投诉", "举报", "曝光", "315", "消协", "法院", "起诉", "律师",
            "骗子", "骗人", "欺诈", "垃圾", "坑人", "太过分", "忍无可忍",
            "怒", "愤怒", "混蛋", "滚", "妈的", "特么",
        ],
        "medium": [
            "差评", "不满", "生气", "气死", "受不了", "太差", "失望透顶",
            "不可接受", "什么态度", "没人管", "踢皮球", "推诿",
            "不负责任", "害人", "坑", "烂",
        ],
        "low": [
            "不高兴", "不开心", "不满意", "不太好",
        ],
    },
    "frustrated": {
        "high": [
            "等了很久", "催了好几次", "第N次", "反复", "来回折腾",
            "一直没解决", "拖了", "没有进展", "石沉大海",
        ],
        "medium": [
            "麻烦", "烦", "搞不懂", "弄不好", "很久了",
            "怎么还没", "到底什么时候", "多久了",
        ],
        "low": [
            "有点烦", "不太方便", "复杂",
        ],
    },
    "anxious": {
        "high": [
            "紧急", "急", "马上", "立刻", "赶紧", "着急死了",
            "来不及", "等不了", "火烧眉毛",
        ],
        "medium": [
            "担心", "害怕", "怕", "不放心", "焦虑",
            "什么时候能", "还要等多久", "能不能快点",
        ],
        "low": [
            "有点急", "尽快", "催一下",
        ],
    },
    "positive": {
        "high": [
            "太好了", "太棒了", "非常感谢", "非常满意", "完美",
            "超赞", "好评", "五星", "强烈推荐",
        ],
        "medium": [
            "谢谢", "感谢", "不错", "挺好", "满意", "很好",
            "方便", "好用", "喜欢",
        ],
        "low": [
            "还行", "可以", "ok", "好的",
        ],
    },
}

# 情绪显示映射
EMOTION_DISPLAY = {
    "angry": {"high": "😤 愤怒", "medium": "😠 不满", "low": "😕 轻微不满"},
    "frustrated": {"high": "😫 非常沮丧", "medium": "😩 沮丧", "low": "😐 略有不耐"},
    "anxious": {"high": "😰 焦急", "medium": "😟 担忧", "low": "🤔 轻微焦虑"},
    "positive": {"high": "😄 非常满意", "medium": "🙂 满意", "low": "😊 正面"},
    "neutral": {"high": "😐 中性", "medium": "😐 中性", "low": "😐 中性"},
}

# 强度修饰词（出现在关键词附近会提升强度）
INTENSIFIERS = [
    "非常", "特别", "极其", "太", "真的", "简直", "完全",
    "一点都", "根本", "绝对", "实在", "确实", "真是",
]

# 重复符号模式（如 "！！！" "？？？" 表示强烈情绪）
REPEAT_PATTERN = re.compile(r"[！!？?]{2,}|[。.]{3,}")
# 大写/全角感叹（虽然中文没大写，但感叹号重复是强信号）
EXCLAMATION_PATTERN = re.compile(r"！{2,}|!{2,}")


class EmotionDetector:
    """
    情绪检测器

    使用关键词匹配 + 规则推理，无需 LLM 调用
    适合在 IntentionAgent 之前快速运行
    """

    def detect(self, text: str) -> EmotionResult:
        """
        检测文本中的情绪

        Args:
            text: 用户输入文本

        Returns:
            EmotionResult 对象
        """
        if not text or not text.strip():
            return EmotionResult(
                emotion="neutral", intensity="low", confidence=0.5,
                display=EMOTION_DISPLAY["neutral"]["low"]
            )

        text_lower = text.lower()
        matches = {}  # emotion -> [(intensity, keyword), ...]

        # 关键词匹配
        for emotion, levels in EMOTION_KEYWORDS.items():
            for intensity, keywords in levels.items():
                for kw in keywords:
                    if kw in text_lower:
                        if emotion not in matches:
                            matches[emotion] = []
                        matches[emotion].append((intensity, kw))

        if not matches:
            return EmotionResult(
                emotion="neutral", intensity="low", confidence=0.6,
                display=EMOTION_DISPLAY["neutral"]["low"]
            )

        # 选择匹配最多的情绪
        best_emotion = max(matches, key=lambda e: len(matches[e]))
        emotion_matches = matches[best_emotion]

        # 计算强度
        intensity = self._calc_intensity(text_lower, emotion_matches)

        # 计算置信度
        confidence = min(0.5 + len(emotion_matches) * 0.15, 0.95)

        # 提取匹配的关键词
        keywords = [kw for _, kw in emotion_matches]

        # 计算优先级提升
        priority_boost, should_escalate = self._calc_priority_boost(best_emotion, intensity)

        display = EMOTION_DISPLAY.get(best_emotion, {}).get(intensity, f"{best_emotion}/{intensity}")

        return EmotionResult(
            emotion=best_emotion,
            intensity=intensity,
            confidence=round(confidence, 2),
            keywords_matched=keywords,
            priority_boost=priority_boost,
            should_escalate=should_escalate,
            display=display,
        )

    def _calc_intensity(self, text: str, matches: list) -> str:
        """计算情绪强度"""
        # 基础强度取匹配到的最高级别
        intensity_order = {"high": 3, "medium": 2, "low": 1}
        max_level = max(intensity_order.get(m[0], 1) for m in matches)

        # 修饰词提升
        has_intensifier = any(word in text for word in INTENSIFIERS)
        if has_intensifier:
            max_level = min(max_level + 1, 3)

        # 重复符号提升
        if REPEAT_PATTERN.search(text):
            max_level = min(max_level + 1, 3)
        if EXCLAMATION_PATTERN.search(text):
            max_level = min(max_level + 1, 3)

        # 多个关键词命中提升
        if len(matches) >= 3:
            max_level = min(max_level + 1, 3)

        level_map = {1: "low", 2: "medium", 3: "high"}
        return level_map.get(max_level, "medium")

    def _calc_priority_boost(self, emotion: str, intensity: str) -> tuple:
        """
        计算优先级提升和是否升级

        Returns:
            (priority_boost: int, should_escalate: bool)
        """
        if emotion == "positive":
            return 0, False

        if emotion == "neutral":
            return 0, False

        boost_matrix = {
            "angry": {"high": (2, True), "medium": (1, False), "low": (0, False)},
            "frustrated": {"high": (1, True), "medium": (1, False), "low": (0, False)},
            "anxious": {"high": (1, False), "medium": (0, False), "low": (0, False)},
        }

        return boost_matrix.get(emotion, {}).get(intensity, (0, False))

    def get_emotion_context(self, result: EmotionResult) -> str:
        """
        生成情绪上下文描述，用于注入 Agent prompt

        Args:
            result: 情绪检测结果

        Returns:
            用于 prompt 的上下文描述
        """
        if result.emotion == "neutral":
            return ""

        parts = [f"【用户情绪提示】当前用户情绪: {result.display}"]

        if result.emotion in ("angry", "frustrated"):
            parts.append("请使用安抚性语气，优先解决问题，表达歉意和理解。")
            if result.should_escalate:
                parts.append("用户情绪强烈，建议优先处理并考虑升级到人工客服。")
        elif result.emotion == "anxious":
            parts.append("请明确告知处理时间和进度，减少用户焦虑感。")
        elif result.emotion == "positive":
            parts.append("用户情绪积极，可以适当推荐相关产品或服务。")

        return "\n".join(parts)
