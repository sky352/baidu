"""
Reward 函数模块
GRPO 的核心：根据模型输出与真实标签计算奖励分数

奖励设计：
- 格式正确（合法JSON）: +0.2
- 感兴趣判断正确: +0.4（正样本正确额外 +0.15）
- 愿意加微信判断正确: +0.4（正样本正确额外 +0.15）
- 两项都正确: 额外 +0.2 (总分最高 1.0)
- 格式错误: -0.5
"""
import json
import re
from typing import Any, Optional


def completion_to_text(completion: Any) -> str:
    """兼容 TRL 不同格式的 completion，统一转成文本"""
    if isinstance(completion, str):
        return completion

    if isinstance(completion, dict):
        return str(completion.get("content", ""))

    if isinstance(completion, list):
        parts = []
        for item in completion:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("content", "")))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)

    return str(completion)


def parse_model_output(text: str) -> Optional[dict]:
    """从模型输出中提取JSON"""
    text = text.strip()
    # 去掉 markdown 代码块
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```\s*$", "", text)
    text = text.strip()

    # 尝试直接解析
    try:
        return json.loads(text)
    except Exception:
        pass

    # 提取第一个 {...}
    match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass

    return None


def normalize_bool(val: str) -> Optional[bool]:
    """将字符串转为布尔值"""
    if val is None:
        return None
    v = str(val).strip().lower()
    if v in ("是", "yes", "true", "1", "感兴趣", "愿意", "愿意加微信"):
        return True
    if v in ("否", "no", "false", "0", "不感兴趣", "不愿意", "不愿意加微信"):
        return False
    return None


def compute_reward(completion: Any, label: dict) -> float:
    """
    计算单条样本的奖励值

    Args:
        completion: 模型生成的文本或对话结构
        label: {"感兴趣": "是/否", "愿意加微信": "是/否"}

    Returns:
        reward: float in [-0.5, 1.0]
    """
    completion_text = completion_to_text(completion)
    parsed = parse_model_output(completion_text)

    if parsed is None:
        return -0.5  # 格式错误惩罚

    reward = 0.2  # 格式正确基础分

    # 感兴趣判断
    pred_interest = normalize_bool(parsed.get("感兴趣", ""))
    true_interest = normalize_bool(label.get("感兴趣", ""))
    interest_correct = (pred_interest is not None) and (pred_interest == true_interest)
    if interest_correct:
        reward += 0.4
        # 正样本（感兴趣=是）正确判断额外加分，引导模型关注少数类
        if true_interest is True:
            reward += 0.15

    # 愿意加微信判断
    pred_wechat = normalize_bool(parsed.get("愿意加微信", ""))
    true_wechat = normalize_bool(label.get("愿意加微信", ""))
    wechat_correct = (pred_wechat is not None) and (pred_wechat == true_wechat)
    if wechat_correct:
        reward += 0.4
        # 正样本（愿意加微信=是）正确判断额外加分
        if true_wechat is True:
            reward += 0.15

    # 两项都对的额外奖励
    if interest_correct and wechat_correct:
        reward += 0.2

    # 归一化到 [0, 1]
    reward = min(reward, 1.0)
    return reward


def batch_compute_rewards(completions: list[Any], labels: list[dict]) -> list[float]:
    """批量计算奖励"""
    return [compute_reward(c, l) for c, l in zip(completions, labels)]


# ===== 用于 trl GRPOTrainer 的 reward function 接口 =====
def reward_fn(completions: list[Any], labels: list[dict], **kwargs) -> list[float]:
    """
    trl GRPOTrainer 要求的 reward function 签名
    completions: list of model generated strings
    labels: list of ground truth dicts (从 dataset 的 label 字段传入)
    """
    return batch_compute_rewards(completions, labels)


if __name__ == "__main__":
    # 测试
    test_cases = [
        ('{"感兴趣": "是", "愿意加微信": "否", "理由": "用户询问了课程内容"}',
         {"感兴趣": "是", "愿意加微信": "否"}),
        ('{"感兴趣": "否", "愿意加微信": "否", "理由": "用户拒绝"}',
         {"感兴趣": "否", "愿意加微信": "否"}),
        ('这是错误格式的输出',
         {"感兴趣": "是", "愿意加微信": "是"}),
        ('{"感兴趣": "是", "愿意加微信": "是", "理由": "用户同意加微信"}',
         {"感兴趣": "是", "愿意加微信": "是"}),
    ]
    for completion, label in test_cases:
        r = compute_reward(completion, label)
        print(f"reward={r:.2f} | output={completion[:50]}")
