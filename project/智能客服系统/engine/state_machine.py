# -*- coding: utf-8 -*-
"""
SmartCS 多轮对话状态机 (FSM)
支持复杂多步骤业务流程：投诉处理、退货退款等
每个流程定义状态转移图 + 必填槽位(slot filling) + 追问策略
"""
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any, Callable
from enum import Enum


class FlowStatus(Enum):
    """对话流程状态"""
    ACTIVE = "active"       # 进行中
    COMPLETED = "completed" # 已完成
    CANCELLED = "cancelled" # 已取消
    TIMEOUT = "timeout"     # 已超时


@dataclass
class SlotDefinition:
    """槽位定义"""
    name: str                 # 槽位名称，如 "order_id"
    display_name: str         # 显示名，如 "订单号"
    required: bool = True     # 是否必填
    prompt: str = ""          # 追问提示语
    pattern: str = ""         # 正则校验
    examples: List[str] = field(default_factory=list)  # 示例值
    extractor: str = ""       # 提取规则描述（给 LLM 用）


@dataclass
class FlowState:
    """流程中的一个状态"""
    name: str
    description: str = ""
    slots: List[SlotDefinition] = field(default_factory=list)  # 此状态需要收集的槽位
    on_complete: str = ""     # 所有槽位填完后转移到的下一个状态
    on_cancel: str = ""       # 取消时跳转的状态
    message: str = ""         # 进入此状态时的提示语
    is_terminal: bool = False # 是否为终态


@dataclass
class ActiveFlow:
    """用户当前活跃的对话流程"""
    flow_name: str
    current_state: str
    collected_slots: Dict[str, Any] = field(default_factory=dict)
    started_at: str = ""
    last_updated: str = ""
    turn_count: int = 0
    max_turns: int = 10       # 最大轮次


@dataclass
class StateMachineResult:
    """状态机处理结果"""
    status: str            # "continue" / "completed" / "cancelled" / "timeout"
    message: str           # 回复给用户的消息
    next_prompt: str = ""  # 下一步追问
    collected_slots: Dict[str, Any] = field(default_factory=dict)
    flow_name: str = ""
    current_state: str = ""
    should_process_intent: bool = False  # 是否还需要走正常的意图识别流程


class StateMachine:
    """
    多轮对话状态机

    用法：
    1. IntentionAgent 识别到需要多步流程的意图时，触发状态机
    2. 状态机接管对话，逐步收集必填信息
    3. 所有信息收集完毕后，返回 completed + 完整数据
    4. 对话回到正常的意图识别流程
    """

    # 触发状态机的意图关键词
    FLOW_TRIGGERS = {
        "complaint_handling": "complaint_flow",
        "return_request": "return_flow",
        "refund_request": "refund_flow",
    }

    def __init__(self):
        self._active_flows: Dict[str, ActiveFlow] = {}  # user_id -> ActiveFlow
        self._flows: Dict[str, Dict[str, FlowState]] = {}
        self._register_predefined_flows()

    def _register_predefined_flows(self):
        """注册预定义的业务流程"""

        # ===== 投诉处理流程 =====
        self._flows["complaint_flow"] = {
            "collect_info": FlowState(
                name="collect_info",
                description="收集投诉基本信息",
                message="为了更好地处理您的投诉，我需要了解一些信息。",
                slots=[
                    SlotDefinition(
                        name="order_id", display_name="订单号",
                        prompt="请提供相关的订单号（格式如 ORD-2026-XXXX-XXXX）：",
                        pattern=r"ORD-\d{4}-\w{4}-\d{4}",
                        examples=["ORD-2026-DEFA-0003"],
                        extractor="从用户输入中提取以 ORD- 开头的订单号"
                    ),
                    SlotDefinition(
                        name="issue_description", display_name="问题描述",
                        prompt="请描述您遇到的具体问题：",
                        extractor="提取用户描述的问题内容"
                    ),
                ],
                on_complete="classify",
            ),
            "classify": FlowState(
                name="classify",
                description="确认投诉分类",
                message="",  # 由 LLM 自动分类后生成
                slots=[
                    SlotDefinition(
                        name="confirm_category", display_name="确认分类",
                        required=True,
                        prompt="您的投诉已分类，请确认是否正确（是/否）：",
                        extractor="判断用户是否确认"
                    ),
                ],
                on_complete="resolve",
            ),
            "resolve": FlowState(
                name="resolve",
                description="生成解决方案",
                message="正在为您生成解决方案...",
                is_terminal=True,
            ),
        }

        # ===== 退货流程 =====
        self._flows["return_flow"] = {
            "collect_order": FlowState(
                name="collect_order",
                description="收集退货订单信息",
                message="好的，我来帮您办理退货。",
                slots=[
                    SlotDefinition(
                        name="order_id", display_name="订单号",
                        prompt="请提供需要退货的订单号：",
                        pattern=r"ORD-\d{4}-\w{4}-\d{4}",
                        extractor="从用户输入中提取订单号"
                    ),
                    SlotDefinition(
                        name="return_reason", display_name="退货原因",
                        prompt="请选择退货原因：\n  1. 商品质量问题\n  2. 商品与描述不符\n  3. 尺寸/规格不合适\n  4. 不想要了\n  5. 其他原因",
                        extractor="提取退货原因"
                    ),
                ],
                on_complete="confirm_item",
            ),
            "confirm_item": FlowState(
                name="confirm_item",
                description="确认退货商品",
                message="",
                slots=[
                    SlotDefinition(
                        name="confirm_return", display_name="确认退货",
                        prompt="确认要退货吗？退款将在审核通过后 3-5 个工作日内原路退回。（是/否）",
                        extractor="判断用户是否确认退货"
                    ),
                ],
                on_complete="submit",
            ),
            "submit": FlowState(
                name="submit",
                description="提交退货申请",
                message="退货申请已提交，我们会尽快审核。",
                is_terminal=True,
            ),
        }

        # ===== 退款流程 =====
        self._flows["refund_flow"] = {
            "collect_info": FlowState(
                name="collect_info",
                description="收集退款信息",
                message="好的，我来帮您处理退款。",
                slots=[
                    SlotDefinition(
                        name="order_id", display_name="订单号",
                        prompt="请提供需要退款的订单号：",
                        pattern=r"ORD-\d{4}-\w{4}-\d{4}",
                        extractor="从用户输入中提取订单号"
                    ),
                    SlotDefinition(
                        name="refund_reason", display_name="退款原因",
                        prompt="请描述退款原因：",
                        extractor="提取退款原因"
                    ),
                    SlotDefinition(
                        name="refund_amount", display_name="退款金额",
                        required=False,
                        prompt="请输入期望退款金额（留空则全额退款）：",
                        pattern=r"^\d+\.?\d*$",
                        extractor="提取金额数字"
                    ),
                ],
                on_complete="confirm",
            ),
            "confirm": FlowState(
                name="confirm",
                description="确认退款信息",
                slots=[
                    SlotDefinition(
                        name="confirm_refund", display_name="确认退款",
                        prompt="确认提交退款申请吗？（是/否）",
                        extractor="判断用户是否确认"
                    ),
                ],
                on_complete="submit",
            ),
            "submit": FlowState(
                name="submit",
                description="提交退款申请",
                message="退款申请已提交，预计 3-5 个工作日内处理。",
                is_terminal=True,
            ),
        }

    def check_active_flow(self, user_id: str) -> Optional[ActiveFlow]:
        """检查用户是否有活跃的对话流程"""
        flow = self._active_flows.get(user_id)
        if flow and flow.turn_count >= flow.max_turns:
            # 超时
            del self._active_flows[user_id]
            return None
        return flow

    def should_trigger_flow(self, intent_type: str) -> Optional[str]:
        """判断某个意图是否应触发多轮流程"""
        return self.FLOW_TRIGGERS.get(intent_type)

    def start_flow(self, user_id: str, flow_name: str) -> StateMachineResult:
        """启动一个多轮对话流程"""
        if flow_name not in self._flows:
            return StateMachineResult(
                status="error",
                message=f"未知的对话流程: {flow_name}",
            )

        flow_states = self._flows[flow_name]
        initial_state = list(flow_states.keys())[0]
        state = flow_states[initial_state]

        active = ActiveFlow(
            flow_name=flow_name,
            current_state=initial_state,
            started_at=datetime.now().isoformat(),
            last_updated=datetime.now().isoformat(),
        )
        self._active_flows[user_id] = active

        # 构建初始提示
        prompt_parts = []
        if state.message:
            prompt_parts.append(state.message)

        # 找第一个未填的必填槽位
        next_prompt = self._get_next_slot_prompt(state, active.collected_slots)
        if next_prompt:
            prompt_parts.append(next_prompt)

        return StateMachineResult(
            status="continue",
            message="\n".join(prompt_parts),
            next_prompt=next_prompt or "",
            collected_slots=active.collected_slots,
            flow_name=flow_name,
            current_state=initial_state,
        )

    def process_input(self, user_id: str, user_input: str) -> StateMachineResult:
        """
        处理用户在多轮流程中的输入

        Args:
            user_id: 用户ID
            user_input: 用户输入

        Returns:
            StateMachineResult
        """
        active = self._active_flows.get(user_id)
        if not active:
            return StateMachineResult(
                status="error",
                message="没有活跃的对话流程",
                should_process_intent=True,
            )

        # 取消指令
        cancel_keywords = ["取消", "算了", "不要了", "退出流程", "cancel"]
        if user_input.strip().lower() in cancel_keywords:
            return self.cancel_flow(user_id)

        active.turn_count += 1
        active.last_updated = datetime.now().isoformat()

        # 超时检查
        if active.turn_count >= active.max_turns:
            del self._active_flows[user_id]
            return StateMachineResult(
                status="timeout",
                message="对话轮次过多，流程已自动结束。您可以重新发起。",
                should_process_intent=True,
            )

        flow_states = self._flows[active.flow_name]
        current_state = flow_states[active.current_state]

        # 尝试从用户输入中提取槽位值
        self._extract_slots(current_state, active.collected_slots, user_input)

        # 检查当前状态的所有必填槽位是否已填
        missing = self._get_missing_required_slots(current_state, active.collected_slots)

        if missing:
            # 还有未填的槽位，追问
            next_prompt = self._get_next_slot_prompt(current_state, active.collected_slots)
            return StateMachineResult(
                status="continue",
                message=f"收到。还需要以下信息：",
                next_prompt=next_prompt or "",
                collected_slots=dict(active.collected_slots),
                flow_name=active.flow_name,
                current_state=active.current_state,
            )

        # 当前状态槽位已填完，转移到下一状态
        next_state_name = current_state.on_complete
        if not next_state_name or next_state_name not in flow_states:
            # 无下一状态 → 流程完成
            collected = dict(active.collected_slots)
            del self._active_flows[user_id]
            return StateMachineResult(
                status="completed",
                message=current_state.message or "信息收集完毕！",
                collected_slots=collected,
                flow_name=active.flow_name,
                current_state=active.current_state,
            )

        next_state = flow_states[next_state_name]
        active.current_state = next_state_name

        if next_state.is_terminal:
            # 终态 → 流程完成
            collected = dict(active.collected_slots)
            del self._active_flows[user_id]
            return StateMachineResult(
                status="completed",
                message=next_state.message or "流程已完成！",
                collected_slots=collected,
                flow_name=active.flow_name,
                current_state=next_state_name,
            )

        # 进入新状态，提示下一步
        prompt_parts = []
        if next_state.message:
            prompt_parts.append(next_state.message)

        next_prompt = self._get_next_slot_prompt(next_state, active.collected_slots)
        if next_prompt:
            prompt_parts.append(next_prompt)

        return StateMachineResult(
            status="continue",
            message="\n".join(prompt_parts),
            next_prompt=next_prompt or "",
            collected_slots=dict(active.collected_slots),
            flow_name=active.flow_name,
            current_state=next_state_name,
        )

    def cancel_flow(self, user_id: str) -> StateMachineResult:
        """取消当前流程"""
        active = self._active_flows.pop(user_id, None)
        return StateMachineResult(
            status="cancelled",
            message="已取消当前流程。您可以继续提问。",
            collected_slots=dict(active.collected_slots) if active else {},
            should_process_intent=True,
        )

    def _extract_slots(self, state: FlowState, collected: Dict[str, Any], user_input: str):
        """从用户输入中提取槽位值（基于规则）"""
        for slot in state.slots:
            if slot.name in collected:
                continue  # 已填

            # 正则匹配
            if slot.pattern:
                match = re.search(slot.pattern, user_input)
                if match:
                    collected[slot.name] = match.group(0)
                    continue

            # 确认类槽位
            if "确认" in slot.display_name or "confirm" in slot.name:
                positive = ["是", "是的", "对", "确认", "好的", "ok", "yes", "y", "1"]
                negative = ["否", "不", "不是", "取消", "no", "n", "0"]
                lower_input = user_input.strip().lower()
                if lower_input in positive:
                    collected[slot.name] = True
                    continue
                elif lower_input in negative:
                    collected[slot.name] = False
                    continue

            # 选择类槽位（如 "1. xxx  2. xxx"）
            if slot.prompt and any(f"{i}." in slot.prompt for i in range(1, 6)):
                num_match = re.match(r"^(\d)$", user_input.strip())
                if num_match:
                    collected[slot.name] = user_input.strip()
                    continue

            # 通用：如果只有一个未填槽位，直接把整个输入作为值
            missing = self._get_missing_required_slots(state, collected)
            if len(missing) == 1 and missing[0] == slot.name:
                collected[slot.name] = user_input.strip()
                break

            # 如果输入足够长（>5字符），作为描述类槽位的值
            if "描述" in slot.display_name or "原因" in slot.display_name:
                if len(user_input.strip()) > 5:
                    collected[slot.name] = user_input.strip()
                    continue

    def _get_missing_required_slots(self, state: FlowState, collected: Dict[str, Any]) -> List[str]:
        """获取当前状态中未填的必填槽位"""
        return [s.name for s in state.slots if s.required and s.name not in collected]

    def _get_next_slot_prompt(self, state: FlowState, collected: Dict[str, Any]) -> Optional[str]:
        """获取下一个需要追问的槽位提示"""
        for slot in state.slots:
            if slot.name not in collected and slot.required:
                prompt = slot.prompt
                if slot.examples:
                    prompt += f"\n（示例: {', '.join(slot.examples)}）"
                return prompt
        return None

    def get_flow_summary(self, user_id: str) -> Optional[Dict[str, Any]]:
        """获取用户当前流程的摘要"""
        active = self._active_flows.get(user_id)
        if not active:
            return None

        flow_states = self._flows.get(active.flow_name, {})
        state = flow_states.get(active.current_state)
        total_slots = sum(len(s.slots) for s in flow_states.values())
        filled_slots = len(active.collected_slots)

        return {
            "flow_name": active.flow_name,
            "current_state": active.current_state,
            "state_description": state.description if state else "",
            "collected_slots": dict(active.collected_slots),
            "progress": f"{filled_slots}/{total_slots}",
            "turn_count": active.turn_count,
            "started_at": active.started_at,
        }
