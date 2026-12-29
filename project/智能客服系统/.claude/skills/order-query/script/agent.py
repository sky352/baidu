"""
订单查询智能体 OrderQueryAgent
职责：查询用户的订单记录和物流状态
优先从 SQLite OrderDB 查询真实订单，回退到长期记忆
"""
from agentscope.agent import AgentBase
from agentscope.message import Msg
from typing import Optional, Union, List, Dict
import json
import logging
import sys
import os
import re

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

logger = logging.getLogger(__name__)


class OrderQueryAgent(AgentBase):
    """订单查询智能体 - 优先从 OrderDB 查询真实订单"""

    def __init__(self, name: str = "OrderQueryAgent", model=None, memory_manager=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        self.memory_manager = memory_manager
        self._order_db = None
        from utils.skill_loader import SkillLoader
        self.skill_loader = SkillLoader()

    def _get_order_db(self):
        """延迟获取 OrderDB"""
        if self._order_db is None:
            try:
                from models.order_db import OrderDB
                self._order_db = OrderDB()
                user_id = self.memory_manager.user_id if self.memory_manager else "default_user"
                self._order_db.seed_mock_data(user_id)
            except Exception as e:
                logger.warning(f"OrderDB not available: {e}")
        return self._order_db

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
        if x is None:
            return Msg(name=self.name, content=json.dumps({}), role="assistant")

        if isinstance(x, list):
            input_content = x[-1].content if x else "{}"
        else:
            input_content = x.content

        try:
            input_data = json.loads(input_content) if isinstance(input_content, str) else input_content
        except json.JSONDecodeError:
            input_data = {"context": {"rewritten_query": str(input_content)}}

        context = input_data.get("context", {})
        user_query = context.get("rewritten_query", "")
        key_entities = context.get("key_entities", {})
        if not user_query:
            recent_dialogue = context.get("recent_dialogue", [])
            if recent_dialogue:
                for msg in reversed(recent_dialogue):
                    if msg.get("role") == "user":
                        user_query = msg.get("content", "")
                        break

        if not user_query:
            return Msg(name=self.name, content=json.dumps({"status": "error", "message": "无法获取用户查询"}), role="assistant")

        # ===== 优先从 OrderDB 查询 =====
        db = self._get_order_db()
        db_results_text = ""
        order_count = 0
        found_order_id = ""

        if db:
            user_id = self.memory_manager.user_id if self.memory_manager else "default_user"

            # 尝试提取订单号
            order_id = key_entities.get("order_id", "")
            if not order_id:
                match = re.search(r'ORD-\d{4}-\w{4}-\d{4}', user_query)
                if match:
                    order_id = match.group(0)

            if order_id:
                # 精确查询
                order = db.get_order(order_id)
                if order:
                    db_results_text = self._format_order_detail(order)
                    order_count = 1
                    found_order_id = order_id
                else:
                    db_results_text = f"未找到订单 {order_id}"
            else:
                # 关键词搜索或列表查询
                keyword_match = re.search(r'(手机|耳机|电脑|鞋|键盘|鼠标|吸尘器|平板|音箱)', user_query)
                if keyword_match:
                    orders = db.search_orders(user_id, keyword_match.group(1), limit=5)
                elif "全部" in user_query or "所有" in user_query or "列表" in user_query:
                    orders = db.get_user_orders(user_id, limit=10)
                elif "发货" in user_query or "物流" in user_query or "到哪" in user_query or "快递" in user_query:
                    orders = db.get_user_orders(user_id, status="shipped", limit=5)
                    orders += db.get_user_orders(user_id, status="delivered", limit=3)
                elif "退" in user_query:
                    orders = db.get_user_orders(user_id, status="returned", limit=5)
                    orders += db.get_user_orders(user_id, status="refunded", limit=5)
                elif "待付款" in user_query or "未付" in user_query:
                    orders = db.get_user_orders(user_id, status="pending_payment", limit=5)
                else:
                    orders = db.get_user_orders(user_id, limit=5)

                if orders:
                    db_results_text = self._format_order_list(orders)
                    order_count = len(orders)
                else:
                    db_results_text = "未找到匹配的订单"

            # 获取统计信息
            stats = db.get_statistics(user_id)
            db_results_text += f"\n\n【订单统计】总订单: {stats['total_orders']}笔，累计消费: ¥{stats['total_spent']:.2f}"

        # ===== 回退：长期记忆 =====
        memory_text = ""
        if self.memory_manager:
            interactions = self.memory_manager.long_term.get_interaction_history(limit=10, category="order")
            if interactions:
                memory_text = self._format_interaction_history(interactions)

        skill_instruction = self.skill_loader.get_skill_content("order-query")
        if not skill_instruction:
            skill_instruction = "请基于用户的订单记录回答问题。"

        prompt = f"""你是一个订单查询助手，请基于以下数据回答用户的问题。
优先使用【订单数据库】中的信息（真实订单数据），如果数据库无结果则参考【互动记录】。

【用户问题】
{user_query}

【订单数据库查询结果】
{db_results_text if db_results_text else "（数据库不可用）"}

【互动记录（补充参考）】
{memory_text if memory_text else "（暂无互动记录）"}

【任务说明】
{skill_instruction}
"""
        try:
            response = await self.model([
                {"role": "system", "content": "你是一个订单查询助手，帮助用户查询订单状态和物流信息。回答要具体、准确。"},
                {"role": "user", "content": prompt}
            ])

            answer = ""
            if hasattr(response, '__aiter__'):
                async for chunk in response:
                    if isinstance(chunk, str):
                        answer = chunk
                    elif hasattr(chunk, 'content'):
                        if isinstance(chunk.content, str):
                            answer = chunk.content
                        elif isinstance(chunk.content, list):
                            for item in chunk.content:
                                if isinstance(item, dict) and item.get('type') == 'text':
                                    answer = item.get('text', '')
            elif hasattr(response, 'text'):
                answer = response.text
            elif hasattr(response, 'content'):
                answer = response.content
            elif isinstance(response, dict) and 'content' in response:
                answer = response['content']
            else:
                answer = str(response) if response else "无法生成回答"

            if not answer:
                answer = "无法基于记录生成回答"

            result = {
                "status": "success",
                "query": user_query,
                "answer": answer,
                "order_records": order_count,
                "order_id": found_order_id,
                "data_source": "order_db" if db_results_text else "memory",
                "summary": f"订单查询: {user_query[:50]}"
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        except Exception as e:
            logger.error(f"Order query failed: {e}")
            return Msg(name=self.name, content=json.dumps({
                "status": "error", "message": f"订单查询失败: {str(e)}", "query": user_query
            }), role="assistant")

    def _format_order_detail(self, order: Dict) -> str:
        """格式化单个订单详情"""
        lines = [f"📦 订单 {order['order_id']}"]
        lines.append(f"  状态: {order.get('status_display', order['status'])}")
        lines.append(f"  金额: ¥{order['total_amount']:.2f}")
        lines.append(f"  收货人: {order.get('receiver_name', '')} {order.get('receiver_phone', '')}")
        lines.append(f"  地址: {order.get('shipping_address', '')}")

        if order.get("payment_method"):
            lines.append(f"  支付方式: {order['payment_method']}")
        if order.get("logistics_company"):
            lines.append(f"  物流: {order['logistics_company']} {order.get('tracking_number', '')}")
        if order.get("estimated_delivery"):
            lines.append(f"  预计送达: {order['estimated_delivery']}")
        if order.get("notes"):
            lines.append(f"  备注: {order['notes']}")

        lines.append(f"  下单时间: {order.get('created_at', '')[:16]}")

        items = order.get("items", [])
        if items:
            lines.append("  商品清单:")
            for item in items:
                lines.append(f"    - {item['product_name']} ×{item['quantity']}  ¥{item['unit_price']:.2f}")

        return "\n".join(lines)

    def _format_order_list(self, orders: List[Dict]) -> str:
        """格式化订单列表"""
        lines = []
        for i, order in enumerate(orders, 1):
            items_summary = ", ".join(item["product_name"] for item in order.get("items", []))
            status = order.get("status_display", order.get("status", ""))
            lines.append(f"{i}. {order['order_id']} | {status} | ¥{order['total_amount']:.2f} | {items_summary}")
            if order.get("logistics_company"):
                lines.append(f"   物流: {order['logistics_company']} {order.get('tracking_number', '')}")
        return "\n".join(lines)

    def _format_interaction_history(self, interactions: List[Dict]) -> str:
        if not interactions:
            return "（暂无互动记录）"
        lines = []
        for i, record in enumerate(interactions, 1):
            category = record.get("category", "未知")
            summary = record.get("summary", "")
            timestamp = record.get("timestamp", "")
            lines.append(f"{i}. [{timestamp[:10]}] [{category}] {summary}")
        return "\n".join(lines)
