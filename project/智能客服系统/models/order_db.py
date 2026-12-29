# -*- coding: utf-8 -*-
"""
SmartCS 模拟订单数据库
基于 SQLite，预置电商模拟数据，支持按订单号/用户/状态/关键词查询
"""
import sqlite3
import os
import json
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any


class OrderDB:
    """订单数据库管理"""

    # 订单状态流转: pending_payment → paid → shipped → delivered → completed
    #                                                 ↘ returned → refunded
    VALID_STATUSES = [
        "pending_payment", "paid", "shipped", "delivered",
        "completed", "returned", "refunded", "cancelled"
    ]

    STATUS_DISPLAY = {
        "pending_payment": "待付款",
        "paid": "已付款",
        "shipped": "已发货",
        "delivered": "已签收",
        "completed": "已完成",
        "returned": "退货中",
        "refunded": "已退款",
        "cancelled": "已取消",
    }

    def __init__(self, db_path: str = "data/orders.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self):
        """初始化数据库表结构"""
        cursor = self.conn.cursor()
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending_payment',
                total_amount REAL NOT NULL DEFAULT 0,
                payment_method TEXT,
                shipping_address TEXT,
                receiver_name TEXT,
                receiver_phone TEXT,
                logistics_company TEXT,
                tracking_number TEXT,
                estimated_delivery TEXT,
                actual_delivery TEXT,
                notes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                paid_at TEXT,
                shipped_at TEXT,
                delivered_at TEXT
            );

            CREATE TABLE IF NOT EXISTS order_items (
                item_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                product_name TEXT NOT NULL,
                product_category TEXT,
                sku TEXT,
                quantity INTEGER NOT NULL DEFAULT 1,
                unit_price REAL NOT NULL,
                subtotal REAL NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(order_id)
            );

            CREATE INDEX IF NOT EXISTS idx_orders_user_id ON orders(user_id);
            CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
            CREATE INDEX IF NOT EXISTS idx_order_items_order_id ON order_items(order_id);
        """)
        self.conn.commit()

    def seed_mock_data(self, user_id: str = "default_user"):
        """预置模拟订单数据"""
        cursor = self.conn.cursor()

        # 检查是否已有数据
        cursor.execute("SELECT COUNT(*) FROM orders WHERE user_id = ?", (user_id,))
        if cursor.fetchone()[0] > 0:
            return

        now = datetime.now()

        mock_orders = [
            # 已完成订单
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0001",
                "status": "completed",
                "total_amount": 6999.00,
                "payment_method": "支付宝",
                "shipping_address": "北京市海淀区中关村大街1号",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "logistics_company": "顺丰速运",
                "tracking_number": "SF1234567890",
                "created_at": (now - timedelta(days=30)).isoformat(),
                "paid_at": (now - timedelta(days=30)).isoformat(),
                "shipped_at": (now - timedelta(days=28)).isoformat(),
                "delivered_at": (now - timedelta(days=26)).isoformat(),
                "items": [
                    {"product_name": "华为 Mate 70 Pro", "product_category": "手机", "sku": "HW-M70P-256", "quantity": 1, "unit_price": 6999.00},
                ]
            },
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0002",
                "status": "completed",
                "total_amount": 349.00,
                "payment_method": "微信支付",
                "shipping_address": "上海市浦东新区张江高科技园区",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "logistics_company": "中通快递",
                "tracking_number": "ZT9876543210",
                "created_at": (now - timedelta(days=25)).isoformat(),
                "paid_at": (now - timedelta(days=25)).isoformat(),
                "shipped_at": (now - timedelta(days=24)).isoformat(),
                "delivered_at": (now - timedelta(days=21)).isoformat(),
                "items": [
                    {"product_name": "小米手环 9 Pro", "product_category": "智能穿戴", "sku": "XM-SH9P", "quantity": 1, "unit_price": 299.00},
                    {"product_name": "手环替换腕带（3条装）", "product_category": "配件", "sku": "XM-SH-BAND3", "quantity": 1, "unit_price": 50.00},
                ]
            },
            # 已发货 - 在途
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0003",
                "status": "shipped",
                "total_amount": 2499.00,
                "payment_method": "信用卡",
                "shipping_address": "广州市天河区珠江新城",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "logistics_company": "京东物流",
                "tracking_number": "JD2026032500001",
                "estimated_delivery": (now + timedelta(days=2)).strftime("%Y-%m-%d"),
                "created_at": (now - timedelta(days=3)).isoformat(),
                "paid_at": (now - timedelta(days=3)).isoformat(),
                "shipped_at": (now - timedelta(days=1)).isoformat(),
                "items": [
                    {"product_name": "戴森 V15 Detect 吸尘器", "product_category": "家电", "sku": "DY-V15D", "quantity": 1, "unit_price": 2499.00},
                ]
            },
            # 已付款待发货
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0004",
                "status": "paid",
                "total_amount": 1599.00,
                "payment_method": "支付宝",
                "shipping_address": "深圳市南山区科技园",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "created_at": (now - timedelta(hours=6)).isoformat(),
                "paid_at": (now - timedelta(hours=6)).isoformat(),
                "items": [
                    {"product_name": "索尼 WH-1000XM6 降噪耳机", "product_category": "音频", "sku": "SONY-XM6-BK", "quantity": 1, "unit_price": 1599.00},
                ]
            },
            # 待付款
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0005",
                "status": "pending_payment",
                "total_amount": 8999.00,
                "shipping_address": "北京市朝阳区望京SOHO",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "created_at": (now - timedelta(hours=2)).isoformat(),
                "items": [
                    {"product_name": "MacBook Air M4 15英寸", "product_category": "电脑", "sku": "APPLE-MBA-M4-15", "quantity": 1, "unit_price": 8999.00},
                ]
            },
            # 退货中
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0006",
                "status": "returned",
                "total_amount": 459.00,
                "payment_method": "微信支付",
                "shipping_address": "杭州市余杭区未来科技城",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "logistics_company": "圆通速递",
                "tracking_number": "YT5566778899",
                "created_at": (now - timedelta(days=15)).isoformat(),
                "paid_at": (now - timedelta(days=15)).isoformat(),
                "shipped_at": (now - timedelta(days=13)).isoformat(),
                "delivered_at": (now - timedelta(days=10)).isoformat(),
                "notes": "退货原因：尺寸不合适",
                "items": [
                    {"product_name": "耐克 Air Max 270 运动鞋", "product_category": "鞋类", "sku": "NK-AM270-42", "quantity": 1, "unit_price": 459.00},
                ]
            },
            # 已退款
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0007",
                "status": "refunded",
                "total_amount": 199.00,
                "payment_method": "支付宝",
                "shipping_address": "成都市高新区天府大道",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "created_at": (now - timedelta(days=20)).isoformat(),
                "paid_at": (now - timedelta(days=20)).isoformat(),
                "shipped_at": (now - timedelta(days=18)).isoformat(),
                "delivered_at": (now - timedelta(days=16)).isoformat(),
                "notes": "退款原因：商品质量问题",
                "items": [
                    {"product_name": "蓝牙音箱 Mini Pro", "product_category": "音频", "sku": "BT-MINI-PRO", "quantity": 1, "unit_price": 199.00},
                ]
            },
            # 已签收未确认
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0008",
                "status": "delivered",
                "total_amount": 3299.00,
                "payment_method": "信用卡",
                "shipping_address": "北京市海淀区五道口",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "logistics_company": "顺丰速运",
                "tracking_number": "SF2026030100002",
                "created_at": (now - timedelta(days=7)).isoformat(),
                "paid_at": (now - timedelta(days=7)).isoformat(),
                "shipped_at": (now - timedelta(days=6)).isoformat(),
                "delivered_at": (now - timedelta(days=4)).isoformat(),
                "items": [
                    {"product_name": "iPad Air M3 11英寸 256GB", "product_category": "平板", "sku": "APPLE-IPAD-AIR-M3", "quantity": 1, "unit_price": 3299.00},
                ]
            },
            # 多件商品订单
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0009",
                "status": "shipped",
                "total_amount": 847.00,
                "payment_method": "微信支付",
                "shipping_address": "武汉市洪山区光谷广场",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "logistics_company": "韵达快递",
                "tracking_number": "YD1122334455",
                "estimated_delivery": (now + timedelta(days=3)).strftime("%Y-%m-%d"),
                "created_at": (now - timedelta(days=2)).isoformat(),
                "paid_at": (now - timedelta(days=2)).isoformat(),
                "shipped_at": (now - timedelta(hours=12)).isoformat(),
                "items": [
                    {"product_name": "机械键盘 K3 Pro", "product_category": "外设", "sku": "KB-K3PRO-BK", "quantity": 1, "unit_price": 499.00},
                    {"product_name": "无线鼠标 M750", "product_category": "外设", "sku": "MS-M750", "quantity": 1, "unit_price": 199.00},
                    {"product_name": "桌面鼠标垫（大号）", "product_category": "配件", "sku": "PAD-XL-BK", "quantity": 1, "unit_price": 79.00},
                    {"product_name": "Type-C Hub 扩展坞", "product_category": "配件", "sku": "HUB-TC-7IN1", "quantity": 1, "unit_price": 70.00},
                ]
            },
            # 已取消
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0010",
                "status": "cancelled",
                "total_amount": 12999.00,
                "shipping_address": "南京市鼓楼区新街口",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "created_at": (now - timedelta(days=5)).isoformat(),
                "notes": "用户主动取消",
                "items": [
                    {"product_name": "三星 Galaxy S26 Ultra", "product_category": "手机", "sku": "SS-S26U-512", "quantity": 1, "unit_price": 12999.00},
                ]
            },
            # 已完成 - 护肤品
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0011",
                "status": "completed",
                "total_amount": 1280.00,
                "payment_method": "支付宝",
                "shipping_address": "北京市海淀区中关村大街1号",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "logistics_company": "顺丰速运",
                "tracking_number": "SF2026021500003",
                "created_at": (now - timedelta(days=40)).isoformat(),
                "paid_at": (now - timedelta(days=40)).isoformat(),
                "shipped_at": (now - timedelta(days=39)).isoformat(),
                "delivered_at": (now - timedelta(days=37)).isoformat(),
                "items": [
                    {"product_name": "兰蔻小黑瓶精华 50ml", "product_category": "护肤", "sku": "LCM-ADV-50", "quantity": 1, "unit_price": 880.00},
                    {"product_name": "兰蔻清滢柔肤水 200ml", "product_category": "护肤", "sku": "LCM-TONER-200", "quantity": 1, "unit_price": 400.00},
                ]
            },
            # 已完成 - 图书
            {
                "order_id": f"ORD-2026-{user_id[:4].upper()}-0012",
                "status": "completed",
                "total_amount": 156.60,
                "payment_method": "微信支付",
                "shipping_address": "北京市海淀区中关村大街1号",
                "receiver_name": "张三",
                "receiver_phone": "138****1234",
                "logistics_company": "中通快递",
                "tracking_number": "ZT1122009988",
                "created_at": (now - timedelta(days=60)).isoformat(),
                "paid_at": (now - timedelta(days=60)).isoformat(),
                "shipped_at": (now - timedelta(days=59)).isoformat(),
                "delivered_at": (now - timedelta(days=56)).isoformat(),
                "items": [
                    {"product_name": "《系统设计面试》", "product_category": "图书", "sku": "BK-SYSDESIGN", "quantity": 1, "unit_price": 69.80},
                    {"product_name": "《深入理解计算机系统》", "product_category": "图书", "sku": "BK-CSAPP", "quantity": 1, "unit_price": 86.80},
                ]
            },
        ]

        for order_data in mock_orders:
            items = order_data.pop("items")
            order_data["user_id"] = user_id
            order_data["updated_at"] = order_data["created_at"]

            columns = ", ".join(order_data.keys())
            placeholders = ", ".join(["?"] * len(order_data))
            cursor.execute(
                f"INSERT OR IGNORE INTO orders ({columns}) VALUES ({placeholders})",
                list(order_data.values())
            )

            for item in items:
                item["order_id"] = order_data["order_id"]
                item["subtotal"] = item["quantity"] * item["unit_price"]
                item_columns = ", ".join(item.keys())
                item_placeholders = ", ".join(["?"] * len(item))
                cursor.execute(
                    f"INSERT INTO order_items ({item_columns}) VALUES ({item_placeholders})",
                    list(item.values())
                )

        self.conn.commit()

    def get_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        """根据订单号查询订单详情（含商品列表）"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,))
        row = cursor.fetchone()
        if not row:
            return None

        order = dict(row)
        order["status_display"] = self.STATUS_DISPLAY.get(order["status"], order["status"])

        cursor.execute("SELECT * FROM order_items WHERE order_id = ?", (order_id,))
        order["items"] = [dict(r) for r in cursor.fetchall()]
        return order

    def get_user_orders(self, user_id: str, status: str = None, limit: int = 10) -> List[Dict[str, Any]]:
        """查询用户的订单列表"""
        cursor = self.conn.cursor()
        if status:
            cursor.execute(
                "SELECT * FROM orders WHERE user_id = ? AND status = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, status, limit)
            )
        else:
            cursor.execute(
                "SELECT * FROM orders WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit)
            )

        orders = []
        for row in cursor.fetchall():
            order = dict(row)
            order["status_display"] = self.STATUS_DISPLAY.get(order["status"], order["status"])
            cursor2 = self.conn.cursor()
            cursor2.execute("SELECT * FROM order_items WHERE order_id = ?", (order["order_id"],))
            order["items"] = [dict(r) for r in cursor2.fetchall()]
            orders.append(order)

        return orders

    def search_orders(self, user_id: str, keyword: str, limit: int = 10) -> List[Dict[str, Any]]:
        """按关键词搜索订单（模糊匹配商品名、订单号）"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT DISTINCT o.* FROM orders o
            LEFT JOIN order_items oi ON o.order_id = oi.order_id
            WHERE o.user_id = ? AND (
                o.order_id LIKE ? OR
                oi.product_name LIKE ? OR
                oi.product_category LIKE ? OR
                o.notes LIKE ?
            )
            ORDER BY o.created_at DESC LIMIT ?
        """, (user_id, f"%{keyword}%", f"%{keyword}%", f"%{keyword}%", f"%{keyword}%", limit))

        orders = []
        for row in cursor.fetchall():
            order = dict(row)
            order["status_display"] = self.STATUS_DISPLAY.get(order["status"], order["status"])
            cursor2 = self.conn.cursor()
            cursor2.execute("SELECT * FROM order_items WHERE order_id = ?", (order["order_id"],))
            order["items"] = [dict(r) for r in cursor2.fetchall()]
            orders.append(order)

        return orders

    def get_logistics_info(self, order_id: str) -> Optional[Dict[str, Any]]:
        """获取物流信息"""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT order_id, status, logistics_company, tracking_number, "
            "estimated_delivery, actual_delivery, shipped_at, delivered_at "
            "FROM orders WHERE order_id = ?",
            (order_id,)
        )
        row = cursor.fetchone()
        if not row:
            return None

        info = dict(row)
        info["status_display"] = self.STATUS_DISPLAY.get(info["status"], info["status"])
        return info

    def update_status(self, order_id: str, new_status: str) -> bool:
        """更新订单状态"""
        if new_status not in self.VALID_STATUSES:
            return False

        cursor = self.conn.cursor()
        now = datetime.now().isoformat()
        extra_fields = {"updated_at": now}

        if new_status == "paid":
            extra_fields["paid_at"] = now
        elif new_status == "shipped":
            extra_fields["shipped_at"] = now
        elif new_status == "delivered":
            extra_fields["delivered_at"] = now
            extra_fields["actual_delivery"] = now

        set_clause = ", ".join(f"{k} = ?" for k in ["status"] + list(extra_fields.keys()))
        values = [new_status] + list(extra_fields.values()) + [order_id]
        cursor.execute(f"UPDATE orders SET {set_clause} WHERE order_id = ?", values)
        self.conn.commit()
        return cursor.rowcount > 0

    def get_statistics(self, user_id: str) -> Dict[str, Any]:
        """获取用户订单统计"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) as total FROM orders WHERE user_id = ?", (user_id,))
        total = cursor.fetchone()["total"]

        cursor.execute(
            "SELECT status, COUNT(*) as cnt FROM orders WHERE user_id = ? GROUP BY status",
            (user_id,)
        )
        status_counts = {row["status"]: row["cnt"] for row in cursor.fetchall()}

        cursor.execute(
            "SELECT COALESCE(SUM(total_amount), 0) as total_spent FROM orders "
            "WHERE user_id = ? AND status IN ('completed', 'delivered')",
            (user_id,)
        )
        total_spent = cursor.fetchone()["total_spent"]

        return {
            "total_orders": total,
            "status_breakdown": status_counts,
            "total_spent": total_spent,
        }

    def close(self):
        """关闭数据库连接"""
        self.conn.close()
