# -*- coding: utf-8 -*-
"""
SmartCS 工单系统
支持工单生命周期管理：创建 → 处理中 → 待确认 → 已解决 → 已关闭
SLA 时效管理 + 自动升级
"""
import sqlite3
import os
import uuid
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any


class TicketDB:
    """工单数据库管理"""

    VALID_STATUSES = ["created", "processing", "waiting_user", "resolved", "closed", "escalated"]

    STATUS_DISPLAY = {
        "created": "已创建",
        "processing": "处理中",
        "waiting_user": "待用户确认",
        "resolved": "已解决",
        "closed": "已关闭",
        "escalated": "已升级",
    }

    VALID_CATEGORIES = ["complaint", "return", "refund", "consultation", "feedback", "technical"]

    VALID_PRIORITIES = ["urgent", "high", "normal", "low"]

    PRIORITY_DISPLAY = {
        "urgent": "🔴 紧急",
        "high": "🟠 高",
        "normal": "🟡 普通",
        "low": "🟢 低",
    }

    # SLA 时限（小时）
    DEFAULT_SLA = {
        "urgent": 4,
        "high": 12,
        "normal": 24,
        "low": 72,
    }

    def __init__(self, db_path: str = "data/tickets.db", sla_config: Dict[str, int] = None):
        self.db_path = db_path
        self.sla_hours = sla_config or self.DEFAULT_SLA
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self):
        """初始化工单表"""
        cursor = self.conn.cursor()
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                order_id TEXT,
                category TEXT NOT NULL,
                priority TEXT NOT NULL DEFAULT 'normal',
                status TEXT NOT NULL DEFAULT 'created',
                title TEXT NOT NULL,
                description TEXT,
                resolution TEXT,
                assigned_to TEXT DEFAULT 'AI客服',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                sla_deadline TEXT NOT NULL,
                escalated_at TEXT,
                resolved_at TEXT,
                closed_at TEXT,
                satisfaction_score INTEGER,
                escalation_reason TEXT,
                history TEXT DEFAULT '[]'
            );

            CREATE INDEX IF NOT EXISTS idx_tickets_user_id ON tickets(user_id);
            CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status);
            CREATE INDEX IF NOT EXISTS idx_tickets_priority ON tickets(priority);
            CREATE INDEX IF NOT EXISTS idx_tickets_sla ON tickets(sla_deadline);
        """)
        self.conn.commit()

    def _generate_ticket_id(self) -> str:
        """生成工单编号"""
        date_str = datetime.now().strftime("%Y%m%d")
        short_uuid = uuid.uuid4().hex[:6].upper()
        return f"TK-{date_str}-{short_uuid}"

    def _add_history_entry(self, ticket_id: str, action: str, detail: str = ""):
        """追加工单操作历史"""
        import json
        cursor = self.conn.cursor()
        cursor.execute("SELECT history FROM tickets WHERE ticket_id = ?", (ticket_id,))
        row = cursor.fetchone()
        if not row:
            return
        try:
            history = json.loads(row["history"] or "[]")
        except (json.JSONDecodeError, TypeError):
            history = []

        history.append({
            "action": action,
            "detail": detail,
            "timestamp": datetime.now().isoformat(),
        })
        cursor.execute(
            "UPDATE tickets SET history = ?, updated_at = ? WHERE ticket_id = ?",
            (json.dumps(history, ensure_ascii=False), datetime.now().isoformat(), ticket_id)
        )
        self.conn.commit()

    def create_ticket(
        self,
        user_id: str,
        category: str,
        title: str,
        description: str = "",
        priority: str = "normal",
        order_id: str = None,
    ) -> Dict[str, Any]:
        """创建工单"""
        ticket_id = self._generate_ticket_id()
        now = datetime.now()
        sla_hours = self.sla_hours.get(priority, 24)
        sla_deadline = (now + timedelta(hours=sla_hours)).isoformat()

        import json
        initial_history = json.dumps([{
            "action": "created",
            "detail": f"工单创建，优先级: {priority}，SLA: {sla_hours}小时",
            "timestamp": now.isoformat(),
        }], ensure_ascii=False)

        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO tickets
            (ticket_id, user_id, order_id, category, priority, status, title, description,
             created_at, updated_at, sla_deadline, history)
            VALUES (?, ?, ?, ?, ?, 'created', ?, ?, ?, ?, ?, ?)
        """, (ticket_id, user_id, order_id, category, priority, title, description,
              now.isoformat(), now.isoformat(), sla_deadline, initial_history))
        self.conn.commit()

        return self.get_ticket(ticket_id)

    def get_ticket(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        """获取工单详情"""
        import json
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,))
        row = cursor.fetchone()
        if not row:
            return None

        ticket = dict(row)
        ticket["status_display"] = self.STATUS_DISPLAY.get(ticket["status"], ticket["status"])
        ticket["priority_display"] = self.PRIORITY_DISPLAY.get(ticket["priority"], ticket["priority"])
        try:
            ticket["history"] = json.loads(ticket["history"] or "[]")
        except (json.JSONDecodeError, TypeError):
            ticket["history"] = []

        # SLA 状态
        sla_deadline = datetime.fromisoformat(ticket["sla_deadline"])
        now = datetime.now()
        if ticket["status"] not in ("resolved", "closed"):
            ticket["sla_remaining_hours"] = round((sla_deadline - now).total_seconds() / 3600, 1)
            ticket["sla_breached"] = now > sla_deadline
        else:
            ticket["sla_remaining_hours"] = None
            ticket["sla_breached"] = False

        return ticket

    def update_ticket(self, ticket_id: str, **kwargs) -> bool:
        """更新工单字段"""
        allowed = {"status", "priority", "resolution", "assigned_to", "description", "title"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return False

        updates["updated_at"] = datetime.now().isoformat()

        if "status" in updates:
            now_iso = datetime.now().isoformat()
            if updates["status"] == "resolved":
                updates["resolved_at"] = now_iso
            elif updates["status"] == "closed":
                updates["closed_at"] = now_iso

        set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
        values = list(updates.values()) + [ticket_id]

        cursor = self.conn.cursor()
        cursor.execute(f"UPDATE tickets SET {set_clause} WHERE ticket_id = ?", values)
        self.conn.commit()

        detail_parts = [f"{k}={v}" for k, v in kwargs.items() if k in allowed]
        self._add_history_entry(ticket_id, "updated", "; ".join(detail_parts))

        return cursor.rowcount > 0

    def escalate_ticket(self, ticket_id: str, reason: str = "SLA超时自动升级") -> bool:
        """升级工单"""
        now_iso = datetime.now().isoformat()
        cursor = self.conn.cursor()
        cursor.execute(
            "UPDATE tickets SET status = 'escalated', escalated_at = ?, "
            "escalation_reason = ?, assigned_to = '人工客服', updated_at = ? "
            "WHERE ticket_id = ? AND status NOT IN ('resolved', 'closed')",
            (now_iso, reason, now_iso, ticket_id)
        )
        self.conn.commit()
        if cursor.rowcount > 0:
            self._add_history_entry(ticket_id, "escalated", reason)
            return True
        return False

    def resolve_ticket(self, ticket_id: str, resolution: str) -> bool:
        """解决工单"""
        return self.update_ticket(ticket_id, status="resolved", resolution=resolution)

    def close_ticket(self, ticket_id: str, satisfaction_score: int = None) -> bool:
        """关闭工单"""
        cursor = self.conn.cursor()
        now_iso = datetime.now().isoformat()

        if satisfaction_score is not None:
            cursor.execute(
                "UPDATE tickets SET status = 'closed', closed_at = ?, "
                "satisfaction_score = ?, updated_at = ? WHERE ticket_id = ?",
                (now_iso, satisfaction_score, now_iso, ticket_id)
            )
        else:
            cursor.execute(
                "UPDATE tickets SET status = 'closed', closed_at = ?, updated_at = ? WHERE ticket_id = ?",
                (now_iso, now_iso, ticket_id)
            )

        self.conn.commit()
        if cursor.rowcount > 0:
            self._add_history_entry(ticket_id, "closed",
                                    f"满意度: {satisfaction_score}" if satisfaction_score else "")
            return True
        return False

    def get_user_tickets(self, user_id: str, status: str = None, limit: int = 10) -> List[Dict[str, Any]]:
        """查询用户的工单列表"""
        cursor = self.conn.cursor()
        if status:
            cursor.execute(
                "SELECT ticket_id, category, priority, status, title, created_at, sla_deadline "
                "FROM tickets WHERE user_id = ? AND status = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, status, limit)
            )
        else:
            cursor.execute(
                "SELECT ticket_id, category, priority, status, title, created_at, sla_deadline "
                "FROM tickets WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit)
            )

        results = []
        for row in cursor.fetchall():
            ticket = dict(row)
            ticket["status_display"] = self.STATUS_DISPLAY.get(ticket["status"], ticket["status"])
            ticket["priority_display"] = self.PRIORITY_DISPLAY.get(ticket["priority"], ticket["priority"])
            results.append(ticket)

        return results

    def check_sla_violations(self) -> List[Dict[str, Any]]:
        """检查 SLA 超时的工单"""
        now_iso = datetime.now().isoformat()
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT ticket_id, user_id, category, priority, title, sla_deadline, created_at "
            "FROM tickets WHERE status NOT IN ('resolved', 'closed', 'escalated') "
            "AND sla_deadline < ? ORDER BY sla_deadline ASC",
            (now_iso,)
        )

        violations = []
        for row in cursor.fetchall():
            ticket = dict(row)
            sla_deadline = datetime.fromisoformat(ticket["sla_deadline"])
            ticket["overdue_hours"] = round((datetime.now() - sla_deadline).total_seconds() / 3600, 1)
            violations.append(ticket)

        return violations

    def auto_escalate_overdue(self) -> int:
        """自动升级所有超时工单，返回升级数量"""
        violations = self.check_sla_violations()
        count = 0
        for v in violations:
            if self.escalate_ticket(v["ticket_id"], f"SLA超时 {v['overdue_hours']}小时，自动升级"):
                count += 1
        return count

    def get_statistics(self, user_id: str = None) -> Dict[str, Any]:
        """获取工单统计"""
        cursor = self.conn.cursor()
        where = "WHERE user_id = ?" if user_id else ""
        params = (user_id,) if user_id else ()

        cursor.execute(f"SELECT COUNT(*) as total FROM tickets {where}", params)
        total = cursor.fetchone()["total"]

        cursor.execute(
            f"SELECT status, COUNT(*) as cnt FROM tickets {where} GROUP BY status", params
        )
        status_counts = {row["status"]: row["cnt"] for row in cursor.fetchall()}

        cursor.execute(
            f"SELECT category, COUNT(*) as cnt FROM tickets {where} GROUP BY category", params
        )
        category_counts = {row["category"]: row["cnt"] for row in cursor.fetchall()}

        # 平均满意度
        cursor.execute(
            f"SELECT AVG(satisfaction_score) as avg_score FROM tickets "
            f"{where + ' AND' if where else 'WHERE'} satisfaction_score IS NOT NULL",
            params
        )
        row = cursor.fetchone()
        avg_satisfaction = round(row["avg_score"], 1) if row["avg_score"] else None

        # SLA 达标率
        cursor.execute(
            f"SELECT COUNT(*) as cnt FROM tickets "
            f"{where + ' AND' if where else 'WHERE'} status IN ('resolved', 'closed') "
            f"AND resolved_at <= sla_deadline",
            params
        )
        sla_met = cursor.fetchone()["cnt"]

        cursor.execute(
            f"SELECT COUNT(*) as cnt FROM tickets "
            f"{where + ' AND' if where else 'WHERE'} status IN ('resolved', 'closed')",
            params
        )
        total_resolved = cursor.fetchone()["cnt"]

        sla_compliance_rate = round(sla_met / total_resolved * 100, 1) if total_resolved > 0 else None

        return {
            "total_tickets": total,
            "status_breakdown": status_counts,
            "category_breakdown": category_counts,
            "avg_satisfaction": avg_satisfaction,
            "sla_compliance_rate": sla_compliance_rate,
        }

    def close(self):
        """关闭数据库连接"""
        self.conn.close()
