"""生成营销 Agent 的示例 SQLite 数据。"""
import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "marketing.db"


def _ensure_parent() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _rand_date(start: date, end: date) -> date:
    delta_days = (end - start).days
    return start + timedelta(days=random.randint(0, max(delta_days, 0)))


def _build_users(num_users: int) -> List[Dict[str, Any]]:
    base_date = date.today() - timedelta(days=60)
    channels = ["organic", "paid_search", "feed_ads", "push", "seo", "partner"]
    cities = ["北京", "上海", "深圳", "杭州", "广州", "成都", "武汉", "南京"]
    age_groups = ["18-24", "25-29", "30-39", "40-49"]
    genders = ["male", "female"]
    levels = ["L0", "L1", "L2", "L3"]

    users: List[Dict[str, Any]] = []
    for user_id in range(1, num_users + 1):
        users.append(
            {
                "user_id": user_id,
                "register_date": _rand_date(base_date, date.today()).isoformat(),
                "register_channel": random.choice(channels),
                "city": random.choice(cities),
                "age_group": random.choice(age_groups),
                "gender": random.choice(genders),
                "member_level": random.choice(levels),
            }
        )
    return users


def _build_user_profile(users: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for user in users:
        total_order_cnt = random.randint(0, 18)
        total_pay_amt = round(total_order_cnt * random.uniform(20, 180), 2)
        last_order_days = random.randint(0, 180) if total_order_cnt > 0 else None
        rows.append(
            {
                "user_id": user["user_id"],
                "register_date": user["register_date"],
                "register_channel": user["register_channel"],
                "city": user["city"],
                "age_group": user["age_group"],
                "gender": user["gender"],
                "member_level": user["member_level"],
                "total_order_cnt": total_order_cnt,
                "total_pay_amt": total_pay_amt,
                "last_order_date": (
                    (date.today() - timedelta(days=last_order_days)).isoformat()
                    if last_order_days is not None
                    else None
                ),
                "rfm_segment": random.choice(
                    ["重要价值客户", "重要发展客户", "重要保持客户", "一般价值客户", "低价值客户"]
                ),
                "user_lifecycle_stage": random.choice(
                    ["新用户", "成长用户", "成熟用户", "沉睡用户", "流失用户"]
                ),
                "dt": date.today().isoformat(),
            }
        )
    return rows


def _build_active_log(users: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    event_names = [
        "event_app_start",
        "event_page_view",
        "event_click_banner",
        "event_add_to_cart",
        "event_submit_order",
        "event_payment_success",
        "event_search",
        "event_push_received",
    ]

    for user in users:
        register_dt = datetime.strptime(user["register_date"], "%Y-%m-%d")
        active_days = sorted(random.sample(range(0, 30), k=random.randint(3, 18)))
        for delta_days in active_days:
            current_dt = register_dt + timedelta(days=delta_days)
            rows.append(
                {
                    "device_id": f"device_{user['user_id']}",
                    "user_id": user["user_id"],
                    "app_version": random.choice(["7.1.0", "7.1.1", "7.2.0"]),
                    "channel": user["register_channel"],
                    "platform": random.choice(["iOS", "Android"]),
                    "active_time": current_dt.isoformat(sep=" "),
                    "last_active_time": (
                        current_dt + timedelta(minutes=random.randint(1, 180))
                    ).isoformat(sep=" "),
                    "date": current_dt.date().isoformat(),
                    "dt": current_dt.date().isoformat(),
                    "event_name": random.choice(event_names),
                }
            )
    return rows


def _build_orders(users: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for user in users:
        register_dt = datetime.strptime(user["register_date"], "%Y-%m-%d")
        order_cnt = random.randint(0, 8)
        for _ in range(order_cnt):
            pay_dt = register_dt + timedelta(days=random.randint(0, 59))
            order_amount = round(random.uniform(20, 500), 2)
            pay_amount = round(order_amount * random.uniform(0.7, 1.0), 2)
            rows.append(
                {
                    "order_id": f"O{user['user_id']}-{random.randint(1000, 9999)}",
                    "user_id": user["user_id"],
                    "order_amount": order_amount,
                    "pay_amount": pay_amount,
                    "order_status": "paid",
                    "payment_method": random.choice(["wechat", "alipay", "card"]),
                    "coupon_id": random.choice([None, "C10", "C20", "C50"]),
                    "create_time": pay_dt.isoformat(sep=" "),
                    "pay_time": (pay_dt + timedelta(minutes=random.randint(1, 60))).isoformat(sep=" "),
                    "dt": pay_dt.date().isoformat(),
                }
            )
    return rows


def _build_retention(users: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for user in users:
        cohort_date = user["register_date"]
        rows.append(
            {
                "cohort_date": cohort_date,
                "user_id": user["user_id"],
                "d1_active": 1 if random.random() < 0.45 else 0,
                "d7_active": 1 if random.random() < 0.28 else 0,
                "d14_active": 1 if random.random() < 0.18 else 0,
                "d30_active": 1 if random.random() < 0.12 else 0,
                "cohort_dt": cohort_date,
            }
        )
    return rows


def _build_channel_effect(users: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for user in users:
        rows.append(
            {
                "channel_name": user["register_channel"],
                "campaign_id": f"cmp_{random.randint(1, 12)}",
                "date": user["register_date"],
                "impressions": random.randint(1000, 50000),
                "clicks": random.randint(100, 5000),
                "cost": round(random.uniform(100, 20000), 2),
                "conversions": random.randint(5, 500),
                "revenue": round(random.uniform(1000, 40000), 2),
                "ctr": round(random.uniform(0.01, 0.12), 4),
                "cvr": round(random.uniform(0.01, 0.08), 4),
                "roas": round(random.uniform(0.8, 4.5), 2),
                "dt": user["register_date"],
            }
        )
    return rows


def build_demo_data(num_users: int = 500) -> Dict[str, List[Dict[str, Any]]]:
    random.seed(42)
    users = _build_users(num_users)
    return {
        "dwd_user_active_log": _build_active_log(users),
        "dwd_order_detail": _build_orders(users),
        "dws_user_profile": _build_user_profile(users),
        "dws_user_retention": _build_retention(users),
        "ads_channel_effect": _build_channel_effect(users),
        "dim_event_dict": [
            {
                "event_name": "event_app_start",
                "event_id": "E001",
                "event_category": "lifecycle",
                "params_json": '{"entry_type": "string", "pre_page": "string"}',
                "description": "用户打开App时触发",
                "owner": "growth_team",
                "create_time": date.today().isoformat(),
            },
            {
                "event_name": "event_payment_success",
                "event_id": "E006",
                "event_category": "conversion",
                "params_json": '{"order_id": "string", "pay_amount": "number"}',
                "description": "用户支付成功时触发",
                "owner": "payment_team",
                "create_time": date.today().isoformat(),
            },
        ],
    }


def _create_table(conn: sqlite3.Connection, table_name: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return

    columns = list(rows[0].keys())
    column_defs = ["{} TEXT".format(col) for col in columns]
    if "user_id" in columns:
        column_defs = [
            "{} INTEGER".format(col) if col == "user_id" else defn
            for col, defn in zip(columns, column_defs)
        ]

    conn.execute("DROP TABLE IF EXISTS {}".format(table_name))
    conn.execute(
        "CREATE TABLE {} ({})".format(table_name, ", ".join(column_defs))
    )

    placeholders = ", ".join(["?"] * len(columns))
    insert_sql = "INSERT INTO {} ({}) VALUES ({})".format(
        table_name,
        ", ".join(columns),
        placeholders,
    )

    values = [tuple(row.get(col) for col in columns) for row in rows]
    conn.executemany(insert_sql, values)


def init_database() -> None:
    _ensure_parent()
    tables = build_demo_data()

    with sqlite3.connect(str(DB_PATH)) as conn:
        for table_name, rows in tables.items():
            _create_table(conn, table_name, rows)
        conn.commit()

    print("Demo database created at: {}".format(DB_PATH))
    for name, rows in tables.items():
        print("- {}: {} rows".format(name, len(rows)))


if __name__ == "__main__":
    init_database()
