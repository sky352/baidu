"""
探查表结构
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

try:
    from config import DATABASE_CONFIG
except ImportError:
    DATABASE_CONFIG = {"type": "sqlite", "sqlite_path": "./data/marketing.db"}

from datasources.sqlite_connector import SQLiteConnector


def explore_table(table_name: str) -> dict:
    """
    探查表结构、字段定义和数据分布

    Args:
        table_name: 表名（如 dwd_user_active_log, dws_user_profile）

    Returns:
        表结构信息，包括字段列表、行数、缺失率、样本数据
    """
    try:
        db_path = DATABASE_CONFIG.get("sqlite_path", "./data/marketing.db")
        connector = SQLiteConnector(db_path=db_path)

        # 检查表是否存在
        tables = connector.list_tables()
        if table_name not in tables:
            return {
                "success": False,
                "error": f"表 '{table_name}' 不存在",
                "available_tables": tables[:20],
                "hint": f"可用的表: {', '.join(tables[:10])}"
            }

        result = connector.explore_table(table_name)
        result["available_tables"] = tables
        return result

    except Exception as e:
        return {"success": False, "error": str(e), "table_name": table_name}
