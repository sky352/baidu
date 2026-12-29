"""
执行 SQL 查询
支持 SQLite（开发）/ Hive / ClickHouse
"""
import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

try:
    from config import DATABASE_CONFIG
except ImportError:
    DATABASE_CONFIG = {"type": "sqlite", "sqlite_path": "./data/marketing.db"}

from datasources.sqlite_connector import SQLiteConnector


def sql_query(sql: str, limit: int = 1000, table_name: str = "") -> dict:
    """
    执行 SQL 查询语句

    Args:
        sql: SQL 查询语句（SELECT 语句）
        limit: 最大返回行数（默认1000，防止全表扫描）
        table_name: 可选，指定查询的表名

    Returns:
        查询结果，包含行数、列、数据预览和统计信息
    """
    try:
        db_path = DATABASE_CONFIG.get("sqlite_path", "./data/marketing.db")
        connector = SQLiteConnector(db_path=db_path)

        result = connector.execute_sql(sql, limit=limit)

        if not result.get("success"):
            return {
                "success": False,
                "error": result.get("error", "未知错误"),
                "sql": sql,
                "hint": "请检查 SQL 语法是否正确，表名和字段是否存在"
            }

        # 安全检查提示
        warnings = []
        row_count = result.get("row_count", 0)
        if row_count >= limit:
            warnings.append(f"结果已截断为 {limit} 行，如需完整数据请增大 LIMIT 或使用导出功能")

        result["warnings"] = warnings
        result["table_name"] = table_name
        return result

    except Exception as e:
        return {"success": False, "error": str(e), "sql": sql}
