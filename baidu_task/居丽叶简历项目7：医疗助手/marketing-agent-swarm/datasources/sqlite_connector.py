"""
SQLite 连接器（开发/演示用）
"""
import sqlite3
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
from loguru import logger


class SQLiteConnector:
    """SQLite 数据库连接器"""

    def __init__(self, db_path: str = "./data/marketing.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"SQLite connector initialized: {db_path}")

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def execute_sql(self, sql: str, limit: int = 1000) -> Dict[str, Any]:
        """执行 SQL 查询并返回结果"""
        try:
            # 自动添加 LIMIT（如果没有）
            sql_stripped = sql.strip().rstrip(';').strip()
            if 'limit' not in sql_stripped.lower() and 'select' in sql_stripped.lower():
                sql_stripped += f" LIMIT {limit}"

            with self.get_connection() as conn:
                df = pd.read_sql_query(sql_stripped, conn)

            result = {
                "success": True,
                "row_count": len(df),
                "columns": list(df.columns),
                "data": df.head(limit).to_dict(orient="records"),
                "sql": sql_stripped,
                "preview": df.head(5).to_markdown(index=False) if len(df) > 0 else "无数据"
            }

            if len(df) > 0:
                result["statistics"] = {
                    "numeric_columns": df.select_dtypes(include=['number']).columns.tolist(),
                    "categorical_columns": df.select_dtypes(include=['object', 'category']).columns.tolist(),
                    "null_counts": df.isnull().sum().to_dict(),
                }

            logger.info(f"SQL executed: {len(df)} rows returned")
            return result

        except Exception as e:
            logger.error(f"SQL execution failed: {e}")
            return {"success": False, "error": str(e), "sql": sql}

    def explore_table(self, table_name: str) -> Dict[str, Any]:
        """探查表结构"""
        try:
            with self.get_connection() as conn:
                # 表结构
                schema_df = pd.read_sql_query(f"PRAGMA table_info({table_name})", conn)

                # 行数
                count_df = pd.read_sql_query(f"SELECT COUNT(*) as cnt FROM {table_name}", conn)
                row_count = count_df.iloc[0]['cnt']

                # 样本数据
                sample_df = pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT 5", conn)

                # 各列统计
                stats = {}
                for col in schema_df['name']:
                    try:
                        col_stats = pd.read_sql_query(
                            f"SELECT COUNT(*) as total, "
                            f"SUM(CASE WHEN [{col}] IS NULL THEN 1 ELSE 0 END) as null_cnt "
                            f"FROM {table_name}", conn
                        )
                        col_info = col_stats.iloc[0].to_dict()
                        col_info["null_rate"] = round(col_info["null_cnt"] / max(col_info["total"], 1), 4)
                        stats[col] = col_info
                    except:
                        stats[col] = {"error": "无法统计"}

            return {
                "success": True,
                "table_name": table_name,
                "row_count": row_count,
                "columns": schema_df.to_dict(orient="records"),
                "sample_data": sample_df.to_dict(orient="records") if len(sample_df) > 0 else [],
                "column_statistics": stats
            }

        except Exception as e:
            logger.error(f"Table exploration failed: {e}")
            return {"success": False, "error": str(e)}

    def list_tables(self) -> List[str]:
        """列出所有表"""
        try:
            with self.get_connection() as conn:
                df = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", conn)
                return df['name'].tolist()
        except Exception as e:
            logger.error(f"List tables failed: {e}")
            return []
