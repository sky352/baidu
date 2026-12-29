import json
import os
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional


def _json_loads(value: Any, default: Any) -> Any:
    if not value:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


class DownloadTaskDB:
    """Tracks download tasks and their network/provenance metadata."""

    TASK_COLUMNS = {
        "source_name": "TEXT",
        "resolved_url": "TEXT",
        "http_status": "INTEGER",
        "content_type": "TEXT",
        "file_size": "INTEGER NOT NULL DEFAULT 0",
        "sha256": "TEXT",
        "retries": "INTEGER NOT NULL DEFAULT 0",
        "metadata_json": "TEXT NOT NULL DEFAULT '{}'",
    }

    def __init__(self, db_path: str = "data/download_tasks.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        cursor = self.conn.cursor()
        cursor.executescript(
            """
            CREATE TABLE IF NOT EXISTS download_tasks (
                task_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                paper_id TEXT NOT NULL,
                source_url TEXT,
                target_path TEXT,
                status TEXT NOT NULL DEFAULT 'queued',
                failure_reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_download_tasks_user_id ON download_tasks(user_id);
            CREATE INDEX IF NOT EXISTS idx_download_tasks_status ON download_tasks(status);
            """
        )
        self.conn.commit()
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        cursor = self.conn.cursor()
        cursor.execute("PRAGMA table_info(download_tasks)")
        existing = {row[1] for row in cursor.fetchall()}
        for column_name, column_type in self.TASK_COLUMNS.items():
            if column_name in existing:
                continue
            cursor.execute(f"ALTER TABLE download_tasks ADD COLUMN {column_name} {column_type}")
        self.conn.commit()

    def create_task(
        self,
        user_id: str,
        paper_id: str,
        source_url: str = "",
        target_path: str = "",
        status: str = "queued",
        source_name: str = "",
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> Dict:
        task_id = f"DL-{uuid.uuid4().hex[:8].upper()}"
        now = datetime.now().isoformat()
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT INTO download_tasks (
                task_id, user_id, paper_id, source_url, target_path, status,
                failure_reason, created_at, updated_at, source_name, resolved_url,
                http_status, content_type, file_size, sha256, retries, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, '', ?, ?, ?, '', NULL, '', 0, '', 0, ?)
            """,
            (
                task_id,
                user_id,
                paper_id,
                source_url,
                target_path,
                status,
                now,
                now,
                source_name,
                json.dumps(metadata_json or {}, ensure_ascii=False),
            ),
        )
        self.conn.commit()
        return self.get_task(task_id) or {}

    def update_task(
        self,
        task_id: str,
        status: str,
        failure_reason: str = "",
        target_path: str = "",
        *,
        source_name: str = "",
        resolved_url: str = "",
        http_status: Optional[int] = None,
        content_type: str = "",
        file_size: Optional[int] = None,
        sha256: str = "",
        metadata_patch: Optional[Dict[str, Any]] = None,
        increment_retries: bool = False,
    ) -> bool:
        task = self.get_task(task_id)
        if not task:
            return False

        metadata = dict(task.get("metadata_json", {}))
        if metadata_patch:
            metadata.update(metadata_patch)

        retries = int(task.get("retries", 0))
        if increment_retries:
            retries += 1

        updates = {
            "status": status,
            "failure_reason": failure_reason,
            "target_path": target_path or task.get("target_path", ""),
            "updated_at": datetime.now().isoformat(),
            "source_name": source_name or task.get("source_name", ""),
            "resolved_url": resolved_url or task.get("resolved_url", ""),
            "http_status": http_status if http_status is not None else task.get("http_status"),
            "content_type": content_type or task.get("content_type", ""),
            "file_size": file_size if file_size is not None else task.get("file_size", 0),
            "sha256": sha256 or task.get("sha256", ""),
            "retries": retries,
            "metadata_json": json.dumps(metadata, ensure_ascii=False),
        }

        set_clause = ", ".join(f"{key} = ?" for key in updates.keys())
        values = list(updates.values()) + [task_id]
        cursor = self.conn.cursor()
        cursor.execute(f"UPDATE download_tasks SET {set_clause} WHERE task_id = ?", values)
        self.conn.commit()
        return cursor.rowcount > 0

    def get_task(self, task_id: str) -> Optional[Dict]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM download_tasks WHERE task_id = ?", (task_id,))
        row = cursor.fetchone()
        if not row:
            return None
        task = dict(row)
        task["metadata_json"] = _json_loads(task.get("metadata_json"), {})
        return task

    def get_latest_task_for_paper(self, user_id: str, paper_id: str) -> Optional[Dict]:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT * FROM download_tasks
            WHERE user_id = ? AND paper_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (user_id, paper_id),
        )
        row = cursor.fetchone()
        if not row:
            return None
        task = dict(row)
        task["metadata_json"] = _json_loads(task.get("metadata_json"), {})
        return task

    def list_tasks(self, user_id: str, limit: int = 20) -> List[Dict]:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT * FROM download_tasks
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        )
        tasks = []
        for row in cursor.fetchall():
            item = dict(row)
            item["metadata_json"] = _json_loads(item.get("metadata_json"), {})
            tasks.append(item)
        return tasks

    def get_statistics(self, user_id: str) -> Dict[str, int]:
        tasks = self.list_tasks(user_id, limit=1000)
        stats = {
            "total_tasks": len(tasks),
            "queued": 0,
            "resolving": 0,
            "downloading": 0,
            "completed": 0,
            "failed": 0,
            "manual_review": 0,
        }
        for task in tasks:
            status = task.get("status", "")
            if status in stats:
                stats[status] += 1
        return stats

    def close(self) -> None:
        self.conn.close()
