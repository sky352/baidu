# -*- coding: utf-8 -*-
"""
知识库自动更新 Pipeline — 监控文档目录变化，增量更新向量索引

工作原理:
    1. 定期扫描 documents 目录（轮询，无需 watchdog 依赖）
    2. 对比文件的 mtime + size 检测变化（新增/修改/删除）
    3. 增量更新向量索引：新增/修改 → 重新编码插入，删除 → 标记清理
    4. 记录 checkpoint（JSON），避免重启后全量重建

使用:
    # 作为后台线程在 Service 启动时运行
    watcher = KBWatcher(docs_dir, kb_path, model_path)
    watcher.start()      # 启动后台线程
    watcher.stop()       # 停止

    # 也可以单独运行
    python engine/kb_watcher.py
"""
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class KBWatcher:
    """知识库文档目录监控 & 增量更新"""

    def __init__(
        self,
        docs_dir: str,
        kb_path: str,
        embedding_model_path: str,
        collection_name: str = "customer_service_knowledge",
        poll_interval_sec: float = 30.0,
        chunk_max_chars: int = 600,
        chunk_overlap: int = 100,
    ):
        self.docs_dir = Path(docs_dir)
        self.kb_path = Path(kb_path)
        self.embedding_model_path = embedding_model_path
        self.collection_name = collection_name
        self.poll_interval_sec = poll_interval_sec
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap = chunk_overlap

        self._checkpoint_file = self.kb_path / ".kb_checkpoint.json"
        self._checkpoint: Dict[str, Dict] = self._load_checkpoint()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._encoder = None
        self._store = None
        self._update_count = 0

    # ===================== Lifecycle =====================

    def start(self):
        """启动后台监控线程"""
        if self._thread and self._thread.is_alive():
            logger.warning("KB watcher already running")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="kb-watcher")
        self._thread.start()
        logger.info(f"KB watcher started, polling every {self.poll_interval_sec}s: {self.docs_dir}")

    def stop(self):
        """停止后台监控"""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("KB watcher stopped")

    def check_and_update(self) -> Dict:
        """
        手动触发一次检查 & 更新

        Returns:
            {"added": N, "updated": N, "deleted": N, "unchanged": N}
        """
        return self._scan_and_update()

    # ===================== Internal =====================

    def _run_loop(self):
        """后台轮询主循环"""
        while not self._stop_event.is_set():
            try:
                result = self._scan_and_update()
                total_changes = result["added"] + result["updated"] + result["deleted"]
                if total_changes > 0:
                    logger.info(f"KB auto-update: +{result['added']} ~{result['updated']} -{result['deleted']}")
            except Exception as e:
                logger.error(f"KB watcher error: {e}")
            self._stop_event.wait(self.poll_interval_sec)

    def _scan_and_update(self) -> Dict:
        """扫描文档目录，检测变化并增量更新"""
        stats = {"added": 0, "updated": 0, "deleted": 0, "unchanged": 0}

        if not self.docs_dir.exists():
            return stats

        # 当前文件快照
        current_files: Dict[str, Dict] = {}
        for f in sorted(self.docs_dir.glob("*.txt")):
            stat = f.stat()
            current_files[f.name] = {
                "mtime": stat.st_mtime,
                "size": stat.st_size,
                "path": str(f),
            }

        # 对比 checkpoint
        to_add = []     # 新增文件
        to_update = []  # 修改文件
        to_delete = []  # 删除文件

        for fname, info in current_files.items():
            prev = self._checkpoint.get(fname)
            if prev is None:
                to_add.append(fname)
            elif prev["mtime"] != info["mtime"] or prev["size"] != info["size"]:
                to_update.append(fname)
            else:
                stats["unchanged"] += 1

        for fname in self._checkpoint:
            if fname not in current_files:
                to_delete.append(fname)

        if not to_add and not to_update and not to_delete:
            return stats

        # 执行更新
        self._ensure_encoder()
        self._ensure_store()

        # 处理删除（标记，不物理删除，避免 id 重映射）
        for fname in to_delete:
            del self._checkpoint[fname]
            stats["deleted"] += 1

        # 处理新增和修改
        for fname in to_add + to_update:
            info = current_files[fname]
            try:
                docs = self._load_and_chunk(info["path"])
                self._upsert_documents(fname, docs)
                self._checkpoint[fname] = info
                if fname in to_add:
                    stats["added"] += 1
                else:
                    stats["updated"] += 1
            except Exception as e:
                logger.warning(f"Failed to process {fname}: {e}")

        # 如果有删除，重建整个索引（简单策略）
        if to_delete:
            self._rebuild_index()

        self._save_checkpoint()
        self._update_count += 1
        return stats

    def _load_and_chunk(self, file_path: str) -> List[Dict]:
        """加载文件并切分"""
        content = Path(file_path).read_text(encoding="utf-8").strip()
        if not content:
            return []

        fname = Path(file_path).name
        lines = content.split("\n")
        title = lines[0].strip() if lines else fname

        # 类别映射
        category_mapping = {
            "return_policy": "退换货政策",
            "warranty_policy": "保修政策",
            "membership_guide": "会员体系",
            "payment_faq": "支付FAQ",
            "shipping_guide": "配送指南",
            "after_sales_service": "售后服务",
        }
        category = "客服知识"
        stem = Path(file_path).stem
        for key, cat in category_mapping.items():
            if key in stem:
                category = cat
                break

        chunks = self._split_text(content)
        docs = []
        for i, chunk in enumerate(chunks):
            docs.append({
                "content": chunk,
                "metadata": {
                    "category": category,
                    "title": f"{title} (Part {i+1})",
                    "source": "客服知识库文档",
                    "parent_doc": fname,
                },
            })
        return docs

    def _split_text(self, text: str) -> List[str]:
        """按段落切分文本"""
        chunks = []
        paragraphs = []
        current_para = []

        for line in text.split("\n"):
            if line.strip() == "":
                if current_para:
                    paragraphs.append("\n".join(current_para))
                    current_para = []
            else:
                current_para.append(line)
        if current_para:
            paragraphs.append("\n".join(current_para))

        current_chunk = ""
        for para in paragraphs:
            if len(current_chunk) + len(para) <= self.chunk_max_chars:
                current_chunk += "\n\n" + para
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                if len(para) > self.chunk_max_chars:
                    remaining = para
                    while len(remaining) > self.chunk_max_chars:
                        chunks.append(remaining[:self.chunk_max_chars])
                        remaining = remaining[self.chunk_max_chars - self.chunk_overlap:]
                    current_chunk = remaining
                else:
                    current_chunk = para
        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _ensure_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.embedding_model_path)

    def _ensure_store(self):
        if self._store is None:
            from engine.numpy_vector_store import NumpyVectorStore
            store_path = str(self.kb_path / "vector_store")
            self._store = NumpyVectorStore(store_path)
            if not self._store.has_collection(self.collection_name):
                dim = self._encoder.get_sentence_embedding_dimension()
                self._store.create_collection(
                    self.collection_name, dimension=dim, metric_type="COSINE",
                )

    def _upsert_documents(self, filename: str, docs: List[Dict]):
        """将文档编码并插入（追加模式）"""
        if not docs:
            return

        data_to_insert = []
        stats = self._store.get_collection_stats(self.collection_name)
        base_id = stats.get("row_count", 0)

        for i, doc in enumerate(docs):
            vector = self._encoder.encode(doc["content"]).tolist()
            data_to_insert.append({
                "id": base_id + i + 1,
                "vector": vector,
                "content": doc["content"],
                "metadata": json.dumps(doc["metadata"], ensure_ascii=False),
            })

        self._store.insert(self.collection_name, data_to_insert)

    def _rebuild_index(self):
        """全量重建索引（删除文件时触发）"""
        logger.info("Rebuilding full index due to file deletion")

        # 删除旧 collection
        if self._store.has_collection(self.collection_name):
            self._store.drop_collection(self.collection_name)

        dim = self._encoder.get_sentence_embedding_dimension()
        self._store.create_collection(
            self.collection_name, dimension=dim, metric_type="COSINE",
        )

        # 重新加载所有 checkpoint 中的文件
        all_docs = []
        for fname, info in self._checkpoint.items():
            try:
                docs = self._load_and_chunk(info["path"])
                all_docs.extend(docs)
            except Exception as e:
                logger.warning(f"Failed to reload {fname}: {e}")

        if all_docs:
            data_to_insert = []
            for i, doc in enumerate(all_docs):
                vector = self._encoder.encode(doc["content"]).tolist()
                data_to_insert.append({
                    "id": i + 1,
                    "vector": vector,
                    "content": doc["content"],
                    "metadata": json.dumps(doc["metadata"], ensure_ascii=False),
                })
            self._store.insert(self.collection_name, data_to_insert)

        logger.info(f"Index rebuilt with {len(all_docs)} documents")

    def _load_checkpoint(self) -> Dict:
        if self._checkpoint_file.exists():
            try:
                return json.loads(self._checkpoint_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _save_checkpoint(self):
        self._checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        self._checkpoint_file.write_text(
            json.dumps(self._checkpoint, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_stats(self) -> Dict:
        return {
            "docs_dir": str(self.docs_dir),
            "checkpoint_files": len(self._checkpoint),
            "poll_interval_sec": self.poll_interval_sec,
            "update_count": self._update_count,
            "running": self._thread.is_alive() if self._thread else False,
        }


# ===================== 独立运行 =====================

if __name__ == "__main__":
    import sys

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, project_root)

    from config import RAG_CONFIG

    docs_dir = os.path.join(project_root, ".claude/skills/ask-faq/data/documents")
    kb_path = os.path.join(project_root, ".claude/skills/ask-faq/data/rag_knowledge")

    model_path = RAG_CONFIG.get("embedding_model", "data/models/bge-small-zh-v1.5")
    path_obj = Path(model_path)
    if not path_obj.is_absolute():
        path_obj = Path(project_root) / path_obj
    model_path = str(path_obj.resolve())

    print(f"文档目录: {docs_dir}")
    print(f"知识库路径: {kb_path}")
    print(f"Embedding模型: {model_path}")

    watcher = KBWatcher(
        docs_dir=docs_dir,
        kb_path=kb_path,
        embedding_model_path=model_path,
        poll_interval_sec=10,
    )

    print("\n手动执行一次检查...")
    result = watcher.check_and_update()
    print(f"结果: 新增={result['added']}, 修改={result['updated']}, "
          f"删除={result['deleted']}, 未变={result['unchanged']}")

    print(f"\n启动后台监控（每 10 秒轮询）... Ctrl+C 退出")
    watcher.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        watcher.stop()
        print("已停止")
