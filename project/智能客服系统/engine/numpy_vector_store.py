# -*- coding: utf-8 -*-
"""
NumpyVectorStore — 纯 Python 向量存储，替代 Milvus Lite
使用 numpy 进行 cosine similarity 检索，数据持久化到磁盘

优势：零二进制依赖、无 GLIBC 版本要求、兼容任何 Linux 发行版
"""
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class NumpyVectorStore:
    """
    基于 numpy 的轻量向量数据库

    接口设计兼容 pymilvus.MilvusClient 的常用方法，
    方便从 Milvus Lite 无缝切换。
    """

    def __init__(self, db_path: str, **kwargs):
        """
        Args:
            db_path: 数据库存储目录路径（每个 collection 在该目录下有独立子文件夹）
        """
        self._db_path = Path(db_path).resolve()
        self._db_path.mkdir(parents=True, exist_ok=True)
        self._collections: Dict[str, "_Collection"] = {}
        # 自动加载已有 collection
        self._load_existing_collections()

    def _load_existing_collections(self):
        """扫描目录下已有的 collection"""
        if not self._db_path.exists():
            return
        for item in self._db_path.iterdir():
            if item.is_dir():
                meta_file = item / "meta.json"
                if meta_file.exists():
                    try:
                        col = _Collection.load(item)
                        self._collections[col.name] = col
                        logger.info(f"Loaded collection: {col.name} ({col.count()} docs)")
                    except Exception as e:
                        logger.warning(f"Failed to load collection from {item}: {e}")

    def has_collection(self, collection_name: str) -> bool:
        return collection_name in self._collections

    def create_collection(
        self,
        collection_name: str,
        dimension: int,
        metric_type: str = "COSINE",
        auto_id: bool = False,
        **kwargs,
    ):
        col_dir = self._db_path / collection_name
        col_dir.mkdir(parents=True, exist_ok=True)
        col = _Collection(
            name=collection_name,
            dimension=dimension,
            metric_type=metric_type,
            base_dir=col_dir,
        )
        col.save()
        self._collections[collection_name] = col
        logger.info(f"Created collection: {collection_name} (dim={dimension})")

    def drop_collection(self, collection_name: str):
        if collection_name in self._collections:
            col = self._collections.pop(collection_name)
            col.clear()
            logger.info(f"Dropped collection: {collection_name}")

    def insert(self, collection_name: str, data: List[Dict[str, Any]]):
        col = self._collections.get(collection_name)
        if col is None:
            raise ValueError(f"Collection '{collection_name}' does not exist")
        col.insert(data)
        col.save()

    def search(
        self,
        collection_name: str,
        data: List[List[float]],
        limit: int = 10,
        output_fields: Optional[List[str]] = None,
        **kwargs,
    ) -> List[List[Dict[str, Any]]]:
        """
        向量检索

        Args:
            collection_name: collection 名称
            data: 查询向量列表，每个元素是一个 float list
            limit: 返回 top-k
            output_fields: 需要返回的字段名列表

        Returns:
            与 MilvusClient.search 相同格式：[[{entity: {...}, distance: float}, ...]]
        """
        col = self._collections.get(collection_name)
        if col is None:
            raise ValueError(f"Collection '{collection_name}' does not exist")

        all_results = []
        for query_vec in data:
            results = col.search(query_vec, limit=limit, output_fields=output_fields)
            all_results.append(results)
        return all_results

    def get_collection_stats(self, collection_name: str) -> Dict[str, Any]:
        col = self._collections.get(collection_name)
        if col is None:
            return {"row_count": 0}
        return {"row_count": col.count()}

    def close(self):
        for col in self._collections.values():
            col.save()
        logger.info("NumpyVectorStore closed")


class _Collection:
    """单个 collection 的存储与检索"""

    def __init__(
        self,
        name: str,
        dimension: int,
        metric_type: str = "COSINE",
        base_dir: Optional[Path] = None,
    ):
        self.name = name
        self.dimension = dimension
        self.metric_type = metric_type.upper()
        self._base_dir = base_dir

        # 存储
        self._vectors: Optional[np.ndarray] = None  # shape: (N, dim)
        self._fields: List[Dict[str, Any]] = []      # 每行对应的字段数据

    @classmethod
    def load(cls, base_dir: Path) -> "_Collection":
        meta_file = base_dir / "meta.json"
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        col = cls(
            name=meta["name"],
            dimension=meta["dimension"],
            metric_type=meta.get("metric_type", "COSINE"),
            base_dir=base_dir,
        )

        vectors_file = base_dir / "vectors.npy"
        fields_file = base_dir / "fields.json"

        if vectors_file.exists() and fields_file.exists():
            col._vectors = np.load(str(vectors_file))
            with open(fields_file, "r", encoding="utf-8") as f:
                col._fields = json.load(f)

        return col

    def save(self):
        if self._base_dir is None:
            return

        self._base_dir.mkdir(parents=True, exist_ok=True)

        # meta
        meta = {
            "name": self.name,
            "dimension": self.dimension,
            "metric_type": self.metric_type,
        }
        with open(self._base_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

        # vectors
        if self._vectors is not None and len(self._vectors) > 0:
            np.save(str(self._base_dir / "vectors.npy"), self._vectors)
        else:
            vec_path = self._base_dir / "vectors.npy"
            if vec_path.exists():
                vec_path.unlink()

        # fields
        with open(self._base_dir / "fields.json", "w", encoding="utf-8") as f:
            json.dump(self._fields, f, ensure_ascii=False)

    def clear(self):
        """删除所有数据和目录"""
        import shutil
        if self._base_dir and self._base_dir.exists():
            shutil.rmtree(self._base_dir)
        self._vectors = None
        self._fields = []

    def count(self) -> int:
        return len(self._fields)

    def insert(self, data: List[Dict[str, Any]]):
        """
        插入数据

        每条记录至少包含 "vector" 字段，其余字段存入 fields。
        """
        if not data:
            return

        new_vectors = []
        new_fields = []

        for record in data:
            vec = record.get("vector")
            if vec is None:
                raise ValueError("Each record must contain a 'vector' field")

            vec_array = np.array(vec, dtype=np.float32)
            if vec_array.shape[0] != self.dimension:
                raise ValueError(
                    f"Vector dimension mismatch: expected {self.dimension}, got {vec_array.shape[0]}"
                )

            new_vectors.append(vec_array)

            # 存储除 vector 之外的所有字段
            fields = {k: v for k, v in record.items() if k != "vector"}
            new_fields.append(fields)

        new_matrix = np.stack(new_vectors)

        if self._vectors is not None and len(self._vectors) > 0:
            self._vectors = np.concatenate([self._vectors, new_matrix], axis=0)
        else:
            self._vectors = new_matrix

        self._fields.extend(new_fields)

    def search(
        self,
        query_vector: List[float],
        limit: int = 10,
        output_fields: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        cosine similarity 检索

        Returns:
            MilvusClient 兼容格式: [{"entity": {field: val}, "distance": float}, ...]
            distance 含义：cosine similarity（1 = 完全相同，0 = 正交）
        """
        if self._vectors is None or len(self._vectors) == 0:
            return []

        query = np.array(query_vector, dtype=np.float32)

        if self.metric_type == "COSINE":
            scores = self._cosine_similarity(query, self._vectors)
        elif self.metric_type == "L2":
            distances = np.linalg.norm(self._vectors - query, axis=1)
            scores = 1.0 / (1.0 + distances)
        elif self.metric_type == "IP":
            scores = self._vectors @ query
        else:
            scores = self._cosine_similarity(query, self._vectors)

        # top-k
        k = min(limit, len(scores))
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = []
        for idx in top_indices:
            entity = {}
            field_data = self._fields[idx]

            if output_fields:
                for field_name in output_fields:
                    if field_name in field_data:
                        entity[field_name] = field_data[field_name]
            else:
                entity = dict(field_data)

            results.append({
                "entity": entity,
                "distance": float(scores[idx]),
            })

        return results

    @staticmethod
    def _cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """计算 query 与 matrix 中每一行的 cosine similarity"""
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return np.zeros(len(matrix))

        matrix_norms = np.linalg.norm(matrix, axis=1)
        matrix_norms[matrix_norms == 0] = 1e-10

        return (matrix @ query) / (matrix_norms * query_norm)
