# -*- coding: utf-8 -*-
"""
SmartCS 混合检索引擎
BM25 关键词检索 + 向量语义检索 → RRF 融合排序 + LLM Query 改写
大幅提升 RAG 检索召回率和准确率
"""
import os
import re
import math
import json
import hashlib
from typing import Dict, List, Any, Optional, Tuple
from collections import Counter


class BM25:
    """
    BM25 关键词检索
    轻量级实现，无需外部依赖
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = []      # [{"id": ..., "tokens": [...], "metadata": {...}}]
        self.doc_len = []     # 每篇文档的 token 数
        self.avgdl = 0        # 平均文档长度
        self.doc_freqs = {}   # token -> 出现在几篇文档中
        self.idf = {}         # token -> IDF 值
        self.n_docs = 0

    def _tokenize(self, text: str) -> List[str]:
        """中文分词（按字/词混合切分）"""
        # 去除标点
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = []
        # 按空格分词
        for segment in text.split():
            if re.match(r'^[a-zA-Z0-9]+$', segment):
                tokens.append(segment.lower())
            else:
                # 中文按 2-gram 切分（模拟分词效果）
                chars = list(segment)
                tokens.extend(chars)
                for i in range(len(chars) - 1):
                    tokens.append(chars[i] + chars[i + 1])
        return tokens

    def build_index(self, documents: List[Dict[str, Any]]):
        """
        构建 BM25 索引

        documents: [{"content": "文本内容", "metadata": {...}}, ...]
        """
        self.corpus = []
        self.doc_len = []
        self.doc_freqs = Counter()

        for i, doc in enumerate(documents):
            content = doc.get("content", "")
            tokens = self._tokenize(content)
            self.corpus.append({
                "id": doc.get("id", str(i)),
                "tokens": tokens,
                "content": content,
                "metadata": doc.get("metadata", {}),
            })
            self.doc_len.append(len(tokens))

            # 统计文档频率（每个 token 在几篇文档中出现过）
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self.doc_freqs[token] += 1

        self.n_docs = len(self.corpus)
        self.avgdl = sum(self.doc_len) / self.n_docs if self.n_docs > 0 else 0

        # 计算 IDF
        self.idf = {}
        for token, df in self.doc_freqs.items():
            self.idf[token] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        BM25 检索

        Returns:
            [{"content": ..., "metadata": ..., "score": float, "source": "bm25"}, ...]
        """
        query_tokens = self._tokenize(query)

        scores = []
        for i, doc in enumerate(self.corpus):
            score = self._score_document(query_tokens, doc["tokens"], self.doc_len[i])
            if score > 0:
                scores.append((i, score))

        # 排序
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scores[:top_k]:
            doc = self.corpus[idx]
            results.append({
                "content": doc["content"],
                "metadata": doc["metadata"],
                "score": round(score, 4),
                "source": "bm25",
            })

        return results

    def _score_document(self, query_tokens: List[str], doc_tokens: List[str], doc_len: int) -> float:
        """计算单篇文档的 BM25 分数"""
        score = 0
        doc_tf = Counter(doc_tokens)

        for token in query_tokens:
            if token not in self.idf:
                continue
            tf = doc_tf.get(token, 0)
            idf = self.idf[token]
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
            score += idf * (numerator / denominator)

        return score


class HybridRetriever:
    """
    混合检索器

    结合 BM25（精确关键词匹配）和向量检索（语义理解）
    使用 RRF（Reciprocal Rank Fusion）融合两路结果
    可选 LLM Query 改写增强检索效果
    """

    def __init__(
        self,
        vector_db_path: str = "data/milvus_customer_service.db",
        embedding_model_path: str = "data/models/bge-small-zh-v1.5",
        collection_name: str = "customer_service_knowledge",
        top_k: int = 5,
    ):
        self.vector_db_path = vector_db_path
        self.embedding_model_path = embedding_model_path
        self.collection_name = collection_name
        self.top_k = top_k

        self._bm25 = BM25()
        self._encoder = None        # 延迟加载
        self._milvus_client = None  # 延迟加载
        self._bm25_built = False
        self._documents = []        # 原始文档缓存

    def _ensure_encoder(self):
        """延迟加载 embedding 模型"""
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.embedding_model_path)

    def _ensure_milvus(self):
        """延迟加载向量存储"""
        if self._milvus_client is None:
            from engine.numpy_vector_store import NumpyVectorStore
            self._milvus_client = NumpyVectorStore(self.vector_db_path)

    def build_bm25_index(self, documents: List[Dict[str, Any]]):
        """
        构建 BM25 索引

        Args:
            documents: [{"content": "...", "metadata": {...}}, ...]
        """
        self._documents = documents
        self._bm25.build_index(documents)
        self._bm25_built = True

    def search(
        self,
        query: str,
        top_k: int = None,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        混合检索

        Args:
            query: 查询文本
            top_k: 返回结果数
            vector_weight: 向量检索权重
            bm25_weight: BM25 权重
            rrf_k: RRF 参数

        Returns:
            融合排序后的结果列表
        """
        k = top_k or self.top_k
        fetch_k = k * 3  # 每路多取一些用于融合

        # BM25 检索
        bm25_results = []
        if self._bm25_built:
            bm25_results = self._bm25.search(query, top_k=fetch_k)

        # 向量检索
        vector_results = self._vector_search(query, top_k=fetch_k)

        # 如果只有一路有结果，直接返回
        if not bm25_results:
            return vector_results[:k]
        if not vector_results:
            return bm25_results[:k]

        # RRF 融合
        fused = self._rrf_fusion(
            vector_results, bm25_results,
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
            k=rrf_k,
        )

        return fused[:k]

    def _vector_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """向量语义检索"""
        try:
            self._ensure_encoder()
            self._ensure_milvus()

            query_embedding = self._encoder.encode([query])[0].tolist()
            results = self._milvus_client.search(
                collection_name=self.collection_name,
                data=[query_embedding],
                limit=top_k,
                output_fields=["text", "metadata"],
            )

            search_results = []
            if results and len(results) > 0:
                for hit in results[0]:
                    entity = hit.get("entity", {})
                    metadata = entity.get("metadata", {})
                    if isinstance(metadata, str):
                        try:
                            metadata = json.loads(metadata)
                        except json.JSONDecodeError:
                            metadata = {}

                    search_results.append({
                        "content": entity.get("text", ""),
                        "metadata": metadata,
                        "score": round(float(hit.get("distance", 0)), 4),
                        "source": "vector",
                    })

            return search_results

        except Exception as e:
            # 向量检索失败时降级到纯 BM25
            return []

    def _rrf_fusion(
        self,
        vector_results: List[Dict],
        bm25_results: List[Dict],
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        k: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        RRF (Reciprocal Rank Fusion) 融合排序

        公式: RRF_score = Σ (weight / (k + rank))
        """
        # 以 content 的 hash 作为去重 key
        def content_key(item):
            return hashlib.md5(item["content"].encode()).hexdigest()[:16]

        scores = {}       # key -> rrf_score
        items = {}        # key -> item
        source_info = {}  # key -> {"vector_rank": ..., "bm25_rank": ...}

        # 向量结果贡献
        for rank, item in enumerate(vector_results, start=1):
            key = content_key(item)
            rrf_score = vector_weight / (k + rank)
            scores[key] = scores.get(key, 0) + rrf_score
            if key not in items:
                items[key] = item.copy()
                source_info[key] = {}
            source_info[key]["vector_rank"] = rank

        # BM25 结果贡献
        for rank, item in enumerate(bm25_results, start=1):
            key = content_key(item)
            rrf_score = bm25_weight / (k + rank)
            scores[key] = scores.get(key, 0) + rrf_score
            if key not in items:
                items[key] = item.copy()
                source_info[key] = {}
            source_info[key]["bm25_rank"] = rank

        # 排序
        sorted_keys = sorted(scores, key=lambda x: scores[x], reverse=True)

        results = []
        for key in sorted_keys:
            item = items[key]
            item["rrf_score"] = round(scores[key], 6)
            item["source"] = "hybrid"
            item["retrieval_info"] = source_info.get(key, {})
            results.append(item)

        return results

    async def rewrite_query(self, query: str, model) -> str:
        """
        LLM Query 改写

        将用户的口语化查询改写为更适合检索的标准化查询
        同时扩展同义词和相关概念

        Args:
            query: 原始用户查询
            model: LLM 模型实例

        Returns:
            改写后的查询
        """
        from agentscope.message import Msg

        prompt = f"""你是一个查询改写助手。将用户的口语化问题改写为适合知识库检索的标准化查询。

要求：
1. 保留核心语义，去除口语化表达
2. 扩展关键同义词（用空格分隔）
3. 输出纯文本，不要解释
4. 控制在 50 字以内

用户原始问题: {query}

改写后的查询:"""

        try:
            response = model(
                [Msg(name="user", content=prompt, role="user")],
            )
            rewritten = response.text.strip() if hasattr(response, 'text') else str(response).strip()
            # 安全检查：如果改写结果过短或过长，返回原始查询
            if len(rewritten) < 2 or len(rewritten) > 100:
                return query
            return rewritten
        except Exception:
            return query

    def get_stats(self) -> Dict[str, Any]:
        """获取检索引擎统计信息"""
        stats = {
            "bm25_indexed": self._bm25_built,
            "bm25_doc_count": self._bm25.n_docs,
            "vector_db_path": self.vector_db_path,
            "collection_name": self.collection_name,
            "embedding_model": self.embedding_model_path,
        }

        if self._milvus_client:
            try:
                info = self._milvus_client.get_collection_stats(self.collection_name)
                stats["vector_doc_count"] = info.get("row_count", 0)
            except Exception:
                stats["vector_doc_count"] = "未知"

        return stats

    def close(self):
        """释放资源"""
        self._encoder = None
        if self._milvus_client:
            self._milvus_client = None
