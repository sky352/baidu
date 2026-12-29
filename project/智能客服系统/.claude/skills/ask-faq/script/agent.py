"""
RAG知识库智能体 RAGKnowledgeAgent — 增强版
新增：混合检索（BM25 + 向量 + RRF 融合）

技术栈：
- Milvus Lite: 轻量级向量数据库（本地存储）
- sentence-transformers: 文本向量化模型
- BM25: 关键词检索（内置实现，无外部依赖）
- RRF: Reciprocal Rank Fusion 融合排序
- LLM: 用户配置的模型用于生成答案
"""
from agentscope.agent import AgentBase
from agentscope.message import Msg
from typing import Optional, Union, List, Dict
import json
import logging
import os
from pathlib import Path

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

logger = logging.getLogger(__name__)

try:
    from engine.numpy_vector_store import NumpyVectorStore
    from sentence_transformers import SentenceTransformer
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    logger.warning(f"RAG dependencies not available: {e}")
    DEPENDENCIES_AVAILABLE = False


class RAGKnowledgeAgent(AgentBase):
    """RAG知识库智能体"""

    def __init__(
        self,
        name: str = "RAGKnowledgeAgent",
        model=None,
        knowledge_base_path: str = None,
        collection_name: str = "customer_service_knowledge",
        embedding_model: str = "BAAI/bge-small-zh-v1.5",
        top_k: int = 3,
        **kwargs
    ):
        super().__init__()
        self.name = name
        self.model = model

        if knowledge_base_path is None:
            current_dir = Path(__file__).parent.parent
            knowledge_base_path = str(current_dir / "data" / "rag_knowledge")

        self.knowledge_base_path = Path(knowledge_base_path)
        self.collection_name = collection_name
        self.top_k = top_k
        from utils.skill_loader import SkillLoader
        self.skill_loader = SkillLoader()

        if not DEPENDENCIES_AVAILABLE:
            logger.error("RAG dependencies not installed.")
            self.initialized = False
            return

        try:
            from config import RAG_CONFIG
            embedding_model = RAG_CONFIG.get("embedding_model", embedding_model)
        except Exception:
            pass

        model_path_or_id = embedding_model
        path_obj = Path(embedding_model).expanduser()
        if not path_obj.is_absolute():
            path_obj = Path.cwd() / path_obj
        if path_obj.exists():
            model_path_or_id = str(path_obj.resolve())
            logger.info(f"Using local embedding model: {model_path_or_id}")
        else:
            if "/" in embedding_model or "\\" in embedding_model or embedding_model.startswith("."):
                logger.warning(f"Configured embedding path does not exist: {embedding_model}")
                model_path_or_id = "BAAI/bge-small-zh-v1.5"
        logger.info(f"Loading embedding model: {model_path_or_id}")
        self.embedding_model = SentenceTransformer(model_path_or_id)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        milvus_db_path = str(self.knowledge_base_path / "vector_store")
        logger.info(f"Initializing NumpyVectorStore at: {milvus_db_path}")

        self.milvus_client = NumpyVectorStore(milvus_db_path)
        self._client_created_at = None

        if self.milvus_client.has_collection(collection_name):
            logger.info(f"Loaded existing collection: {collection_name}")
        else:
            logger.info(f"Creating new collection: {collection_name}")
            self.milvus_client.create_collection(
                collection_name=collection_name,
                dimension=self.embedding_dim,
                metric_type="COSINE",
                auto_id=False,
            )

        self.initialized = True
        self._milvus_db_path = milvus_db_path

        # ===== 初始化混合检索引擎 =====
        self._hybrid_retriever = None
        try:
            from engine.hybrid_retriever import HybridRetriever
            self._hybrid_retriever = HybridRetriever(
                vector_db_path=milvus_db_path,
                embedding_model_path=model_path_or_id,
                collection_name=collection_name,
                top_k=self.top_k,
            )
            # 构建 BM25 索引（从知识库文档目录加载）
            self._build_bm25_from_documents()
            logger.info("Hybrid retriever initialized (BM25 + Vector)")
        except Exception as e:
            logger.warning(f"Hybrid retriever init failed, using vector-only: {e}")

        logger.info("RAG Knowledge Agent (Milvus Lite + Hybrid) initialized successfully")

    def _ensure_connection(self):
        """NumpyVectorStore 无需连接管理，保留接口兼容"""
        pass

    def _build_bm25_from_documents(self):
        """从知识库文档目录构建 BM25 索引"""
        if not self._hybrid_retriever:
            return

        docs_dir = Path(__file__).parent.parent / "data" / "documents"
        if not docs_dir.exists():
            logger.info("No documents directory for BM25 index")
            return

        documents = []
        for txt_file in sorted(docs_dir.glob("*.txt")):
            try:
                content = txt_file.read_text(encoding="utf-8")
                # 按段落分割
                paragraphs = [p.strip() for p in content.split("\n\n") if p.strip() and len(p.strip()) > 20]
                for para in paragraphs:
                    documents.append({
                        "content": para,
                        "metadata": {"source": txt_file.name, "category": txt_file.stem},
                    })
            except Exception as e:
                logger.warning(f"Failed to read {txt_file}: {e}")

        if documents:
            self._hybrid_retriever.build_bm25_index(documents)
            logger.info(f"BM25 index built with {len(documents)} paragraphs from {docs_dir}")

    def add_documents(self, documents: List[Dict[str, str]]) -> Dict:
        if not self.initialized:
            return {"status": "error", "message": "RAG Agent not initialized"}

        try:
            self._ensure_connection()
            stats = self.milvus_client.get_collection_stats(self.collection_name)
            current_count = stats.get("row_count", 0)

            data_to_insert = []
            for i, doc in enumerate(documents):
                doc_id = current_count + i + 1
                content = doc['content']
                metadata = doc.get('metadata', {})
                embedding = self.embedding_model.encode(content).tolist()
                data_to_insert.append({
                    "id": doc_id,
                    "vector": embedding,
                    "content": content,
                    "metadata": json.dumps(metadata, ensure_ascii=False)
                })

            self.milvus_client.insert(collection_name=self.collection_name, data=data_to_insert)
            stats = self.milvus_client.get_collection_stats(self.collection_name)
            total_count = stats.get("row_count", len(documents))

            logger.info(f"Successfully added {len(documents)} documents to knowledge base")
            return {"status": "success", "added_count": len(documents), "total_count": total_count}
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            return {"status": "error", "message": str(e)}

    def search_knowledge(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        if not self.initialized:
            return []

        try:
            self._ensure_connection()
            k = top_k or self.top_k
            query_embedding = self.embedding_model.encode(query).tolist()
            results = self.milvus_client.search(
                collection_name=self.collection_name,
                data=[query_embedding],
                limit=k,
                output_fields=["id", "content", "metadata"]
            )

            retrieved_docs = []
            if results and len(results) > 0:
                for hit in results[0]:
                    metadata_str = hit.get("entity", {}).get("metadata", "{}")
                    try:
                        metadata = json.loads(metadata_str)
                    except:
                        metadata = {}
                    retrieved_docs.append({
                        'id': hit.get("entity", {}).get("id", ""),
                        'content': hit.get("entity", {}).get("content", ""),
                        'metadata': metadata,
                        'distance': hit.get("distance", 0.0)
                    })

            logger.info(f"Retrieved {len(retrieved_docs)} documents for query: {query[:50]}")
            return retrieved_docs
        except Exception as e:
            logger.error(f"Error searching knowledge: {e}")
            return []

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
        if not self.initialized:
            return Msg(name=self.name, content=json.dumps({"status": "error", "message": "RAG Agent not initialized."}), role="assistant")

        if x is None:
            return Msg(name=self.name, content=json.dumps({}), role="assistant")

        if isinstance(x, list):
            content = x[-1].content if x else ""
        else:
            content = x.content

        user_query = content
        if isinstance(content, str) and content.strip().startswith('{'):
            try:
                data = json.loads(content)
                extracted_query = ""
                if "context" in data and isinstance(data["context"], dict):
                    extracted_query = data["context"].get("rewritten_query", "")
                elif "rewritten_query" in data:
                    extracted_query = data.get("rewritten_query", "")
                user_query = extracted_query
            except:
                pass

        retrieved_docs = self._hybrid_search(user_query)

        if not retrieved_docs:
            result = {
                "status": "no_knowledge",
                "query": user_query,
                "answer": "抱歉，我在知识库中没有找到相关信息。",
                "retrieved_documents": []
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        knowledge_context = "\n\n".join([
            f"【知识片段{i+1}】\n{doc['content']}"
            for i, doc in enumerate(retrieved_docs)
        ])

        if self.model:
            skill_instruction = self.skill_loader.get_skill_content("ask-faq")
            if not skill_instruction:
                skill_instruction = "请基于知识库中的信息回答用户的问题。"

            prompt = f"""你是一个客服知识专家。请严格基于以下知识库中的信息回答用户的问题。

【用户问题】
{user_query}

【知识库信息】
{knowledge_context}

【任务说明】
{skill_instruction}

【重要约束】
1. 如果【知识库信息】中没有包含回答用户问题所需的信息，请直接回答"抱歉，知识库中没有找到相关信息"，不要编造答案。
2. 即使问题很基础，如果知识库里没写，就说不知道。
3. 请以专业、客观的语气回答。
"""
            try:
                messages = [
                    {"role": "system", "content": "你是一个客服知识专家。"},
                    {"role": "user", "content": prompt}
                ]
                response = await self.model(messages)

                answer = ""
                if hasattr(response, '__aiter__'):
                    async for chunk in response:
                        if isinstance(chunk, str):
                            answer = chunk
                        elif hasattr(chunk, 'content'):
                            if isinstance(chunk.content, str):
                                answer = chunk.content
                            elif isinstance(chunk.content, list):
                                for item in chunk.content:
                                    if isinstance(item, dict) and item.get('type') == 'text':
                                        answer = item.get('text', '')
                elif hasattr(response, 'text'):
                    answer = response.text
                elif hasattr(response, 'content'):
                    answer = response.content
                elif isinstance(response, dict) and 'content' in response:
                    answer = response['content']
                else:
                    answer = str(response) if response else "无法生成答案"

                if not answer:
                    answer = "无法生成答案"

                answer_str = answer.strip()
                if answer_str.startswith("{") and answer_str.endswith("}"):
                    try:
                        json_obj = json.loads(answer_str)
                        if isinstance(json_obj, dict):
                            answer = json_obj.get("answer") or json_obj.get("content") or answer
                    except:
                        pass

            except Exception as e:
                logger.error(f"Error generating answer with LLM: {e}")
                answer = f"知识库中找到相关信息，但生成答案时出错：{str(e)}"
        else:
            answer = "以下是知识库中的相关信息：\n\n" + knowledge_context

        result = {
            "status": "success",
            "query": user_query,
            "answer": answer,
            "retrieved_documents": [
                {
                    "content": doc['content'][:200] + "..." if len(doc['content']) > 200 else doc['content'],
                    "metadata": doc['metadata']
                }
                for doc in retrieved_docs
            ]
        }

        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

    def _hybrid_search(self, query: str) -> List[Dict]:
        """优先使用混合检索，回退到纯向量检索"""
        if self._hybrid_retriever:
            try:
                results = self._hybrid_retriever.search(query, top_k=self.top_k)
                if results:
                    logger.info(f"Hybrid search returned {len(results)} results")
                    return results
            except Exception as e:
                logger.warning(f"Hybrid search failed, falling back to vector: {e}")

        # 回退到纯向量检索
        return self.search_knowledge(query)

    def get_stats(self) -> Dict:
        if not self.initialized:
            return {"status": "error", "message": "Not initialized"}
        try:
            self._ensure_connection()
            stats = self.milvus_client.get_collection_stats(self.collection_name)
            return {
                "status": "success",
                "collection_name": self.collection_name,
                "total_documents": stats.get("row_count", 0),
                "knowledge_base_path": str(self.knowledge_base_path)
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def close(self):
        if hasattr(self, 'milvus_client'):
            try:
                if hasattr(self.milvus_client, 'close'):
                    self.milvus_client.close()
                    logger.info("Milvus client closed successfully")
            except Exception as e:
                logger.warning(f"Error closing Milvus client: {e}")

    def __del__(self):
        self.close()
