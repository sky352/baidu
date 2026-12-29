"""
产品咨询智能体 ProductInquiryAgent
职责：通过网络搜索查询产品信息（功能/价格/对比），结合LLM生成摘要
"""
from agentscope.agent import AgentBase
from agentscope.message import Msg
from typing import Optional, Union, List, Dict, Any
import json
import logging
import re
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

logger = logging.getLogger(__name__)

try:
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    DDGS_AVAILABLE = False
    logger.warning("ddgs not installed. Install with: pip install ddgs")

_SUSPICIOUS_DOMAIN_PATTERN = re.compile(
    r"\.(cc|tk|ml|ga|cf|gq|xyz|top|work|click|link|pw|buzz)(/|$)", re.I
)
_RANDOM_DOMAIN_PATTERN = re.compile(r"^[a-z0-9]{10,}$", re.I)


def _is_suspicious_url(url: str) -> bool:
    if not url or not url.startswith("http"):
        return True
    try:
        from urllib.parse import urlparse
        host = urlparse(url).netloc or ""
        host = host.split(":")[0].lower()
        if not host:
            return True
        if _SUSPICIOUS_DOMAIN_PATTERN.search(host):
            return True
        parts = host.rsplit(".", 2)
        name = parts[0] if parts else ""
        if len(name) >= 10 and _RANDOM_DOMAIN_PATTERN.match(name):
            return True
        return False
    except Exception:
        return False


class ProductInquiryAgent(AgentBase):
    """产品咨询智能体 - 通过网络搜索查询产品信息"""

    def __init__(self, name: str = "ProductInquiryAgent", model=None, **kwargs):
        super().__init__()
        self.name = name
        self.model = model
        from utils.skill_loader import SkillLoader
        self.skill_loader = SkillLoader()

    async def reply(self, x: Optional[Union[Msg, List[Msg]]] = None) -> Msg:
        if x is None:
            return Msg(name=self.name, content=json.dumps({"status": "error"}), role="assistant")

        content = x.content if not isinstance(x, list) else x[-1].content

        if isinstance(content, str):
            try:
                data = json.loads(content)
                context = data.get("context", {})
                user_query = context.get("rewritten_query", "") or content
            except json.JSONDecodeError:
                user_query = content
        else:
            user_query = str(content)

        # 使用网络搜索查询产品信息
        search_results = await self._search_product(user_query)

        if not search_results:
            result = {
                "status": "error",
                "query": user_query,
                "product_info": "抱歉，未能找到相关产品信息。",
                "sources": []
            }
            return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

        # 使用LLM总结产品信息
        summary = await self._summarize_product_info(user_query, search_results)

        result = {
            "status": "success",
            "query": user_query,
            "product_info": summary,
            "sources": search_results[:3]
        }

        return Msg(name=self.name, content=json.dumps(result, ensure_ascii=False), role="assistant")

    async def _search_product(self, query: str) -> List[Dict]:
        if not DDGS_AVAILABLE:
            return []

        try:
            ddgs = DDGS()
            search_results = []
            for backend in ("bing", "duckduckgo", "auto"):
                try:
                    raw = ddgs.text(query, max_results=10, safesearch="on", region="cn-zh", backend=backend)
                    search_results = list(raw)
                    if search_results:
                        break
                except Exception as e:
                    logger.debug(f"DDGS backend {backend} failed: {e}")
                    continue

            results = []
            for r in search_results:
                href = r.get("href", "")
                if _is_suspicious_url(href):
                    continue
                results.append({
                    "title": r.get("title", ""),
                    "snippet": r.get("body", ""),
                    "url": href,
                })
                if len(results) >= 5:
                    break

            return results
        except Exception as e:
            logger.error(f"Product search failed: {e}")
            return []

    async def _summarize_product_info(self, query: str, results: List[Dict]) -> str:
        if not results or not self.model:
            return "未找到相关产品信息"

        results_text = ""
        for i, r in enumerate(results, 1):
            results_text += f"\n{i}. {r['title']}\n{r['snippet']}\n"

        skill_instruction = self.skill_loader.get_skill_content("product-inquiry")
        if not skill_instruction:
            skill_instruction = "请基于搜索结果回答用户的产品咨询问题。"

        prompt = f"""根据以下搜索结果，回答用户的产品咨询问题。

【用户问题】
{query}

【搜索结果】
{results_text}

【任务说明】
{skill_instruction}
"""
        try:
            response = await self.model([{"role": "user", "content": prompt}])

            text = ""
            if hasattr(response, '__aiter__'):
                async for chunk in response:
                    if isinstance(chunk, str):
                        text = chunk
                    elif hasattr(chunk, 'content'):
                        if isinstance(chunk.content, str):
                            text = chunk.content
                        elif isinstance(chunk.content, list):
                            for item in chunk.content:
                                if isinstance(item, dict) and item.get('type') == 'text':
                                    text = item.get('text', '')
            elif hasattr(response, 'text'):
                text = response.text
            elif hasattr(response, 'content'):
                text = response.content
            elif isinstance(response, dict) and 'content' in response:
                text = response['content']
            else:
                text = str(response) if response else ""

            return text.strip() if text else "无法生成产品信息摘要"
        except Exception as e:
            logger.error(f"Product summarization failed: {e}")
            return "搜索成功，但摘要生成失败"
