#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
百家号作者标题爬取工具（加速版：Session连接复用 + 限制内容大小 + 禁止重定向 + timeout=(2,5)）

改动点（对应你的 B）：
1) requests.Session() + HTTPAdapter(pool_connections/pool_maxsize) 复用连接
2) stream=True 按块读取，但只读前 N KB（避免整页下载）
3) allow_redirects=False（很多反爬/跳转会拖慢）
4) timeout=(2,5)（connect 2s, read 5s）

使用示例：
    python bjh_title_crawler.py --input bjh_infos.json --output bjh_titles_cache.json --workers 10
"""

import json
import re
import time
import threading
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Selenium 相关
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.common.by import By
    SELENIUM_AVAILABLE = True

    try:
        from webdriver_manager.chrome import ChromeDriverManager
        from webdriver_manager.core.os_manager import ChromeType
        WEBDRIVER_MANAGER_AVAILABLE = True
    except ImportError:
        WEBDRIVER_MANAGER_AVAILABLE = False
except ImportError:
    SELENIUM_AVAILABLE = False
    WEBDRIVER_MANAGER_AVAILABLE = False
    print("[警告] Selenium 未安装，mainUrl 爬取将被跳过。安装命令: pip install selenium webdriver-manager")


# ============ 标题清洗 ============
TITLE_NOISE_PATTERNS = [
    r"#\S+",
    r"[\[\(（【].{0,12}(合集|直播|回放|链接|置顶|评论|关注|转发|点赞|收藏|上集|下集).{0,12}[\]\)）】]",
    r"(点击|戳|关注|转发|点赞|收藏|评论|私信|扫码).{0,12}",
]


def clean_title(t: str) -> str:
    if not t:
        return ""
    t = t.strip()
    t = re.sub(r"\s+", " ", t)
    for p in TITLE_NOISE_PATTERNS:
        t = re.sub(p, "", t, flags=re.IGNORECASE)
    t = re.sub(r"[|｜•·]+", " ", t).strip()
    if len(t) < 4:
        return ""
    if len(t) > 80:
        t = t[:80]
    return t.strip()


def clean_titles(titles: List[str], max_keep: int = 10) -> List[str]:
    seen = set()
    out = []
    for t in titles or []:
        ct = clean_title(t)
        if not ct:
            continue
        if ct in seen:
            continue
        seen.add(ct)
        out.append(ct)
        if len(out) >= max_keep:
            break
    return out


# ============ requests Session（线程内复用）===========

# 每个线程持有自己的 Session（线程安全 + 连接复用）
_thread_local = threading.local()

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Connection": "keep-alive",
}

# 只读前多少字节（比如 256KB 基本足够拿到 <title> / og:title）
MAX_READ_BYTES = 256 * 1024

# connect/read timeout
REQ_TIMEOUT = (2, 5)

# 连接池大小：一般设置为 workers 的 2~4 倍更稳
POOL_CONNECTIONS = 200
POOL_MAXSIZE = 200

# ============ mbd.baidu.com API 爬取 ============
MBD_API_BASE = "https://mbd.baidu.com/webpage"


def _get_api_session() -> requests.Session:
    """获取线程内复用的 API Session（不禁止重定向，适用于 JSON API 请求）。"""
    s = getattr(_thread_local, "api_session", None)
    if s is not None:
        return s
    s = requests.Session()
    s.headers.update({
        "User-Agent": DEFAULT_HEADERS["User-Agent"],
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Connection": "keep-alive",
    })
    _thread_local.api_session = s
    return s


def fetch_titles_via_api(uk: str, max_titles: int = 10) -> List[str]:
    """
    通过 mbd.baidu.com/webpage API 获取百家号作者文章标题。
    流程：先请求 action=home 建立 session，再请求 action=dynamic 获取文章列表。
    标题在 data.list[].itemData.title 中。
    """
    if not uk:
        return []

    s = _get_api_session()
    try:
        # 1) 先请求 home 获取 cookies/session
        s.get(MBD_API_BASE, params={
            "type": "newhome", "action": "home", "format": "json",
            "uk": uk, "source": "pc",
        }, timeout=(5, 10))

        # 2) 请求文章列表
        resp = s.get(MBD_API_BASE, params={
            "type": "newhome", "action": "dynamic", "format": "json",
            "tab": "article", "uk": uk, "num": max_titles, "source": "pc",
        }, timeout=(5, 10))

        j = resp.json()
        if str(j.get("errno")) != "0":
            return []

        items = j.get("data", {}).get("list", [])
        titles = []
        for item in items:
            item_data = item.get("itemData", {})
            if isinstance(item_data, dict):
                title = item_data.get("title", "")
                if title:
                    titles.append(title)
        return clean_titles(titles, max_keep=max_titles)
    except Exception:
        return []


def parse_bjh_dir(bjh_dir: str) -> List[Dict[str, Any]]:
    """
    从 bjh/ 目录的 JSON 文件中解析作者信息，提取 uk（用于 API 爬取）。
    返回 [{"bid": filename_without_ext, "uk": "...", "nickname": "..."}, ...]
    """
    import os
    authors = []
    for fn in os.listdir(bjh_dir):
        if not fn.endswith(".json"):
            continue
        fpath = os.path.join(bjh_dir, fn)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        user = data.get("user", {})
        bid = fn.replace(".json", "")
        uk = None
        for tab in user.get("tabs", []):
            m = re.search(r"uk=([^&]+)", tab.get("url", ""))
            if m:
                uk = m.group(1)
                break
        if not uk:
            continue

        authors.append({
            "bid": bid,
            "uk": uk,
            "nickname": user.get("nickname", ""),
        })
    return authors


def batch_fetch_titles_api(
    authors: List[Dict[str, Any]],
    max_workers: int = 10,
    max_titles_per_author: int = 12,
) -> Dict[str, List[str]]:
    """
    通过 mbd.baidu.com API 批量爬取 bjh/ 目录作者的文章标题。
    """
    titles_map: Dict[str, List[str]] = {}
    total = len(authors)
    t0 = time.time()

    print(f"[API爬取] 开始爬取 {total} 个作者的文章标题, workers={max_workers}")

    def fetch_one(author):
        bid = author["bid"]
        uk = author["uk"]
        titles = fetch_titles_via_api(uk, max_titles=max_titles_per_author)
        return bid, titles

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_one, a): a for a in authors}
        done = 0

        for fut in as_completed(futures):
            bid, titles = fut.result()
            titles_map[bid] = titles
            done += 1

            if done % 200 == 0:
                elapsed = time.time() - t0
                speed = done / elapsed if elapsed > 0 else 0
                rem = (total - done) / speed if speed > 0 else 0
                success_so_far = sum(1 for v in titles_map.values() if v)
                print(f"[API进度] {done}/{total} ({speed:.1f}/s, "
                      f"成功={success_so_far}, 剩余约{rem:.0f}秒)")

    t_end = time.time()
    success = sum(1 for v in titles_map.values() if v)
    avg = sum(len(v) for v in titles_map.values()) / total if total > 0 else 0
    print(f"[API完成] 耗时: {t_end-t0:.1f}s, 成功: {success}/{total} ({success/total*100:.1f}%), 平均标题: {avg:.1f}")
    return titles_map


def get_session() -> requests.Session:
    """
    获取线程内复用的 Session（每个线程一个），带连接池 + 轻量重试。
    注意：这里的重试只针对部分网络错误/5xx，不会跟随重定向（我们禁重定向）。
    """
    s = getattr(_thread_local, "session", None)
    if s is not None:
        return s

    s = requests.Session()
    s.headers.update(DEFAULT_HEADERS)

    retry = Retry(
        total=1,                 # 轻量重试 1 次，别太高，免得拖慢
        backoff_factor=0.2,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        pool_connections=POOL_CONNECTIONS,
        pool_maxsize=POOL_MAXSIZE,
        max_retries=retry
    )
    s.mount("http://", adapter)
    s.mount("https://", adapter)

    _thread_local.session = s
    return s


def _read_head_bytes(resp: requests.Response, max_bytes: int) -> str:
    """
    流式读取响应前 max_bytes 字节，尽量避免整页下载。
    """
    buf = bytearray()
    for chunk in resp.iter_content(chunk_size=8192):
        if not chunk:
            continue
        buf += chunk
        if len(buf) >= max_bytes:
            break

    # 编码处理：优先 resp.apparent_encoding
    enc = resp.encoding
    if not enc or enc.lower() in ("iso-8859-1",):
        enc = resp.apparent_encoding or "utf-8"

    try:
        return buf.decode(enc, errors="ignore")
    except Exception:
        return buf.decode("utf-8", errors="ignore")


def fetch_video_title(url: str) -> Optional[str]:
    """
    从 URL 抓取页面标题：
    - Session 复用 + 连接池
    - 禁止重定向 allow_redirects=False
    - timeout=(2,5)
    - stream=True 只读前 N KB
    """
    if not url:
        return None

    s = get_session()
    try:
        resp = s.get(
            url,
            timeout=REQ_TIMEOUT,
            allow_redirects=False,   # 禁止重定向（反爬跳转常见）
            stream=True
        )

        # 被重定向（3xx）直接放弃：很多会跳到验证页/中转页
        if 300 <= resp.status_code < 400:
            return None

        if resp.status_code != 200:
            return None

        # 只读取前 N KB
        html = _read_head_bytes(resp, MAX_READ_BYTES)

        # 快速过滤风控/验证
        if any(x in html for x in ["百度安全验证", "安全验证", "验证码", "请完成验证", "访问验证"]):
            return None

        soup = BeautifulSoup(html, "html.parser")

        # 优先 og:title
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            title = og_title.get("content")
        else:
            title = None

        # 其次 <title>
        if not title:
            title_tag = soup.find("title")
            if title_tag:
                title = title_tag.get_text(strip=True)

        # 最后 <h1>
        if not title:
            h1_tag = soup.find("h1")
            if h1_tag:
                title = h1_tag.get_text(strip=True)

        if not title:
            return None

        # 再次过滤验证标题
        invalid_titles = ["百度安全验证", "安全验证", "验证码", "请完成验证", "访问验证"]
        if any(x in title for x in invalid_titles):
            return None

        return title
    except Exception:
        return None
    finally:
        try:
            # 重要：stream=True 时要关闭连接以回收到连接池（否则会耗尽连接）
            if "resp" in locals():
                resp.close()
        except Exception:
            pass


# ============ Selenium 浏览器管理 ============
_selenium_driver = None


def get_selenium_driver():
    global _selenium_driver
    if not SELENIUM_AVAILABLE:
        return None
    if _selenium_driver is not None:
        return _selenium_driver

    try:
        chrome_options = Options()
        chrome_options.add_argument("--headless")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-gpu")
        chrome_options.add_argument("--window-size=1920,1080")
        chrome_options.add_argument(
            "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )

        chrome_options.binary_location = "/usr/bin/chromium-browser"

        if WEBDRIVER_MANAGER_AVAILABLE:
            print("[Selenium] 使用 webdriver-manager 获取 chromedriver...")
            service = Service(ChromeDriverManager(chrome_type=ChromeType.CHROMIUM).install())
            _selenium_driver = webdriver.Chrome(service=service, options=chrome_options)
        else:
            _selenium_driver = webdriver.Chrome(options=chrome_options)

        print("[Selenium] 浏览器启动成功")
        return _selenium_driver
    except Exception as e:
        print(f"[Selenium] 浏览器启动失败: {e}")
        return None


def close_selenium_driver():
    global _selenium_driver
    if _selenium_driver is not None:
        try:
            _selenium_driver.quit()
            print("[Selenium] 浏览器已关闭")
        except Exception:
            pass
        _selenium_driver = None


def fetch_titles_from_mainurl_selenium(main_url: str, max_titles: int = 10, wait_time: int = 3) -> List[str]:
    if not SELENIUM_AVAILABLE or not main_url:
        return []

    driver = get_selenium_driver()
    if driver is None:
        return []

    titles = []
    try:
        driver.get(main_url)
        time.sleep(wait_time)

        selectors = [
            ".list-container .item-title",
            ".article-list .title",
            ".content-list .title-text",
            ".feed-item .title",
            ".article-item .article-title",
            "a[href*='/s?id=']",
            ".list-item .title",
        ]

        for selector in selectors:
            try:
                elements = driver.find_elements(By.CSS_SELECTOR, selector)
                for elem in elements[:max_titles * 2]:
                    text = elem.text.strip()
                    if text and len(text) >= 4:
                        titles.append(text)
                if titles:
                    break
            except Exception:
                continue

        if not titles:
            try:
                elements = driver.find_elements(By.XPATH, "//div[contains(@class,'title') or contains(@class,'Title')]")
                for elem in elements[:max_titles * 2]:
                    text = elem.text.strip()
                    if text and 4 <= len(text) <= 80:
                        titles.append(text)
            except Exception:
                pass

    except Exception as e:
        print(f"[Selenium] 爬取失败 {main_url}: {e}")

    return titles[:max_titles]


# ============ 业务逻辑 ============
def fetch_titles_for_author(author: Dict[str, Any], max_titles: int = 10, use_selenium: bool = False) -> List[str]:
    titles = []

    nid_list = author.get("topNidInfoList", [])
    for nid_info in (nid_list or [])[:max_titles]:
        url = nid_info.get("url", "")
        if url:
            title = fetch_video_title(url)
            if title:
                titles.append(title)

    if use_selenium and len(titles) < max_titles:
        main_url = author.get("mainUrl", "")
        if main_url:
            selenium_titles = fetch_titles_from_mainurl_selenium(main_url, max_titles=max_titles - len(titles))
            titles.extend(selenium_titles)

    return clean_titles(titles, max_keep=max_titles)


def batch_fetch_titles(
    authors: List[Dict[str, Any]],
    max_workers: int = 10,
    max_titles_per_author: int = 12,
    use_selenium: bool = False,
    min_titles_threshold: int = 3
) -> Dict[str, List[str]]:
    """
    批量爬取所有作者的标题
    
    混合模式（use_selenium=True）：
    1. 先用 requests 并发爬取 topNidInfoList（快）
    2. 只对标题数量 < min_titles_threshold 的作者，用 Selenium 补充
    """
    titles_map: Dict[str, List[str]] = {}
    total = len(authors)
    t0 = time.time()

    # 阶段1: requests 并发爬取（无论哪种模式都先执行）
    print(f"[阶段1] requests 并发爬取 topNidInfoList ({total} 个作者), workers={max_workers}")

    def fetch_one_requests(author):
        """仅用 requests 爬取 topNidInfoList"""
        bid = author.get("bid", "")
        titles = []
        nid_list = author.get("topNidInfoList", [])
        for nid_info in (nid_list or [])[:max_titles_per_author]:
            url = nid_info.get("url", "")
            if url:
                title = fetch_video_title(url)
                if title:
                    titles.append(title)
        return bid, clean_titles(titles, max_keep=max_titles_per_author), author

    need_selenium = []  # 需要 Selenium 补充的作者
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_one_requests, a): a for a in authors}
        done = 0
        
        for fut in as_completed(futures):
            bid, titles, author = fut.result()
            titles_map[bid] = titles
            done += 1
            
            # 记录需要补充的作者（标题太少且有 mainUrl）
            if use_selenium and len(titles) < min_titles_threshold and author.get("mainUrl"):
                need_selenium.append((bid, author, titles))
            
            if done % 100 == 0:
                elapsed = time.time() - t0
                speed = done / elapsed if elapsed > 0 else 0
                rem = (total - done) / speed if speed > 0 else 0
                print(f"[阶段1进度] {done}/{total} ({speed:.1f}/s, 剩余约{rem:.0f}秒)")

    t1 = time.time()
    success1 = sum(1 for v in titles_map.values() if v)
    print(f"[阶段1完成] 耗时: {t1-t0:.1f}s, 成功获取标题: {success1}/{total}")

    # 阶段2: Selenium 补充（仅对标题不够的作者，数量大大减少）
    if use_selenium and need_selenium and SELENIUM_AVAILABLE:
        print(f"\n[阶段2] Selenium 补充爬取 ({len(need_selenium)} 个标题不足的作者)...")
        t2 = time.time()
        
        for i, (bid, author, existing_titles) in enumerate(need_selenium):
            main_url = author.get("mainUrl", "")
            if main_url:
                try:
                    new_titles = fetch_titles_from_mainurl_selenium(
                        main_url, 
                        max_titles=max_titles_per_author - len(existing_titles),
                        wait_time=2  # 缩短等待时间
                    )
                    combined = existing_titles + new_titles
                    titles_map[bid] = clean_titles(combined, max_keep=max_titles_per_author)
                except Exception:
                    pass
            
            if (i + 1) % 10 == 0:
                elapsed = time.time() - t2
                speed = (i + 1) / elapsed if elapsed > 0 else 0
                rem = (len(need_selenium) - i - 1) / speed if speed > 0 else 0
                print(f"[阶段2进度] {i + 1}/{len(need_selenium)} ({speed:.2f}/s, 剩余约{rem:.0f}秒)")
        
        close_selenium_driver()
        t3 = time.time()
        print(f"[阶段2完成] 耗时: {t3-t2:.1f}s")

    # 统计
    t_end = time.time()
    success = sum(1 for v in titles_map.values() if v)
    print(f"\n[爬取完成] 总耗时: {t_end-t0:.1f}s, 成功获取标题: {success}/{total}")
    return titles_map


# ============ I/O ============
def load_bjh_data(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_titles_cache(titles_map: Dict[str, List[str]], output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        for bid, titles in titles_map.items():
            record = {"bid": bid, "titles": titles}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[保存] 标题缓存已保存到: {output_path} (JSONL格式，共 {len(titles_map)} 条)")


# ============ 主流程 ============
def main():
    parser = argparse.ArgumentParser(description="百家号作者标题爬取工具（加速版）")
    parser.add_argument("--input", type=str, default="bjh_infos.json", help="输入文件（作者数据，bjh_infos.json格式）")
    parser.add_argument("--output", type=str, default="bjh_titles_cache.json", help="输出文件（标题缓存）")
    parser.add_argument("--workers", type=int, default=20, help="爬虫并发数")
    parser.add_argument("--max-titles", type=int, default=12, help="每个作者最多爬取的标题数")
    parser.add_argument("--limit", type=int, default=0, help="限制处理数量，0=全部")
    parser.add_argument("--start", type=int, default=0, help="起始位置")
    parser.add_argument("--use-selenium", action="store_true", help="使用 Selenium 从 mainUrl 补充爬取（较慢）")
    parser.add_argument("--bjh-dir", type=str, default="", help="bjh/ 目录路径，从JSON文件提取uk通过API爬取标题（与--input互斥）")
    args = parser.parse_args()

    # ---- 模式选择 ----
    if args.bjh_dir:
        # 模式B: 从 bjh/ 目录读取，通过 mbd.baidu.com API 爬取
        print(f"[模式] bjh 目录 API 爬取: {args.bjh_dir}")
        authors = parse_bjh_dir(args.bjh_dir)
        print(f"解析到 {len(authors)} 个有效作者（含 uk）")

        if args.limit > 0:
            authors = authors[args.start:args.start + args.limit]
        elif args.start > 0:
            authors = authors[args.start:]

        print(f"待处理记录数: {len(authors)}")

        titles_map = batch_fetch_titles_api(
            authors,
            max_workers=args.workers,
            max_titles_per_author=args.max_titles,
        )
    else:
        # 模式A: 原有逻辑，从 bjh_infos.json 读取 topNidInfoList
        print(f"[模式] topNidInfoList 爬取: {args.input}")
        data = load_bjh_data(args.input)

        if args.limit > 0:
            data = data[args.start:args.start + args.limit]
        elif args.start > 0:
            data = data[args.start:]

        print(f"待处理记录数: {len(data)}")

        titles_map = batch_fetch_titles(
            data,
            max_workers=args.workers,
            max_titles_per_author=args.max_titles,
            use_selenium=args.use_selenium
        )

    save_titles_cache(titles_map, args.output)

    total = len(titles_map)
    success = sum(1 for v in titles_map.values() if v)
    avg_titles = sum(len(v) for v in titles_map.values()) / total if total > 0 else 0
    print(f"\n========== 爬取统计 ==========")
    print(f"总作者数: {total}")
    print(f"成功获取标题的作者: {success} ({(success/total*100 if total else 0):.1f}%)")
    print(f"平均每作者标题数: {avg_titles:.1f}")


if __name__ == "__main__":
    main()