"""Search API data provider — highest-priority tier in the 4-tier chain.

Supports:
- Tavily Search API (https://tavily.com) — free tier available
- SerpAPI (https://serpapi.com)

Falls back gracefully when no API key is configured.
"""

import json
import re
from datetime import datetime
from typing import Optional

import requests

from config import config


_session = requests.Session()
_session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
})


def _has_credentials() -> bool:
    return bool(config.SEARCH_API_KEY)


# ── Tavily Search API ──────────────────────────────────────────────────

TAVILY_URL = "https://api.tavily.com/search"


def _tavily_search(query: str, max_results: int = 5) -> list[dict]:
    """Search via Tavily API."""
    resp = _session.post(
        TAVILY_URL,
        json={
            "api_key": config.SEARCH_API_KEY,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": True,
        },
        timeout=15,
    )
    data = resp.json()
    results = []
    if data.get("answer"):
        results.append({
            "title": "Summary",
            "content": data["answer"],
            "source": "Tavily",
            "date": datetime.now().strftime("%Y-%m-%d"),
        })
    for r in data.get("results", []):
        results.append({
            "title": r.get("title", ""),
            "content": r.get("content", ""),
            "source": "Tavily",
            "url": r.get("url", ""),
            "date": datetime.now().strftime("%Y-%m-%d"),
        })
    return results


# ── SerpAPI ────────────────────────────────────────────────────────────

SERPAPI_URL = "https://serpapi.com/search"


def _serpapi_search(query: str, max_results: int = 5) -> list[dict]:
    """Search via SerpAPI."""
    resp = _session.get(
        SERPAPI_URL,
        params={
            "api_key": config.SEARCH_API_KEY,
            "q": query,
            "engine": "google",
            "num": max_results,
        },
        timeout=15,
    )
    data = resp.json()
    results = []
    for r in data.get("organic_results", [])[:max_results]:
        results.append({
            "title": r.get("title", ""),
            "content": r.get("snippet", ""),
            "source": "SerpAPI",
            "url": r.get("link", ""),
            "date": r.get("date", datetime.now().strftime("%Y-%m-%d")),
        })
    # Also check knowledge graph / answer box for stock data
    kg = data.get("knowledge_graph", {})
    if kg:
        kg_text = f"{kg.get('title', '')}: {kg.get('description', '')} " + \
                  " ".join(f"{k}={v}" for k, v in kg.items()
                           if k in ("price", "market_cap", "pe_ratio"))
        results.insert(0, {
            "title": kg.get("title", "Stock Info"),
            "content": kg_text.strip(),
            "source": "SerpAPI-KG",
            "date": datetime.now().strftime("%Y-%m-%d"),
        })
    return results


# ── Generic search (no API key → returns empty) ────────────────────────

def search(query: str, max_results: int = 5) -> list[dict]:
    """Execute a search via the configured provider. Returns empty list if not configured."""
    if not _has_credentials():
        return []

    provider = config.SEARCH_API_PROVIDER.lower()
    try:
        if provider == "serpapi":
            return _serpapi_search(query, max_results)
        else:
            return _tavily_search(query, max_results)
    except Exception:
        return []


# ── Financial-specific search helpers ──────────────────────────────────

def search_stock_quote(code: str, name: str) -> Optional[dict]:
    """Search for a stock's current quote info."""
    if not _has_credentials():
        return None

    query = f"{name} {code} 股票 最新价格 涨跌幅 A股 today"
    results = search(query, max_results=5)
    if not results:
        return None

    # Try to extract price info from search results
    combined = " ".join(r.get("content", "") for r in results)

    price_match = re.search(r'(\d+\.?\d*)\s*元', combined)
    change_match = re.search(r'[涨跌][幅]?\s*[-+]?\s*(\d+\.?\d*)\s*%', combined)
    pe_match = re.search(r'市盈率[：:\s]*(\d+\.?\d*)', combined)

    return {
        "code": code,
        "name": name,
        "search_summary": results[0]["content"][:200] if results else "",
        "price": float(price_match.group(1)) if price_match else None,
        "change_pct": float(change_match.group(1)) if change_match else None,
        "pe": float(pe_match.group(1)) if pe_match else None,
    }


def search_news(code: str, name: str, limit: int = 5) -> list[dict]:
    """Search for recent news about a stock."""
    if not _has_credentials():
        return []

    query = f"{name} {code} 股票 最新消息 新闻"
    results = search(query, max_results=limit)
    return [
        {
            "title": r["title"],
            "date": r.get("date", datetime.now().strftime("%Y-%m-%d")),
            "source": r["source"],
            "url": r.get("url", ""),
            "content": r.get("content", ""),
            "sentiment": "neutral",
        }
        for r in results
    ]


def search_market_overview() -> Optional[dict]:
    """Search for current market overview."""
    if not _has_credentials():
        return None

    results = search("A股 大盘 上证指数 深证成指 今日行情 涨跌幅", max_results=5)
    if not results:
        return None

    combined = " ".join(r.get("content", "") for r in results)

    sh_match = re.search(r'上证[指数]*[：:\s]*(\d+\.?\d*)', combined)
    sz_match = re.search(r'深证[成指]*[：:\s]*(\d+\.?\d*)', combined)
    chg_match = re.search(r'[涨跌幅][：:\s]*[-+]?\s*(\d+\.?\d*)\s*%', combined)

    indices = {}
    if sh_match:
        indices["上证指数"] = {
            "price": float(sh_match.group(1)),
            "change_pct": float(chg_match.group(1)) if chg_match else 0,
        }
    if sz_match:
        indices["深证成指"] = {
            "price": float(sz_match.group(1)),
            "change_pct": float(chg_match.group(1)) if chg_match else 0,
        }

    return {
        "indices": indices,
        "summary": results[0]["content"][:300] if results else "",
    }


# ── DataProvider-compliant wrapper ─────────────────────────────────────

from interfaces import DataProvider


class SearchApiProvider(DataProvider):
    """Search API as a DataProvider implementation."""

    @property
    def name(self) -> str:
        return "search_api"

    def search_stock_quote(self, code: str, name: str):
        return search_stock_quote(code, name)

    def search_news(self, code: str, name: str, limit: int = 5):
        return search_news(code, name, limit)

    def search_market_overview(self):
        return search_market_overview()

    def get_realtime_quote(self, codes: list):
        # search_api doesn't do batch quotes natively; handled via search_stock_quote in chain
        return {}


search_api_provider = SearchApiProvider()
