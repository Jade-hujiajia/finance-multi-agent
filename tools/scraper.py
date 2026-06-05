"""Web scraper for financial data — direct HTTP requests, no third-party API needed.

Data sources:
- Sina Finance (新浪财经): Primary — real-time quotes (plain HTTP, highly reliable)
- East Money (东方财富): Fallback — indices, K-line, news (JSON API)
"""

import json
import re
import time
from datetime import datetime
from typing import Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def _build_session() -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(max_retries=Retry(total=1, backoff_factor=0.3))
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    })
    return s


_session = _build_session()


# ── Sina code helpers ──────────────────────────────────────────────────

def _to_sina_code(code: str, market: str) -> str:
    m = market.upper()
    if m == "SH":
        return f"sh{code}"
    elif m == "BJ":
        return f"bj{code}"
    return f"sz{code}"


def _parse_sina_market(code: str) -> str:
    """Guess market from code prefix."""
    if code.startswith("6"):
        return "SH"
    if code.startswith(("0", "3")):
        return "SZ"
    if code.startswith(("8", "4")):
        return "BJ"
    return "SZ"


# ── Sina Finance: Real-time quotes ──────────────────────────────────
#
# Sina returns JS-variable style plain text:
#   var hq_str_sz000001="name,open,pre_close,price,high,low,..."
#
# Field mapping (key indices from Sina's comma-separated string):
#   0:name  1:open  2:pre_close  3:price  4:high  5:low
#   6:bid   7:ask   8:volume(手)  9:amount(万)
#   10:buy1_vol 11:buy1  12:buy2_vol 13:buy2  ... 20:sell1_vol  21:sell1 ...
#   30:date  31:time  32:status

SINA_FIELDS_QUOTE = {
    "name": 0, "open": 1, "pre_close": 2, "price": 3,
    "high": 4, "low": 5, "volume": 8, "amount": 9,
}


def _parse_sina_quote(text: str) -> Optional[dict]:
    """Parse a single Sina quote line into a dict."""
    m = re.search(r'hq_str_\w+="([^"]*)"', text)
    if not m:
        return None
    parts = m.group(1).split(",")
    if len(parts) < 10:
        return None

    def _f(i):
        try:
            return float(parts[i])
        except (ValueError, IndexError):
            return 0.0

    price = _f(3)
    pre_close = _f(2)
    change_pct = round((price - pre_close) / pre_close * 100, 2) if pre_close else 0

    name = parts[0].replace(" ", "")  # Remove GBK encoding artifacts
    return {
        "name": name,
        "price": price,
        "change_pct": change_pct,
        "open": _f(1),
        "pre_close": pre_close,
        "high": _f(4),
        "low": _f(5),
        "volume": _f(8) * 100,  # convert 手 → 股 for consistency
        "amount": _f(9) * 10000,
    }


def fetch_realtime_quote(codes: list[dict]) -> dict:
    """Batch-fetch real-time quotes from Sina Finance.

    Args:
        codes: [{"code": "000001", "market": "SZ"}, ...]
    Returns:
        {code: {name, price, change_pct, open, high, low, volume, ...}, ...}
    """
    if not codes:
        return {}

    sina_codes = [_to_sina_code(c["code"], c.get("market", "SZ")) for c in codes]
    url = f"https://hq.sinajs.cn/list={','.join(sina_codes)}"

    try:
        resp = _session.get(
            url,
            headers={"Referer": "https://finance.sina.com.cn/"},
            timeout=8,
        )
        resp.encoding = "gbk"
    except Exception:
        return {}

    results = {}
    lines = resp.text.strip().split("\n")
    for line in lines:
        if not line or "=" not in line:
            continue
        parsed = _parse_sina_quote(line)
        if not parsed:
            continue
        # Extract code from var name: var hq_str_sz000001=...
        code_match = re.search(r"hq_str_(?:sh|sz|bj)?(\d{6})", line)
        if code_match:
            code = code_match.group(1)
            parsed["code"] = code
            results[code] = parsed

    return results


# ── Batch quote with market-mapped keys ─────────────────────────────────

def fetch_quotes_by_symbols(symbols: list[str]) -> dict:
    """Fetch quotes for akshare-style symbols ['sz000001', 'sh600519'].

    Returns: {symbol: {name, price, ...}, ...}
    """
    codes = []
    for sym in symbols:
        if sym.startswith("sh"):
            codes.append({"code": sym[2:], "market": "SH"})
        elif sym.startswith("sz"):
            codes.append({"code": sym[2:], "market": "SZ"})
        elif sym.startswith("bj"):
            codes.append({"code": sym[2:], "market": "BJ"})
        else:
            codes.append({"code": sym, "market": _parse_sina_market(sym)})

    raw = fetch_realtime_quote(codes)

    # Map back to input symbol keys
    mapped = {}
    for c in codes:
        market = c["market"]
        prefix = {"SH": "sh", "BJ": "bj"}.get(market, "sz")
        sym = f"{prefix}{c['code']}"
        if c["code"] in raw:
            mapped[sym] = raw[c["code"]]
    return mapped


# ── Historical K-line (East Money, with Sina fallback stub) ────────────

def _to_eastmoney_secid(code: str, market: str) -> str:
    m = market.upper()
    return f"1.{code}" if m == "SH" else f"0.{code}"


def fetch_history(code: str, market: str = "SZ", days: int = 60) -> Optional[pd.DataFrame]:
    """Fetch daily K-line from East Money."""
    secid = _to_eastmoney_secid(code, market)

    params = {
        "secid": secid,
        "ut": "fa5fd1943c7b386f172d6893d3bf54d6",
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": 101,
        "fqt": 1,
        "end": "20500101",
        "lmt": days + 20,
    }

    try:
        resp = _session.get(
            "https://push2his.eastmoney.com/api/qt/stock/kline/get",
            params=params,
            timeout=10,
        )
        data = resp.json()
    except Exception:
        return None

    if not data.get("data") or not data["data"].get("klines"):
        return None

    rows = []
    for line in data["data"]["klines"]:
        parts = line.split(",")
        rows.append({
            "日期": pd.to_datetime(parts[0]),
            "开盘": float(parts[1]),
            "收盘": float(parts[2]),
            "最高": float(parts[3]),
            "最低": float(parts[4]),
            "成交量": float(parts[5]),
            "成交额": float(parts[6]),
            "振幅": float(parts[7]) if len(parts) > 7 else 0,
            "涨跌幅": float(parts[8]) if len(parts) > 8 else 0,
            "涨跌额": float(parts[9]) if len(parts) > 9 else 0,
            "换手率": float(parts[10]) if len(parts) > 10 else 0,
        })

    df = pd.DataFrame(rows)
    return df.tail(days) if len(df) > days else df


# ── Market indices (East Money) ────────────────────────────────────────

def fetch_indices() -> dict:
    """Fetch major market indices."""
    index_map = [
        ("1.000001", "上证指数"),
        ("0.399001", "深证成指"),
        ("0.399006", "创业板指"),
        ("1.000688", "科创50"),
    ]

    secids = ",".join(c[0] for c in index_map)
    name_map = dict(index_map)

    params = {
        "fltt": 2,
        "fields": "f2,f3,f12,f14",
        "secids": secids,
        "_": int(time.time() * 1000),
    }

    try:
        resp = _session.get(
            "https://push2.eastmoney.com/api/qt/ulist.np/get",
            params=params,
            timeout=10,
        )
        text = resp.text
        json_str = re.sub(r"^jQuery\d*\(|\)$", "", text)
        data = json.loads(json_str)
    except Exception:
        return {}

    results = {}
    if data.get("data") and data["data"].get("diff"):
        for item in data["data"]["diff"]:
            code = item.get("f12", "")
            name = name_map.get(code, item.get("f14", code))
            results[name] = {
                "code": name,
                "price": item.get("f2"),
                "change_pct": item.get("f3"),
            }
    return results


# ── News (East Money) ──────────────────────────────────────────────────

def fetch_news(code: str, limit: int = 5) -> list[dict]:
    """Fetch recent stock news from East Money."""
    market = "SH" if code.startswith("6") else "SZ"
    secid = _to_eastmoney_secid(code, market)

    params = {
        "secid": secid,
        "page": 1,
        "size": limit,
        "ut": "fa5fd1943c7b386f172d6893db3d54d6",
    }

    try:
        resp = _session.get(
            "https://push2.eastmoney.com/api/qt/stock/news/get",
            params=params,
            timeout=10,
        )
        data = resp.json()
    except Exception:
        return []

    news_list = []
    if data.get("data") and data["data"].get("list"):
        for item in data["data"]["list"]:
            news_list.append({
                "title": item.get("title", ""),
                "date": item.get("showTime", ""),
                "source": item.get("source", ""),
                "url": item.get("url", ""),
                "sentiment": "neutral",
            })
    return news_list


# ── Unified interface ──────────────────────────────────────────────────

from interfaces import DataProvider


class ScraperAPI(DataProvider):
    """Unified scraper interface compatible with existing agent expectations."""

    @property
    def name(self) -> str:
        return "scraper"

    @staticmethod
    def get_realtime_quote(symbols: list[str]) -> dict:
        return fetch_quotes_by_symbols(symbols)

    @staticmethod
    def get_history(code: str, period: str = "daily", days: int = 60) -> Optional[pd.DataFrame]:
        market = "SH" if code.startswith("6") else ("BJ" if code.startswith(("8", "4")) else "SZ")
        return fetch_history(code, market, days)

    @staticmethod
    def get_market_index() -> dict:
        return fetch_indices()

    @staticmethod
    def fetch_news(code: str, limit: int = 5) -> list[dict]:
        return fetch_news(code, limit)


scraper = ScraperAPI()
