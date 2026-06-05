"""Local data provider — works offline without network APIs.

Supports:
1. Reading pre-saved CSV/JSON stock data files
2. Generating synthetic historical data for testing
3. Managing a local data cache directory
"""

import json
import os
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
from interfaces import DataProvider

DATA_DIR = Path(__file__).parent.parent / "local_data"


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


class LocalStockData(DataProvider):
    """Offline stock data provider.

    Reads from local JSON/CSV files if available,
    otherwise generates realistic synthetic data for testing.
    """

    @property
    def name(self) -> str:
        return "local_data"

    # Approximate real stock profiles for better synthetic generation
    STOCK_PROFILES = {
        "000001": {"name": "平安银行", "base_price": 12.0, "volatility": 0.018, "sector": "银行"},
        "600519": {"name": "贵州茅台", "base_price": 1680.0, "volatility": 0.014, "sector": "白酒"},
        "000858": {"name": "五粮液", "base_price": 145.0, "volatility": 0.017, "sector": "白酒"},
        "300750": {"name": "宁德时代", "base_price": 210.0, "volatility": 0.025, "sector": "新能源"},
        "601318": {"name": "中国平安", "base_price": 48.0, "volatility": 0.015, "sector": "保险"},
        "600036": {"name": "招商银行", "base_price": 42.0, "volatility": 0.016, "sector": "银行"},
        "002594": {"name": "比亚迪", "base_price": 280.0, "volatility": 0.024, "sector": "新能源"},
        "688981": {"name": "中芯国际", "base_price": 55.0, "volatility": 0.028, "sector": "半导体"},
    }

    def __init__(self):
        ensure_data_dir()
        self._seed = int(datetime.now().strftime("%Y%m%d"))

    # ── Real-time quote (synthetic or cached) ──────────────────────────

    def get_realtime_quote(self, codes: list[str]) -> dict:
        """Get real-time quotes from local cache or generate synthetic ones."""
        results = {}

        for code in codes:
            cache_file = DATA_DIR / f"quote_{code}.json"
            if cache_file.exists():
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    ts = datetime.fromisoformat(data.get("timestamp", "2000-01-01"))
                    if datetime.now() - ts < timedelta(hours=1):
                        results[code] = data["quote"]
                        continue
                except (json.JSONDecodeError, KeyError):
                    pass

            # Generate synthetic quote
            profile = self.STOCK_PROFILES.get(code, {"base_price": 30.0, "volatility": 0.02})
            rng = random.Random(f"{self._seed}-{code}")
            base = profile["base_price"]
            vol = profile["volatility"]

            change_pct = rng.gauss(0, 1.5) * vol * 100
            change_pct = max(-10, min(10, change_pct))
            price = base * (1 + change_pct / 100)
            pre_close = base
            daily_range = price * vol * rng.uniform(0.5, 1.5)

            results[code] = {
                "code": code,
                "name": profile.get("name", code),
                "price": round(price, 2),
                "change_pct": round(change_pct, 2),
                "volume": int(rng.uniform(50000, 500000)),
                "high": round(price + daily_range, 2),
                "low": round(price - daily_range, 2),
                "open": round(pre_close * (1 + rng.gauss(0, 0.5) / 100), 2),
                "pre_close": round(pre_close, 2),
                "pe": round(rng.uniform(5, 40), 2),
                "pb": round(rng.uniform(0.8, 8), 2),
                "market_cap": round(price * rng.uniform(100, 5000), 2),
            }

        return results

    def save_quotes(self, quotes: dict):
        """Cache real quotes to local files."""
        ensure_data_dir()
        now = datetime.now().isoformat()
        for code, quote in quotes.items():
            pure_code = code
            for prefix in ("sh", "sz", "bj"):
                if code.startswith(prefix):
                    pure_code = code[len(prefix):]
                    break
            with open(DATA_DIR / f"quote_{pure_code}.json", "w", encoding="utf-8") as f:
                json.dump({"timestamp": now, "quote": quote}, f, ensure_ascii=False, indent=2)

    # ── Historical data (synthetic or cached) ──────────────────────────

    def get_history(self, code: str, days: int = 60) -> pd.DataFrame:
        """Get historical daily data from local cache or generate synthetic."""
        cache_file = DATA_DIR / f"history_{code}.csv"
        if cache_file.exists():
            try:
                df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                if len(df) >= days:
                    return df.tail(days)
            except Exception:
                pass

        # Generate synthetic history
        return self._generate_history(code, days)

    def save_history(self, code: str, df: pd.DataFrame):
        """Cache historical data to local CSV."""
        ensure_data_dir()
        df.to_csv(DATA_DIR / f"history_{code}.csv", encoding="utf-8")

    def _generate_history(self, code: str, days: int) -> pd.DataFrame:
        profile = self.STOCK_PROFILES.get(code, {"base_price": 30.0, "volatility": 0.02})
        base = profile["base_price"]
        vol = profile["volatility"]

        rng = random.Random(f"history-{code}-{self._seed}")
        # Generate extra days to have enough after MA calculations
        extra = max(60, days + 60)

        # Random walk with mean reversion
        returns = []
        price = base
        for _ in range(extra):
            drift = (base - price) / base * 0.01  # Mean reversion
            ret = rng.gauss(drift, vol)
            returns.append(ret)
            price = price * (1 + ret)

        prices = base * np.cumprod(1 + np.array(returns))
        prices = prices[-days:]

        dates = pd.date_range(end=datetime.now(), periods=days, freq="B")

        # Build OHLC
        daily_vol = vol / np.sqrt(252)
        opens = prices * (1 + np.array([rng.gauss(0, daily_vol * 0.3) for _ in range(days)]))
        closes = prices
        highs = np.maximum(opens, closes) * (1 + np.abs([rng.gauss(0, daily_vol) for _ in range(days)]))
        lows = np.minimum(opens, closes) * (1 - np.abs([rng.gauss(0, daily_vol) for _ in range(days)]))
        volumes = np.array([int(rng.uniform(10000, 200000)) for _ in range(days)])

        df = pd.DataFrame(
            {
                "日期": dates,
                "开盘": np.round(opens, 2),
                "收盘": np.round(closes, 2),
                "最高": np.round(highs, 2),
                "最低": np.round(lows, 2),
                "成交量": volumes,
                "成交额": volumes * closes,
                "振幅": np.round((highs - lows) / closes * 100, 2),
                "涨跌幅": np.round(np.append([0], np.diff(closes) / closes[:-1] * 100), 2),
                "涨跌额": np.round(np.append([0], np.diff(closes)), 2),
                "换手率": np.round([rng.uniform(0.5, 5) for _ in range(days)], 2),
            },
            index=dates,
        )
        return df

    # ── Market indices (synthetic) ─────────────────────────────────────

    def get_market_index(self) -> dict:
        """Get major market indices (synthetic for offline use)."""
        indices = {
            "上证指数": 3350 + random.gauss(0, 15),
            "深证成指": 10800 + random.gauss(0, 80),
            "创业板指": 2150 + random.gauss(0, 25),
            "科创50": 980 + random.gauss(0, 15),
        }
        rng = random.Random(f"indices-{self._seed}")
        results = {}
        for name, base in indices.items():
            change = round(rng.gauss(0, 0.6), 2)
            price = round(base, 2)
            results[name] = {
                "code": name,
                "price": price,
                "change_pct": change,
                "volume": int(rng.uniform(100000, 500000)),
            }
        return results

    # ── Company fundamentals (static local data) ───────────────────────

    def get_fundamentals(self, code: str) -> dict:
        """Get company fundamental data from local profile."""
        profile = self.STOCK_PROFILES.get(code, {"name": code, "sector": "其他"})
        rng = random.Random(f"fund-{code}")
        return {
            "code": code,
            "name": profile["name"],
            "sector": profile["sector"],
            "pe": round(rng.uniform(5, 45), 2),
            "pb": round(rng.uniform(0.8, 10), 2),
            "roe": round(rng.uniform(3, 30), 2),
            "debt_ratio": round(rng.uniform(20, 80), 2),
            "revenue_growth": round(rng.uniform(-15, 40), 2),
            "profit_growth": round(rng.uniform(-20, 50), 2),
        }

    # ── News (synthetic headlines) ─────────────────────────────────────

    def get_news(self, code: str, limit: int = 5) -> list[dict]:
        """Get recent news headlines (synthetic for offline use)."""
        profile = self.STOCK_PROFILES.get(code, {"name": code, "sector": "其他"})
        name = profile["name"]
        sector = profile["sector"]

        templates = [
            f"{name}发布最新财报，业绩超市场预期",
            f"{sector}板块集体走强，{name}领涨",
            f"机构调研{name}，关注新业务布局进展",
            f"{name}公告回购计划，彰显发展信心",
            f"{sector}行业政策利好，{name}有望受益",
            f"分析师上调{name}目标价，维持买入评级",
            f"{name}技术突破获市场认可，股价表现活跃",
            f"北向资金持续加仓{name}",
        ]
        rng = random.Random(f"news-{code}-{self._seed}")
        selected = rng.sample(templates, min(limit, len(templates)))
        days_ago = list(range(1, 8))
        rng.shuffle(days_ago)

        news = []
        for i, title in enumerate(selected):
            date = datetime.now() - timedelta(days=days_ago[i % len(days_ago)])
            news.append({
                "title": title,
                "date": date.strftime("%Y-%m-%d"),
                "source": rng.choice(["证券时报", "上海证券报", "中国证券报", "21世纪经济报道"]),
                "sentiment": rng.choice(["positive", "positive", "neutral"]),
            })
        return sorted(news, key=lambda x: x["date"], reverse=True)


local_data = LocalStockData()
