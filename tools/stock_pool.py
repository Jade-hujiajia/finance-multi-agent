"""User custom stock pool management."""

import json
import os
from pathlib import Path
from config import config


class StockPool:
    """Manages user's custom stock watchlist with persistence."""

    def __init__(self, filepath: str = None):
        self.filepath = Path(filepath or config.STOCK_POOL_FILE)
        self._stocks: list[dict] = []
        self._load()

    def _load(self):
        if self.filepath.exists():
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    self._stocks = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._stocks = list(config.DEFAULT_STOCK_POOL)
        else:
            self._stocks = list(config.DEFAULT_STOCK_POOL)
            self._save()

    def _save(self):
        os.makedirs(self.filepath.parent, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self._stocks, f, ensure_ascii=False, indent=2)

    def list_stocks(self) -> list[dict]:
        return self._stocks

    def add_stock(self, code: str, name: str, market: str = "SZ") -> bool:
        market = market.upper()
        if market not in ("SH", "SZ", "BJ"):
            return False
        if any(s["code"] == code for s in self._stocks):
            return False
        self._stocks.append({"code": code, "name": name, "market": market})
        self._save()
        return True

    def remove_stock(self, code: str) -> bool:
        before = len(self._stocks)
        self._stocks = [s for s in self._stocks if s["code"] != code]
        if len(self._stocks) != before:
            self._save()
            return True
        return False

    def get_codes(self) -> list[str]:
        return [s["code"] for s in self._stocks]

    def get_akshare_symbols(self) -> list[str]:
        """Convert stock entries to akshare-compatible symbols."""
        symbols = []
        for s in self._stocks:
            market = s.get("market", "SZ").lower()
            if market == "sh":
                symbols.append(f"sh{s['code']}")
            elif market == "bj":
                symbols.append(f"bj{s['code']}")
            else:
                symbols.append(f"sz{s['code']}")
        return symbols

    def find_by_code(self, code: str) -> dict | None:
        for s in self._stocks:
            if s["code"] == code:
                return s
        return None


stock_pool = StockPool()
