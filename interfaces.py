"""Abstract interfaces for data providers, agents, and storage.

All data sources implement DataProvider. All agents implement Agent.
The DataProviderChain manages the 4-tier fallback priority.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Callable
import pandas as pd
from state import AgentState


# ── Data Provider Interface ────────────────────────────────────────────

class DataProvider(ABC):
    """Abstract base for all data sources.

    Each concrete provider (search_api, akshare, scraper, local_data)
    implements these three methods. Unsupported methods return empty results.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name, e.g. 'search_api', 'akshare', 'scraper', 'local_data'."""
        ...

    def get_realtime_quote(self, codes: list) -> dict:
        """Fetch real-time quotes. codes format depends on provider.

        Returns: {symbol/ code: {name, price, change_pct, ...}, ...}
        """
        return {}

    def get_history(self, code: str, days: int = 60) -> Optional[pd.DataFrame]:
        """Fetch historical OHLC data for a single stock.

        Returns DataFrame with columns 日期/ 开盘/ 收盘/ 最高/ 最低/ 成交量.
        """
        return None

    def get_market_index(self) -> dict:
        """Fetch market indices.

        Returns: {index_name: {price, change_pct}, ...}
        """
        return {}

    def fetch_news(self, code: str, limit: int = 5) -> list[dict]:
        """Fetch recent news for a stock.

        Returns: [{title, date, source, sentiment}, ...]
        """
        return []

    def get_fundamentals(self, code: str) -> Optional[dict]:
        """Fetch fundamental data (PE, PB, ROE, sector, etc)."""
        return None

    def search_stock_quote(self, code: str, name: str) -> Optional[dict]:
        """Search for a stock's latest quote info (search_api only)."""

        return None

    def search_news(self, code: str, name: str, limit: int = 5) -> list[dict]:
        """Search for news about a stock (search_api only)."""
        return []

    def search_market_overview(self) -> Optional[dict]:
        """Search for market overview (search_api only)."""
        return None


@dataclass
class DataFetchResult:
    """Result of a data fetch operation, tracking which provider succeeded."""
    data: dict = field(default_factory=dict)
    provider: str = ""
    success: bool = False


# ── Data Provider Chain ────────────────────────────────────────────────

class DataProviderChain(DataProvider):
    """Chains multiple DataProviders in priority order.

    Each method tries providers in order and returns the first successful result.
    Also tracks which provider was used.
    """

    def __init__(self, providers: list[DataProvider]):
        self._providers = providers

    @property
    def name(self) -> str:
        return "chain"

    def add(self, provider: DataProvider):
        self._providers.append(provider)

    def _log_result(self, method: str, result: DataFetchResult):
        from logger import get_logger
        get_logger("DataChain").debug("%s → provider=%s success=%s items=%d",
                                      method, result.provider, result.success, len(result.data))

    # ── Overrides ──────────────────────────────────────────────────────

    def get_realtime_quote(self, codes: list) -> DataFetchResult:
        for p in self._providers:
            try:
                result = p.get_realtime_quote(codes)
                if result:
                    return DataFetchResult(data=result, provider=p.name, success=True)
            except Exception:
                continue
        return DataFetchResult(data={}, provider="none", success=False)

    def get_history(self, code: str, days: int = 60) -> Optional[pd.DataFrame]:
        for p in self._providers:
            try:
                result = p.get_history(code, days)
                if result is not None and len(result) >= 20:
                    return result
            except Exception:
                continue
        return None

    def get_market_index(self) -> DataFetchResult:
        for p in self._providers:
            try:
                result = p.get_market_index()
                if result:
                    return DataFetchResult(data=result, provider=p.name, success=True)
            except Exception:
                continue
        return DataFetchResult(data={}, provider="none", success=False)

    def fetch_news(self, code: str, limit: int = 5) -> DataFetchResult:
        for p in self._providers:
            try:
                result = p.fetch_news(code, limit)
                if result:
                    return DataFetchResult(data=result, provider=p.name, success=True)
            except Exception:
                continue
        return DataFetchResult(data=[], provider="none", success=False)

    def get_fundamentals(self, code: str) -> Optional[dict]:
        for p in self._providers:
            try:
                result = p.get_fundamentals(code)
                if result:
                    return result
            except Exception:
                continue
        return None

    def search_stock_quote(self, code: str, name: str) -> Optional[dict]:
        for p in self._providers:
            try:
                result = p.search_stock_quote(code, name)
                if result and result.get("price"):
                    return result
            except Exception:
                continue
        return None

    def search_news(self, code: str, name: str, limit: int = 5) -> list[dict]:
        for p in self._providers:
            try:
                result = p.search_news(code, name, limit)
                if result:
                    return result
            except Exception:
                continue
        return []

    def search_market_overview(self) -> Optional[dict]:
        for p in self._providers:
            try:
                result = p.search_market_overview()
                if result and result.get("indices"):
                    return result
            except Exception:
                continue
        return None


# ── Agent Interface ────────────────────────────────────────────────────

class Agent(ABC):
    """Abstract base for all workflow agents."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Agent identifier: task_decomposer, info_retriever, etc."""
        ...

    @abstractmethod
    async def __call__(self, state: AgentState) -> AgentState:
        """Execute the agent's logic and return updated state (called as async function)."""
        ...

    async def execute(self, state: AgentState) -> AgentState:
        """Convenience wrapper around __call__."""
        return await self(state)


# ── Storage Interface ──────────────────────────────────────────────────

class StorageBackend(ABC):
    """Abstract storage for conversations and market data."""

    @abstractmethod
    def save_message(self, session_id: str, role: str, content: str, data_source: str = ""):
        ...

    @abstractmethod
    def get_session(self, session_id: str) -> list[dict]:
        ...

    @abstractmethod
    def list_sessions(self, limit: int = 20) -> list[dict]:
        ...

    @abstractmethod
    def save_quotes(self, quotes: dict, data_source: str):
        ...

    @abstractmethod
    def save_indices(self, indices: dict, data_source: str):
        ...

    @abstractmethod
    def get_stats(self) -> dict:
        ...
