"""Market data fetching via akshare."""

from typing import Optional
import pandas as pd
from config import config
from interfaces import DataProvider


class MarketDataFetcher(DataProvider):
    """Fetches real-time and historical market data for Chinese stocks."""

    @property
    def name(self) -> str:
        return "akshare"

    @staticmethod
    def get_realtime_quote(symbols: list[str]) -> dict:
        """Fetch real-time quotes for given akshare symbols (e.g. ['sz000001', 'sh600519'])."""
        results = {}
        try:
            import akshare as ak

            if not symbols:
                return results

            # Map akshare symbol back to our stock code
            code_map = {}
            for sym in symbols:
                if sym.startswith("sh"):
                    code_map[sym[2:]] = sym
                elif sym.startswith("sz"):
                    code_map[sym[2:]] = sym
                elif sym.startswith("bj"):
                    code_map[sym[2:]] = sym
                else:
                    code_map[sym] = sym

            codes_for_ak = list(code_map.keys())

            # Fetch spot data from akshare
            try:
                df = ak.stock_zh_a_spot_em()
                if df is not None and not df.empty:
                    for code in codes_for_ak:
                        row = df[df["代码"] == code]
                        if not row.empty:
                            r = row.iloc[0]
                            results[code_map[code]] = {
                                "code": code,
                                "name": r.get("名称", ""),
                                "price": float(r.get("最新价", 0)),
                                "change_pct": float(r.get("涨跌幅", 0)),
                                "volume": float(r.get("成交量", 0)),
                                "high": float(r.get("最高", 0)),
                                "low": float(r.get("最低", 0)),
                                "open": float(r.get("今开", 0)),
                                "pre_close": float(r.get("昨收", 0)),
                                "pe": float(r.get("市盈率-动态", 0)) if r.get("市盈率-动态") else None,
                                "pb": float(r.get("市净率", 0)) if r.get("市净率") else None,
                                "market_cap": float(r.get("总市值", 0)) if r.get("总市值") else None,
                            }
            except Exception:
                pass
        except ImportError:
            pass
        return results

    @staticmethod
    def get_history(symbol: str, period: str = "daily", days: int = 60) -> Optional[pd.DataFrame]:
        """Fetch historical daily data for a single stock code (6-digit code)."""
        try:
            import akshare as ak

            start_date = pd.Timestamp.now() - pd.Timedelta(days=days * 2)
            start_str = start_date.strftime("%Y%m%d")
            end_str = pd.Timestamp.now().strftime("%Y%m%d")

            df = ak.stock_zh_a_hist(
                symbol=symbol, period=period,
                start_date=start_str, end_date=end_str, adjust="qfq"
            )
            if df is not None and not df.empty:
                df = df.tail(days)
                return df
        except Exception:
            pass
        return None

    @staticmethod
    def get_market_index() -> dict:
        """Fetch major market indices (SSE, SZSE, ChiNext, SSE STAR)."""
        indices = {}
        try:
            import akshare as ak

            index_map = {
                "sh000001": "上证指数",
                "sz399001": "深证成指",
                "sz399006": "创业板指",
                "sh000688": "科创50",
            }
            df = ak.stock_zh_index_spot_em()
            if df is not None and not df.empty:
                for code, name in index_map.items():
                    row = df[df["代码"] == code]
                    if not row.empty:
                        r = row.iloc[0]
                        indices[name] = {
                            "code": code,
                            "price": float(r.get("最新价", 0)),
                            "change_pct": float(r.get("涨跌幅", 0)),
                            "volume": float(r.get("成交量", 0)),
                        }
        except Exception:
            pass
        return indices


market_data = MarketDataFetcher()
