"""Technical indicator calculations."""

import numpy as np
import pandas as pd


class TechnicalIndicators:
    """Computes common technical indicators for stock analysis."""

    @staticmethod
    def moving_average(close: pd.Series, window: int = 20) -> pd.Series:
        return close.rolling(window=window).mean()

    @staticmethod
    def exponential_ma(close: pd.Series, window: int = 12) -> pd.Series:
        return close.ewm(span=window, adjust=False).mean()

    @staticmethod
    def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=signal, adjust=False).mean()
        bar = 2 * (dif - dea)
        return {"dif": dif, "dea": dea, "bar": bar}

    @staticmethod
    def rsi(close: pd.Series, window: int = 14) -> pd.Series:
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def bollinger_bands(close: pd.Series, window: int = 20, num_std: float = 2.0) -> dict:
        ma = close.rolling(window=window).mean()
        std = close.rolling(window=window).std()
        return {
            "middle": ma,
            "upper": ma + num_std * std,
            "lower": ma - num_std * std,
        }

    @staticmethod
    def kdj(high: pd.Series, low: pd.Series, close: pd.Series,
            n: int = 9, m1: int = 3, m2: int = 3) -> dict:
        lowest_low = low.rolling(window=n).min()
        highest_high = high.rolling(window=n).max()
        rsv = (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan) * 100
        k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
        d = k.ewm(alpha=1 / m2, adjust=False).mean()
        j = 3 * k - 2 * d
        return {"k": k, "d": d, "j": j}

    @staticmethod
    def compute_all(df: pd.DataFrame) -> dict:
        """Compute a full suite of indicators from an OHLC DataFrame."""
        close = df["收盘"].astype(float)
        high = df["最高"].astype(float)
        low = df["最低"].astype(float)

        ma5 = TechnicalIndicators.moving_average(close, 5)
        ma10 = TechnicalIndicators.moving_average(close, 10)
        ma20 = TechnicalIndicators.moving_average(close, 20)
        ma60 = TechnicalIndicators.moving_average(close, 60)

        macd_result = TechnicalIndicators.macd(close)
        rsi_val = TechnicalIndicators.rsi(close)
        boll = TechnicalIndicators.bollinger_bands(close)
        kdj_result = TechnicalIndicators.kdj(high, low, close)

        last_close = close.iloc[-1]

        def last_val(s):
            vals = s.dropna()
            return float(vals.iloc[-1]) if len(vals) > 0 else None

        def trend(ma_short, ma_long):
            s = last_val(ma_short)
            l = last_val(ma_long)
            if s is None or l is None:
                return "数据不足"
            return "上升趋势" if s > l else "下降趋势"

        rsi_last = last_val(rsi_val)
        rsi_signal = "超买" if rsi_last and rsi_last > 70 else ("超卖" if rsi_last and rsi_last < 30 else "中性")

        price_vs_ma20 = "上方" if last_close > (last_val(ma20) or last_close) else "下方"

        return {
            "latest_price": last_close,
            "ma5": last_val(ma5),
            "ma10": last_val(ma10),
            "ma20": last_val(ma20),
            "ma60": last_val(ma60),
            "trend_5_20": trend(ma5, ma20),
            "trend_20_60": trend(ma20, ma60),
            "macd_dif": last_val(macd_result["dif"]),
            "macd_dea": last_val(macd_result["dea"]),
            "macd_bar": last_val(macd_result["bar"]),
            "rsi": rsi_last,
            "rsi_signal": rsi_signal,
            "boll_upper": last_val(boll["upper"]),
            "boll_middle": last_val(boll["middle"]),
            "boll_lower": last_val(boll["lower"]),
            "boll_position": price_vs_ma20,
            "kdj_k": last_val(kdj_result["k"]),
            "kdj_d": last_val(kdj_result["d"]),
            "kdj_j": last_val(kdj_result["j"]),
        }


indicators = TechnicalIndicators()
