"""Data Analysis Agent — computes technical indicators and performs analysis."""

from functools import cached_property
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from state import AgentState, AnalysisResult
from tools.indicators import indicators
from config import config
from interfaces import Agent

SYSTEM_PROMPT = """你是一个专业的股票技术分析专家。你会获得每只股票的技术指标数据，你需要基于这些数据给出专业分析。

分析维度：
1. 趋势判断：根据均线系统（MA5/MA10/MA20/MA60）判断短期、中期趋势
2. MACD信号：金叉/死叉、多空力量对比
3. RSI状态：超买（>70）、超卖（<30）、中性
4. 布林带位置：价格在布林带中的位置
5. KDJ信号：超买超卖判断
6. 综合风险评级：低/中/高

请用中文清晰、简洁地分析每只股票的技术面情况。"""


class DataAnalyzerAgent(Agent):
    """Computes technical indicators and performs multi-dimensional analysis."""

    @property
    def name(self) -> str:
        return "data_analyzer"

    @cached_property
    def llm(self):
        return ChatOpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            model=config.LLM_MODEL,
            temperature=0.1,
        )

    async def __call__(self, state: AgentState) -> AgentState:
        sp = state.get("stock_pool", [])
        quotes = state.get("market_data", {})

        indicator_results = {}

        for s in sp:
            code = s["code"]
            market = s.get("market", "SZ").lower()
            prefix = "sh" if market == "sh" else ("bj" if market == "bj" else "sz")
            symbol = f"{prefix}{code}"

            from tools import data_chain
            # 4-tier history via DataProviderChain
            hist = data_chain.get_history(code, days=60)
            if hist is not None and len(hist) >= 20:
                try:
                    ind = indicators.compute_all(hist)
                    indicator_results[symbol] = ind
                except Exception:
                    indicator_results[symbol] = None
            else:
                indicator_results[symbol] = None

        analysis_text = []
        for sym, ind in indicator_results.items():
            stock_name = ""
            for s in sp:
                m = s.get("market", "SZ").lower()
                p = "sh" if m == "sh" else ("bj" if m == "bj" else "sz")
                if f"{p}{s['code']}" == sym:
                    stock_name = s["name"]
                    break

            quote = quotes.get(sym, {})
            price_change = quote.get("change_pct", 0)

            if ind is not None:
                analysis_text.append(f"""
【{stock_name}({sym})】最新价: {ind.get('latest_price', 'N/A')} | 涨跌幅: {price_change}%
均线系统: MA5={ind.get('ma5', 'N/A')}, MA10={ind.get('ma10', 'N/A')}, MA20={ind.get('ma20', 'N/A')}, MA60={ind.get('ma60', 'N/A')}
趋势(5/20日): {ind.get('trend_5_20', 'N/A')} | 趋势(20/60日): {ind.get('trend_20_60', 'N/A')}
MACD: DIF={ind.get('macd_dif', 'N/A')}, DEA={ind.get('macd_dea', 'N/A')}, BAR={ind.get('macd_bar', 'N/A')}
RSI(14): {ind.get('rsi', 'N/A')} ({ind.get('rsi_signal', 'N/A')})
布林带: 上={ind.get('boll_upper', 'N/A')}, 中={ind.get('boll_middle', 'N/A')}, 下={ind.get('boll_lower', 'N/A')}
价格位于布林带{ind.get('boll_position', 'N/A')}
KDJ: K={ind.get('kdj_k', 'N/A')}, D={ind.get('kdj_d', 'N/A')}, J={ind.get('kdj_j', 'N/A')}
""")
            else:
                analysis_text.append(f"【{stock_name}({sym})】数据不足，暂无法进行技术分析。")

        user_msg = f"请对以下股票的技术指标进行综合分析：\n" + "\n".join(analysis_text)

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ])
            analysis_result = response.content.strip()
        except Exception:
            analysis_result = "技术分析暂时无法完成，请稍后重试。"

        scores = {}
        for sym, ind in indicator_results.items():
            if ind is None:
                scores[sym] = 50
                continue
            score = 50
            if ind.get("trend_5_20") == "上升趋势":
                score += 10
            if ind.get("trend_20_60") == "上升趋势":
                score += 10
            macd_bar = ind.get("macd_bar") or 0
            if macd_bar > 0:
                score += 10
            rsi_val = ind.get("rsi") or 50
            if 30 < rsi_val < 70:
                score += 5
            elif rsi_val >= 70:
                score -= 10
            else:
                score += 10
            scores[sym] = min(100, max(0, score))

        analysis: AnalysisResult = {
            "trend_analysis": analysis_result,
            "technical_indicators": indicator_results,
            "risk_assessment": "中等风险",
            "sector_analysis": analysis_result,
            "recommendation_score": sum(scores.values()) / len(scores) if scores else 50,
        }

        updated_tasks = []
        for t in state.get("sub_tasks", []):
            t = dict(t)
            if t["agent"] == "technical":
                t["status"] = "completed"
                t["result"] = analysis_result
            updated_tasks.append(t)

        return AgentState(
            analysis=analysis,
            sub_tasks=updated_tasks,
            current_step="data_analyzer",
        )


data_analyzer = DataAnalyzerAgent()
