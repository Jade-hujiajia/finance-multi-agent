"""Information Retrieval Agent — fetches market data, fundamentals, and news."""

import re
from functools import cached_property
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from state import AgentState, MarketDataItem
from tools.stock_pool import stock_pool
from config import config
from interfaces import Agent

SYSTEM_PROMPT = """你是一个金融数据检索助手。基于获取到的实时行情数据，整理并回答用户的问题。

你有以下数据来源：
1. 股票实时行情（价格、涨跌幅、成交量、PE、PB、市值等）
2. 大盘指数行情

请根据用户的任务需求，对获取到的数据进行清晰的整理和解读。"""


class InfoRetrieverAgent(Agent):
    """Fetches real market data and organizes it for downstream agents."""

    @property
    def name(self) -> str:
        return "info_retriever"

    @cached_property
    def llm(self):
        return ChatOpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            model=config.LLM_MODEL,
            temperature=0,
        )

    async def __call__(self, state: AgentState) -> AgentState:
        from tools import data_chain
        from tools.local_data import local_data

        sp = state.get("stock_pool", []) or stock_pool.list_stocks()
        symbols = stock_pool.get_akshare_symbols()
        codes = [s["code"] for s in sp]

        # ── 4-tier data fetching via DataProviderChain ──

        # 1. Quotes: chain handles search_api → akshare → scraper → local_data
        quote_result = data_chain.get_realtime_quote(symbols)
        quotes = quote_result.data
        data_source = quote_result.provider if quote_result.success else "none"
        if not quotes:
            quotes = local_data.get_realtime_quote(codes)
            data_source = "local_data"

        # 2. Indices: chain
        index_result = data_chain.get_market_index()
        indices = index_result.data if index_result.success else local_data.get_market_index()

        # 3. Fundamentals: local_data only (others don't provide structured fundamentals)
        fundamentals = {}
        for s in sp:
            fund = data_chain.get_fundamentals(s["code"])
            fundamentals[s["code"]] = fund if fund else local_data.get_fundamentals(s["code"])

        # 4. News: chain + RAG hybrid
        news_data = {}
        has_news_task = any(t.get("agent") == "news" for t in state.get("sub_tasks", []))
        if has_news_task:
            from tools.news_rag import news_rag
            user_query = state.get("user_query", "")

            for s in sp:
                code = s["code"]
                name = s["name"]

                # 4a. Fetch live news via existing chain (4-tier fallback)
                news_result = data_chain.fetch_news(code, limit=3)
                articles = news_result.data if news_result.success else []
                if not articles:
                    articles = local_data.get_news(code)

                # 4b. Ingest into RAG (persistent, deduplicated)
                if articles:
                    try:
                        quote = quotes.get(code, {})
                        price_change = float(quote.get("change_pct", 0))
                        vol_ratio = 1.0
                        is_breaking = news_rag.detect_breaking(
                            code, price_change, vol_ratio, articles)
                        news_rag.ingest_batch(code, articles, is_breaking=is_breaking)
                    except Exception:
                        pass

                # 4c. Query RAG for historical semantic matches
                rag_articles = []
                try:
                    rag_results = news_rag.search(
                        query=user_query, codes=[code], top_k=3,
                        time_decay=True, rerank=config.RAG_ENABLE_RERANK,
                    )
                    rag_articles = [r for r in rag_results if r.get("title")]
                except Exception:
                    pass

                # 4d. Merge: deduplicate by normalized title
                def _normalize(title):
                    return re.sub(r"\s+", "", (title or "")).lower()[:80]

                merged = list(articles)
                existing = {_normalize(a.get("title", "")) for a in articles}
                for r in rag_articles:
                    if _normalize(r.get("title", "")) not in existing:
                        r["source"] = r.get("source", "") + " [RAG]"
                        merged.append(r)
                        existing.add(_normalize(r.get("title", "")))

                news_data[code] = merged[:5]

        market_data_dict: dict[str, MarketDataItem] = {}
        for s in sp:
            code = s["code"]
            market = s.get("market", "SZ").lower()
            prefix = "sh" if market == "sh" else ("bj" if market == "bj" else "sz")
            symbol = f"{prefix}{code}"

            if symbol in quotes:
                market_data_dict[symbol] = quotes[symbol]
            elif code in quotes:
                market_data_dict[symbol] = quotes[code]
            else:
                market_data_dict[symbol] = MarketDataItem(
                    code=code,
                    name=s["name"],
                    price=0,
                    change_pct=0,
                    volume=0,
                    high=0,
                    low=0,
                    open=0,
                    pre_close=0,
                )

        data_lines = []
        for sym, item in market_data_dict.items():
            code = item.get("code", "")
            fund = fundamentals.get(code, {})
            data_lines.append(
                f"{item.get('name', '')}({code}): "
                f"最新价 {item.get('price', '-')}, "
                f"涨跌幅 {item.get('change_pct', '-')}%, "
                f"PE {item.get('pe', fund.get('pe', '-'))}, "
                f"PB {item.get('pb', fund.get('pb', '-'))}, "
                f"ROE {fund.get('roe', '-')}%, "
                f"营收增速 {fund.get('revenue_growth', '-')}%, "
                f"行业: {fund.get('sector', '-')}"
            )
        idx_lines = [f"{k}: {v['price']} ({v['change_pct']}%)" for k, v in indices.items()]

        # News summary
        news_lines = []
        if news_data:
            for code, articles in news_data.items():
                s_name = ""
                for s in sp:
                    if s["code"] == code:
                        s_name = s["name"]
                        break
                for a in articles[:2]:
                    news_lines.append(f"[{s_name}] {a['date']} {a['title']} ({a['sentiment']})")

        sub_tasks = state.get("sub_tasks", [])
        task_desc = "\n".join(f"- {t['description']}" for t in sub_tasks) if sub_tasks else "获取数据"

        user_msg = f"""数据检索任务：
{task_desc}

数据来源: {data_source}

大盘指数：
{chr(10).join(idx_lines) if idx_lines else '未获取到'}

股票池实时行情与基本面：
{chr(10).join(data_lines) if data_lines else '未获取到数据'}

相关资讯：
{chr(10).join(news_lines) if news_lines else '无'}"""

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ])
            summary = response.content.strip()
        except Exception:
            summary = f"数据摘要：共 {len(quotes)} 只股票（{data_source}），{len(indices)} 个大盘指数。"

        updated_tasks = []
        for t in sub_tasks:
            t = dict(t)
            if t["agent"] in ("market_data", "news", "fundamental"):
                t["status"] = "completed"
                t["result"] = summary
            updated_tasks.append(t)

        # Persist fetched data
        if data_source != "none":
            try:
                from tools.data_store import save_quotes, save_indices
                save_quotes(quotes, data_source)
                save_indices(indices, data_source)
            except Exception:
                pass

        return AgentState(
            market_data=market_data_dict,
            sub_tasks=updated_tasks,
            data_source=data_source,
            current_step="info_retriever",
        )


info_retriever = InfoRetrieverAgent()
