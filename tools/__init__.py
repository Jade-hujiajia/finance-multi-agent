from .stock_pool import stock_pool, StockPool
from .market_data import market_data, MarketDataFetcher
from .indicators import indicators, TechnicalIndicators
from .local_data import local_data, LocalStockData
from .scraper import scraper, ScraperAPI, fetch_realtime_quote, fetch_history, fetch_indices, fetch_news
from .search_api import search, search_stock_quote, search_news, search_market_overview, search_api_provider
from .news_rag import news_rag, NewsRAG
from .data_store import (
    init_session, save_message, get_session, list_sessions, delete_session,
    save_quotes, save_indices, save_kline, load_kline, get_latest_quotes,
    get_quote_history, export_session_to_markdown, get_stats, init_db,
)

# Build the 4-tier data provider chain: search_api > akshare > scraper > local_data
from interfaces import DataProviderChain
data_chain = DataProviderChain([
    search_api_provider,
    market_data,
    scraper,
    local_data,
])
