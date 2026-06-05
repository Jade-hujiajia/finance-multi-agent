"""Configuration for the multi-agent financial decision system."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")


class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
    @staticmethod
    def _float_env(key: str, default: float) -> float:
        try:
            return float(os.getenv(key, str(default)))
        except (ValueError, TypeError):
            return default

    LLM_TEMPERATURE = _float_env("LLM_TEMPERATURE", 0.1)

    SEARCH_API_KEY = os.getenv("SEARCH_API_KEY", "")
    SEARCH_API_PROVIDER = os.getenv("SEARCH_API_PROVIDER", "tavily")

    # RAG Configuration
    CHROMA_PERSIST_DIR = os.getenv(
        "CHROMA_PERSIST_DIR", str(BASE_DIR / "data" / "chroma_news"))
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
    RAG_ALPHA = _float_env("RAG_ALPHA", 0.3)
    RAG_TIME_DECAY_LAMBDA = _float_env("RAG_TIME_DECAY_LAMBDA", 0.05)
    RAG_ENABLE_RERANK = os.getenv("RAG_ENABLE_RERANK", "true").lower() == "true"
    BREAKING_PRICE_THRESHOLD = _float_env("BREAKING_PRICE_THRESHOLD", 3.0)
    BREAKING_VOLUME_RATIO = _float_env("BREAKING_VOLUME_RATIO", 2.0)

    STOCK_POOL_FILE = os.getenv("STOCK_POOL_FILE", str(BASE_DIR / "stock_pool.json"))

    MAX_RETRIES = 3
    REQUEST_TIMEOUT = 30

    DEFAULT_STOCK_POOL = [
        {"code": "000001", "name": "平安银行", "market": "SZ"},
        {"code": "600519", "name": "贵州茅台", "market": "SH"},
        {"code": "000858", "name": "五粮液", "market": "SZ"},
        {"code": "300750", "name": "宁德时代", "market": "SZ"},
        {"code": "601318", "name": "中国平安", "market": "SH"},
        {"code": "600036", "name": "招商银行", "market": "SH"},
        {"code": "002594", "name": "比亚迪", "market": "SZ"},
        {"code": "688981", "name": "中芯国际", "market": "SH"},
    ]


config = Config()
