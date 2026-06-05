"""RAG pipeline for financial news — hybrid retrieval + time decay + reranking.

Components:
  - NewsEmbedder: sentence-transformers (BAAI/bge-small-zh-v1.5)
  - BM25Index: keyword matching via rank-bm25
  - NewsIngestionTracker: SQLite dedup tracker
  - NewsRAG: orchestrator — ingest, hybrid search, LLM rerank, breaking detection
"""

import hashlib
import math
import re
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import config
from logger import get_logger

_log = get_logger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
DB_PATH = DATA_DIR / "finance.db"
CHROMA_DIR = Path(config.CHROMA_PERSIST_DIR)
os = __import__("os")

BREAKING_KEYWORDS = [
    "突发", "暴涨", "暴跌", "涨停", "跌停",
    "重大", "紧急", "公告", "停牌", "闪崩",
]


# ── NewsEmbedder ────────────────────────────────────────────────────────────

class NewsEmbedder:
    """Lazy-loaded embedding model (BAAI/bge-small-zh-v1.5)."""

    def __init__(self, model_name: str | None = None):
        self._model_name = model_name or config.EMBEDDING_MODEL
        self._model = None

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer
        _log.info("Loading embedding model: %s", self._model_name)
        return SentenceTransformer(self._model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.model.encode([query], normalize_embeddings=True).tolist()[0]


# ── BM25Index ───────────────────────────────────────────────────────────────

def _tokenize_chinese(text: str) -> list[str]:
    """Character-level bigram tokenization for Chinese text."""
    text = re.sub(r"\s+", " ", text.strip())
    tokens = []
    chars = list(text)
    for i, ch in enumerate(chars):
        tokens.append(ch)
        if i < len(chars) - 1:
            tokens.append(ch + chars[i + 1])
    return tokens


class BM25Index:
    """Keyword search index backed by rank-bm25."""

    def __init__(self):
        self._bm25 = None
        self._docs: list[dict] = []

    @property
    def doc_count(self) -> int:
        return len(self._docs)

    def build(self, documents: list[dict]):
        """Build BM25 index from documents with 'text' field."""
        self._docs = list(documents)
        if not self._docs:
            self._bm25 = None
            return
        from rank_bm25 import BM25Okapi
        corpus = [_tokenize_chinese(d["text"]) for d in self._docs]
        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return [(doc_index, score), ...] sorted descending."""
        if self._bm25 is None:
            return []
        tokenized = _tokenize_chinese(query)
        scores = self._bm25.get_scores(tokenized)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


# ── NewsIngestionTracker ────────────────────────────────────────────────────

class NewsIngestionTracker:
    """Tracks ingested news in SQLite to prevent duplicate embeddings."""

    def __init__(self):
        self._ensure_table()

    def _ensure_table(self):
        import sqlite3
        os.makedirs(str(DATA_DIR), exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH))
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ingested_news (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL,
                    title_hash TEXT NOT NULL,
                    news_date TEXT,
                    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(code, title_hash)
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ingested_code "
                "ON ingested_news(code)"
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _hash_title(title: str) -> str:
        return hashlib.sha256(title[:100].encode("utf-8")).hexdigest()

    def is_ingested(self, code: str, title: str) -> bool:
        import sqlite3
        conn = sqlite3.connect(str(DB_PATH))
        try:
            row = conn.execute(
                "SELECT 1 FROM ingested_news WHERE code=? AND title_hash=?",
                (code, self._hash_title(title)),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def mark_ingested(self, code: str, title: str, news_date: str = ""):
        import sqlite3
        conn = sqlite3.connect(str(DB_PATH))
        try:
            conn.execute(
                "INSERT OR IGNORE INTO ingested_news (code, title_hash, news_date) "
                "VALUES (?, ?, ?)",
                (code, self._hash_title(title), news_date),
            )
            conn.commit()
        finally:
            conn.close()


# ── NewsRAG ─────────────────────────────────────────────────────────────────

class NewsRAG:
    """Hybrid RAG pipeline for financial news.

    Retrieval pipeline:
      1. BM25 keyword search → top-15
      2. ChromaDB vector search (with code filter) → top-15
      3. Hybrid fusion: alpha * BM25_norm + (1-alpha) * cosine_sim
      4. Time decay: score *= exp(-lambda * days_old), breaking gets 2x base
      5. LLM rerank (optional): DeepSeek scores each candidate 1-5
    """

    def __init__(
        self,
        chroma_dir: str | None = None,
        embedding_model: str | None = None,
        collection_name: str = "financial_news",
    ):
        self._chroma_dir = chroma_dir or str(CHROMA_DIR)
        self._embedding_model = embedding_model or config.EMBEDDING_MODEL
        self._collection_name = collection_name
        self._tracker = NewsIngestionTracker()
        self._bm25 = BM25Index()
        self._rebuild_bm25()

    # ── Lazy properties ──

    @cached_property
    def _client(self) -> chromadb.PersistentClient:
        os.makedirs(self._chroma_dir, exist_ok=True)
        return chromadb.PersistentClient(
            path=self._chroma_dir,
            settings=Settings(anonymized_telemetry=False),
        )

    @cached_property
    def collection(self):
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @cached_property
    def embedder(self) -> NewsEmbedder:
        return NewsEmbedder(self._embedding_model)

    # ── Ingestion ──

    def _article_to_text(self, article: dict) -> str:
        title = article.get("title", "")
        content = (article.get("content") or article.get("summary") or "")[:500]
        return f"{title}\n{content}"

    def ingest_batch(
        self, code: str, articles: list[dict], is_breaking: bool = False,
    ) -> int:
        """Ingest articles into ChromaDB + BM25. Skips duplicates. Returns count of new items."""
        new_count = 0
        ids = []
        docs = []
        metas = []
        all_texts_for_bm25: list[dict] = []

        for a in articles:
            title = a.get("title", "")
            if not title:
                continue
            if self._tracker.is_ingested(code, title):
                continue

            text = self._article_to_text(a)
            doc_id = f"{code}_{hashlib.sha256(title.encode()).hexdigest()[:16]}"

            ids.append(doc_id)
            docs.append(text)
            metas.append({
                "code": code,
                "title": title,
                "date": a.get("date", ""),
                "source": a.get("source", ""),
                "sentiment": a.get("sentiment", "neutral"),
                "url": a.get("url", ""),
                "is_breaking": is_breaking,
                "ingested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })
            all_texts_for_bm25.append({"text": text, "id": doc_id, **metas[-1]})
            self._tracker.mark_ingested(code, title, a.get("date", ""))
            new_count += 1

        if ids:
            try:
                vectors = self.embedder.embed(docs)
                self.collection.add(ids=ids, embeddings=vectors, documents=docs, metadatas=metas)
                self._rebuild_bm25()
                _log.debug("Ingested %d new articles for %s (breaking=%s)", new_count, code, is_breaking)
            except Exception:
                _log.exception("Ingestion failed for %s", code)

        return new_count

    # ── Retrieval ──

    def search(
        self,
        query: str,
        codes: list[str],
        top_k: int = 5,
        time_decay: bool = True,
        rerank: bool = True,
        alpha: float | None = None,
    ) -> list[dict]:
        """Hybrid search: BM25 + vector → fuse → time decay → optional LLM rerank."""
        if alpha is None:
            alpha = config.RAG_ALPHA

        # 1. BM25 keyword search
        bm25_results = self._bm25.search(query, top_k=15)
        bm25_map: dict[str, float] = {}
        for idx, score in bm25_results:
            doc = self._bm25._docs[idx]
            bm25_map[doc.get("id", "")] = score

        # 2. Vector search with code filter
        query_vec = self.embedder.embed_query(query)
        code_filter = {"code": {"$in": codes}} if len(codes) == 1 else None
        # ChromaDB $in only works for single-item lists well; for multi-code, fetch all
        if len(codes) > 1:
            code_filter = None

        try:
            vec_results = self.collection.query(
                query_embeddings=[query_vec],
                n_results=min(15, self.collection.count()) if self.collection.count() > 0 else 1,
                where=code_filter,
            )
        except Exception:
            vec_results = {"ids": [[]], "distances": [[]], "metadatas": [[]], "documents": [[]]}

        # 3. Hybrid fuse
        fused: dict[str, dict] = {}

        # Add vector results
        max_vec_dist = 1.0
        if vec_results["distances"] and vec_results["distances"][0]:
            max_vec_dist = max(vec_results["distances"][0]) or 1.0

        for i, doc_id in enumerate(vec_results["ids"][0]):
            if i >= len(vec_results["metadatas"][0]):
                continue
            meta = vec_results["metadatas"][0][i] or {}
            if len(codes) > 1 and meta.get("code") not in codes:
                continue
            dist = vec_results["distances"][0][i] if i < len(vec_results["distances"][0]) else 1.0
            vec_score = 1.0 - (dist / max(max_vec_dist, 1.0))
            bm25_score = bm25_map.get(doc_id, 0)

            # Normalize BM25 score
            max_bm25 = max(bm25_map.values()) if bm25_map else 1.0
            bm25_norm = bm25_score / max(max_bm25, 1.0)

            hybrid = alpha * bm25_norm + (1 - alpha) * vec_score
            fused[doc_id] = {
                "id": doc_id,
                "title": meta.get("title", ""),
                "date": meta.get("date", ""),
                "source": meta.get("source", ""),
                "sentiment": meta.get("sentiment", "neutral"),
                "url": meta.get("url", ""),
                "content": vec_results["documents"][0][i] if i < len(vec_results["documents"][0]) else "",
                "score": hybrid,
                "is_breaking": meta.get("is_breaking", False),
                "code": meta.get("code", ""),
            }

        # Add BM25-only results (not in vector results)
        for idx, bm25_score in bm25_results:
            doc = self._bm25._docs[idx]
            doc_id = doc.get("id", "")
            if doc_id in fused:
                continue
            if len(codes) > 1 and doc.get("code") not in codes:
                continue
            max_bm25 = max(bm25_map.values()) if bm25_map else 1.0
            bm25_norm = bm25_score / max(max_bm25, 1.0)
            fused[doc_id] = {
                "id": doc_id,
                "title": doc.get("title", ""),
                "date": doc.get("date", ""),
                "source": doc.get("source", ""),
                "sentiment": doc.get("sentiment", "neutral"),
                "url": doc.get("url", ""),
                "content": doc.get("text", ""),
                "score": alpha * bm25_norm,
                "is_breaking": doc.get("is_breaking", False),
                "code": doc.get("code", ""),
            }

        candidates = sorted(fused.values(), key=lambda x: x["score"], reverse=True)

        # 4. Time decay
        if time_decay:
            candidates = self._apply_time_decay(candidates)
            candidates.sort(key=lambda x: x["score"], reverse=True)

        # 5. LLM rerank
        if rerank and config.RAG_ENABLE_RERANK and len(candidates) > top_k:
            candidates = self._llm_rerank(query, candidates[:10])
            candidates.sort(key=lambda x: x["score"], reverse=True)

        return candidates[:top_k]

    def _apply_time_decay(self, articles: list[dict]) -> list[dict]:
        now = datetime.now()
        decay_lambda = config.RAG_TIME_DECAY_LAMBDA
        for a in articles:
            date_str = a.get("date", "")
            try:
                date = datetime.strptime(date_str[:10], "%Y-%m-%d")
            except (ValueError, TypeError):
                date = now - timedelta(days=7)
            days_old = max(0, (now - date).days)
            w_base = 2.0 if a.get("is_breaking") else 1.0
            decay = w_base * math.exp(-decay_lambda * days_old)
            a["score"] *= decay
        return articles

    def _llm_rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        """Pointwise relevance scoring via DeepSeek API (sync invoke)."""
        try:
            evaluation_llm = ChatOpenAI(
                api_key=config.OPENAI_API_KEY,
                base_url=config.OPENAI_BASE_URL,
                model=config.LLM_MODEL,
                temperature=0,
            )
        except Exception:
            return candidates

        for candidate in candidates:
            prompt = f"""你是一个金融新闻相关性评估专家。根据用户的查询，对以下新闻的相关性打分（1-5分）
1分：完全无关  3分：部分相关  5分：高度相关
只输出分数数字，不要解释。

用户查询：{query}
新闻标题：{candidate.get("title", "")}
新闻日期：{candidate.get("date", "")}
新闻内容：{candidate.get("content", "")[:300]}"""
            try:
                response = evaluation_llm.invoke([
                    SystemMessage(content="输出格式：仅一个1-5的整数"),
                    HumanMessage(content=prompt),
                ])
                score_text = response.content.strip()
                relevance = float(re.search(r"(\d+)", score_text).group(1)) / 5.0
            except Exception:
                relevance = 0.6
            candidate["score"] *= (0.5 + relevance * 0.5)
        return candidates

    # ── Breaking news detection ──

    def detect_breaking(
        self,
        code: str,
        price_change_pct: float,
        volume_ratio: float,
        articles: list[dict],
    ) -> bool:
        """Heuristic breaking news detection.

        Returns True when EITHER price/volume signal fires AND a keyword match exists.
        """
        price_signal = abs(price_change_pct) >= config.BREAKING_PRICE_THRESHOLD
        volume_signal = volume_ratio >= config.BREAKING_VOLUME_RATIO

        if not (price_signal or volume_signal):
            return False

        for a in articles:
            title = a.get("title", "")
            if any(kw in title for kw in BREAKING_KEYWORDS):
                _log.info("Breaking detected for %s: price=%.2f%%, vol_ratio=%.1f, title='%s'",
                          code, price_change_pct, volume_ratio, title[:60])
                return True
        return False

    # ── BM25 maintenance ──

    def _rebuild_bm25(self):
        """Rebuild BM25 index from all documents in ChromaDB."""
        try:
            count = self.collection.count()
            if count == 0:
                return
            all_data = self.collection.get(limit=min(count, 5000))
            docs = []
            for i, doc_id in enumerate(all_data.get("ids", [])):
                meta = all_data.get("metadatas", [])[i] if i < len(all_data.get("metadatas", [])) else {}
                doc_text = all_data.get("documents", [])[i] if i < len(all_data.get("documents", [])) else ""
                docs.append({
                    "id": doc_id,
                    "text": doc_text,
                    "title": meta.get("title", ""),
                    "date": meta.get("date", ""),
                    "source": meta.get("source", ""),
                    "sentiment": meta.get("sentiment", "neutral"),
                    "url": meta.get("url", ""),
                    "is_breaking": meta.get("is_breaking", False),
                    "code": meta.get("code", ""),
                })
            self._bm25.build(docs)
            _log.debug("BM25 rebuilt: %d documents", len(docs))
        except Exception:
            _log.debug("BM25 rebuild skipped (empty collection)")


# Singleton
news_rag = NewsRAG()
