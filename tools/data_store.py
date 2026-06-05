"""Persistent storage for market data and conversation history.

Uses SQLite for structured data + JSON for K-line cache.
All DB access uses context managers to prevent connection leaks.
"""

import json
import sqlite3
import os
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
from logger import get_logger

_log = get_logger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
DB_PATH = DATA_DIR / "finance.db"


def _ensure_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


@contextmanager
def _db():
    _ensure_dir()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    with _db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS market_quotes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT NOT NULL, name TEXT, price REAL, change_pct REAL,
                open REAL, high REAL, low REAL, pre_close REAL, volume REAL,
                pe REAL, pb REAL, market_cap REAL, data_source TEXT,
                fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS market_indices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL, price REAL, change_pct REAL,
                data_source TEXT, fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL, role TEXT NOT NULL,
                content TEXT NOT NULL, data_source TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS stock_pool_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stocks_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_quotes_code_date ON market_quotes(code, fetched_at);
            CREATE INDEX IF NOT EXISTS idx_conv_session ON conversations(session_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_indices_date ON market_indices(fetched_at);
        """)
        conn.commit()


# ── Market data storage ────────────────────────────────────────────────

def save_quotes(quotes: dict, data_source: str):
    if not quotes:
        return
    with _db() as conn:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for key, item in quotes.items():
            code = item.get("code", key)
            if not code.isdigit() and len(code) > 6:
                code = code[-6:]
            conn.execute("""
                INSERT INTO market_quotes (code, name, price, change_pct, open, high, low,
                                           pre_close, volume, pe, pb, market_cap,
                                           data_source, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (code, item.get("name", ""), item.get("price"), item.get("change_pct"),
                  item.get("open"), item.get("high"), item.get("low"),
                  item.get("pre_close"), item.get("volume"), item.get("pe"),
                  item.get("pb"), item.get("market_cap"), data_source, now))
        conn.commit()
    _log.debug("Saved %d quotes [source=%s]", len(quotes), data_source)


def save_indices(indices: dict, data_source: str):
    if not indices:
        return
    with _db() as conn:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for name, item in indices.items():
            conn.execute(
                "INSERT INTO market_indices (name, price, change_pct, data_source, fetched_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (name, item.get("price"), item.get("change_pct"), data_source, now))
        conn.commit()


def get_latest_quotes(codes: Optional[list[str]] = None, within_hours: int = 4) -> dict:
    with _db() as conn:
        cutoff = (datetime.now() - timedelta(hours=within_hours)).strftime("%Y-%m-%d %H:%M:%S")
        if codes:
            placeholders = ",".join("?" for _ in codes)
            rows = conn.execute(
                f"""SELECT DISTINCT code, name, price, change_pct, data_source, MAX(fetched_at) as fetched_at
                    FROM market_quotes WHERE code IN ({placeholders}) AND fetched_at >= ?
                    GROUP BY code""",
                (*codes, cutoff)).fetchall()
        else:
            rows = conn.execute(
                "SELECT DISTINCT code, name, price, change_pct, data_source, MAX(fetched_at) as fetched_at "
                "FROM market_quotes WHERE fetched_at >= ? GROUP BY code",
                (cutoff,)).fetchall()
    return {r["code"]: dict(r) for r in rows}


def get_quote_history(code: str, days: int = 7) -> list[dict]:
    with _db() as conn:
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
        rows = conn.execute(
            "SELECT code, name, price, change_pct, data_source, fetched_at "
            "FROM market_quotes WHERE code = ? AND fetched_at >= ? ORDER BY fetched_at DESC",
            (code, cutoff)).fetchall()
    return [dict(r) for r in rows]


# ── Conversation storage ───────────────────────────────────────────────

def init_session() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def save_message(session_id: str, role: str, content: str, data_source: str = ""):
    with _db() as conn:
        conn.execute(
            "INSERT INTO conversations (session_id, role, content, data_source) VALUES (?, ?, ?, ?)",
            (session_id, role, content, data_source))
        conn.commit()


def get_session(session_id: str) -> list[dict]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT role, content, data_source, created_at FROM conversations "
            "WHERE session_id = ? ORDER BY created_at", (session_id,)).fetchall()
    return [dict(r) for r in rows]


def list_sessions(limit: int = 20) -> list[dict]:
    with _db() as conn:
        rows = conn.execute(
            """SELECT session_id, MIN(created_at) as started_at,
                      (SELECT content FROM conversations c2
                       WHERE c2.session_id = c1.session_id AND role = 'user'
                       ORDER BY created_at LIMIT 1) as first_question,
                      COUNT(*) as total_messages
               FROM conversations c1 GROUP BY session_id
               ORDER BY started_at DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


def delete_session(session_id: str):
    with _db() as conn:
        conn.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
        conn.commit()


# ── K-line data file cache ─────────────────────────────────────────────

def save_kline(code: str, df: pd.DataFrame):
    _ensure_dir()
    kline_dir = DATA_DIR / "kline"
    os.makedirs(kline_dir, exist_ok=True)
    csv_path = kline_dir / f"{code}.csv"
    df.to_csv(csv_path, encoding="utf-8")


def load_kline(code: str, max_age_days: int = 1) -> Optional[pd.DataFrame]:
    kline_dir = DATA_DIR / "kline"
    csv_path = kline_dir / f"{code}.csv"
    if not csv_path.exists():
        return None
    mtime = datetime.fromtimestamp(os.path.getmtime(csv_path))
    if datetime.now() - mtime > timedelta(days=max_age_days):
        return None
    try:
        return pd.read_csv(csv_path, index_col=0, parse_dates=True)
    except Exception as e:
        _log.warning("Failed to load kline cache %s: %s", code, e)
        return None


# ── Export ──────────────────────────────────────────────────────────────

def export_session_to_markdown(session_id: str) -> str:
    messages = get_session(session_id)
    if not messages:
        return "空会话"
    lines = [f"# 对话记录 - {session_id}\n"]
    for msg in messages:
        role_label = "用户" if msg["role"] == "user" else "系统"
        ts = msg["created_at"][:19] if msg["created_at"] else ""
        lines.append(f"## {role_label} - {ts}\n")
        lines.append(msg["content"])
        lines.append("\n---\n")
    return "\n".join(lines)


def get_stats() -> dict:
    with _db() as conn:
        quote_count = conn.execute("SELECT COUNT(*) as c FROM market_quotes").fetchone()["c"]
        conv_count = conn.execute("SELECT COUNT(*) as c FROM conversations").fetchone()["c"]
        session_count = conn.execute(
            "SELECT COUNT(DISTINCT session_id) as c FROM conversations").fetchone()["c"]
        latest = conn.execute("SELECT MAX(fetched_at) as c FROM market_quotes").fetchone()["c"]
    return {
        "db_path": str(DB_PATH),
        "db_size_kb": round(os.path.getsize(str(DB_PATH)) / 1024, 1) if DB_PATH.exists() else 0,
        "total_quotes": quote_count, "total_messages": conv_count,
        "total_sessions": session_count,
        "latest_data": latest[:19] if latest else "无",
    }


init_db()
