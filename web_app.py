#!/usr/bin/env python3
"""Web frontend for the Multi-Agent Financial Decision System."""

import asyncio
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from config import config
from tools.stock_pool import stock_pool
from tools.data_store import (
    init_session, save_message, get_session, list_sessions,
    export_session_to_markdown, get_stats, save_quotes, save_indices,
)
from tools.local_data import local_data

app = FastAPI(title="多Agent金融决策系统")


# ── HTML template ──────────────────────────────────────────────────────

INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>多Agent金融决策系统</title>
<style>
:root { --bg: #0f172a; --surface: #1e293b; --border: #334155; --text: #e2e8f0;
        --muted: #94a3b8; --accent: #38bdf8; --green: #4ade80; --red: #f87171;
        --gold: #fbbf24; --purple: #a78bfa; }
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, 'Microsoft YaHei', sans-serif; background: var(--bg);
       color: var(--text); display: flex; height: 100vh; overflow: hidden; }

/* Sidebar */
.sidebar { width: 320px; background: var(--surface); border-right: 1px solid var(--border);
           display: flex; flex-direction: column; padding: 16px; gap: 16px; overflow-y: auto; }
.sidebar h2 { font-size: 1.1em; color: var(--accent); }
.stock-list { display: flex; flex-direction: column; gap: 8px; }
.stock-item { display: flex; justify-content: space-between; align-items: center;
              padding: 10px 12px; background: var(--bg); border-radius: 8px;
              border: 1px solid var(--border); font-size: 0.9em; }
.stock-item .name { font-weight: 600; }
.stock-item .code { color: var(--muted); font-size: 0.8em; }
.stock-item .price { font-weight: 700; }
.stock-item .up { color: var(--red); }
.stock-item .down { color: var(--green); }
.stock-item .remove-btn { background: none; border: none; color: var(--red); cursor: pointer; font-size: 1.1em; }
.add-form { display: flex; gap: 6px; }
.add-form input, .add-form select { flex: 1; padding: 8px; border: 1px solid var(--border);
        border-radius: 6px; background: var(--bg); color: var(--text); font-size: 0.85em; }
.add-form button { padding: 8px 14px; background: var(--accent); border: none; border-radius: 6px;
                   color: #0f172a; font-weight: 700; cursor: pointer; }
.stats-box { font-size: 0.8em; color: var(--muted); line-height: 1.6; }

/* Chat area */
.chat-area { flex: 1; display: flex; flex-direction: column; }
.chat-header { padding: 16px 24px; border-bottom: 1px solid var(--border);
               display: flex; justify-content: space-between; align-items: center; }
.chat-header h1 { font-size: 1.3em; }
.source-tag { padding: 4px 10px; border-radius: 12px; font-size: 0.75em; font-weight: 600; }
.src-search { background: rgba(168,85,247,0.2); color: var(--purple); }
.src-akshare { background: rgba(56,189,248,0.2); color: var(--accent); }
.src-scraper { background: rgba(251,191,36,0.2); color: var(--gold); }
.src-local { background: rgba(148,163,184,0.2); color: var(--muted); }

.messages { flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 16px; }
.msg { max-width: 85%; padding: 14px 18px; border-radius: 12px; line-height: 1.7; font-size: 0.93em; }
.msg.user { align-self: flex-end; background: var(--accent); color: #0f172a; }
.msg.assistant { align-self: flex-start; background: var(--surface); border: 1px solid var(--border);
                 white-space: pre-wrap; word-wrap: break-word; }
.msg.assistant h3 { color: var(--accent); margin: 12px 0 6px; }
.msg.assistant ul, .msg.assistant ol { margin: 6px 0 6px 20px; }
.msg.assistant li { margin: 3px 0; }
.msg.assistant strong { color: var(--gold); }
.msg.assistant code { background: rgba(255,255,255,0.1); padding: 2px 6px; border-radius: 4px; }
.msg-meta { font-size: 0.75em; color: var(--muted); margin-top: 6px; }
.msg-meta .tag { padding: 1px 8px; border-radius: 8px; font-size: 0.8em; margin-left: 8px; }

/* Input */
.input-area { padding: 16px 24px; border-top: 1px solid var(--border);
              display: flex; gap: 10px; }
.input-area textarea { flex: 1; padding: 12px; border: 1px solid var(--border);
        border-radius: 8px; background: var(--surface); color: var(--text);
        font-size: 0.9em; resize: none; height: 52px; }
.input-area button { padding: 12px 24px; background: var(--accent); border: none;
        border-radius: 8px; color: #0f172a; font-weight: 700; cursor: pointer; }
.input-area button:disabled { opacity: 0.5; cursor: not-allowed; }

/* Loading */
.loading { display: none; align-self: flex-start; padding: 14px 18px; background: var(--surface);
           border-radius: 12px; border: 1px solid var(--border); }
.loading.active { display: flex; align-items: center; gap: 10px; }
.spinner { width: 20px; height: 20px; border: 3px solid var(--border);
           border-top: 3px solid var(--accent); border-radius: 50%; animation: spin 0.8s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }

/* Toast */
.toast { position: fixed; top: 16px; right: 16px; padding: 12px 20px; border-radius: 8px;
         font-size: 0.85em; z-index: 99; animation: fadeIn 0.3s; }
.toast.success { background: #16a34a; color: white; }
.toast.error { background: #dc2626; color: white; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(-10px); } }
</style>
</head>
<body>

<div class="sidebar">
    <h2>📊 股票池</h2>
    <div class="stock-list" id="stockList"></div>
    <div class="add-form">
        <input type="text" id="addCode" placeholder="代码(000001)" maxlength="6">
        <input type="text" id="addName" placeholder="名称(平安银行)">
        <select id="addMarket"><option value="SZ">SZ</option><option value="SH">SH</option><option value="BJ">BJ</option></select>
        <button onclick="addStock()">+</button>
    </div>

    <h2>📈 大盘</h2>
    <div id="indicesPanel" class="stock-list"></div>

    <h2>📋 统计</h2>
    <div class="stats-box" id="statsBox">加载中...</div>

    <button onclick="location.reload()" style="margin-top:8px;padding:8px;background:var(--border);border:none;border-radius:6px;color:var(--text);cursor:pointer;">🔄 刷新</button>
</div>

<div class="chat-area">
    <div class="chat-header">
        <h1>🤖 多Agent金融决策系统</h1>
        <span class="source-tag src-local" id="sourceTag">就绪</span>
    </div>

    <div class="messages" id="messages">
        <div class="msg assistant">
👋 欢迎使用多Agent金融决策系统!

你可以直接输入问题,如:
• 分析我的股票池
• 贵州茅台现在值得买入吗？
• 哪只股票最近表现最好？
        </div>
    </div>

    <div class="loading" id="loading">
        <div class="spinner"></div>
        <span>Agent 正在分析中...</span>
    </div>

    <div class="input-area">
        <textarea id="queryInput" placeholder="输入你的投资问题..." onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendQuery()}"></textarea>
        <button onclick="sendQuery()" id="sendBtn">发送</button>
    </div>
</div>

<script>
const API = '';
let currentSource = '';

async function loadStocks() {
    const resp = await fetch(API + '/api/pool');
    const data = await resp.json();
    const el = document.getElementById('stockList');
    el.innerHTML = data.stocks.map(s => `
        <div class="stock-item">
            <div>
                <span class="name">${s.name}</span>
                <span class="code">${s.code}.${s.market}</span>
            </div>
            <div>
                <span class="price">${s.price ? s.price.toFixed(2) : '-'}</span>
                <span class="${s.change_pct >= 0 ? 'down' : 'up'}">${s.change_pct != null ? (s.change_pct >= 0 ? '+' : '') + s.change_pct.toFixed(2) + '%' : ''}</span>
                <button class="remove-btn" onclick="removeStock('${s.code}')" title="移除">×</button>
            </div>
        </div>`).join('');
}

async function addStock() {
    const code = document.getElementById('addCode').value.trim();
    const name = document.getElementById('addName').value.trim();
    const market = document.getElementById('addMarket').value;
    if(!code || !name) return toast('请填写代码和名称', 'error');
    const resp = await fetch(API + '/api/pool/add', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({code, name, market})
    });
    if(resp.ok) { document.getElementById('addCode').value = ''; document.getElementById('addName').value = ''; loadStocks(); toast('已添加', 'success'); }
    else toast('添加失败', 'error');
}

async function removeStock(code) {
    await fetch(API + '/api/pool/remove', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({code})
    });
    loadStocks();
}

async function loadIndices() {
    try {
        const resp = await fetch(API + '/api/indices');
        const data = await resp.json();
        const el = document.getElementById('indicesPanel');
        el.innerHTML = Object.entries(data.indices).map(([name, d]) => {
            const cls = (d.change_pct||0) >= 0 ? 'down' : 'up';
            return `<div class="stock-item">
                <span class="name">${name}</span>
                <span class="price ${cls}">${d.price?.toFixed(2)} <small>(${(d.change_pct||0)>=0?'+':''}${(d.change_pct||0).toFixed(2)}%)</small></span>
            </div>`;
        }).join('');
    } catch(e) {}
}

async function loadStats() {
    try {
        const resp = await fetch(API + '/api/stats');
        const data = await resp.json();
        document.getElementById('statsBox').innerHTML = `
            行情快照: ${data.total_quotes} 条<br>
            对话消息: ${data.total_messages} 条<br>
            数据来源: ${currentSource || '就绪'}<br>
            数据库: ${data.db_size_kb} KB
        `;
    } catch(e) {}
}

async function sendQuery() {
    const input = document.getElementById('queryInput');
    const query = input.value.trim();
    if(!query) return;

    const btn = document.getElementById('sendBtn');
    const loading = document.getElementById('loading');
    const messages = document.getElementById('messages');

    // Add user message
    messages.innerHTML += `<div class="msg user">${escapeHtml(query)}</div>`;
    input.value = '';
    input.disabled = true;
    btn.disabled = true;
    loading.classList.add('active');
    messages.scrollTop = messages.scrollHeight;

    try {
        const resp = await fetch(API + '/api/query', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({query, mock: false})
        });
        const data = await resp.json();

        loading.classList.remove('active');

        if(data.error) {
            messages.innerHTML += `<div class="msg assistant">❌ ${escapeHtml(data.error)}</div>`;
        } else {
            // Data source tag
            currentSource = data.data_source || 'unknown';
            const srcCls = {search_api:'src-search', akshare:'src-akshare', scraper:'src-scraper'}[currentSource] || 'src-local';
            document.getElementById('sourceTag').textContent = '来源: ' + currentSource;
            document.getElementById('sourceTag').className = 'source-tag ' + srcCls;

            // Tasks
            let tasksHtml = '';
            if(data.tasks && data.tasks.length) {
                tasksHtml = '<div style="margin-bottom:12px;font-size:0.85em;color:var(--muted)">';
                data.tasks.forEach(t => {
                    const icon = t.status === 'completed' ? '✅' : '⏳';
                    tasksHtml += `<div>${icon} ${escapeHtml(t.description)}</div>`;
                });
                tasksHtml += '</div>';
            }

            messages.innerHTML += `
                <div class="msg assistant">
                    ${tasksHtml}
                    ${renderMarkdown(data.response || '')}
                    <div class="msg-meta">
                        数据来源: <span class="tag ${srcCls}">${currentSource}</span>
                    </div>
                </div>`;
        }
    } catch(e) {
        loading.classList.remove('active');
        messages.innerHTML += `<div class="msg assistant">❌ 请求失败: ${escapeHtml(e.message)}</div>`;
    } finally {
        input.disabled = false;
        btn.disabled = false;
        input.focus();
        messages.scrollTop = messages.scrollHeight;
        loadStats();
    }
}

function renderMarkdown(text) {
    if(!text) return '';
    return text
        .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
        .replace(/^### (.+)$/gm, '<h3>$1</h3>')
        .replace(/^## (.+)$/gm, '<h2 style="color:var(--accent);font-size:1.1em;margin:14px 0 6px">$1</h2>')
        .replace(/^# (.+)$/gm, '<h1 style="color:var(--accent);font-size:1.2em;margin:16px 0 8px">$1</h1>')
        .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
        .replace(/\*(.+?)\*/g, '<em>$1</em>')
        .replace(/^- (.+)$/gm, '<li>$1</li>')
        .replace(/(<li>.*<\/li>\n?)+/g, '<ul>$&</ul>')
        .replace(/\n/g, '<br>');
}

function escapeHtml(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

function toast(msg, type) {
    const t = document.createElement('div');
    t.className = 'toast ' + type;
    t.textContent = msg;
    document.body.appendChild(t);
    setTimeout(() => t.remove(), 2500);
}

// Init
loadStocks();
loadIndices();
loadStats();
setInterval(() => { loadIndices(); loadStats(); }, 60000);
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return INDEX_HTML


# ── API Routes ─────────────────────────────────────────────────────────

@app.get("/api/pool")
async def api_pool():
    stocks = stock_pool.list_stocks()
    from tools.local_data import local_data
    codes = [s["code"] for s in stocks]
    quotes = local_data.get_realtime_quote(codes)
    result = []
    for s in stocks:
        code = s["code"]
        q = quotes.get(code, {})
        result.append({
            "code": s["code"], "name": s["name"], "market": s.get("market", "SZ"),
            "price": q.get("price"), "change_pct": q.get("change_pct"),
        })
    return {"stocks": result}


@app.post("/api/pool/add")
async def api_pool_add(req: Request):
    data = await req.json()
    ok = stock_pool.add_stock(data["code"], data["name"], data.get("market", "SZ"))
    return {"ok": ok}


@app.post("/api/pool/remove")
async def api_pool_remove(req: Request):
    data = await req.json()
    ok = stock_pool.remove_stock(data["code"])
    return {"ok": ok}


@app.get("/api/indices")
async def api_indices():
    from tools.local_data import local_data
    indices = local_data.get_market_index()
    return {"indices": indices}


@app.get("/api/stats")
async def api_stats():
    return get_stats()


@app.get("/health")
async def health_check():
    from tools.data_store import DB_PATH
    db_ok = DB_PATH.exists()
    return {"status": "healthy" if db_ok else "degraded", "db_ok": db_ok}


@app.post("/api/query")
async def api_query(req: Request):
    from logger import get_logger
    _log = get_logger("web.api_query")

    data = await req.json()
    query = str(data.get("query", ""))[:5000]  # Limit input length
    use_mock = data.get("mock", False)

    if not query.strip():
        return {"error": "查询内容不能为空", "data_source": "error"}

    try:
        if not config.OPENAI_API_KEY:
            use_mock = True

        if use_mock:
            from main import _run_mock_pipeline
            result = await _run_mock_pipeline(query)
            return {
                "response": result.get("strategy", ""),
                "data_source": "local_data",
                "tasks": [
                    {"description": "获取股票池实时行情", "status": "completed"},
                    {"description": "技术指标分析", "status": "completed"},
                    {"description": "生成投资策略", "status": "completed"},
                ],
            }

        # Full LLM pipeline
        from state import AgentState
        from graph_workflow import app as langgraph_app

        sp = stock_pool.list_stocks()
        initial_state: AgentState = {
            "messages": [],
            "user_query": query,
            "stock_pool": sp,
            "sub_tasks": [],
            "market_data": {},
            "analysis": {},
            "strategy": "",
            "strategy_summary": "",
            "current_step": "init",
            "error": "",
            "final_response": "",
        }

        result = await langgraph_app.ainvoke(initial_state)

        # Save conversation
        from tools.data_store import save_message, init_session as new_sid
        sid = new_sid()
        save_message(sid, "user", query)
        save_message(sid, "assistant",
                     result.get("final_response", result.get("strategy", "")),
                     result.get("data_source", ""))

        tasks = [
            {"description": t["description"], "status": t.get("status", "pending")}
            for t in result.get("sub_tasks", [])
        ]

        return {
            "response": result.get("final_response", result.get("strategy", "")),
            "data_source": result.get("data_source", "unknown"),
            "tasks": tasks,
        }

    except Exception:
        _log.exception("Query failed")
        return {"error": "处理请求时发生内部错误，请稍后重试", "data_source": "error"}


# ── Main ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  多Agent金融决策系统 Web 前端")
    print(f"  地址: http://localhost:8899\n")
    uvicorn.run(app, host="0.0.0.0", port=8899)
