#!/usr/bin/env python3
"""
Multi-Agent Financial Decision System based on LangGraph.

面向个人投资分析与决策支持场景，通过任务拆解、信息检索、数据分析与策略生成
等 Agent 协同，结合用户自定义股票池实现个性化分析。

Usage:
    python main.py                    # Interactive CLI mode
    python main.py --query "分析我的股票池"  # Single query mode
    python main.py --demo             # Demo mode (no API key required)
"""

import argparse
import asyncio
import sys
import json
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from logger import get_logger
logger = get_logger(__name__)

from config import config
from tools.stock_pool import stock_pool
from tools.data_store import init_session, save_message, get_session, list_sessions, \
    delete_session, get_stats, export_session_to_markdown, save_quotes, save_indices

_cur_session_id = init_session()


def _get_session() -> str:
    return _cur_session_id


def _new_session() -> str:
    global _cur_session_id
    _cur_session_id = init_session()
    return _cur_session_id


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║       多 Agent 金融决策系统 (LangGraph)                      ║
║       Multi-Agent Financial Decision System              ║
╚══════════════════════════════════════════════════════════╝
""")


def print_help():
    print("""
可用命令：
  /query <问题>   - 向系统提问（如：/query 分析我的股票池）
  /pool           - 查看当前股票池
  /add <代码> <名称> [市场] - 添加股票到股票池
  /remove <代码>  - 从股票池移除股票
  /indices        - 查看大盘指数
  /quote          - 查看股票池实时行情
  /analyze        - 深度分析股票池
  /history        - 查看历史对话列表
  /session [id]   - 查看指定对话详情
  /export [id]    - 导出对话为 Markdown
  /stats          - 查看数据存储统计
  /help           - 显示帮助
  /quit           - 退出系统
""")


# ── History / Storage commands ────────────────────────────────────────

def cmd_history():
    """List recent conversation sessions."""
    sessions = list_sessions(10)
    if not sessions:
        print("暂无历史对话。")
        return
    print(f"\n{'Session ID':<18} {'时间':<22} {'消息数':<8} 首个问题")
    print("-" * 80)
    for s in sessions:
        q = (s["first_question"] or "")[:40]
        print(f"{s['session_id']:<18} {s['started_at']:<22} {s['total_messages']:<8} {q}")


def cmd_session(args: list[str]):
    """Show a specific session's messages."""
    sid = args[0] if args else _get_session()
    msgs = get_session(sid)
    if not msgs:
        print(f"会话 {sid} 不存在或为空。")
        return
    print(f"\n=== 会话 {sid} ===\n")
    for m in msgs:
        role = "🧑 用户" if m["role"] == "user" else "🤖 系统"
        src = f" [来源: {m['data_source']}]" if m.get("data_source") else ""
        print(f"{role}{src} ({m['created_at'][:19]}):")
        content = m["content"]
        if len(content) > 500:
            content = content[:500] + "..."
        print(content)
        print("-" * 50)


def cmd_export(args: list[str]):
    """Export a session to a Markdown file."""
    sid = args[0] if args else _get_session()
    md = export_session_to_markdown(sid)
    if md == "空会话":
        print(f"会话 {sid} 不存在或为空。")
        return
    export_path = Path(config.BASE_DIR) / "data" / f"session_{sid}.md"
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_path.write_text(md, encoding="utf-8")
    print(f"已导出到: {export_path}")


def cmd_stats():
    """Show storage statistics."""
    stats = get_stats()
    print(f"""
📊 数据存储统计
─────────────────────────────
  数据库路径:  {stats['db_path']}
  数据库大小:  {stats['db_size_kb']} KB
  行情快照:    {stats['total_quotes']} 条
  对话消息:    {stats['total_messages']} 条
  对话会话:    {stats['total_sessions']} 个
  最新数据:    {stats['latest_data']}
""")


def cmd_pool():
    """Display current stock pool."""
    stocks = stock_pool.list_stocks()
    if not stocks:
        print("股票池为空。使用 /add <代码> <名称> [市场] 添加股票。")
        return
    print(f"\n{'代码':<10} {'名称':<12} {'市场':<6}")
    print("-" * 28)
    for s in stocks:
        print(f"{s['code']:<10} {s['name']:<12} {s.get('market', 'SZ'):<6}")
    print(f"\n共 {len(stocks)} 只股票")


def cmd_add(args: list[str]):
    """Add a stock to the pool. Usage: /add <code> <name> [market]"""
    if len(args) < 2:
        print("用法: /add <代码> <名称> [市场:SZ|SH|BJ]")
        return
    code = args[0]
    name = args[1]
    market = args[2] if len(args) > 2 else "SZ"
    if stock_pool.add_stock(code, name, market):
        print(f"已添加: {name}({code}) [{market}]")
    else:
        print(f"添加失败：代码 {code} 已存在或市场代码无效。")


def cmd_remove(args: list[str]):
    """Remove a stock from the pool. Usage: /remove <code>"""
    if len(args) < 1:
        print("用法: /remove <代码>")
        return
    code = args[0]
    if stock_pool.remove_stock(code):
        print(f"已移除股票代码: {code}")
    else:
        print(f"未找到代码: {code}")


def cmd_indices():
    """Show market indices."""
    from tools.market_data import market_data
    indices = market_data.get_market_index()
    if not indices:
        print("未能获取大盘指数数据，请检查网络连接。")
        return
    print(f"\n{'指数名称':<12} {'最新价':<12} {'涨跌幅':<10}")
    print("-" * 34)
    for name, data in indices.items():
        print(f"{name:<12} {data['price']:<12.2f} {data['change_pct']:<10.2f}%")


def cmd_quote():
    """Show real-time quotes for stock pool."""
    from tools.market_data import market_data
    symbols = stock_pool.get_akshare_symbols()
    if not symbols:
        print("股票池为空，请先添加股票。")
        return
    print("正在获取实时行情...")
    quotes = market_data.get_realtime_quote(symbols)
    if not quotes:
        print("未能获取实时行情数据。")
        return
    print(f"\n{'名称':<10} {'价格':<10} {'涨跌幅':<10} {'PE':<10} {'总市值':<15}")
    print("-" * 55)
    for sym, item in quotes.items():
        print(f"{item.get('name', sym):<10} {item.get('price', '-'):<10.2f} "
              f"{item.get('change_pct', '-'):<+10.2f}% "
              f"{item.get('pe', '-'):<10} "
              f"{item.get('market_cap', '-'):<15}")


async def run_query(query: str, use_mock: bool = False):
    """Execute a full multi-agent pipeline for a user query."""
    if use_mock:
        return await _run_mock_pipeline(query)

    if not config.OPENAI_API_KEY:
        print("⚠ 未配置 OPENAI_API_KEY，切换到演示模式。")
        print("  请复制 .env.example 为 .env 并填入 API key。")
        return await _run_mock_pipeline(query)

    from state import AgentState
    from graph_workflow import app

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

    logger.info("Processing query [session=%s]: %s", _get_session(), query[:80])

    try:
        result = await app.ainvoke(initial_state)

        src = result.get("data_source", "unknown")
        logger.info("Query done, data_source=%s, tasks=%d", src, len(result.get("sub_tasks", [])))

        # Display results
        print("\n" + "=" * 60)
        print("  📊 分析结果")

        print("\n【任务执行状态】")
        for t in result.get("sub_tasks", []):
            status_icon = "✅" if t.get("status") == "completed" else "⏳"
            print(f"  {status_icon} {t['description']}")
        print(f"\n  数据来源: {src}")

        final_output = result.get("final_response", result.get("strategy", ""))
        print(f"\n【投资策略建议】")
        print(final_output)
        print("\n" + "=" * 60)

        # Save Q&A
        from tools.data_store import save_message
        session_id = _get_session()
        save_message(session_id, "user", query)
        save_message(session_id, "assistant", final_output, src)
        print(f"  📝 对话已保存 (session: {session_id})")

        return result
    except Exception:
        logger.exception("LLM pipeline failed, falling back to demo")
        print("\n⚠️ LLM 处理出错，切换到演示模式...")
        return await _run_mock_pipeline(query)


async def _run_mock_pipeline(query: str):
    """Demo pipeline that works without API keys — uses real data + heuristic analysis."""
    from tools import data_chain
    from tools.local_data import local_data
    from tools.indicators import indicators
    from tools.stock_pool import stock_pool as sp

    stocks = sp.list_stocks()
    symbols = sp.get_akshare_symbols()
    codes = [s["code"] for s in stocks]

    # Step 1: Task decomposition (rule-based)
    print("\n【步骤 1: 任务拆解】")
    tasks = [
        {"id": 1, "desc": "获取股票池实时行情与基本面数据", "agent": "market_data"},
        {"id": 2, "desc": "计算技术指标并分析", "agent": "technical"},
        {"id": 3, "desc": "生成投资策略建议", "agent": "strategy"},
    ]
    for t in tasks:
        print(f"  → {t['desc']}")

    # Step 2: Data fetching via DataProviderChain
    quote_result = data_chain.get_realtime_quote(symbols)
    quotes = quote_result.data
    data_tag = quote_result.provider if quote_result.success else "none"
    if not quotes:
        quotes = local_data.get_realtime_quote(codes)
        data_tag = "本地离线模拟"

    print(f"\n【步骤 2: 数据获取（{data_tag}）】")
    print(f"  ✅ 获取到 {len(quotes)} 只股票行情：")
    print(f"\n{'名称':<10} {'最新价':<10} {'涨跌幅':<10}")
    print("-" * 30)
    for key, item in quotes.items():
        change = item.get('change_pct') or 0
        arrow = "🔴" if change < 0 else ("🟢" if change > 0 else "⚪")
        print(f"{arrow} {item.get('name', key):<8} {item.get('price', 0):<10.2f} "
                  f"{change:<+10.2f}%")

    # Fundamentals
    print(f"\n  基本面数据：")
    for s in stocks:
        fund = local_data.get_fundamentals(s["code"])
        print(f"    {s['name']}: 行业={fund['sector']} | ROE={fund['roe']}% | "
              f"营收增速={fund['revenue_growth']}% | 净利增速={fund['profit_growth']}%")

    # News: via chain
    print(f"\n  最新资讯：")
    for s in stocks:
        news_result = data_chain.fetch_news(s["code"], limit=1)
        articles = news_result.data if news_result.success else []
        if not articles:
            articles = local_data.get_news(s["code"], limit=1)
        if articles:
            n = articles[0]
            print(f"    [{s['name']}] {n['date']} {n['title']}")

    # Market indices: via chain
    index_result = data_chain.get_market_index()
    indices_data = index_result.data if index_result.success else {}
    if not indices_data:
        indices_data = local_data.get_market_index()
    if indices_data:
        print(f"\n  大盘指数：")
        for name, d in indices_data.items():
            arrow = "🔴" if d['change_pct'] < 0 else ("🟢" if d['change_pct'] > 0 else "⚪")
            print(f"    {arrow} {name}: {d['price']:.2f} ({d['change_pct']:+.2f}%)")

    # Step 3: Technical analysis
    print("\n【步骤 3: 技术指标分析】")
    analysis_results = []
    for s in stocks:
        code = s["code"]
        hist = data_chain.get_history(code, days=60)
        if hist is None or len(hist) < 20:
            hist = local_data.get_history(code, days=60)
        if hist is not None and len(hist) >= 20:
            ind = indicators.compute_all(hist)
            if ind:
                analysis_results.append((s, ind))
                trend = ind.get("trend_5_20", "N/A")
                rsi = ind.get("rsi", "N/A")
                rsi_sig = ind.get("rsi_signal", "N/A")
                macd_bar = ind.get("macd_bar", 0) or 0
                price_str = f"{ind.get('latest_price', 0):.2f}" if ind.get('latest_price') else "N/A"
                rsi_str = f"{rsi:.1f}" if rsi and rsi != "N/A" else "N/A"
                print(f"  {s['name']}({code}): 价格{price_str} | "
                      f"趋势: {trend} | RSI: {rsi_str} ({rsi_sig}) | "
                      f"MACD柱: {macd_bar:+.4f}")
            else:
                print(f"  {s['name']}({code}): 指标计算失败")
        else:
            print(f"  {s['name']}({code}): 历史数据不足（需要20个交易日以上）")

    # Step 4: Strategy generation (heuristic)
    print("\n【步骤 4: 策略建议】")
    print("=" * 60)

    # Heuristic strategy
    if analysis_results:
        # Sort by a simple score
        scored = []
        for s, ind in analysis_results:
            score = 50
            if ind.get("trend_5_20") == "上升趋势":
                score += 15
            if ind.get("trend_20_60") == "上升趋势":
                score += 10
            macd_bar = ind.get("macd_bar") or 0
            if macd_bar > 0:
                score += 10
            rsi = ind.get("rsi") or 50
            if 30 < rsi < 40:
                score += 10  # Oversold, potential rebound
            elif 60 < rsi < 70:
                score += 5   # Momentum
            elif rsi >= 70:
                score -= 10  # Overbought
            elif rsi <= 30:
                score += 5   # Deep oversold
            scored.append((s, ind, score))

        scored.sort(key=lambda x: x[2], reverse=True)

        print("\n📈 个股综合评分 (满分100):")
        for s, ind, score in scored:
            bar = "█" * (score // 5)
            signal = "🟢 推荐" if score >= 70 else ("🟡 中性" if score >= 50 else "🔴 谨慎")
            print(f"  {s['name']}({s['code']}): {score:3d}分 {bar} {signal}")

        print("\n📋 策略建议:")
        print("-" * 40)
        top_pick = scored[0]
        print(f"  短期关注: {top_pick[0]['name']}({top_pick[0]['code']}) — 技术评分最高({top_pick[2]}分)")

        # Find oversold candidates
        oversold = [x for x in scored if (x[1].get('rsi') or 50) < 35]
        if oversold:
            names = ", ".join(f"{x[0]['name']}" for x in oversold)
            print(f"  超卖机会: {names} — RSI处于低位，关注反弹信号")

        # Find rising trend stocks
        rising = [x for x in scored if x[1].get('trend_5_20') == '上升趋势' and x[1].get('trend_20_60') == '上升趋势']
        if rising:
            names = ", ".join(f"{x[0]['name']}" for x in rising)
            print(f"  趋势向好: {names} — 短中期均呈上升趋势")

        print(f"\n  中期策略: 建议关注评分≥70分的股票，分批建仓，控制单只仓位不超过总资金20%")
        print(f"  长期策略: 关注PE/PB估值合理的标的，结合基本面分析做长期配置")

    print("\n⚠ 重要提示: 以上分析基于技术指标，不构成投资建议。投资有风险，入市需谨慎。")
    print("=" * 60)

    # Save fetched data
    if data_tag and data_tag != "none":
        try:
            save_quotes(quotes, data_tag)
            save_indices(indices_data, data_tag)
        except Exception:
            pass

    # Save conversation
    session_id = _get_session()
    save_message(session_id, "user", query)
    top_picks = ""
    if analysis_results:
        top_picks = ", ".join(
            s[0]["name"] + "(" + str(s[2]) + "分)" for s in scored[:3]
        )
    summary = (f"[Demo | source: {data_tag}] Analyzed {len(stocks)} stocks. "
               f"Top picks: {top_picks or 'none'}")
    save_message(session_id, "assistant", summary, data_tag)
    print(f"  📝 对话已保存 (session: {session_id})")

    return {"strategy": "演示模式分析完成"}


async def interactive_mode():
    """Interactive CLI loop."""
    print_banner()
    print("提示: 输入 /help 查看可用命令，/quit 退出")
    print(f"当前股票池: {len(stock_pool.list_stocks())} 只股票")

    while True:
        try:
            user_input = input("\n💬 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input[1:].split(maxsplit=1)
            cmd = parts[0].lower()
            args = parts[1].split() if len(parts) > 1 else []

            if cmd == "quit" or cmd == "exit":
                print("再见！")
                break
            elif cmd == "help":
                print_help()
            elif cmd == "pool":
                cmd_pool()
            elif cmd == "add":
                cmd_add(args)
            elif cmd == "remove":
                cmd_remove(args)
            elif cmd == "indices":
                cmd_indices()
            elif cmd == "quote":
                cmd_quote()
            elif cmd == "query":
                if args:
                    await run_query(" ".join(args))
                else:
                    print("用法: /query <问题>")
            elif cmd == "analyze":
                sp = stock_pool.list_stocks()
                if not sp:
                    print("股票池为空！请先添加股票。")
                else:
                    query = f"请对股票池中{len(sp)}只股票进行全面分析，包括技术面和基本面，并给出投资建议。"
                    await run_query(query)
            elif cmd == "history":
                cmd_history()
            elif cmd == "session":
                cmd_session(args)
            elif cmd == "export":
                cmd_export(args)
            elif cmd == "stats":
                cmd_stats()
            else:
                print(f"未知命令: /{cmd}，输入 /help 查看帮助")
        else:
            # Treat as query
            await run_query(user_input)


async def single_query_mode(query: str, demo: bool = False):
    """Run a single query and exit."""
    await run_query(query, use_mock=demo)


def main():
    parser = argparse.ArgumentParser(
        description="多Agent金融决策系统 — 基于LangGraph的个人投资分析助手"
    )
    parser.add_argument(
        "--query", "-q", type=str,
        help="单次查询模式（不进入交互模式）"
    )
    parser.add_argument(
        "--demo", "-d", action="store_true",
        help="演示模式（无需API Key，使用真实数据+启发式分析）"
    )
    parser.add_argument(
        "--pool", action="store_true",
        help="仅显示当前股票池"
    )
    args = parser.parse_args()

    if args.pool:
        cmd_pool()
        return

    if args.query:
        asyncio.run(single_query_mode(args.query, demo=args.demo))
    else:
        asyncio.run(interactive_mode())


if __name__ == "__main__":
    main()
