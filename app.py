"""
Outlook Terminal — Web GUI version.
Run:  python app.py
"""

import os
import json
import webbrowser
import threading
from flask import Flask, render_template, jsonify, request

from data import (
    fetch_ticker_data,
    fetch_all_news,
    fetch_ohlc_json,
    fetch_ohlc_json_range,
    fetch_live_price,
    fetch_latest_bar,
    TIMEFRAMES,
    format_large_number,
    format_pct,
)
from timeframes import CANDLE_TIMEFRAMES, DEFAULT_TIMEFRAME, TIMEFRAME_LABELS
from scanner import start_scanner, get_screener, get_signals, get_scan_status
from backtest import run_backtest, get_backtest_status, get_backtest_results, stop_backtest, force_reset

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/quote/<symbol>")
def api_quote(symbol):
    """Fetch full quote data for a ticker."""
    symbol = symbol.upper().strip()
    try:
        data = fetch_ticker_data(symbol)
        # Pre-format values for the frontend
        data["market_cap_fmt"] = format_large_number(data.get("market_cap"))
        data["revenue_fmt"] = format_large_number(data.get("revenue"))
        data["gross_profit_fmt"] = format_large_number(data.get("gross_profit"))
        data["ebitda_fmt"] = format_large_number(data.get("ebitda"))
        data["free_cash_flow_fmt"] = format_large_number(data.get("free_cash_flow"))
        data["profit_margin_fmt"] = format_pct(data.get("profit_margin"))
        data["dividend_yield_fmt"] = format_pct(data.get("dividend_yield"))
        data["return_on_equity_fmt"] = format_pct(data.get("return_on_equity"))
        data["volume_fmt"] = format_large_number(data.get("volume"))
        data["avg_volume_fmt"] = format_large_number(data.get("avg_volume"))
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/chart/<symbol>")
def api_chart(symbol):
    """Fetch OHLC candle data for a ticker and timeframe."""
    symbol = symbol.upper().strip()
    tf = request.args.get("tf", DEFAULT_TIMEFRAME)
    if tf not in CANDLE_TIMEFRAMES:
        tf = DEFAULT_TIMEFRAME
    try:
        candles = fetch_ohlc_json(symbol, tf)
        return jsonify(candles)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/chart/<symbol>/more")
def api_chart_more(symbol):
    """Fetch older candles before a given timestamp (for infinite scroll-back)."""
    symbol = symbol.upper().strip()
    tf = request.args.get("tf", DEFAULT_TIMEFRAME)
    if tf not in CANDLE_TIMEFRAMES:
        tf = DEFAULT_TIMEFRAME
    before = request.args.get("before", type=int)
    if before is None:
        return jsonify({"error": "missing 'before' parameter"}), 400
    days = request.args.get("days", 90, type=int)
    days = min(max(days, 7), 730)  # clamp
    try:
        candles = fetch_ohlc_json_range(symbol, tf, before, num_extra_days=days)
        return jsonify(candles)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/timeframes")
def api_timeframes():
    """Return available timeframe labels and the default."""
    return jsonify({"labels": TIMEFRAME_LABELS, "default": DEFAULT_TIMEFRAME})


@app.route("/api/live_price/<symbol>")
def api_live_price(symbol):
    """Fast live price refresh — works for stocks and crypto (BTC-USD, ETH-USD, etc.)."""
    symbol = symbol.upper().strip()
    # Allow alphanumeric, hyphen (BTC-USD), dot (BRK.B)
    if not all(c.isalnum() or c in "-. " for c in symbol):
        return jsonify({"error": "invalid symbol"}), 400
    try:
        return jsonify(fetch_live_price(symbol))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/latest_bar/<symbol>")
def api_latest_bar(symbol):
    """Fetch the single latest candle bar for live chart updating."""
    symbol = symbol.upper().strip()
    if not all(c.isalnum() or c in "-. " for c in symbol):
        return jsonify({"error": "invalid symbol"}), 400
    tf = request.args.get("tf", DEFAULT_TIMEFRAME)
    if tf not in CANDLE_TIMEFRAMES:
        tf = DEFAULT_TIMEFRAME
    try:
        bar = fetch_latest_bar(symbol, tf)
        return jsonify(bar) if bar else (jsonify({"error": "no data"}), 404)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/news/<symbol>")
def api_news(symbol):
    """Fetch aggregated news for a ticker."""
    symbol = symbol.upper().strip()
    name = request.args.get("name", symbol)
    try:
        news = fetch_all_news(symbol, name)
        # Build a quick summary from the article titles and summaries
        summary = _build_news_summary(news, symbol, name)
        return jsonify({"articles": news, "summary": summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _build_news_summary(articles, symbol, company_name):
    """Generate a 2-3 sentence summary from the collected news articles."""
    if not articles:
        return ""
    # Gather key phrases from titles and summaries
    snippets = []
    for a in articles[:15]:
        t = a.get("title", "").strip()
        s = a.get("summary", "").strip()
        if t:
            snippets.append(t)
        if s and s != t:
            snippets.append(s)

    if not snippets:
        return ""

    # Extract the most common themes by finding repeated significant words
    import re
    from collections import Counter
    stop = {"the","a","an","is","are","was","were","be","been","being","have","has",
            "had","do","does","did","will","would","shall","should","may","might",
            "can","could","for","and","nor","but","or","yet","so","in","on","at",
            "to","of","by","with","from","up","about","into","through","after",
            "over","between","out","its","it","this","that","as","not","no","s",
            "new","says","said","stock","shares","inc","corp","company","market",
            "just","also","more","than","how","what","why","when","who","which",
            "all","get","got","us","vs","per","now","like","still","here","much"}

    words = []
    for snip in snippets:
        for w in re.findall(r"[a-z]+", snip.lower()):
            if len(w) > 2 and w not in stop and w != symbol.lower() and w != company_name.split()[0].lower():
                words.append(w)

    top_themes = [w for w, _ in Counter(words).most_common(5)]

    # Build a concise extractive summary from the top 2-3 article titles
    # Pick titles that mention the top themes
    scored = []
    for a in articles[:15]:
        title = a.get("title", "")
        title_lower = title.lower()
        score = sum(1 for t in top_themes if t in title_lower)
        if score > 0:
            scored.append((score, title, a.get("summary", "")))
    scored.sort(key=lambda x: x[0], reverse=True)

    # Take top 2-3 unique points
    used = []
    for _, title, summ in scored:
        line = summ if summ else title
        if line and line not in used:
            used.append(line)
        if len(used) >= 3:
            break

    # Fallback: just use first 2 titles if themes didn't produce enough
    if len(used) < 2:
        for a in articles[:3]:
            t = a.get("title", "")
            if t and t not in used:
                used.append(t)
            if len(used) >= 2:
                break

    return " ".join(used)


def open_browser():
    webbrowser.open("http://127.0.0.1:5006")


@app.route("/api/screener")
def api_screener():
    """Return screener data for all scanned stocks."""
    return jsonify(get_screener())


@app.route("/api/screener/live")
def api_screener_live():
    """Return screener data with prices/change_pct refreshed live via yfinance batch download."""
    import yfinance as yf
    import math
    rows = get_screener()
    if not rows:
        return jsonify(rows)

    symbols = [r["symbol"] for r in rows]
    try:
        # Single batch download — very fast (one HTTP request for all symbols)
        dl = yf.download(symbols, period="2d", interval="1d", progress=False, auto_adjust=True)
        # dl["Close"] is a DataFrame with symbol columns when multi-ticker
        closes = dl["Close"] if hasattr(dl["Close"], "columns") else dl[["Close"]]
        live_map = {}
        for sym in symbols:
            try:
                col = closes[sym].dropna() if sym in closes.columns else None
                if col is None or len(col) < 1:
                    continue
                price = float(col.iloc[-1])
                prev  = float(col.iloc[-2]) if len(col) >= 2 else price
                if math.isnan(price) or price <= 0:
                    continue
                chg = price - prev
                chg_pct = (chg / prev * 100) if prev != 0 else 0
                live_map[sym] = {"price": round(price, 2), "change": round(chg, 2), "change_pct": round(chg_pct, 2)}
            except Exception:
                continue

        # Merge live prices into cached rows
        updated = []
        for r in rows:
            r = dict(r)
            live = live_map.get(r["symbol"])
            if live:
                r.update(live)
            updated.append(r)
        return jsonify(updated)
    except Exception as e:
        # Fallback: return cached data unchanged
        return jsonify(rows)


@app.route("/api/signals")
def api_signals():
    """Return smart buy/sell/alert signals."""
    return jsonify(get_signals())


@app.route("/api/scan_status")
def api_scan_status():
    """Return current scanner status."""
    return jsonify(get_scan_status())


@app.route("/api/batch_quotes")
def api_batch_quotes():
    """Return current prices for a list of symbols (for alert checking)."""
    symbols = request.args.get("symbols", "")
    if not symbols:
        return jsonify({})
    sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()][:20]
    result = {}
    screener = get_screener()
    screener_map = {s["symbol"]: s["price"] for s in screener}
    for sym in sym_list:
        if sym in screener_map:
            result[sym] = screener_map[sym]
        else:
            try:
                from data import fetch_ticker_data
                d = fetch_ticker_data(sym)
                result[sym] = d.get("current_price", 0)
            except Exception:
                result[sym] = None
    return jsonify(result)


@app.route("/api/backtest/run", methods=["POST"])
def api_backtest_run():
    """Start a backtest with the given parameters."""
    body = request.get_json(force=True, silent=True) or {}
    period = float(body.get("period_years", 1.0))
    period = max(0.5, min(period, 10.0))
    num_stocks = int(body.get("num_stocks", 100))
    num_stocks = max(20, min(num_stocks, 200))
    strategy_filter = str(body.get("strategy_filter", "all"))
    # Whitelist valid strategy names
    valid_strategies = {
        "all",
        "50 EMA Pullback in Uptrend",
        "VP Value Area Low Bounce",
        "Bullish Engulfing Reversal",
        "RSI Oversold at 50 EMA Support",
        "Bullish RSI Divergence",
        "Swing Failure False Breakdown",
        "Oversold Multi-Day Down Bounce",
        "Power Trend 21 EMA Pullback",
        "200 EMA Bounce",
        "Volume Surge Reversal",
        "Nexus",
    }
    if strategy_filter not in valid_strategies:
        strategy_filter = "all"
    started = run_backtest(period_years=period, num_stocks=num_stocks, strategy_filter=strategy_filter)
    return jsonify({"ok": True})


@app.route("/api/backtest/status")
def api_backtest_status():
    """Return backtest progress."""
    return jsonify(get_backtest_status())


@app.route("/api/backtest/results")
def api_backtest_results():
    """Return full backtest results."""
    results = get_backtest_results()
    if results is None:
        return jsonify({"error": "No results yet"}), 404
    return jsonify(results)


@app.route("/api/backtest/stop", methods=["POST"])
def api_backtest_stop():
    """Stop a running backtest and force-clear state."""
    force_reset()
    return jsonify({"stopped": True})


if __name__ == "__main__":
    start_scanner()
    threading.Timer(1.0, open_browser).start()
    app.run(debug=True, port=5006, use_reloader=False)
