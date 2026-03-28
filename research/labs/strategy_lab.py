"""
Strategy Lab — Automated Strategy Discovery Engine
===================================================
Runs thousands of strategy variations across S&P 500 stocks,
backtests each over 1 year of daily data, and records every result
into a local SQLite database in real time.

Launch:
    python strategy_lab.py

View results live:
    Open http://localhost:5099 in your browser
    (auto-launched when you run this script)

The system will run continuously, generating and testing new strategy
parameter combinations until stopped (Ctrl+C).  Results are persisted
in  strategy_lab.db  so you never lose progress.
"""

import sqlite3, os, sys, json, time, math, itertools, random, hashlib
import threading, logging, signal
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import yfinance as yf
import requests
from bs4 import BeautifulSoup
import pytz

# ── Flask for the live viewer ────────────────────────────────────────────────
from flask import Flask, jsonify, render_template_string

CST = pytz.timezone("US/Central")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("strategy_lab")

DB_PATH = os.path.join(os.path.dirname(__file__), "strategy_lab.db")
SHUTDOWN = threading.Event()

# ═════════════════════════════════════════════════════════════════════════════
# 1.  DATABASE
# ═════════════════════════════════════════════════════════════════════════════

def _get_db():
    """Thread-local SQLite connection."""
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = _get_db()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS strategies (
        id          TEXT PRIMARY KEY,
        name        TEXT NOT NULL,
        family      TEXT NOT NULL,
        params      TEXT NOT NULL,          -- JSON parameter dict
        description TEXT,
        created_at  TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS backtest_runs (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        strategy_id     TEXT NOT NULL REFERENCES strategies(id),
        universe        TEXT NOT NULL,       -- 'sp500', 'sector:Technology', etc
        period_days     INTEGER NOT NULL,
        num_stocks      INTEGER NOT NULL,
        total_trades    INTEGER DEFAULT 0,
        wins            INTEGER DEFAULT 0,
        losses          INTEGER DEFAULT 0,
        win_rate        REAL DEFAULT 0,
        avg_pnl_pct     REAL DEFAULT 0,
        total_return_pct REAL DEFAULT 0,
        profit_factor   REAL DEFAULT 0,
        max_drawdown_pct REAL DEFAULT 0,
        avg_hold_days   REAL DEFAULT 0,
        expectancy      REAL DEFAULT 0,
        avg_rr_actual   REAL DEFAULT 0,
        sharpe_ratio    REAL DEFAULT 0,
        best_trade_pct  REAL DEFAULT 0,
        worst_trade_pct REAL DEFAULT 0,
        target_exits    INTEGER DEFAULT 0,
        stop_exits      INTEGER DEFAULT 0,
        expiry_exits    INTEGER DEFAULT 0,
        status          TEXT DEFAULT 'running',  -- running / done / error
        error_msg       TEXT,
        started_at      TEXT DEFAULT (datetime('now')),
        finished_at     TEXT
    );

    CREATE TABLE IF NOT EXISTS trades (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id          INTEGER NOT NULL REFERENCES backtest_runs(id),
        strategy_id     TEXT NOT NULL,
        symbol          TEXT NOT NULL,
        sector          TEXT,
        entry_date      TEXT,
        exit_date       TEXT,
        entry_price     REAL,
        exit_price      REAL,
        target_price    REAL,
        stop_price      REAL,
        pnl_pct         REAL,
        exit_reason     TEXT,       -- target / stop / expiry
        hold_days       INTEGER,
        direction       TEXT DEFAULT 'BUY'
    );

    CREATE TABLE IF NOT EXISTS progress (
        id          INTEGER PRIMARY KEY CHECK (id = 1),
        total_strategies_tested  INTEGER DEFAULT 0,
        total_trades_simulated   INTEGER DEFAULT 0,
        strategies_queued        INTEGER DEFAULT 0,
        current_strategy         TEXT,
        current_stock            TEXT,
        status                   TEXT DEFAULT 'idle',
        last_update              TEXT DEFAULT (datetime('now'))
    );

    INSERT OR IGNORE INTO progress (id) VALUES (1);

    CREATE INDEX IF NOT EXISTS idx_runs_strategy ON backtest_runs(strategy_id);
    CREATE INDEX IF NOT EXISTS idx_runs_winrate ON backtest_runs(win_rate);
    CREATE INDEX IF NOT EXISTS idx_runs_pf ON backtest_runs(profit_factor);
    CREATE INDEX IF NOT EXISTS idx_trades_run ON trades(run_id);
    CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol);
    """)
    conn.commit()
    conn.close()
    log.info(f"Database initialized: {DB_PATH}")


# ═════════════════════════════════════════════════════════════════════════════
# 2.  INDICATOR LIBRARY  (pure Python, no pandas dependency for indicators)
# ═════════════════════════════════════════════════════════════════════════════

def ema(values, period):
    if len(values) < period:
        return [None] * len(values)
    result = [None] * (period - 1)
    k = 2.0 / (period + 1)
    s = sum(values[:period]) / period
    result.append(s)
    for i in range(period, len(values)):
        s = values[i] * k + s * (1 - k)
        result.append(s)
    return result

def sma(values, period):
    result = [None] * (period - 1)
    for i in range(period - 1, len(values)):
        result.append(sum(values[i - period + 1:i + 1]) / period)
    return result

def rsi(closes, period=14):
    if len(closes) < period + 1:
        return [None] * len(closes)
    result = [None] * period
    gains, losses = [], []
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0)); losses.append(max(-d, 0))
    ag = sum(gains) / period; al = sum(losses) / period
    result.append(100.0 if al == 0 else 100 - 100 / (1 + ag / al))
    for i in range(period + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (period - 1) + max(d, 0)) / period
        al = (al * (period - 1) + max(-d, 0)) / period
        result.append(100.0 if al == 0 else 100 - 100 / (1 + ag / al))
    return result

def atr(highs, lows, closes, period=14):
    if len(closes) < 2:
        return [None] * len(closes)
    tr = [highs[0] - lows[0]]
    for i in range(1, len(closes)):
        tr.append(max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1])))
    return sma(tr, period)

def macd(closes, fast=12, slow=26, sig=9):
    e_fast = ema(closes, fast); e_slow = ema(closes, slow)
    line = [ef - es if ef is not None and es is not None else None for ef, es in zip(e_fast, e_slow)]
    valid = [v for v in line if v is not None]
    if len(valid) < sig:
        return line, [None]*len(closes), [None]*len(closes)
    sig_vals = ema(valid, sig)
    signal = [None] * len(closes)
    j = 0
    for i in range(len(closes)):
        if line[i] is not None:
            signal[i] = sig_vals[j] if j < len(sig_vals) else None
            j += 1
    hist = [l - s if l is not None and s is not None else None for l, s in zip(line, signal)]
    return line, signal, hist

def bollinger(closes, period=20, num_std=2.0):
    mid = sma(closes, period)
    upper, lower = [], []
    for i in range(len(closes)):
        if mid[i] is None:
            upper.append(None); lower.append(None)
        else:
            w = closes[max(0, i-period+1):i+1]
            std = (sum((x - mid[i])**2 for x in w) / len(w)) ** 0.5
            upper.append(mid[i] + num_std * std)
            lower.append(mid[i] - num_std * std)
    return upper, mid, lower

def keltner(closes, highs, lows, ema_period=20, atr_period=14, mult=2.0):
    """Keltner Channels: EMA ± mult * ATR."""
    mid = ema(closes, ema_period)
    atr_v = atr(highs, lows, closes, atr_period)
    upper = [m + mult * a if m and a else None for m, a in zip(mid, atr_v)]
    lower = [m - mult * a if m and a else None for m, a in zip(mid, atr_v)]
    return upper, mid, lower

def stochastic(highs, lows, closes, k_period=14, d_period=3):
    """Stochastic %K and %D."""
    k_vals = [None] * (k_period - 1)
    for i in range(k_period - 1, len(closes)):
        h = max(highs[i-k_period+1:i+1])
        l = min(lows[i-k_period+1:i+1])
        k_vals.append(((closes[i] - l) / (h - l) * 100) if h != l else 50)
    d_vals = sma(k_vals[k_period-1:], d_period)
    d_full = [None] * (k_period - 1) + [None] * (d_period - 1) + d_vals
    if len(d_full) < len(closes):
        d_full += [None] * (len(closes) - len(d_full))
    return k_vals, d_full[:len(closes)]

def adx(highs, lows, closes, period=14):
    """Average Directional Index."""
    if len(closes) < period + 1:
        return [None] * len(closes)
    plus_dm = []; minus_dm = []; tr_vals = []
    for i in range(1, len(closes)):
        up = highs[i] - highs[i-1]
        down = lows[i-1] - lows[i]
        plus_dm.append(up if up > down and up > 0 else 0)
        minus_dm.append(down if down > up and down > 0 else 0)
        tr_vals.append(max(highs[i]-lows[i], abs(highs[i]-closes[i-1]), abs(lows[i]-closes[i-1])))
    smooth_tr = sma(tr_vals, period)
    smooth_pdm = sma(plus_dm, period)
    smooth_mdm = sma(minus_dm, period)
    dx_vals = []
    for st, sp, sm in zip(smooth_tr, smooth_pdm, smooth_mdm):
        if st and sp is not None and sm is not None and st > 0:
            pdi = sp / st * 100; mdi = sm / st * 100
            dx_vals.append(abs(pdi - mdi) / (pdi + mdi) * 100 if (pdi + mdi) > 0 else 0)
        else:
            dx_vals.append(None)
    valid_dx = [v for v in dx_vals if v is not None]
    adx_v = sma(valid_dx, period) if len(valid_dx) >= period else []
    result = [None] * len(closes)
    j = len(closes) - len(adx_v)
    for i, v in enumerate(adx_v):
        if j + i < len(result):
            result[j + i] = v
    return result

def vwap_ratio(closes, volumes, period=20):
    """Rolling VWAP ratio (price / VWAP). >1 = above VWAP."""
    result = [None] * (period - 1)
    for i in range(period - 1, len(closes)):
        pv = sum(closes[j]*volumes[j] for j in range(i-period+1, i+1))
        vol = sum(volumes[j] for j in range(i-period+1, i+1))
        vw = pv / vol if vol > 0 else closes[i]
        result.append(closes[i] / vw if vw > 0 else 1.0)
    return result

def volume_profile_va(closes, volumes, bins=30, pct=0.70):
    """Value Area (VAL, POC, VAH)."""
    if not closes or not volumes or len(closes) != len(volumes):
        return None
    mn, mx = min(closes), max(closes)
    if mn == mx: return None
    step = (mx - mn) / bins
    vap = [0.0] * bins
    for c, v in zip(closes, volumes):
        idx = min(int((c - mn) / step), bins - 1)
        vap[idx] += v
    total = sum(vap)
    if total == 0: return None
    poc_bin = vap.index(max(vap))
    poc = mn + (poc_bin + 0.5) * step
    lo_b, hi_b = poc_bin, poc_bin
    cap = vap[poc_bin]
    while cap / total < pct and (lo_b > 0 or hi_b < bins - 1):
        vb = vap[lo_b-1] if lo_b > 0 else 0
        va = vap[hi_b+1] if hi_b < bins-1 else 0
        if vb >= va and lo_b > 0:
            lo_b -= 1; cap += vap[lo_b]
        elif hi_b < bins - 1:
            hi_b += 1; cap += vap[hi_b]
        elif lo_b > 0:
            lo_b -= 1; cap += vap[lo_b]
        else: break
    return (round(mn + lo_b * step, 4), round(poc, 4), round(mn + (hi_b+1) * step, 4))

def detect_divergence(closes, rsi_vals, lookback=20):
    n = len(closes)
    if n < lookback or len(rsi_vals) < n: return None
    sc = closes[-lookback:]; sr = rsi_vals[-lookback:]
    if any(v is None for v in sr): return None
    mid = lookback // 2
    pl1 = min(sc[:mid]); pl2 = min(sc[mid:])
    i1 = sc[:mid].index(pl1); i2 = mid + sc[mid:].index(pl2)
    if pl2 < pl1 and sr[i2] > sr[i1]: return "bullish"
    ph1 = max(sc[:mid]); ph2 = max(sc[mid:])
    ih1 = sc[:mid].index(ph1); ih2 = mid + sc[mid:].index(ph2)
    if ph2 > ph1 and sr[ih2] < sr[ih1]: return "bearish"
    return None

def swing_levels(highs, lows, window=5):
    """Find swing high/low prices."""
    sh, sl = [], []
    n = len(highs)
    for i in range(window, n - window):
        if highs[i] == max(highs[i-window:i+window+1]):
            sh.append(highs[i])
        if lows[i] == min(lows[i-window:i+window+1]):
            sl.append(lows[i])
    return sh, sl

# ── Candlestick Patterns ─────────────────────────────────────────────────────

def is_bullish_engulfing(o, h, l, c, idx):
    if idx < 1: return False
    return c[idx-1] < o[idx-1] and c[idx] > o[idx] and c[idx] > o[idx-1] and o[idx] < c[idx-1]

def is_hammer(o, h, l, c, idx):
    body = abs(c[idx] - o[idx])
    rng = h[idx] - l[idx]
    if rng == 0: return False
    lower_wick = min(o[idx], c[idx]) - l[idx]
    upper_wick = h[idx] - max(o[idx], c[idx])
    return lower_wick >= body * 2 and upper_wick <= body * 0.5 and body / rng <= 0.35

def is_morning_star(o, h, l, c, idx):
    if idx < 2: return False
    b1 = c[idx-2] < o[idx-2] and abs(c[idx-2]-o[idx-2]) / (h[idx-2]-l[idx-2]+1e-9) > 0.5
    b2 = abs(c[idx-1]-o[idx-1]) / (h[idx-1]-l[idx-1]+1e-9) < 0.3
    b3 = c[idx] > o[idx] and c[idx] > (o[idx-2]+c[idx-2])/2
    return b1 and b2 and b3

def is_three_white_soldiers(o, h, l, c, idx):
    if idx < 2: return False
    for i in range(idx-2, idx+1):
        if c[i] <= o[i]: return False
        if i > idx-2 and o[i] <= o[i-1]: return False
        if i > idx-2 and c[i] <= c[i-1]: return False
    return True

def is_doji(o, h, l, c, idx):
    body = abs(c[idx] - o[idx])
    rng = h[idx] - l[idx]
    return rng > 0 and body / rng < 0.1

def is_bearish_engulfing(o, h, l, c, idx):
    if idx < 1: return False
    return c[idx-1] > o[idx-1] and c[idx] < o[idx] and c[idx] < o[idx-1] and o[idx] > c[idx-1]

def consecutive_down_days(closes, idx, max_look=10):
    d = 0
    for i in range(idx, max(idx-max_look, 0), -1):
        if closes[i] < closes[i-1]: d += 1
        else: break
    return d

def consecutive_up_days(closes, idx, max_look=10):
    d = 0
    for i in range(idx, max(idx-max_look, 0), -1):
        if closes[i] > closes[i-1]: d += 1
        else: break
    return d

# ═════════════════════════════════════════════════════════════════════════════
# 3.  STOCK UNIVERSE
# ═════════════════════════════════════════════════════════════════════════════

def fetch_sp500():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", {"id": "constituents"})
    if not table:
        table = soup.find("table", class_="wikitable")
    if not table: return []
    rows = table.find_all("tr")[1:]
    result = []
    for row in rows:
        cols = row.find_all("td")
        if len(cols) >= 4:
            sym = cols[0].text.strip().replace(".", "-")
            name = cols[1].text.strip()
            sector = cols[3].text.strip() if len(cols) > 3 else ""
            if sym:
                result.append({"symbol": sym, "name": name, "sector": sector})
    return result

def download_price_data(symbols, period="1y"):
    """Download OHLCV for a list of symbols. Returns dict[sym] -> {closes, highs, lows, opens, volumes, dates}."""
    log.info(f"Downloading price data for {len(symbols)} stocks ({period})...")
    data = yf.download(
        symbols, period=period, interval="1d",
        auto_adjust=True, threads=True, progress=False,
    )
    if data.empty:
        return {}
    import pandas as pd
    multi = isinstance(data.columns, pd.MultiIndex)
    result = {}
    for sym in symbols:
        try:
            if multi:
                cl = data["Close"][sym].dropna()
                hi = data["High"][sym].dropna()
                lo = data["Low"][sym].dropna()
                op = data["Open"][sym].dropna()
                vo = data["Volume"][sym].dropna()
            else:
                cl = data["Close"].dropna()
                hi = data["High"].dropna()
                lo = data["Low"].dropna()
                op = data["Open"].dropna()
                vo = data["Volume"].dropna()
            if len(cl) < 200:
                continue
            result[sym] = {
                "closes": [float(x) for x in cl.values],
                "highs": [float(x) for x in hi.values],
                "lows": [float(x) for x in lo.values],
                "opens": [float(x) for x in op.values],
                "volumes": [float(x) for x in vo.values],
                "dates": [d.strftime("%Y-%m-%d") for d in cl.index],
            }
        except Exception:
            continue
    log.info(f"Got data for {len(result)} stocks")
    return result

# ═════════════════════════════════════════════════════════════════════════════
# 4.  STRATEGY DEFINITION FRAMEWORK
# ═════════════════════════════════════════════════════════════════════════════

class StrategySignal:
    __slots__ = ("direction", "entry", "target", "stop", "title", "trailing", "max_hold")
    def __init__(self, direction, entry, target, stop, title, trailing=False, max_hold=20):
        self.direction = direction
        self.entry = entry
        self.target = target
        self.stop = stop
        self.title = title
        self.trailing = trailing
        self.max_hold = max_hold


def _check_rr(entry, target, stop, min_rr=2.0):
    risk = entry - stop; reward = target - entry
    return risk > 0 and reward > 0 and reward / risk >= min_rr


def precompute_indicators(closes, highs, lows, opens, volumes):
    """Precompute all indicators once for a stock. Returns a dict."""
    n = len(closes)
    ind = {}
    ind["rsi14"] = rsi(closes, 14)
    ind["rsi7"] = rsi(closes, 7)
    ind["rsi21"] = rsi(closes, 21)
    ind["ema9"] = ema(closes, 9)
    ind["ema12"] = ema(closes, 12)
    ind["ema21"] = ema(closes, 21)
    ind["ema50"] = ema(closes, 50)
    ind["ema100"] = ema(closes, 100)
    ind["ema200"] = ema(closes, 200)
    ind["sma10"] = sma(closes, 10)
    ind["sma20"] = sma(closes, 20)
    ind["sma50"] = sma(closes, 50)
    ind["sma200"] = sma(closes, 200)
    ind["atr14"] = atr(highs, lows, closes, 14)
    ind["atr7"] = atr(highs, lows, closes, 7)
    ind["atr21"] = atr(highs, lows, closes, 21)
    ind["macd_line"], ind["macd_signal"], ind["macd_hist"] = macd(closes)
    ind["bb_upper20"], ind["bb_mid20"], ind["bb_lower20"] = bollinger(closes, 20, 2.0)
    ind["bb_upper20_1"], _, ind["bb_lower20_1"] = bollinger(closes, 20, 1.0)
    ind["kelt_upper"], ind["kelt_mid"], ind["kelt_lower"] = keltner(closes, highs, lows)
    ind["stoch_k"], ind["stoch_d"] = stochastic(highs, lows, closes)
    ind["adx14"] = adx(highs, lows, closes, 14)
    ind["vwap_r20"] = vwap_ratio(closes, volumes, 20)
    ind["vol_sma20"] = sma(volumes, 20)
    return ind


def _g(ind, key, idx, default=None):
    """Safe get from precomputed indicator at index."""
    vals = ind.get(key)
    if vals is None or idx >= len(vals) or vals[idx] is None:
        return default
    return vals[idx]


# ═════════════════════════════════════════════════════════════════════════════
# 5.  STRATEGY FAMILIES  —  Each generates signals at bar `idx`
# ═════════════════════════════════════════════════════════════════════════════

def strat_ema_pullback(closes, highs, lows, opens, volumes, ind, idx, params):
    """EMA Pullback: price pulls back to a fast EMA in an uptrend."""
    fast = params["fast_ema"]        # e.g. 21, 50
    slow = params["slow_ema"]        # e.g. 200
    rsi_key = params.get("rsi_key", "rsi14")
    rsi_max = params["rsi_max"]      # e.g. 40, 45, 50
    proximity_pct = params.get("proximity_pct", 2.0)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    trail = params.get("trail", False)
    max_hold = params.get("max_hold", 20)

    c = closes[idx]; ef = _g(ind, f"ema{fast}", idx); es = _g(ind, f"ema{slow}", idx)
    r = _g(ind, rsi_key, idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if ef is None or es is None: return None
    if c <= es or ef <= es: return None
    if r >= rsi_max: return None
    if abs(c - ef) / c * 100 > proximity_pct: return None
    if c < ef * (1 - proximity_pct/100): return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = es - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, f"EMA{fast} Pullback", trail, max_hold)


def strat_vp_bounce(closes, highs, lows, opens, volumes, ind, idx, params):
    """Volume Profile Value Area Low bounce."""
    lookback = params.get("vp_lookback", 60)
    rsi_max = params.get("rsi_max", 45)
    stop_mult = params.get("stop_mult", 2.0)
    min_rr = params.get("min_rr", 1.5)
    max_hold = params.get("max_hold", 20)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if e200 is None or c <= e200: return None
    if r >= rsi_max: return None

    start = max(0, idx - lookback)
    vp = volume_profile_va(closes[start:idx+1], volumes[start:idx+1])
    if vp is None: return None
    val, poc, vah = vp
    if c > val * 1.03: return None

    bb_l = _g(ind, "bb_lower20", idx, c * 0.95)
    target = vah
    stop = bb_l - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "VP VAL Bounce", False, max_hold)


def strat_engulfing(closes, highs, lows, opens, volumes, ind, idx, params):
    """Bullish engulfing reversal at oversold."""
    rsi_max = params.get("rsi_max", 40)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    require_above_200 = params.get("above_200", True)
    max_hold = params.get("max_hold", 15)

    if idx < 2: return None
    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if require_above_200 and (e200 is None or c <= e200): return None
    if r >= rsi_max: return None
    if not is_bullish_engulfing(opens, highs, lows, closes, idx): return None

    e21 = _g(ind, "ema21", idx, c)
    recent_high = max(highs[max(0,idx-20):idx+1])
    target = max(e21 if e21 > c * 1.03 else recent_high * 0.98, c * 1.04)
    stop = lows[idx] - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Bullish Engulfing", False, max_hold)


def strat_hammer(closes, highs, lows, opens, volumes, ind, idx, params):
    """Hammer candle at support."""
    rsi_max = params.get("rsi_max", 45)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 15)

    if idx < 2: return None
    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if e200 is None or c <= e200 * 0.97: return None
    if r >= rsi_max: return None
    if not is_hammer(opens, highs, lows, closes, idx): return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = lows[idx] - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Hammer Reversal", False, max_hold)


def strat_morning_star(closes, highs, lows, opens, volumes, ind, idx, params):
    """Morning star reversal."""
    rsi_max = params.get("rsi_max", 45)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 15)

    if idx < 3: return None
    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if e200 is None or c <= e200 * 0.95: return None
    if r >= rsi_max: return None
    if not is_morning_star(opens, highs, lows, closes, idx): return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = min(lows[idx], lows[idx-1], lows[idx-2]) - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Morning Star", False, max_hold)


def strat_three_white(closes, highs, lows, opens, volumes, ind, idx, params):
    """Three white soldiers."""
    min_rr = params.get("min_rr", 2.0)
    stop_mult = params.get("stop_mult", 1.5)
    max_hold = params.get("max_hold", 15)

    if idx < 3: return None
    c = closes[idx]; a = _g(ind, "atr14", idx, c*0.02)
    e200 = _g(ind, "ema200", idx)
    if e200 is None or c <= e200 * 0.95: return None
    if not is_three_white_soldiers(opens, highs, lows, closes, idx): return None

    target = c + a * 4.0
    stop = min(lows[idx-2:idx+1]) - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Three White Soldiers", False, max_hold)


def strat_rsi_oversold_ema(closes, highs, lows, opens, volumes, ind, idx, params):
    """RSI oversold at EMA support."""
    ema_key = params.get("ema_key", "ema50")
    rsi_max = params.get("rsi_max", 40)
    proximity_pct = params.get("proximity_pct", 2.5)
    stop_mult = params.get("stop_mult", 0.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 20)

    c = closes[idx]; e = _g(ind, ema_key, idx); e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if e is None or e200 is None: return None
    if c <= e200 or e <= e200: return None
    if r >= rsi_max: return None
    if abs(c - e) / c * 100 > proximity_pct: return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = max(recent_high, c * 1.05)
    stop = e - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, f"RSI Oversold @ {ema_key.upper()}", False, max_hold)


def strat_divergence(closes, highs, lows, opens, volumes, ind, idx, params):
    """Bullish RSI divergence."""
    rsi_max = params.get("rsi_max", 40)
    lookback = params.get("div_lookback", 20)
    stop_mult = params.get("stop_mult", 2.0)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 20)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if e200 is None or c <= e200: return None
    if r >= rsi_max: return None
    rp = _g(ind, "rsi14", idx-1, r)
    if r <= rp: return None  # RSI should be turning up

    recent_low = min(lows[max(0,idx-20):idx+1])
    if c > recent_low * 1.01: return None

    rsi_vals = ind.get("rsi14", [])
    div = detect_divergence(closes[:idx+1], rsi_vals[:idx+1], lookback)
    if div != "bullish": return None

    e21 = _g(ind, "ema21", idx, c)
    target = max(e21, c * 1.05)
    stop = recent_low - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Bullish RSI Divergence", False, max_hold)


def strat_swing_failure(closes, highs, lows, opens, volumes, ind, idx, params):
    """Swing failure / false breakdown."""
    rsi_max = params.get("rsi_max", 50)
    stop_mult = params.get("stop_mult", 0.3)
    min_rr = params.get("min_rr", 2.0)
    trail = params.get("trail", True)
    max_hold = params.get("max_hold", 15)

    if idx < 10: return None
    c = closes[idx]; a = _g(ind, "atr14", idx, c*0.02)
    r = _g(ind, "rsi14", idx, 50); rp = _g(ind, "rsi14", idx-1, r)
    five_low = min(lows[max(0,idx-4):idx+1])
    prev_low = min(lows[max(0,idx-9):max(0,idx-4)])
    if five_low >= prev_low * 0.998: return None
    if c <= prev_low: return None
    if closes[idx] <= closes[idx-1]: return None
    if r >= rsi_max or r <= rp: return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = five_low - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Swing Failure", trail, max_hold)


def strat_oversold_bounce(closes, highs, lows, opens, volumes, ind, idx, params):
    """Oversold multi-day selloff bounce."""
    min_down_days = params.get("min_down_days", 3)
    rsi_max = params.get("rsi_max", 40)
    stop_mult = params.get("stop_mult", 2.0)
    min_rr = params.get("min_rr", 1.8)
    max_hold = params.get("max_hold", 15)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if e200 is None or c <= e200: return None
    if r >= rsi_max: return None
    dd = consecutive_down_days(closes, idx)
    if dd < min_down_days: return None

    bb_m = _g(ind, "bb_mid20", idx, c * 1.02)
    target = bb_m
    stop = c - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, f"Oversold Bounce ({dd}d)", False, max_hold)


def strat_bb_squeeze(closes, highs, lows, opens, volumes, ind, idx, params):
    """Bollinger Band squeeze breakout — BB inside Keltner, then expansion."""
    lookback = params.get("squeeze_lookback", 6)
    min_rr = params.get("min_rr", 2.0)
    stop_mult = params.get("stop_mult", 1.5)
    max_hold = params.get("max_hold", 20)

    if idx < lookback + 1: return None
    c = closes[idx]; a = _g(ind, "atr14", idx, c*0.02)
    e200 = _g(ind, "ema200", idx)
    if e200 is None or c <= e200: return None

    # Check squeeze: BB was inside Keltner for `lookback` bars
    squeeze_count = 0
    for i in range(idx - lookback, idx):
        bb_u = _g(ind, "bb_upper20", i); bb_l = _g(ind, "bb_lower20", i)
        kt_u = _g(ind, "kelt_upper", i); kt_l = _g(ind, "kelt_lower", i)
        if bb_u and bb_l and kt_u and kt_l and bb_u < kt_u and bb_l > kt_l:
            squeeze_count += 1

    if squeeze_count < lookback - 1: return None  # must be in squeeze recently

    # Now check if expansion started (BB breaks out of Keltner)
    bb_u = _g(ind, "bb_upper20", idx); kt_u = _g(ind, "kelt_upper", idx)
    if bb_u is None or kt_u is None: return None
    if bb_u <= kt_u: return None  # still in squeeze

    # Bullish if price above mid + MACD positive
    bb_m = _g(ind, "bb_mid20", idx, c)
    mh = _g(ind, "macd_hist", idx, 0)
    if c <= bb_m or mh <= 0: return None

    target = c + a * 3.0
    stop = bb_m - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "BB Squeeze Breakout", True, max_hold)


def strat_mean_reversion_bb(closes, highs, lows, opens, volumes, ind, idx, params):
    """Mean reversion from lower Bollinger Band."""
    rsi_max = params.get("rsi_max", 35)
    stop_mult = params.get("stop_mult", 1.0)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 15)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    bb_l = _g(ind, "bb_lower20", idx); bb_m = _g(ind, "bb_mid20", idx)
    if e200 is None or bb_l is None or bb_m is None: return None
    if c <= e200 * 0.95: return None
    if r >= rsi_max: return None
    if c > bb_l * 1.01: return None  # must be at or below lower band

    target = bb_m
    stop = bb_l - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "BB Mean Reversion", False, max_hold)


def strat_200ema_bounce(closes, highs, lows, opens, volumes, ind, idx, params):
    """Bounce off 200 EMA."""
    rsi_max = params.get("rsi_max", 50)
    proximity_pct = params.get("proximity_pct", 1.5)
    stop_mult = params.get("stop_mult", 0.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 25)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if e200 is None: return None
    if abs(c - e200) / c * 100 > proximity_pct: return None
    if c < e200 * (1 - proximity_pct/100): return None
    if r >= rsi_max or r < 25: return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = max(recent_high, c * 1.05)
    stop = e200 - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "200 EMA Bounce", False, max_hold)


def strat_volume_surge(closes, highs, lows, opens, volumes, ind, idx, params):
    """Volume surge reversal."""
    vol_mult = params.get("vol_mult", 1.5)
    rsi_max = params.get("rsi_max", 50)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 20)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    vs20 = _g(ind, "vol_sma20", idx, 1)
    if e200 is None or c <= e200: return None
    if r >= rsi_max: return None
    if vs20 <= 0: return None
    if volumes[idx] / vs20 < vol_mult: return None
    if closes[idx] <= closes[idx-1]: return None  # must be green

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = lows[idx] - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, f"Volume Surge {volumes[idx]/vs20:.1f}x", False, max_hold)


def strat_power_trend(closes, highs, lows, opens, volumes, ind, idx, params):
    """Power trend: EMA ribbon stacked, pullback to fast EMA."""
    fast = params.get("fast_ema", 21)
    mid = params.get("mid_ema", 50)
    rsi_min = params.get("rsi_min", 30)
    rsi_max = params.get("rsi_max", 55)
    stop_mult = params.get("stop_mult", 1.0)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 15)

    c = closes[idx]
    e9 = _g(ind, "ema9", idx); e_fast = _g(ind, f"ema{fast}", idx)
    e_mid = _g(ind, f"ema{mid}", idx); e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    if any(v is None for v in [e9, e_fast, e_mid, e200]): return None
    if not (e9 > e_fast > e_mid > e200): return None
    if c > e_fast * 1.005: return None
    if c < e_mid * 0.99: return None
    if not (rsi_min <= r <= rsi_max): return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = e_fast - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, f"Power Trend EMA{fast}", False, max_hold)


def strat_golden_cross_pullback(closes, highs, lows, opens, volumes, ind, idx, params):
    """Recent golden cross (50 crosses above 200) + pullback."""
    lookback = params.get("cross_lookback", 20)
    rsi_max = params.get("rsi_max", 50)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 25)

    if idx < lookback + 1: return None
    c = closes[idx]; a = _g(ind, "atr14", idx, c*0.02)
    r = _g(ind, "rsi14", idx, 50)
    e50_now = _g(ind, "ema50", idx); e200_now = _g(ind, "ema200", idx)
    if e50_now is None or e200_now is None: return None
    if e50_now <= e200_now: return None
    if r >= rsi_max: return None

    # Check that 50 was below 200 within lookback
    crossed = False
    for i in range(max(0, idx - lookback), idx):
        e50_i = _g(ind, "ema50", i); e200_i = _g(ind, "ema200", i)
        if e50_i and e200_i and e50_i < e200_i:
            crossed = True
            break
    if not crossed: return None

    # Price should be pulling back near 50 EMA
    if abs(c - e50_now) / c * 100 > 3.0: return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = e200_now - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Golden Cross Pullback", False, max_hold)


def strat_stochastic_oversold(closes, highs, lows, opens, volumes, ind, idx, params):
    """Stochastic oversold reversal."""
    k_max = params.get("k_max", 20)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 15)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    a = _g(ind, "atr14", idx, c*0.02)
    k = _g(ind, "stoch_k", idx, 50); d = _g(ind, "stoch_d", idx, 50)
    k_prev = _g(ind, "stoch_k", idx-1, 50) if idx > 0 else 50
    if e200 is None or c <= e200: return None
    if k >= k_max: return None
    if k <= k_prev: return None  # must be turning up
    if k <= d: return None       # %K must cross above %D

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = min(lows[max(0,idx-3):idx+1]) - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Stochastic Oversold", False, max_hold)


def strat_adx_trend_entry(closes, highs, lows, opens, volumes, ind, idx, params):
    """Strong trend entry: ADX > threshold, price at EMA."""
    adx_min = params.get("adx_min", 25)
    ema_key = params.get("ema_key", "ema21")
    proximity_pct = params.get("proximity_pct", 2.0)
    stop_mult = params.get("stop_mult", 1.0)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 20)

    c = closes[idx]; e = _g(ind, ema_key, idx); e200 = _g(ind, "ema200", idx)
    a = _g(ind, "atr14", idx, c*0.02); adx_v = _g(ind, "adx14", idx, 0)
    if e is None or e200 is None: return None
    if c <= e200: return None
    if adx_v < adx_min: return None
    if abs(c - e) / c * 100 > proximity_pct: return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = e - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, f"ADX Trend @ {ema_key.upper()}", False, max_hold)


def strat_vwap_reclaim(closes, highs, lows, opens, volumes, ind, idx, params):
    """VWAP reclaim: price crosses back above VWAP after being below."""
    rsi_max = params.get("rsi_max", 55)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 15)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    a = _g(ind, "atr14", idx, c*0.02); r = _g(ind, "rsi14", idx, 50)
    vr = _g(ind, "vwap_r20", idx, 1.0)
    vr_prev = _g(ind, "vwap_r20", idx-1, 1.0) if idx > 0 else 1.0
    if e200 is None or c <= e200: return None
    if r >= rsi_max: return None
    if vr_prev >= 1.0: return None   # was above VWAP before
    if vr < 1.0: return None         # must now be at or above
    if closes[idx] <= closes[idx-1]: return None  # green candle

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = lows[idx] - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "VWAP Reclaim", False, max_hold)


def strat_double_bottom(closes, highs, lows, opens, volumes, ind, idx, params):
    """Double bottom pattern near support."""
    lookback = params.get("lookback", 30)
    tolerance_pct = params.get("tolerance_pct", 2.0)
    rsi_max = params.get("rsi_max", 45)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 20)

    if idx < lookback: return None
    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    a = _g(ind, "atr14", idx, c*0.02); r = _g(ind, "rsi14", idx, 50)
    if e200 is None or c <= e200 * 0.95: return None
    if r >= rsi_max: return None

    # Find two lows in the lookback window
    seg = lows[idx-lookback:idx+1]
    mid = lookback // 2
    low1 = min(seg[:mid]); low2 = min(seg[mid:])
    # Must be at roughly same level
    if low1 == 0: return None
    if abs(low1 - low2) / low1 * 100 > tolerance_pct: return None
    # Price must be near the second bottom and recovering
    if c > low2 * 1.03: return None  # not too far from bottom
    if closes[idx] <= closes[idx-1]: return None  # must be green

    neckline = max(highs[idx-lookback:idx+1])
    target = min(neckline, c * 1.08)
    stop = min(low1, low2) - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Double Bottom", False, max_hold)


def strat_gap_recovery(closes, highs, lows, opens, volumes, ind, idx, params):
    """Gap down recovery: opens below prev close, reclaims by close."""
    min_gap_pct = params.get("min_gap_pct", 1.0)
    rsi_max = params.get("rsi_max", 50)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 15)

    if idx < 1: return None
    c = closes[idx]; o = opens[idx]; prev_c = closes[idx-1]
    e200 = _g(ind, "ema200", idx); a = _g(ind, "atr14", idx, c*0.02)
    r = _g(ind, "rsi14", idx, 50)
    if e200 is None or c <= e200 * 0.95: return None
    if r >= rsi_max: return None
    gap_pct = (prev_c - o) / prev_c * 100
    if gap_pct < min_gap_pct: return None  # must gap down enough
    if c < prev_c * 0.995: return None      # must reclaim most of the gap

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = lows[idx] - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Gap Recovery", False, max_hold)


def strat_keltner_bounce(closes, highs, lows, opens, volumes, ind, idx, params):
    """Bounce off lower Keltner Channel."""
    rsi_max = params.get("rsi_max", 40)
    stop_mult = params.get("stop_mult", 1.0)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 15)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    a = _g(ind, "atr14", idx, c*0.02); r = _g(ind, "rsi14", idx, 50)
    kl = _g(ind, "kelt_lower", idx); km = _g(ind, "kelt_mid", idx)
    if e200 is None or c <= e200 * 0.95: return None
    if kl is None or km is None: return None
    if r >= rsi_max: return None
    if c > kl * 1.01: return None  # must be at or below lower channel

    target = km
    stop = kl - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Keltner Bounce", False, max_hold)


def strat_wide_range_reversal(closes, highs, lows, opens, volumes, ind, idx, params):
    """Wide range reversal bar (Aura concept)."""
    body_pct_min = params.get("body_pct_min", 1.0)
    close_pos_min = params.get("close_pos_min", 55)
    min_down_days = params.get("min_down_days", 1)
    rsi_max = params.get("rsi_max", 55)
    vol_mult = params.get("vol_mult", 1.0)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 1.5)
    max_hold = params.get("max_hold", 15)

    c = closes[idx]; o = opens[idx]; e200 = _g(ind, "ema200", idx)
    r = _g(ind, "rsi14", idx, 50); a = _g(ind, "atr14", idx, c*0.02)
    vs20 = _g(ind, "vol_sma20", idx, 1)
    if e200 is None or c <= e200: return None
    if r >= rsi_max: return None
    if vs20 > 0 and volumes[idx] / vs20 < vol_mult: return None

    dd = consecutive_down_days(closes, idx-1) if idx > 0 else 0  # days before today
    if dd < min_down_days: return None
    if c <= o: return None  # must be green
    body_pct = abs(c - o) / c * 100
    if body_pct < body_pct_min: return None
    day_range = highs[idx] - lows[idx]
    close_pos = (c - lows[idx]) / day_range * 100 if day_range > 0 else 50
    if close_pos < close_pos_min: return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high if recent_high > c * 1.02 else c + a * 3.0
    stop = lows[idx] - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, "Wide Range Reversal", False, max_hold)


def strat_multi_indicator_confluence(closes, highs, lows, opens, volumes, ind, idx, params):
    """Multi-indicator confluence — requires N out of M conditions to be true."""
    min_conditions = params.get("min_conditions", 4)
    rsi_max = params.get("rsi_max", 45)
    stop_mult = params.get("stop_mult", 1.5)
    min_rr = params.get("min_rr", 2.0)
    max_hold = params.get("max_hold", 20)

    c = closes[idx]; e200 = _g(ind, "ema200", idx)
    if e200 is None or c <= e200: return None
    a = _g(ind, "atr14", idx, c*0.02)

    score = 0
    # 1. RSI oversold
    r = _g(ind, "rsi14", idx, 50)
    if r < rsi_max: score += 1
    # 2. Near a key EMA
    e50 = _g(ind, "ema50", idx, c * 2)
    if abs(c - e50) / c * 100 < 3: score += 1
    # 3. MACD histogram positive or turning
    mh = _g(ind, "macd_hist", idx, 0)
    mh_prev = _g(ind, "macd_hist", idx-1, 0) if idx > 0 else 0
    if mh > mh_prev: score += 1
    # 4. At lower Bollinger
    bb_l = _g(ind, "bb_lower20", idx, c * 0.9)
    if c <= bb_l * 1.02: score += 1
    # 5. Volume above average
    vs20 = _g(ind, "vol_sma20", idx, 1)
    if vs20 > 0 and volumes[idx] / vs20 >= 1.2: score += 1
    # 6. Stochastic oversold
    k = _g(ind, "stoch_k", idx, 50)
    if k < 25: score += 1
    # 7. Green candle
    if closes[idx] > closes[idx-1] if idx > 0 else False: score += 1

    if score < min_conditions: return None

    recent_high = max(highs[max(0,idx-20):idx+1])
    target = recent_high
    stop = c - a * stop_mult
    if not _check_rr(c, target, stop, min_rr): return None
    return StrategySignal("BUY", c, target, stop, f"Confluence ({score}/7)", False, max_hold)


# ═════════════════════════════════════════════════════════════════════════════
# 6.  STRATEGY PARAMETER GRID  —  Generates all combinations to test
# ═════════════════════════════════════════════════════════════════════════════

STRATEGY_REGISTRY = {
    "ema_pullback":      strat_ema_pullback,
    "vp_bounce":         strat_vp_bounce,
    "engulfing":         strat_engulfing,
    "hammer":            strat_hammer,
    "morning_star":      strat_morning_star,
    "three_white":       strat_three_white,
    "rsi_oversold_ema":  strat_rsi_oversold_ema,
    "divergence":        strat_divergence,
    "swing_failure":     strat_swing_failure,
    "oversold_bounce":   strat_oversold_bounce,
    "bb_squeeze":        strat_bb_squeeze,
    "mean_reversion_bb": strat_mean_reversion_bb,
    "200ema_bounce":     strat_200ema_bounce,
    "volume_surge":      strat_volume_surge,
    "power_trend":       strat_power_trend,
    "golden_cross":      strat_golden_cross_pullback,
    "stochastic":        strat_stochastic_oversold,
    "adx_trend":         strat_adx_trend_entry,
    "vwap_reclaim":      strat_vwap_reclaim,
    "double_bottom":     strat_double_bottom,
    "gap_recovery":      strat_gap_recovery,
    "keltner_bounce":    strat_keltner_bounce,
    "wide_range_rev":    strat_wide_range_reversal,
    "confluence":        strat_multi_indicator_confluence,
}

def _param_combos(grid: dict) -> list:
    """All combinations of a parameter grid."""
    keys = sorted(grid.keys())
    vals = [grid[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def generate_all_strategies():
    """Generate the full list of strategy variations to test."""
    strategies = []

    # ── EMA Pullback variants ────────────────────────────────────────
    for params in _param_combos({
        "fast_ema": [21, 50],
        "slow_ema": [200],
        "rsi_key": ["rsi14"],
        "rsi_max": [35, 40, 45, 50],
        "proximity_pct": [1.5, 2.0, 3.0],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0, 2.5],
        "trail": [True, False],
        "max_hold": [15, 20, 30],
    }):
        strategies.append(("ema_pullback", "EMA Pullback", params))

    # ── VP Bounce variants ───────────────────────────────────────────
    for params in _param_combos({
        "vp_lookback": [40, 60, 90],
        "rsi_max": [40, 45, 50],
        "stop_mult": [1.5, 2.0, 2.5],
        "min_rr": [1.5, 2.0],
        "max_hold": [15, 20, 30],
    }):
        strategies.append(("vp_bounce", "VP Bounce", params))

    # ── Engulfing variants ───────────────────────────────────────────
    for params in _param_combos({
        "rsi_max": [35, 40, 45, 50],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0, 2.5],
        "above_200": [True, False],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("engulfing", "Engulfing", params))

    # ── Hammer variants ──────────────────────────────────────────────
    for params in _param_combos({
        "rsi_max": [40, 45, 50],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("hammer", "Hammer", params))

    # ── Morning Star ─────────────────────────────────────────────────
    for params in _param_combos({
        "rsi_max": [40, 45, 50],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("morning_star", "Morning Star", params))

    # ── Three White Soldiers ─────────────────────────────────────────
    for params in _param_combos({
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("three_white", "Three White Soldiers", params))

    # ── RSI Oversold at EMA ──────────────────────────────────────────
    for params in _param_combos({
        "ema_key": ["ema21", "ema50", "ema100"],
        "rsi_max": [30, 35, 40, 45],
        "proximity_pct": [1.5, 2.5, 3.5],
        "stop_mult": [0.3, 0.5, 1.0],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [15, 20, 25],
    }):
        strategies.append(("rsi_oversold_ema", "RSI Oversold EMA", params))

    # ── Divergence ───────────────────────────────────────────────────
    for params in _param_combos({
        "rsi_max": [35, 40, 45],
        "div_lookback": [15, 20, 30],
        "stop_mult": [1.5, 2.0, 2.5],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [15, 20, 25],
    }):
        strategies.append(("divergence", "RSI Divergence", params))

    # ── Swing Failure ────────────────────────────────────────────────
    for params in _param_combos({
        "rsi_max": [45, 50, 55],
        "stop_mult": [0.3, 0.5, 1.0],
        "min_rr": [1.5, 2.0, 2.5],
        "trail": [True, False],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("swing_failure", "Swing Failure", params))

    # ── Oversold Bounce ──────────────────────────────────────────────
    for params in _param_combos({
        "min_down_days": [3, 4, 5],
        "rsi_max": [30, 35, 40, 45],
        "stop_mult": [1.5, 2.0, 2.5],
        "min_rr": [1.5, 2.0],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("oversold_bounce", "Oversold Bounce", params))

    # ── BB Squeeze ───────────────────────────────────────────────────
    for params in _param_combos({
        "squeeze_lookback": [4, 6, 8],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [15, 20, 25],
    }):
        strategies.append(("bb_squeeze", "BB Squeeze", params))

    # ── Mean Reversion BB ────────────────────────────────────────────
    for params in _param_combos({
        "rsi_max": [25, 30, 35, 40],
        "stop_mult": [0.5, 1.0, 1.5],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("mean_reversion_bb", "Mean Reversion BB", params))

    # ── 200 EMA Bounce ───────────────────────────────────────────────
    for params in _param_combos({
        "rsi_max": [40, 50, 55],
        "proximity_pct": [1.0, 1.5, 2.0],
        "stop_mult": [0.3, 0.5, 1.0],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [15, 20, 30],
    }):
        strategies.append(("200ema_bounce", "200 EMA Bounce", params))

    # ── Volume Surge ─────────────────────────────────────────────────
    for params in _param_combos({
        "vol_mult": [1.5, 2.0, 2.5],
        "rsi_max": [40, 50, 55],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [15, 20, 25],
    }):
        strategies.append(("volume_surge", "Volume Surge", params))

    # ── Power Trend ──────────────────────────────────────────────────
    for params in _param_combos({
        "fast_ema": [9, 21],
        "mid_ema": [50],
        "rsi_min": [25, 30, 35],
        "rsi_max": [50, 55, 60],
        "stop_mult": [0.5, 1.0, 1.5],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("power_trend", "Power Trend", params))

    # ── Golden Cross Pullback ────────────────────────────────────────
    for params in _param_combos({
        "cross_lookback": [15, 20, 30],
        "rsi_max": [45, 50, 55],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0],
        "max_hold": [15, 20, 30],
    }):
        strategies.append(("golden_cross", "Golden Cross", params))

    # ── Stochastic Oversold ──────────────────────────────────────────
    for params in _param_combos({
        "k_max": [15, 20, 25],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("stochastic", "Stochastic", params))

    # ── ADX Trend ────────────────────────────────────────────────────
    for params in _param_combos({
        "adx_min": [20, 25, 30],
        "ema_key": ["ema21", "ema50"],
        "proximity_pct": [1.5, 2.0, 3.0],
        "stop_mult": [0.5, 1.0, 1.5],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [15, 20],
    }):
        strategies.append(("adx_trend", "ADX Trend", params))

    # ── VWAP Reclaim ─────────────────────────────────────────────────
    for params in _param_combos({
        "rsi_max": [45, 50, 55],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("vwap_reclaim", "VWAP Reclaim", params))

    # ── Double Bottom ────────────────────────────────────────────────
    for params in _param_combos({
        "lookback": [20, 30, 40],
        "tolerance_pct": [1.5, 2.0, 3.0],
        "rsi_max": [40, 45, 50],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0],
        "max_hold": [15, 20, 25],
    }):
        strategies.append(("double_bottom", "Double Bottom", params))

    # ── Gap Recovery ─────────────────────────────────────────────────
    for params in _param_combos({
        "min_gap_pct": [0.5, 1.0, 1.5, 2.0],
        "rsi_max": [45, 50, 55],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("gap_recovery", "Gap Recovery", params))

    # ── Keltner Bounce ───────────────────────────────────────────────
    for params in _param_combos({
        "rsi_max": [35, 40, 45],
        "stop_mult": [0.5, 1.0, 1.5],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("keltner_bounce", "Keltner Bounce", params))

    # ── Wide Range Reversal ──────────────────────────────────────────
    for params in _param_combos({
        "body_pct_min": [0.8, 1.0, 1.5],
        "close_pos_min": [50, 55, 65],
        "min_down_days": [1, 2, 3],
        "rsi_max": [50, 55, 60],
        "vol_mult": [0.8, 1.0, 1.5],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0],
        "max_hold": [10, 15, 20],
    }):
        strategies.append(("wide_range_rev", "Wide Range Reversal", params))

    # ── Multi-Indicator Confluence ───────────────────────────────────
    for params in _param_combos({
        "min_conditions": [3, 4, 5, 6],
        "rsi_max": [40, 45, 50],
        "stop_mult": [1.0, 1.5, 2.0],
        "min_rr": [1.5, 2.0, 2.5],
        "max_hold": [15, 20, 25],
    }):
        strategies.append(("confluence", "Confluence", params))

    log.info(f"Generated {len(strategies)} strategy variations")
    return strategies


def strategy_id(family: str, params: dict) -> str:
    """Deterministic hash for a strategy + params combination."""
    key = json.dumps({"f": family, "p": params}, sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# ═════════════════════════════════════════════════════════════════════════════
# 7.  BACKTESTING ENGINE
# ═════════════════════════════════════════════════════════════════════════════

def backtest_strategy(family: str, func, params: dict, price_data: dict,
                      stock_info: dict, start_bar: int = 200) -> dict:
    """
    Walk-forward backtest of a single strategy across all stocks.
    Returns performance stats + trade list.
    """
    all_trades = []

    for sym, pd_entry in price_data.items():
        closes = pd_entry["closes"]
        highs = pd_entry["highs"]
        lows = pd_entry["lows"]
        opens = pd_entry["opens"]
        volumes = pd_entry["volumes"]
        dates = pd_entry["dates"]
        n = len(closes)
        ind = pd_entry.get("_indicators")
        if ind is None:
            ind = precompute_indicators(closes, highs, lows, opens, volumes)
            pd_entry["_indicators"] = ind

        open_trade = None  # only one open trade per stock at a time

        for idx in range(start_bar, n):
            # Check open trade first
            if open_trade is not None:
                t = open_trade
                # Check stop
                if lows[idx] <= t["stop"]:
                    t["exit_price"] = t["stop"]
                    t["exit_date"] = dates[idx]
                    t["exit_reason"] = "stop"
                    t["hold_days"] = idx - t["_entry_idx"]
                    t["pnl_pct"] = (t["exit_price"] - t["entry_price"]) / t["entry_price"] * 100
                    all_trades.append(t)
                    open_trade = None
                    continue
                # Check target
                if highs[idx] >= t["target"]:
                    t["exit_price"] = t["target"]
                    t["exit_date"] = dates[idx]
                    t["exit_reason"] = "target"
                    t["hold_days"] = idx - t["_entry_idx"]
                    t["pnl_pct"] = (t["exit_price"] - t["entry_price"]) / t["entry_price"] * 100
                    all_trades.append(t)
                    open_trade = None
                    continue
                # Trailing stop: move to breakeven when 50% to target
                if t.get("trailing"):
                    halfway = t["entry_price"] + (t["target"] - t["entry_price"]) * 0.5
                    if highs[idx] >= halfway:
                        t["stop"] = max(t["stop"], t["entry_price"])
                # Check expiry
                max_hold = params.get("max_hold", 20)
                if idx - t["_entry_idx"] >= max_hold:
                    t["exit_price"] = closes[idx]
                    t["exit_date"] = dates[idx]
                    t["exit_reason"] = "expiry"
                    t["hold_days"] = idx - t["_entry_idx"]
                    t["pnl_pct"] = (t["exit_price"] - t["entry_price"]) / t["entry_price"] * 100
                    all_trades.append(t)
                    open_trade = None
                    continue
                continue  # don't open new trade while one is open

            # Generate signal
            sig = func(closes, highs, lows, opens, volumes, ind, idx, params)
            if sig is not None:
                sector = stock_info.get(sym, {}).get("sector", "")
                open_trade = {
                    "symbol": sym,
                    "sector": sector,
                    "entry_date": dates[idx],
                    "entry_price": sig.entry,
                    "target": sig.target,
                    "stop": sig.stop,
                    "trailing": sig.trailing,
                    "_entry_idx": idx,
                    "direction": "BUY",
                }

        # Close any remaining open trade at last bar
        if open_trade is not None:
            t = open_trade
            t["exit_price"] = closes[-1]
            t["exit_date"] = dates[-1]
            t["exit_reason"] = "expiry"
            t["hold_days"] = n - 1 - t["_entry_idx"]
            t["pnl_pct"] = (t["exit_price"] - t["entry_price"]) / t["entry_price"] * 100
            all_trades.append(t)

    # ── Compute stats ────────────────────────────────────────────────
    total = len(all_trades)
    if total == 0:
        return {"total_trades": 0}

    wins = [t for t in all_trades if t["pnl_pct"] > 0]
    losses = [t for t in all_trades if t["pnl_pct"] <= 0]
    win_pnls = [t["pnl_pct"] for t in wins]
    loss_pnls = [t["pnl_pct"] for t in losses]
    all_pnls = [t["pnl_pct"] for t in all_trades]

    wr = len(wins) / total * 100
    avg_win = sum(win_pnls) / len(win_pnls) if win_pnls else 0
    avg_loss = sum(loss_pnls) / len(loss_pnls) if loss_pnls else 0
    avg_pnl = sum(all_pnls) / total
    gross_profit = sum(win_pnls) if win_pnls else 0
    gross_loss = abs(sum(loss_pnls)) if loss_pnls else 0
    pf = gross_profit / gross_loss if gross_loss > 0 else 99.9
    avg_hold = sum(t["hold_days"] for t in all_trades) / total

    # Expectancy
    expectancy = (wr/100 * avg_win) + ((1 - wr/100) * avg_loss)

    # Drawdown (simple cumulative)
    balance = 100000.0
    peak = balance
    max_dd = 0
    for t in all_trades:
        balance *= (1 + t["pnl_pct"] / 100)
        peak = max(peak, balance)
        dd = (peak - balance) / peak * 100
        max_dd = max(max_dd, dd)

    total_return = (balance - 100000) / 100000 * 100

    # Streaks
    max_win_streak = max_loss_streak = cur_win = cur_loss = 0
    for t in all_trades:
        if t["pnl_pct"] > 0:
            cur_win += 1; cur_loss = 0
            max_win_streak = max(max_win_streak, cur_win)
        else:
            cur_loss += 1; cur_win = 0
            max_loss_streak = max(max_loss_streak, cur_loss)

    target_exits = sum(1 for t in all_trades if t["exit_reason"] == "target")
    stop_exits = sum(1 for t in all_trades if t["exit_reason"] == "stop")
    expiry_exits = sum(1 for t in all_trades if t["exit_reason"] == "expiry")

    # Simple Sharpe approximation (daily-ish)
    if len(all_pnls) > 1:
        mean_r = sum(all_pnls) / len(all_pnls)
        std_r = (sum((r - mean_r)**2 for r in all_pnls) / (len(all_pnls)-1)) ** 0.5
        sharpe = mean_r / std_r * (252**0.5) if std_r > 0 else 0
    else:
        sharpe = 0

    return {
        "total_trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(wr, 2),
        "avg_win_pct": round(avg_win, 3),
        "avg_loss_pct": round(avg_loss, 3),
        "avg_pnl_pct": round(avg_pnl, 3),
        "profit_factor": round(pf, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "total_return_pct": round(total_return, 2),
        "avg_hold_days": round(avg_hold, 1),
        "expectancy": round(expectancy, 3),
        "sharpe_ratio": round(sharpe, 3),
        "best_trade_pct": round(max(all_pnls), 2) if all_pnls else 0,
        "worst_trade_pct": round(min(all_pnls), 2) if all_pnls else 0,
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "target_exits": target_exits,
        "stop_exits": stop_exits,
        "expiry_exits": expiry_exits,
        "trades": all_trades,
    }


# ═════════════════════════════════════════════════════════════════════════════
# 8.  CONTINUOUS RUNNER
# ═════════════════════════════════════════════════════════════════════════════

def update_progress(conn, **kw):
    sets = ", ".join(f"{k}=?" for k in kw)
    vals = list(kw.values())
    conn.execute(f"UPDATE progress SET {sets}, last_update=datetime('now') WHERE id=1", vals)
    conn.commit()


def run_engine():
    """Main loop: generate strategies, backtest, store results."""
    init_db()
    conn = _get_db()

    # ── Check how many we've already done ───────────────────────────
    done_ids = set(r[0] for r in conn.execute("SELECT DISTINCT strategy_id FROM backtest_runs WHERE status='done'").fetchall())
    log.info(f"Already completed: {len(done_ids)} strategies")

    update_progress(conn, status="fetching_stocks", current_strategy="Loading S&P 500...")

    # ── Fetch S&P 500 ───────────────────────────────────────────────
    log.info("Fetching S&P 500 constituents...")
    sp500 = fetch_sp500()
    if not sp500:
        log.error("Failed to fetch S&P 500 list")
        return
    stock_info = {s["symbol"]: s for s in sp500}
    symbols = sorted(stock_info.keys())
    log.info(f"Got {len(symbols)} S&P 500 stocks")

    # ── Download price data ─────────────────────────────────────────
    update_progress(conn, status="downloading_data", current_strategy="Downloading 1Y data...")
    price_data = download_price_data(symbols, period="1y")
    if not price_data:
        log.error("No price data downloaded")
        return
    log.info(f"Price data for {len(price_data)} stocks")

    # Precompute all indicators (once per stock)
    update_progress(conn, status="computing_indicators", current_strategy="Precomputing indicators...")
    for sym, pd_entry in price_data.items():
        if "_indicators" not in pd_entry:
            pd_entry["_indicators"] = precompute_indicators(
                pd_entry["closes"], pd_entry["highs"], pd_entry["lows"],
                pd_entry["opens"], pd_entry["volumes"]
            )
    log.info("All indicators precomputed")

    # ── Organize by sector for sector-level testing ─────────────────
    sectors = defaultdict(list)
    for sym in price_data:
        sec = stock_info.get(sym, {}).get("sector", "Unknown")
        sectors[sec].append(sym)

    universes = [("sp500", list(price_data.keys()))]
    for sec, syms in sectors.items():
        if len(syms) >= 10:  # only sectors with enough stocks
            universes.append((f"sector:{sec}", syms))

    # ── Generate all strategy variations ────────────────────────────
    all_strats = generate_all_strategies()
    random.shuffle(all_strats)  # randomize for variety in early results

    update_progress(conn, status="running", strategies_queued=len(all_strats),
                    current_strategy="Starting backtests...")

    total_tested = len(done_ids)
    total_trades_sim = 0

    log.info(f"Starting backtests: {len(all_strats)} strategies × {len(universes)} universes")
    log.info("=" * 70)

    for strat_idx, (family, name, params) in enumerate(all_strats):
        if SHUTDOWN.is_set():
            break

        sid = strategy_id(family, params)

        # Insert strategy definition if new
        try:
            conn.execute(
                "INSERT OR IGNORE INTO strategies (id, name, family, params, description) VALUES (?,?,?,?,?)",
                (sid, name, family, json.dumps(params), f"{name} — {json.dumps(params)}")
            )
            conn.commit()
        except Exception:
            pass

        # Test on each universe
        for uni_name, uni_syms in universes:
            if SHUTDOWN.is_set():
                break

            run_key = f"{sid}_{uni_name}"
            if run_key in done_ids:
                continue

            # Subset price_data for this universe
            uni_pd = {s: price_data[s] for s in uni_syms if s in price_data}
            if len(uni_pd) < 5:
                continue

            update_progress(conn,
                current_strategy=f"[{strat_idx+1}/{len(all_strats)}] {name} | {uni_name}",
                current_stock=f"{len(uni_pd)} stocks",
                total_strategies_tested=total_tested,
                total_trades_simulated=total_trades_sim,
            )

            func = STRATEGY_REGISTRY[family]

            # ── Insert run record ───────────────────────────────────
            cur = conn.execute(
                """INSERT INTO backtest_runs
                   (strategy_id, universe, period_days, num_stocks, status)
                   VALUES (?,?,?,?,?)""",
                (sid, uni_name, 252, len(uni_pd), "running")
            )
            run_id = cur.lastrowid
            conn.commit()

            try:
                result = backtest_strategy(family, func, params, uni_pd, stock_info)

                if result["total_trades"] == 0:
                    conn.execute("UPDATE backtest_runs SET status='done', total_trades=0, finished_at=datetime('now') WHERE id=?", (run_id,))
                    conn.commit()
                    continue

                # Update run with stats
                conn.execute("""
                    UPDATE backtest_runs SET
                        total_trades=?, wins=?, losses=?, win_rate=?,
                        avg_pnl_pct=?, total_return_pct=?, profit_factor=?,
                        max_drawdown_pct=?, avg_hold_days=?, expectancy=?,
                        avg_rr_actual=?, sharpe_ratio=?,
                        best_trade_pct=?, worst_trade_pct=?,
                        target_exits=?, stop_exits=?, expiry_exits=?,
                        status='done', finished_at=datetime('now')
                    WHERE id=?
                """, (
                    result["total_trades"], result["wins"], result["losses"],
                    result["win_rate"], result["avg_pnl_pct"],
                    result["total_return_pct"], result["profit_factor"],
                    result["max_drawdown_pct"], result["avg_hold_days"],
                    result["expectancy"], result.get("avg_rr_actual", 0),
                    result["sharpe_ratio"],
                    result["best_trade_pct"], result["worst_trade_pct"],
                    result["target_exits"], result["stop_exits"], result["expiry_exits"],
                    run_id,
                ))

                # Insert trades (batch)
                trade_rows = []
                for t in result["trades"]:
                    trade_rows.append((
                        run_id, sid, t["symbol"], t.get("sector", ""),
                        t["entry_date"], t.get("exit_date"), t["entry_price"],
                        t.get("exit_price"), t["target"], t["stop"],
                        t.get("pnl_pct", 0), t.get("exit_reason", ""),
                        t.get("hold_days", 0), "BUY",
                    ))
                conn.executemany("""
                    INSERT INTO trades (run_id, strategy_id, symbol, sector,
                        entry_date, exit_date, entry_price, exit_price,
                        target_price, stop_price, pnl_pct, exit_reason,
                        hold_days, direction)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, trade_rows)
                conn.commit()

                total_tested += 1
                total_trades_sim += result["total_trades"]

                # Log notable results
                if result["win_rate"] >= 55 and result["profit_factor"] >= 1.5 and result["total_trades"] >= 20:
                    log.info(
                        f"★ PROMISING: {name} | {uni_name} | "
                        f"WR:{result['win_rate']:.1f}% PF:{result['profit_factor']:.2f} "
                        f"DD:{result['max_drawdown_pct']:.1f}% "
                        f"Trades:{result['total_trades']} Return:{result['total_return_pct']:.1f}%"
                    )
                elif result["win_rate"] >= 65 and result["total_trades"] >= 10:
                    log.info(
                        f"★★ HIGH WIN RATE: {name} | {uni_name} | "
                        f"WR:{result['win_rate']:.1f}% PF:{result['profit_factor']:.2f} "
                        f"Trades:{result['total_trades']}"
                    )

            except Exception as e:
                conn.execute(
                    "UPDATE backtest_runs SET status='error', error_msg=?, finished_at=datetime('now') WHERE id=?",
                    (str(e)[:500], run_id)
                )
                conn.commit()
                log.debug(f"Error testing {name}/{uni_name}: {e}")

        # Periodic summary
        if (strat_idx + 1) % 50 == 0:
            top = conn.execute("""
                SELECT s.name, r.universe, r.win_rate, r.profit_factor,
                       r.total_trades, r.total_return_pct, r.max_drawdown_pct
                FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
                WHERE r.status='done' AND r.total_trades >= 20
                ORDER BY r.profit_factor DESC LIMIT 5
            """).fetchall()
            if top:
                log.info(f"\n{'='*70}\nTOP 5 AFTER {total_tested} STRATEGIES:")
                for t in top:
                    log.info(f"  {t[0]:30s} | {t[1]:20s} | WR:{t[2]:5.1f}% PF:{t[3]:6.2f} "
                             f"Trades:{t[4]:4d} Ret:{t[5]:7.1f}% DD:{t[6]:5.1f}%")
                log.info(f"{'='*70}\n")

    update_progress(conn,
        status="completed",
        total_strategies_tested=total_tested,
        total_trades_simulated=total_trades_sim,
        current_strategy="Done!",
    )
    conn.close()
    log.info(f"\nEngine finished. Tested {total_tested} strategies, {total_trades_sim} total trades simulated.")


# ═════════════════════════════════════════════════════════════════════════════
# 9.  FLASK LIVE VIEWER
# ═════════════════════════════════════════════════════════════════════════════

viewer = Flask(__name__)
viewer.logger.setLevel(logging.WARNING)

VIEWER_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Strategy Lab — Live Results</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: 'SF Mono', 'Menlo', 'Courier New', monospace; background: #0a0a0a; color: #e0e0e0; padding: 16px; }
  h1 { color: #00ff88; margin-bottom: 8px; font-size: 1.4em; }
  .status-bar { background: #1a1a2e; padding: 12px 16px; border-radius: 8px; margin-bottom: 16px; display: flex; gap: 24px; flex-wrap: wrap; align-items: center; border: 1px solid #333; }
  .stat { text-align: center; }
  .stat-value { font-size: 1.5em; font-weight: bold; color: #00ff88; }
  .stat-label { font-size: 0.75em; color: #888; text-transform: uppercase; }
  .status-running { color: #ffaa00; animation: pulse 1s infinite; }
  @keyframes pulse { 50% { opacity: 0.5; } }
  .tabs { display: flex; gap: 4px; margin-bottom: 12px; }
  .tab { padding: 8px 16px; background: #1a1a2e; border: 1px solid #333; border-radius: 6px 6px 0 0; cursor: pointer; color: #888; }
  .tab.active { background: #16213e; color: #00ff88; border-bottom: 2px solid #00ff88; }
  table { width: 100%; border-collapse: collapse; font-size: 0.82em; }
  th { background: #16213e; color: #00ff88; padding: 8px 6px; text-align: left; position: sticky; top: 0; cursor: pointer; }
  th:hover { background: #1a3a5e; }
  td { padding: 6px; border-bottom: 1px solid #1a1a2e; }
  tr:hover { background: #16213e; }
  .positive { color: #00ff88; } .negative { color: #ff4444; } .neutral { color: #888; }
  .highlight { background: #1a3a1a !important; }
  .filter-bar { margin-bottom: 12px; display: flex; gap: 8px; flex-wrap: wrap; }
  .filter-bar input, .filter-bar select { background: #1a1a2e; color: #e0e0e0; border: 1px solid #333; padding: 6px 10px; border-radius: 4px; font-family: inherit; }
  .badge { display: inline-block; padding: 2px 6px; border-radius: 3px; font-size: 0.75em; }
  .badge-good { background: #0a3a0a; color: #00ff88; }
  .badge-great { background: #1a4a1a; color: #44ffaa; font-weight: bold; }
  .badge-bad { background: #3a0a0a; color: #ff4444; }
  #content { max-height: calc(100vh - 220px); overflow-y: auto; }
  .refresh-note { color: #555; font-size: 0.75em; margin-top: 8px; }
</style>
</head>
<body>
<h1>⚡ Strategy Lab — Live Discovery Engine</h1>

<div class="status-bar" id="statusBar">
  <div class="stat"><div class="stat-value" id="sStatus">—</div><div class="stat-label">Status</div></div>
  <div class="stat"><div class="stat-value" id="sTested">0</div><div class="stat-label">Strategies Tested</div></div>
  <div class="stat"><div class="stat-value" id="sTrades">0</div><div class="stat-label">Trades Simulated</div></div>
  <div class="stat"><div class="stat-value" id="sTop">—</div><div class="stat-label">Best Win Rate</div></div>
  <div class="stat"><div class="stat-value" id="sTopPF">—</div><div class="stat-label">Best Profit Factor</div></div>
  <div class="stat"><div class="stat-value" id="sCurrent">—</div><div class="stat-label">Currently Testing</div></div>
</div>

<div class="tabs">
  <div class="tab active" onclick="switchTab('top')">🏆 Top Strategies</div>
  <div class="tab" onclick="switchTab('all')">📊 All Results</div>
  <div class="tab" onclick="switchTab('sectors')">📈 By Sector</div>
  <div class="tab" onclick="switchTab('trades')">💰 Recent Trades</div>
  <div class="tab" onclick="switchTab('families')">🧬 Strategy Families</div>
</div>

<div class="filter-bar">
  <input type="text" id="filterName" placeholder="Filter by name..." oninput="loadData()">
  <select id="filterMinTrades" onchange="loadData()">
    <option value="10">Min 10 trades</option>
    <option value="20" selected>Min 20 trades</option>
    <option value="50">Min 50 trades</option>
    <option value="100">Min 100 trades</option>
  </select>
  <select id="filterMinWR" onchange="loadData()">
    <option value="0">Any win rate</option>
    <option value="50">WR ≥ 50%</option>
    <option value="55">WR ≥ 55%</option>
    <option value="60">WR ≥ 60%</option>
    <option value="65">WR ≥ 65%</option>
  </select>
  <select id="sortBy" onchange="loadData()">
    <option value="profit_factor">Sort: Profit Factor</option>
    <option value="win_rate">Sort: Win Rate</option>
    <option value="total_return_pct">Sort: Total Return</option>
    <option value="expectancy">Sort: Expectancy</option>
    <option value="sharpe_ratio">Sort: Sharpe</option>
    <option value="total_trades">Sort: Trade Count</option>
  </select>
</div>

<div id="content"></div>
<div class="refresh-note">Auto-refreshes every 5 seconds</div>

<script>
let currentTab = 'top';

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  event.target.classList.add('active');
  loadData();
}

function fmt(v, decimals=1) {
  if (v === null || v === undefined) return '—';
  return Number(v).toFixed(decimals);
}

function cls(v) {
  if (v > 0) return 'positive';
  if (v < 0) return 'negative';
  return 'neutral';
}

function badge(wr, pf) {
  if (wr >= 65 && pf >= 2.0) return '<span class="badge badge-great">★★★</span>';
  if (wr >= 60 && pf >= 1.5) return '<span class="badge badge-great">★★</span>';
  if (wr >= 55 && pf >= 1.3) return '<span class="badge badge-good">★</span>';
  if (wr < 45 || pf < 1.0) return '<span class="badge badge-bad">✗</span>';
  return '';
}

function renderTable(rows) {
  if (!rows || rows.length === 0) return '<p style="color:#555;padding:20px;">No results yet...</p>';
  let html = '<table><thead><tr>';
  const keys = Object.keys(rows[0]);
  keys.forEach(k => { html += `<th>${k.replace(/_/g,' ')}</th>`; });
  html += '</tr></thead><tbody>';
  rows.forEach(r => {
    const wr = r.win_rate || 0; const pf = r.profit_factor || 0;
    const rowClass = (wr >= 60 && pf >= 1.5) ? 'highlight' : '';
    html += `<tr class="${rowClass}">`;
    keys.forEach(k => {
      let v = r[k];
      let c = '';
      if (['win_rate','avg_pnl_pct','total_return_pct','profit_factor','expectancy','sharpe_ratio','pnl_pct'].includes(k)) {
        c = cls(v);
        if (k === 'win_rate') v = fmt(v,1) + '%';
        else if (k === 'profit_factor') v = fmt(v,2);
        else if (k.includes('pct')) v = fmt(v,2) + '%';
        else v = fmt(v,2);
      } else if (k === 'max_drawdown_pct') {
        c = 'negative'; v = fmt(v,1) + '%';
      } else if (k === 'rating') {
        v = badge(r.win_rate, r.profit_factor) || v;
      }
      html += `<td class="${c}">${v}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody></table>';
  return html;
}

async function loadData() {
  try {
    // Status
    const sr = await fetch('/api/status');
    const s = await sr.json();
    document.getElementById('sStatus').textContent = s.status || '—';
    document.getElementById('sStatus').className = s.status === 'running' ? 'stat-value status-running' : 'stat-value';
    document.getElementById('sTested').textContent = (s.total_strategies_tested || 0).toLocaleString();
    document.getElementById('sTrades').textContent = (s.total_trades_simulated || 0).toLocaleString();
    document.getElementById('sCurrent').textContent = (s.current_strategy || '—').substring(0, 50);

    // Data
    const minTrades = document.getElementById('filterMinTrades').value;
    const minWR = document.getElementById('filterMinWR').value;
    const sortBy = document.getElementById('sortBy').value;
    const nameFilter = document.getElementById('filterName').value;

    let url = `/api/${currentTab}?min_trades=${minTrades}&min_wr=${minWR}&sort=${sortBy}`;
    if (nameFilter) url += `&name=${encodeURIComponent(nameFilter)}`;
    const dr = await fetch(url);
    const d = await dr.json();

    document.getElementById('content').innerHTML = renderTable(d.rows || []);

    if (d.best_wr) document.getElementById('sTop').textContent = fmt(d.best_wr, 1) + '%';
    if (d.best_pf) document.getElementById('sTopPF').textContent = fmt(d.best_pf, 2);
  } catch (e) {
    console.error(e);
  }
}

setInterval(loadData, 5000);
loadData();
</script>
</body>
</html>
"""


@viewer.route("/")
def index():
    return render_template_string(VIEWER_HTML)


@viewer.route("/api/status")
def api_status():
    conn = _get_db()
    row = conn.execute("SELECT * FROM progress WHERE id=1").fetchone()
    conn.close()
    if row:
        return jsonify(dict(row))
    return jsonify({"status": "idle"})


@viewer.route("/api/top")
def api_top():
    return _query_runs()


@viewer.route("/api/all")
def api_all():
    return _query_runs()


@viewer.route("/api/sectors")
def api_sectors():
    conn = _get_db()
    from flask import request
    min_trades = int(request.args.get("min_trades", 20))
    rows = conn.execute("""
        SELECT r.universe, COUNT(*) as strategies,
               ROUND(AVG(r.win_rate),1) as avg_win_rate,
               ROUND(AVG(r.profit_factor),2) as avg_profit_factor,
               ROUND(AVG(r.total_return_pct),1) as avg_return_pct,
               MAX(r.win_rate) as best_win_rate,
               MAX(r.profit_factor) as best_profit_factor
        FROM backtest_runs r
        WHERE r.status='done' AND r.total_trades >= ?
        GROUP BY r.universe
        ORDER BY avg_profit_factor DESC
    """, (min_trades,)).fetchall()
    best_wr = max((r["best_win_rate"] for r in rows), default=0) if rows else 0
    best_pf = max((r["best_profit_factor"] for r in rows), default=0) if rows else 0
    conn.close()
    return jsonify({"rows": [dict(r) for r in rows], "best_wr": best_wr, "best_pf": best_pf})


@viewer.route("/api/trades")
def api_trades():
    conn = _get_db()
    from flask import request
    rows = conn.execute("""
        SELECT t.symbol, t.sector, t.entry_date, t.exit_date,
               ROUND(t.entry_price,2) as entry, ROUND(t.exit_price,2) as exit,
               ROUND(t.pnl_pct,2) as pnl_pct, t.exit_reason, t.hold_days,
               s.name as strategy
        FROM trades t
        JOIN strategies s ON t.strategy_id = s.id
        ORDER BY t.id DESC LIMIT 200
    """).fetchall()
    conn.close()
    return jsonify({"rows": [dict(r) for r in rows]})


@viewer.route("/api/families")
def api_families():
    conn = _get_db()
    from flask import request
    min_trades = int(request.args.get("min_trades", 20))
    rows = conn.execute("""
        SELECT s.family, COUNT(DISTINCT r.id) as runs,
               SUM(r.total_trades) as total_trades,
               ROUND(AVG(r.win_rate),1) as avg_win_rate,
               ROUND(AVG(r.profit_factor),2) as avg_profit_factor,
               ROUND(AVG(r.total_return_pct),1) as avg_return_pct,
               ROUND(MAX(r.win_rate),1) as best_win_rate,
               ROUND(MAX(r.profit_factor),2) as best_pf,
               ROUND(MIN(r.max_drawdown_pct),1) as min_drawdown
        FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
        WHERE r.status='done' AND r.total_trades >= ?
        GROUP BY s.family
        ORDER BY avg_profit_factor DESC
    """, (min_trades,)).fetchall()
    best_wr = max((r["best_win_rate"] for r in rows), default=0) if rows else 0
    best_pf = max((r["best_pf"] for r in rows), default=0) if rows else 0
    conn.close()
    return jsonify({"rows": [dict(r) for r in rows], "best_wr": best_wr, "best_pf": best_pf})


def _query_runs():
    from flask import request
    conn = _get_db()
    min_trades = int(request.args.get("min_trades", 20))
    min_wr = float(request.args.get("min_wr", 0))
    sort = request.args.get("sort", "profit_factor")
    name_filter = request.args.get("name", "")

    # Whitelist sort column
    allowed = {"profit_factor","win_rate","total_return_pct","expectancy","sharpe_ratio","total_trades"}
    if sort not in allowed:
        sort = "profit_factor"

    query = f"""
        SELECT s.name as strategy, s.family, r.universe,
               r.total_trades, r.wins, r.losses,
               r.win_rate, r.avg_pnl_pct, r.profit_factor,
               r.total_return_pct, r.max_drawdown_pct,
               r.avg_hold_days, r.expectancy, r.sharpe_ratio,
               r.target_exits, r.stop_exits, r.expiry_exits,
               '' as rating
        FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
        WHERE r.status='done' AND r.total_trades >= ? AND r.win_rate >= ?
    """
    params_list = [min_trades, min_wr]
    if name_filter:
        query += " AND s.name LIKE ?"
        params_list.append(f"%{name_filter}%")

    query += f" ORDER BY r.{sort} DESC LIMIT 500"
    rows = conn.execute(query, params_list).fetchall()

    best_wr = max((r["win_rate"] for r in rows), default=0) if rows else 0
    best_pf = max((r["profit_factor"] for r in rows), default=0) if rows else 0
    conn.close()
    return jsonify({"rows": [dict(r) for r in rows], "best_wr": best_wr, "best_pf": best_pf})


# ═════════════════════════════════════════════════════════════════════════════
# 10.  MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║           ⚡ STRATEGY LAB — Discovery Engine ⚡              ║
    ║                                                              ║
    ║  Testing thousands of strategy variations on S&P 500 stocks  ║
    ║  Results stored in: strategy_lab.db                          ║
    ║  Live dashboard:    http://localhost:5099                     ║
    ║                                                              ║
    ║  Press Ctrl+C to stop gracefully                             ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

    init_db()

    # Start Flask viewer in background
    flask_thread = threading.Thread(
        target=lambda: viewer.run(host="0.0.0.0", port=5099, debug=False, use_reloader=False),
        daemon=True,
    )
    flask_thread.start()
    log.info("Live viewer started at http://localhost:5099")

    def _handle_signal(sig, frame):
        log.info("\nShutting down gracefully...")
        SHUTDOWN.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Run the engine
    engine_thread = threading.Thread(target=run_engine, daemon=True)
    engine_thread.start()

    try:
        while engine_thread.is_alive() and not SHUTDOWN.is_set():
            engine_thread.join(timeout=1)
    except KeyboardInterrupt:
        SHUTDOWN.set()
        log.info("Shutting down...")

    log.info("Strategy Lab stopped.")


if __name__ == "__main__":
    main()
