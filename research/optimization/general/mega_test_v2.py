"""
MEGA Strategy Optimizer V2 — Pre-computes indicators, then sweeps strategies.
Downloads S&P500 + NASDAQ100 stocks and runs 2-year backtests.

MUCH faster than V1: indicators computed once per bar, cached, then reused.
"""
import sys, os, math, logging, time, json, pickle
logging.basicConfig(level=logging.WARNING)
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")

import yfinance as yf
import pandas as pd
from scanner import (
    _ema, _sma, _rsi, _macd, _atr,
    _find_support_resistance, _detect_divergence,
    _volume_profile_poc, _volume_profile_value_area, _bollinger_bands,
)

WARMUP = 252  # bars needed before we start scanning

# ══════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════

def load_sp500_nasdaq():
    import requests
    from bs4 import BeautifulSoup
    symbols = set()
    try:
        r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                         timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(r.text, "html.parser")
        table = soup.find("table", {"id": "constituents"}) or soup.find("table", class_="wikitable")
        if table:
            for row in table.find_all("tr")[1:]:
                cols = row.find_all("td")
                if cols:
                    symbols.add(cols[0].text.strip().replace(".", "-"))
    except: pass
    try:
        r = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100",
                         timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(r.text, "html.parser")
        for table in soup.find_all("table", class_="wikitable"):
            ths = table.find_all("th")
            header = " ".join(h.text.strip() for h in ths[:8])
            if "Ticker" in header:
                ticker_idx = next((i for i, h in enumerate(ths) if "ticker" in h.text.strip().lower()), 0)
                for row in table.find_all("tr")[1:]:
                    cols = row.find_all("td")
                    if len(cols) > ticker_idx:
                        symbols.add(cols[ticker_idx].text.strip())
                break
    except: pass
    return sorted(symbols)


def download_data(symbols, years=2):
    print(f"Downloading {years+1}y data for {len(symbols)} stocks...", flush=True)
    data = yf.download(symbols, period=f"{years + 1}y", interval="1d",
                       auto_adjust=True, threads=True, progress=False)
    multi = isinstance(data.columns, pd.MultiIndex)
    stock_data = {}
    for sym in symbols:
        try:
            if multi:
                cs = data["Close"][sym].dropna()
                hs = data["High"][sym].dropna()
                ls = data["Low"][sym].dropna()
                vs = data["Volume"][sym].dropna()
                os_ = data["Open"][sym].dropna()
            else:
                cs = data["Close"].dropna()
                hs = data["High"].dropna()
                ls = data["Low"].dropna()
                vs = data["Volume"].dropna()
                os_ = data["Open"].dropna()
            if len(cs) < 400: continue
            stock_data[sym] = {
                "closes": [float(x) for x in cs.values],
                "highs": [float(x) for x in hs.values],
                "lows": [float(x) for x in ls.values],
                "volumes": [float(x) for x in vs.values],
                "opens": [float(x) for x in os_.values],
            }
        except:
            continue
    print(f"Got data for {len(stock_data)} stocks", flush=True)
    return stock_data


# ══════════════════════════════════════════
# PRE-COMPUTE ALL INDICATORS PER STOCK
# ══════════════════════════════════════════

def precompute_stock(sym, sd):
    """Compute all indicator arrays for one stock. Returns a dict of arrays."""
    c = sd["closes"]; h = sd["highs"]; lo = sd["lows"]; v = sd["volumes"]; op = sd["opens"]
    n = len(c)
    if n < WARMUP + 20: return None

    rsi_arr = _rsi(c, 14)
    macd_l, macd_s, macd_h = _macd(c)
    e9 = _ema(c, 9); e21 = _ema(c, 21); e50 = _ema(c, 50); e200 = _ema(c, 200)
    atr_arr = _atr(h, lo, c, 14)
    bb_u, bb_m, bb_l = _bollinger_bands(c, 20, 2.0)

    # Volume ratio array (20-day avg)
    vol_ratio = [0.0] * n
    for i in range(20, n):
        avg20 = sum(v[i-20:i]) / 20 if sum(v[i-20:i]) > 0 else 1
        vol_ratio[i] = v[i] / avg20 if avg20 > 0 else 1

    # BB width array
    bb_width = [0.0] * n
    for i in range(n):
        if bb_u[i] is not None and bb_l[i] is not None and bb_m[i] is not None and bb_m[i] > 0:
            bb_width[i] = (bb_u[i] - bb_l[i]) / bb_m[i] * 100

    # Recent high/low (20 bar)
    recent_hi = [0.0] * n
    recent_lo = [float('inf')] * n
    for i in range(20, n):
        recent_hi[i] = max(h[i-20:i+1])
        recent_lo[i] = min(lo[i-20:i+1])

    # Down/up days count
    down_days = [0] * n
    up_days = [0] * n
    for i in range(1, n):
        if c[i] < c[i-1]:
            down_days[i] = down_days[i-1] + 1
        else:
            down_days[i] = 0
        if c[i] > c[i-1]:
            up_days[i] = up_days[i-1] + 1
        else:
            up_days[i] = 0

    return {
        "sym": sym, "c": c, "h": h, "lo": lo, "v": v, "op": op, "n": n,
        "rsi": rsi_arr, "macd_h": macd_h, "macd_l": macd_l, "macd_s": macd_s,
        "e9": e9, "e21": e21, "e50": e50, "e200": e200,
        "atr": atr_arr, "bb_u": bb_u, "bb_m": bb_m, "bb_l": bb_l,
        "bb_width": bb_width, "vol_ratio": vol_ratio,
        "recent_hi": recent_hi, "recent_lo": recent_lo,
        "down_days": down_days, "up_days": up_days,
    }


def get_bar(pc, i):
    """Extract bar-level data from precomputed arrays. Fast lookups only."""
    if i < WARMUP or i >= pc["n"]: return None
    cur = pc["c"][i]
    if cur <= 0: return None
    rsi = pc["rsi"][i] if pc["rsi"][i] is not None else 50
    rsi_prev = pc["rsi"][i-1] if i > 0 and pc["rsi"][i-1] is not None else rsi
    mh = pc["macd_h"][i] if pc["macd_h"][i] is not None else 0
    mh_prev = pc["macd_h"][i-1] if i > 0 and pc["macd_h"][i-1] is not None else 0
    e9 = pc["e9"][i] if pc["e9"][i] is not None else cur
    e21 = pc["e21"][i] if pc["e21"][i] is not None else cur
    e50 = pc["e50"][i] if pc["e50"][i] is not None else cur
    e200 = pc["e200"][i] if pc["e200"][i] is not None else cur
    atr = pc["atr"][i] if pc["atr"][i] is not None else cur * 0.02
    bbu = pc["bb_u"][i] if pc["bb_u"][i] is not None else cur * 1.05
    bbm = pc["bb_m"][i] if pc["bb_m"][i] is not None else cur
    bbl = pc["bb_l"][i] if pc["bb_l"][i] is not None else cur * 0.95

    above_200 = cur > e200
    ema_bull = e9 > e21 > e50
    ema_bear = e9 < e21 < e50
    macd_bull_x = mh > 0 and mh_prev <= 0
    macd_bear_x = mh < 0 and mh_prev >= 0

    # BB squeeze: current width < 70% of 20-bar avg width
    bw = pc["bb_width"][i]
    avg_bw = sum(pc["bb_width"][max(0,i-20):i]) / 20 if i >= 20 else bw + 1
    is_squeeze = bw < avg_bw * 0.7 if avg_bw > 0 else False

    # 5-day low/high and prev 5-day
    fd_lo = min(pc["lo"][max(0,i-4):i+1])
    fd_hi = max(pc["h"][max(0,i-4):i+1])
    prev_lo = min(pc["lo"][max(0,i-9):max(1,i-4)]) if i >= 5 else fd_lo
    prev_hi = max(pc["h"][max(0,i-9):max(1,i-4)]) if i >= 5 else fd_hi

    # body today/prev
    body_today = (pc["c"][i] - pc["c"][i-1]) / pc["c"][i-1] * 100 if i > 0 and pc["c"][i-1] > 0 else 0
    body_prev = (pc["c"][i-1] - pc["c"][i-2]) / pc["c"][i-2] * 100 if i > 1 and pc["c"][i-2] > 0 else 0

    # Engulfing
    bullish_engulf = False; bearish_engulf = False
    if i >= 2:
        if pc["c"][i-1] < pc["c"][i-2] and pc["c"][i] > pc["c"][i-1] and pc["h"][i] > pc["h"][i-1] and pc["lo"][i] < pc["lo"][i-1]:
            bullish_engulf = True
        if pc["c"][i-1] > pc["c"][i-2] and pc["c"][i] < pc["c"][i-1] and pc["h"][i] > pc["h"][i-1] and pc["lo"][i] < pc["lo"][i-1]:
            bearish_engulf = True

    # ROC 10
    roc10 = (cur - pc["c"][i-10]) / pc["c"][i-10] * 100 if i >= 10 and pc["c"][i-10] > 0 else 0

    # Open gap
    gap_pct = (pc["op"][i] - pc["c"][i-1]) / pc["c"][i-1] * 100 if i > 0 and pc["c"][i-1] > 0 else 0

    return {
        "cur": cur, "rsi": rsi, "rsi_prev": rsi_prev,
        "mh": mh, "mh_prev": mh_prev, "macd_bull_x": macd_bull_x,
        "e9": e9, "e21": e21, "e50": e50, "e200": e200,
        "above_200": above_200, "ema_bull": ema_bull, "ema_bear": ema_bear,
        "atr": atr, "bbu": bbu, "bbm": bbm, "bbl": bbl,
        "bw": bw, "is_squeeze": is_squeeze,
        "vol_ratio": pc["vol_ratio"][i],
        "recent_hi": pc["recent_hi"][i], "recent_lo": pc["recent_lo"][i],
        "fd_lo": fd_lo, "fd_hi": fd_hi, "prev_lo": prev_lo, "prev_hi": prev_hi,
        "down_days": pc["down_days"][i], "up_days": pc["up_days"][i],
        "body_today": body_today, "body_prev": body_prev,
        "bullish_engulf": bullish_engulf, "bearish_engulf": bearish_engulf,
        "roc10": roc10, "gap_pct": gap_pct,
        "lo_i": pc["lo"][i], "hi_i": pc["h"][i], "open_i": pc["op"][i],
    }


# ══════════════════════════════════════════
# STRATEGIES (take bar dict + params, return signal or None)
# ══════════════════════════════════════════

def sig(type_, entry, target, stop, title, tf, trailing, score=80):
    if type_ == "BUY":
        if target <= entry or stop >= entry: return None
    else:
        if target >= entry or stop <= entry: return None
    risk = abs(entry - stop); reward = abs(target - entry)
    if risk <= 0 or reward <= 0: return None
    return {"type": type_, "entry": entry, "target": target, "stop": stop,
            "title": title, "timeframe": tf, "trailing": trailing, "score": score,
            "rr": round(reward / risk, 2)}


def S_rsi_bb(b, p):
    """A1: RSI oversold at lower BB → mean revert to mid BB."""
    if b["cur"] > b["bbl"] * 1.01: return None
    if b["rsi"] >= p["rsi"]: return None
    if not b["above_200"]: return None
    return sig("BUY", b["cur"], b["bbm"], b["bbl"] - b["atr"] * p["stop"],
               "RSI BB Mean Reversion", p["hold"], p["trail"])


def S_rsi_support(b, p):
    """A2: RSI oversold near 50 EMA (acts as dynamic support) in uptrend."""
    if b["rsi"] > p["rsi"]: return None
    if not b["above_200"]: return None
    if abs(b["cur"] - b["e50"]) / b["cur"] * 100 > 2.5: return None
    if b["cur"] < b["e50"] * 0.975: return None
    if b["e50"] <= b["e200"]: return None
    tgt = b["recent_hi"]
    tgt = max(tgt, b["cur"] * 1.05)
    return sig("BUY", b["cur"], tgt, b["e50"] - b["atr"] * p["stop"],
               "RSI Oversold at 50EMA Support", p["hold"], p["trail"])


def S_vp_val(b, p):
    """A3: We approximate VP using BB lower zone (proxy for VAL)."""
    if b["cur"] > b["bbl"] * p.get("val_mult", 1.02): return None
    if b["rsi"] >= p["rsi"]: return None
    if not b["above_200"]: return None
    tgt = b["bbu"]  # VAH proxy
    return sig("BUY", b["cur"], tgt, b["bbl"] - b["atr"] * p["stop"],
               "VP Value Area Low Bounce", p["hold"], p["trail"])


def S_power_trend(b, p):
    """B1: 21 EMA pullback in power trend (9>21>50>200)."""
    if not (b["ema_bull"] and b["above_200"]): return None
    if not (p["rsi_lo"] <= b["rsi"] <= p["rsi_hi"]): return None
    if abs(b["cur"] - b["e21"]) / b["cur"] * 100 > p.get("ema_pct", 1.5): return None
    if b["cur"] < b["e21"] * 0.99: return None
    if b["lo_i"] > b["e21"] * 1.005: return None
    tgt = b["recent_hi"]
    return sig("BUY", b["cur"], tgt, b["e50"] - b["atr"] * p["stop"],
               "Power Trend 21 EMA Pullback", p["hold"], p["trail"])


def S_50ema_pullback(b, p):
    """B2: 50 EMA pullback in uptrend."""
    if not b["above_200"]: return None
    if b["e50"] <= b["e200"]: return None
    if b["rsi"] > p["rsi"]: return None
    if abs(b["cur"] - b["e50"]) / b["cur"] * 100 > 2.0: return None
    if b["cur"] < b["e50"] * 0.98: return None
    tgt = b["recent_hi"]
    return sig("BUY", b["cur"], tgt, b["e200"] - b["atr"] * p["stop"],
               "50 EMA Pullback in Uptrend", p["hold"], p["trail"])


def S_macd_cross(b, p):
    """B3: MACD bullish cross above 200."""
    if not b["macd_bull_x"]: return None
    if not b["above_200"]: return None
    if b["rsi"] > p.get("rsi_max", 65): return None
    tgt = b["recent_hi"] * 1.02
    return sig("BUY", b["cur"], tgt, b["cur"] - b["atr"] * p["stop"],
               "MACD Bullish Cross", p["hold"], p["trail"])


def S_200ema_bounce(b, p):
    """B4: Price bounces off rising 200 EMA."""
    if abs(b["cur"] - b["e200"]) / b["cur"] * 100 > 1.5: return None
    if b["cur"] < b["e200"] * 0.985: return None
    if b["rsi"] > p["rsi"]: return None
    tgt = b["recent_hi"]
    tgt = max(tgt, b["cur"] * 1.05)
    return sig("BUY", b["cur"], tgt, b["e200"] - b["atr"] * p["stop"],
               "200 EMA Bounce", p["hold"], p["trail"])


def S_bb_squeeze(b, p):
    """C1: BB squeeze then breakout above upper band."""
    if not b["is_squeeze"]: return None
    if b["cur"] <= b["bbu"]: return None
    if not b["above_200"]: return None
    if b["vol_ratio"] < p.get("vol_min", 1.3): return None
    if b["rsi"] > 75 or b["rsi"] < 50: return None
    band_w = b["bbu"] - b["bbl"]
    tgt = b["cur"] + band_w * 1.5
    return sig("BUY", b["cur"], tgt, b["bbm"] - b["atr"] * p["stop"],
               "BB Squeeze Breakout", p["hold"], p["trail"])


def S_resistance_break(b, p):
    """C2: Break above recent high with volume."""
    if b["cur"] < b["recent_hi"] * 0.998: return None
    if not b["above_200"]: return None
    if not b["ema_bull"]: return None
    if b["vol_ratio"] < p.get("vol_min", 1.8): return None
    if not (50 <= b["rsi"] <= 72): return None
    move = b["recent_hi"] - b["recent_lo"]
    tgt = b["recent_hi"] + move * 0.8
    return sig("BUY", b["cur"], tgt, b["recent_hi"] - b["atr"] * p["stop"],
               "Resistance Breakout on Volume", p["hold"], p["trail"])


def S_swing_failure(b, p):
    """E1: Swing failure — false breakdown then reclaim."""
    if p.get("req_200", True) and not b["above_200"]: return None
    if b["fd_lo"] >= b["prev_lo"] * 0.998: return None
    if b["cur"] <= b["prev_lo"]: return None
    if b["body_today"] <= 0: return None
    if b["rsi"] >= 50: return None
    tgt = b["recent_hi"]
    return sig("BUY", b["cur"], tgt, b["fd_lo"] - b["atr"] * p["stop"],
               "Swing Failure False Breakdown", p["hold"], p["trail"])


def S_engulfing(b, p):
    """E2: Bullish engulfing at oversold."""
    if not b["bullish_engulf"]: return None
    if not b["above_200"]: return None
    if b["rsi"] > p["rsi"]: return None
    tgt = max(b["e21"], b["cur"] * 1.04) if b["e21"] > b["cur"] * 1.03 else b["recent_hi"] * 0.98
    tgt = max(tgt, b["cur"] * 1.04)
    return sig("BUY", b["cur"], tgt, b["lo_i"] - b["atr"] * p["stop"],
               "Bullish Engulfing Reversal", p["hold"], p["trail"])


def S_3down_bounce(b, p):
    """E3: 3+ down days + RSI oversold = bounce."""
    if not b["above_200"]: return None
    if b["down_days"] < p.get("min_down", 3): return None
    if b["rsi"] > p["rsi"]: return None
    tgt = b["bbm"]
    return sig("BUY", b["cur"], tgt, b["cur"] - b["atr"] * p["stop"],
               "Oversold Multi-Day Down Bounce", p["hold"], p["trail"])


def S_rsi_divergence(b, p):
    """F1: Bullish divergence (price lower low, RSI higher low)."""
    if not b["above_200"]: return None
    if b["rsi"] > p["rsi"]: return None
    # Simplified divergence: price made new 20-bar low but RSI didn't
    if b["cur"] > b["recent_lo"] * 1.01: return None  # not near low
    if b["rsi"] < b["rsi_prev"]: return None  # RSI should be turning up
    if b["rsi"] < 20: return None  # too extreme, likely broken
    tgt = max(b["e21"], b["cur"] * 1.05)
    return sig("BUY", b["cur"], tgt, b["recent_lo"] - b["atr"] * p["stop"],
               "Bullish RSI Divergence", p["hold"], p["trail"])


def S_roc_momentum(b, p):
    """F2: Rate of change momentum continuation."""
    if not b["above_200"]: return None
    if b["roc10"] < p.get("roc_min", 2.0): return None
    if not (p.get("rsi_lo", 45) <= b["rsi"] <= p.get("rsi_hi", 65)): return None
    if b["vol_ratio"] < 1.2: return None
    tgt = b["cur"] * (1 + b["roc10"] / 100)
    return sig("BUY", b["cur"], tgt, b["cur"] - b["atr"] * p["stop"],
               "ROC Momentum Continuation", p["hold"], p["trail"])


def S_gap_down_rev(b, p):
    """E4: Gap down reversal."""
    if not b["above_200"]: return None
    if b["gap_pct"] > p.get("gap", -2.0): return None
    if b["cur"] < b["bbl"]: return None  # still falling
    if b["body_today"] <= 0: return None  # must be green today
    if b["rsi"] > 50: return None
    tgt = max(b["bbm"], b["cur"] * 1.03)
    return sig("BUY", b["cur"], tgt, b["lo_i"] - b["atr"] * p["stop"],
               "Gap Down Reversal", p["hold"], p["trail"])


def S_golden_cross_pullback(b, p):
    """B5: Golden cross (50>200) + pullback to 50 EMA."""
    if b["e50"] <= b["e200"]: return None
    if not b["above_200"]: return None
    if abs(b["cur"] - b["e50"]) / b["cur"] * 100 > 2.0: return None
    if b["cur"] < b["e50"] * 0.985: return None
    if b["rsi"] > 50: return None
    if b["rsi"] < 25: return None
    tgt = b["recent_hi"]
    tgt = max(tgt, b["cur"] * 1.05)
    return sig("BUY", b["cur"], tgt, b["e50"] - b["atr"] * p["stop"],
               "Golden Cross Pullback to 50EMA", p["hold"], p["trail"])


# ══════════════════════════════════════════
# TRADE SIMULATION
# ══════════════════════════════════════════

def simulate_trade(sig_dict, c, h, lo, entry_idx):
    entry = sig_dict["entry"]; target = sig_dict["target"]; stop = sig_dict["stop"]
    is_buy = sig_dict["type"] == "BUY"
    max_hold = sig_dict.get("timeframe", 20)
    trailing = sig_dict.get("trailing", False)
    n = len(c)

    be_trigger = entry + (target - entry) * 0.5 if is_buy else entry - (entry - target) * 0.5
    cur_stop = stop; trailed = False
    exit_price = None; exit_reason = None

    for i in range(entry_idx + 1, min(entry_idx + max_hold + 1, n)):
        if is_buy:
            if trailing and not trailed and h[i] >= be_trigger:
                cur_stop = entry * 1.001; trailed = True
            if lo[i] <= cur_stop:
                exit_price = cur_stop; exit_reason = "stop"; break
            if h[i] >= target:
                exit_price = target; exit_reason = "target"; break
        else:
            if trailing and not trailed and lo[i] <= be_trigger:
                cur_stop = entry * 0.999; trailed = True
            if h[i] >= cur_stop:
                exit_price = cur_stop; exit_reason = "stop"; break
            if lo[i] <= target:
                exit_price = target; exit_reason = "target"; break

    if exit_price is None:
        last = min(entry_idx + max_hold, n - 1)
        exit_price = c[last]; exit_reason = "expiry"

    pnl = (exit_price - entry) / entry * 100 if is_buy else (entry - exit_price) / entry * 100
    risk = abs(entry - stop)
    return {"pnl_pct": round(pnl, 2), "exit_reason": exit_reason, "is_win": pnl > 0,
            "title": sig_dict["title"], "rr": sig_dict.get("rr", 0),
            "risk_pct": round(risk / entry * 100, 2), "trailed": trailed}


# ══════════════════════════════════════════
# TEST RUNNER (FAST)
# ══════════════════════════════════════════

def run_test(precomputed_stocks, strat_func, params, step=5):
    """Run one strategy config across all pre-computed stocks. step=5 means check every 5th bar."""
    all_trades = []
    for pc in precomputed_stocks:
        n = pc["n"]
        last_idx = -999
        for bar in range(WARMUP, n - 5, step):
            if bar - last_idx < 10: continue
            b = get_bar(pc, bar)
            if b is None: continue
            s = strat_func(b, params)
            if s is None: continue
            result = simulate_trade(s, pc["c"], pc["h"], pc["lo"], bar)
            if result is None: continue
            last_idx = bar
            result["symbol"] = pc["sym"]
            all_trades.append(result)
    return all_trades


def analyze(trades, label=""):
    if not trades:
        return {"label": label, "trades": 0, "wr": 0, "avg_pnl": 0, "total_pnl": 0,
                "tgt_pct": 0, "stp_pct": 0, "exp_pct": 0, "equity": 100000, "dd": 0}
    total = len(trades)
    wins = sum(1 for t in trades if t["is_win"])
    wr = wins / total * 100
    avg_pnl = sum(t["pnl_pct"] for t in trades) / total
    tot_pnl = sum(t["pnl_pct"] for t in trades)
    tgt = sum(1 for t in trades if t["exit_reason"] == "target") / total * 100
    stp = sum(1 for t in trades if t["exit_reason"] == "stop") / total * 100
    exp = sum(1 for t in trades if t["exit_reason"] == "expiry") / total * 100

    # Avg RR
    avg_rr = sum(t.get("rr", 0) for t in trades) / total
    # Profit factor
    gross_profit = sum(t["pnl_pct"] for t in trades if t["pnl_pct"] > 0)
    gross_loss = abs(sum(t["pnl_pct"] for t in trades if t["pnl_pct"] < 0))
    pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Simple equity sim (2% risk per trade)
    bal = 100000; peak = bal; max_dd = 0
    for t in trades:
        rp = t["risk_pct"]
        pos = (bal * 0.02) / (rp / 100) if rp > 0 else bal * 0.05
        pos = min(pos, bal * 0.25)
        bal += pos * (t["pnl_pct"] / 100)
        bal = max(bal, 0)
        if bal > peak: peak = bal
        dd = (peak - bal) / peak * 100 if peak > 0 else 0
        max_dd = max(max_dd, dd)

    return {"label": label, "trades": total, "wins": wins, "wr": round(wr, 1),
            "avg_pnl": round(avg_pnl, 2), "total_pnl": round(tot_pnl, 1),
            "tgt_pct": round(tgt, 1), "stp_pct": round(stp, 1), "exp_pct": round(exp, 1),
            "equity": round(bal), "dd": round(max_dd, 1), "pf": round(pf, 2), "avg_rr": round(avg_rr, 1)}


def pfmt(r):
    return (f"  {r['label']:<58} {r['trades']:>5} trd  WR:{r['wr']:>5.1f}%  "
            f"Avg:{r['avg_pnl']:>+6.2f}%  Tot:{r['total_pnl']:>+8.1f}%  "
            f"${r['equity']:>10,}  DD:{r['dd']:>5.1f}%  PF:{r['pf']:>4.1f}  "
            f"Tgt:{r['tgt_pct']:.0f}% Stp:{r['stp_pct']:.0f}% Exp:{r['exp_pct']:.0f}%")


# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.time()

    # Load data
    symbols = load_sp500_nasdaq()
    print(f"Found {len(symbols)} symbols", flush=True)
    stock_data = download_data(symbols, years=2)

    # Pre-compute indicators
    print("Pre-computing indicators...", flush=True)
    pc_start = time.time()
    precomputed = []
    for sym, sd in stock_data.items():
        pc = precompute_stock(sym, sd)
        if pc is not None:
            precomputed.append(pc)
    print(f"Pre-computed {len(precomputed)} stocks in {time.time()-pc_start:.1f}s", flush=True)

    results = []
    strat_count = 0

    def test(strat_fn, params, label):
        global strat_count
        strat_count += 1
        trades = run_test(precomputed, strat_fn, params)
        r = analyze(trades, label)
        if r["trades"] >= 15:
            results.append(r)
            print(pfmt(r), flush=True)
        return r

    # ═══════ A. MEAN REVERSION ═══════
    print(f"\n{'='*130}\nA. MEAN REVERSION STRATEGIES\n{'='*130}", flush=True)

    for rsi in [30, 35, 40]:
        for stop in [1.0, 1.5, 2.0, 2.5]:
            for trail in [True, False]:
                for hold in [10, 15, 20]:
                    test(S_rsi_bb, {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"A1 RSI-BB  RSI<{rsi} Stp:{stop} Tr:{trail} H:{hold}")

    print(flush=True)
    for rsi in [30, 35, 40, 45]:
        for stop in [0.5, 1.0, 1.5]:
            for trail in [True, False]:
                test(S_rsi_support, {"rsi": rsi, "stop": stop, "trail": trail, "hold": 15},
                     f"A2 RSI@50EMA  RSI<{rsi} Stp:{stop} Tr:{trail}")

    print(flush=True)
    for rsi in [40, 45, 50]:
        for stop in [1.0, 1.5, 2.0]:
            for trail in [True, False]:
                for val in [1.01, 1.02, 1.03]:
                    test(S_vp_val, {"rsi": rsi, "stop": stop, "trail": trail, "hold": 20, "val_mult": val},
                         f"A3 VP-VAL  RSI<{rsi} Stp:{stop} Tr:{trail} V:{val}")

    # ═══════ B. TREND FOLLOWING ═══════
    print(f"\n{'='*130}\nB. TREND FOLLOWING STRATEGIES\n{'='*130}", flush=True)

    for rsi_lo, rsi_hi in [(35, 55), (40, 60), (35, 60), (40, 55)]:
        for stop in [0.3, 0.5, 0.7, 1.0]:
            for trail in [True, False]:
                for hold in [10, 15, 20]:
                    test(S_power_trend, {"rsi_lo": rsi_lo, "rsi_hi": rsi_hi, "stop": stop,
                                         "trail": trail, "hold": hold, "ema_pct": 1.5},
                         f"B1 PwrTrend  RSI:{rsi_lo}-{rsi_hi} S:{stop} T:{trail} H:{hold}")

    print(flush=True)
    for rsi in [40, 45, 50]:
        for stop in [0.3, 0.5, 1.0, 1.5]:
            for trail in [True, False]:
                test(S_50ema_pullback, {"rsi": rsi, "stop": stop, "trail": trail, "hold": 20},
                     f"B2 50EMA PB  RSI<{rsi} S:{stop} T:{trail}")

    print(flush=True)
    for stop in [0.7, 1.0, 1.5, 2.0]:
        for trail in [True, False]:
            for hold in [15, 20, 30]:
                test(S_macd_cross, {"stop": stop, "trail": trail, "hold": hold, "rsi_max": 65},
                     f"B3 MACD  S:{stop} T:{trail} H:{hold}")

    print(flush=True)
    for rsi in [40, 45, 50]:
        for stop in [0.5, 1.0, 1.5]:
            for trail in [True, False]:
                test(S_200ema_bounce, {"rsi": rsi, "stop": stop, "trail": trail, "hold": 20},
                     f"B4 200EMA  RSI<{rsi} S:{stop} T:{trail}")

    print(flush=True)
    for rsi_cutoff in [40, 45, 50]:
        for stop in [0.5, 1.0, 1.5]:
            for trail in [True, False]:
                test(S_golden_cross_pullback, {"rsi": rsi_cutoff, "stop": stop, "trail": trail, "hold": 20},
                     f"B5 GoldenX  RSI<{rsi_cutoff} S:{stop} T:{trail}")

    # ═══════ C. BREAKOUT ═══════
    print(f"\n{'='*130}\nC. BREAKOUT STRATEGIES\n{'='*130}", flush=True)

    for stop in [0.3, 0.5, 1.0]:
        for vol in [1.0, 1.3, 1.5, 2.0]:
            for trail in [True, False]:
                test(S_bb_squeeze, {"stop": stop, "vol_min": vol, "trail": trail, "hold": 20},
                     f"C1 BBSqueeze  S:{stop} V>{vol} T:{trail}")

    print(flush=True)
    for stop in [0.5, 0.8, 1.2]:
        for vol in [1.5, 1.8, 2.5]:
            for trail in [True, False]:
                test(S_resistance_break, {"stop": stop, "vol_min": vol, "trail": trail, "hold": 20},
                     f"C2 ResBreak  S:{stop} V>{vol} T:{trail}")

    # ═══════ E. PATTERNS ═══════
    print(f"\n{'='*130}\nE. PATTERN STRATEGIES\n{'='*130}", flush=True)

    for stop in [0.3, 0.5, 0.7, 1.0]:
        for trail in [True, False]:
            for req200 in [True, False]:
                test(S_swing_failure, {"stop": stop, "trail": trail, "req_200": req200, "hold": 15},
                     f"E1 SwingFail  S:{stop} T:{trail} 200:{req200}")

    print(flush=True)
    for rsi in [35, 40, 45]:
        for stop in [0.5, 1.0, 1.5]:
            for trail in [True, False]:
                test(S_engulfing, {"rsi": rsi, "stop": stop, "trail": trail, "hold": 15},
                     f"E2 Engulf  RSI<{rsi} S:{stop} T:{trail}")

    print(flush=True)
    for rsi in [35, 40, 45]:
        for down in [3, 4, 5]:
            for stop in [1.0, 1.5, 2.0]:
                for trail in [True, False]:
                    test(S_3down_bounce, {"rsi": rsi, "min_down": down, "stop": stop, "trail": trail, "hold": 10},
                         f"E3 {down}Down  RSI<{rsi} S:{stop} T:{trail}")

    print(flush=True)
    for gap in [-1.5, -2.0, -3.0]:
        for stop in [1.0, 1.5, 2.0]:
            for trail in [True, False]:
                test(S_gap_down_rev, {"gap": gap, "stop": stop, "trail": trail, "hold": 10},
                     f"E4 GapRev  G<{gap}% S:{stop} T:{trail}")

    # ═══════ F. MOMENTUM ═══════
    print(f"\n{'='*130}\nF. MOMENTUM / DIVERGENCE STRATEGIES\n{'='*130}", flush=True)

    for rsi in [35, 40, 45]:
        for stop in [1.0, 1.5, 2.0]:
            for trail in [True, False]:
                test(S_rsi_divergence, {"rsi": rsi, "stop": stop, "trail": trail, "hold": 20},
                     f"F1 RSI Div  RSI<{rsi} S:{stop} T:{trail}")

    print(flush=True)
    for roc in [2.0, 3.0, 5.0]:
        for stop in [0.7, 1.0, 1.5]:
            for trail in [True, False]:
                test(S_roc_momentum, {"roc_min": roc, "stop": stop, "trail": trail, "hold": 15,
                                       "rsi_lo": 45, "rsi_hi": 65},
                     f"F2 ROC  ROC>{roc} S:{stop} T:{trail}")

    # ═══════ FINAL RANKINGS ═══════
    min_trades = 30

    print(f"\n{'='*130}")
    print(f"FINAL RANKINGS — TOP 30 BY TOTAL P&L (min {min_trades} trades)")
    print(f"{'='*130}", flush=True)
    ranked = sorted([r for r in results if r["trades"] >= min_trades],
                    key=lambda x: x["total_pnl"], reverse=True)
    for i, r in enumerate(ranked[:30]):
        print(f"#{i+1:>2}" + pfmt(r), flush=True)

    print(f"\n{'='*130}")
    print(f"TOP 20 BY WIN RATE (min {min_trades} trades)")
    print(f"{'='*130}", flush=True)
    ranked_wr = sorted([r for r in results if r["trades"] >= min_trades],
                       key=lambda x: x["wr"], reverse=True)
    for i, r in enumerate(ranked_wr[:20]):
        print(f"#{i+1:>2}" + pfmt(r), flush=True)

    print(f"\n{'='*130}")
    print(f"TOP 20 BY AVG P&L PER TRADE (min {min_trades} trades)")
    print(f"{'='*130}", flush=True)
    ranked_avg = sorted([r for r in results if r["trades"] >= min_trades],
                        key=lambda x: x["avg_pnl"], reverse=True)
    for i, r in enumerate(ranked_avg[:20]):
        print(f"#{i+1:>2}" + pfmt(r), flush=True)

    print(f"\n{'='*130}")
    print(f"TOP 15 BY PROFIT FACTOR (min {min_trades} trades)")
    print(f"{'='*130}", flush=True)
    ranked_pf = sorted([r for r in results if r["trades"] >= min_trades],
                       key=lambda x: x["pf"], reverse=True)
    for i, r in enumerate(ranked_pf[:15]):
        print(f"#{i+1:>2}" + pfmt(r), flush=True)

    print(f"\n{'='*130}")
    print(f"BEST RISK-ADJUSTED (min {min_trades} trades, positive P&L, lowest DD)")
    print(f"{'='*130}", flush=True)
    ranked_dd = sorted([r for r in results if r["trades"] >= min_trades and r["total_pnl"] > 0],
                       key=lambda x: x["dd"])
    for i, r in enumerate(ranked_dd[:15]):
        print(f"#{i+1:>2}" + pfmt(r), flush=True)

    elapsed = time.time() - t0
    print(f"\nTotal combos tested: {strat_count}", flush=True)
    print(f"Combos with >= 15 trades: {len(results)}", flush=True)
    print(f"Time: {elapsed/60:.1f} minutes", flush=True)
