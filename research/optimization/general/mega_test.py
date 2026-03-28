"""
MEGA Strategy Optimizer — Tests every strategy concept with parameter sweep.
Downloads S&P500 + NASDAQ100 stocks and runs 2-year backtests.

Strategy categories tested:
  A. Mean Reversion  (RSI oversold, BB lower, VWAP lower)
  B. Trend Following (EMA pullback, MACD momentum, ADX trend)
  C. Breakout        (Resistance break, BB squeeze, range expansion)
  D. Volume Profile  (VAL bounce, POC magnet)
  E. Pattern         (Swing failure, engulfing candle, gap & go)
  F. Momentum        (RSI momentum, MACD histogram, rate of change)

For each, we test multiple parameter combos:
  - Stop widths: 0.3, 0.5, 0.7, 1.0, 1.5, 2.0 ATR
  - Trailing stop: on/off
  - R:R minimums: 1.5, 2.0, 2.5, 3.0
  - Timeframes: 10, 15, 20, 30 days
"""
import sys, os, math, logging, time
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


# ══════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════

def load_sp500_nasdaq():
    """Get S&P500 + NASDAQ100 symbol list from Wikipedia."""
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
    print(f"Downloading {years}y data for {len(symbols)} stocks...")
    # Download extra year for warmup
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
            else:
                cs = data["Close"].dropna()
                hs = data["High"].dropna()
                ls = data["Low"].dropna()
                vs = data["Volume"].dropna()
            if len(cs) < 400: continue
            stock_data[sym] = {
                "closes": [float(x) for x in cs.values],
                "highs": [float(x) for x in hs.values],
                "lows": [float(x) for x in ls.values],
                "volumes": [float(x) for x in vs.values],
            }
        except:
            continue
    print(f"Got data for {len(stock_data)} stocks")
    return stock_data


# ══════════════════════════════════════════════════════════════════════════
# SHARED INDICATOR COMPUTATION
# ══════════════════════════════════════════════════════════════════════════

def compute_indicators(c, h, lo, v, idx):
    """Pre-compute all indicators up to idx. Returns dict or None if insufficient data."""
    if idx < 250: return None
    cl = c[:idx+1]; hi = h[:idx+1]; lw = lo[:idx+1]; vl = v[:idx+1]
    n = len(cl); current = cl[-1]
    if current <= 0: return None

    rsi_vals = _rsi(cl, 14)
    rsi_now = rsi_vals[-1] if rsi_vals[-1] is not None else 50
    rsi_prev = rsi_vals[-2] if len(rsi_vals) >= 2 and rsi_vals[-2] is not None else rsi_now

    macd_line, macd_signal, macd_hist = _macd(cl)
    macd_now = macd_hist[-1] if macd_hist[-1] is not None else 0
    macd_prev = macd_hist[-2] if len(macd_hist) >= 2 and macd_hist[-2] is not None else 0

    ema9 = _ema(cl, 9); ema21 = _ema(cl, 21)
    ema50 = _ema(cl, 50); ema200 = _ema(cl, 200)

    atr_vals = _atr(hi, lw, cl, 14)
    atr_now = atr_vals[-1] if atr_vals[-1] is not None else current * 0.02

    supports, resistances = _find_support_resistance(hi, lw, cl)
    avg_vol_20 = sum(vl[-21:-1]) / 20 if len(vl) >= 21 and sum(vl[-21:-1]) > 0 else max(vl[-1], 1)
    vol_ratio = vl[-1] / avg_vol_20 if avg_vol_20 > 0 else 1

    vp_60 = _volume_profile_value_area(cl[-60:], vl[-60:])
    bb_upper, bb_mid, bb_lower = _bollinger_bands(cl, 20, 2.0)
    bb_u = bb_upper[-1] if bb_upper[-1] is not None else current * 1.05
    bb_l = bb_lower[-1] if bb_lower[-1] is not None else current * 0.95
    bb_m = bb_mid[-1] if bb_mid[-1] is not None else current
    divergence = _detect_divergence(cl, rsi_vals, 20)

    e9 = ema9[-1] if ema9[-1] is not None else current
    e21 = ema21[-1] if ema21[-1] is not None else current
    e50 = ema50[-1] if ema50[-1] is not None else current
    e200 = ema200[-1] if ema200[-1] is not None else current

    above_200 = current > e200
    ema_bullish = e9 > e21 > e50
    ema_bearish = e9 < e21 < e50

    nearest_support = None
    nearest_resistance = None
    for s_price, s_strength, s_idx in supports:
        if s_price < current * 0.995:
            if nearest_support is None or s_price > nearest_support[0]:
                nearest_support = (s_price, s_strength)
    for r_price, r_strength, r_idx in resistances:
        if r_price > current * 1.005:
            if nearest_resistance is None or r_price < nearest_resistance[0]:
                nearest_resistance = (r_price, r_strength)

    recent_high = max(hi[-20:]) if len(hi) >= 20 else max(hi)
    recent_low = min(lw[-20:]) if len(lw) >= 20 else min(lw)
    five_day_low = min(lw[-5:]) if n >= 5 else lw[-1]
    five_day_high = max(hi[-5:]) if n >= 5 else hi[-1]
    prev_low = min(lw[-10:-5]) if n >= 10 else five_day_low
    prev_high = max(hi[-10:-5]) if n >= 10 else five_day_high

    # BB width for squeeze
    bb_width = (bb_u - bb_l) / bb_m * 100 if bb_m > 0 else 5
    bb_widths = []
    for i in range(max(0, len(cl)-20), len(cl)):
        if bb_upper[i] is not None and bb_lower[i] is not None and bb_mid[i] is not None and bb_mid[i] > 0:
            bb_widths.append((bb_upper[i] - bb_lower[i]) / bb_mid[i] * 100)
    avg_bb_width = sum(bb_widths) / len(bb_widths) if bb_widths else bb_width
    is_squeeze = bb_width < avg_bb_width * 0.7

    # MACD crosses
    macd_bull_cross = macd_now > 0 and macd_prev <= 0
    macd_bear_cross = macd_now < 0 and macd_prev >= 0

    # Rate of change (10 bar)
    roc_10 = (current - cl[-11]) / cl[-11] * 100 if n > 11 and cl[-11] > 0 else 0

    # Consecutive down/up days
    down_days = 0
    for i in range(len(cl)-1, max(len(cl)-8, 0), -1):
        if cl[i] < cl[i-1]: down_days += 1
        else: break
    up_days = 0
    for i in range(len(cl)-1, max(len(cl)-8, 0), -1):
        if cl[i] > cl[i-1]: up_days += 1
        else: break

    # Yesterday body
    body_prev = (cl[-2] - cl[-3]) / cl[-3] * 100 if n >= 3 else 0
    body_today = (cl[-1] - cl[-2]) / cl[-2] * 100 if n >= 2 else 0

    # Bullish engulfing
    bullish_engulf = (n >= 2 and cl[-2] < cl[-3] and  # prev red
                      cl[-1] > cl[-2] and  # today green
                      hi[-1] > hi[-2] and lw[-1] < lw[-2])  # today engulfs
    bearish_engulf = (n >= 2 and cl[-2] > cl[-3] and
                      cl[-1] < cl[-2] and
                      hi[-1] > hi[-2] and lw[-1] < lw[-2])

    return {
        "cl": cl, "hi": hi, "lw": lw, "vl": vl, "n": n, "current": current,
        "rsi_now": rsi_now, "rsi_prev": rsi_prev, "rsi_vals": rsi_vals,
        "macd_now": macd_now, "macd_prev": macd_prev,
        "macd_bull_cross": macd_bull_cross, "macd_bear_cross": macd_bear_cross,
        "e9": e9, "e21": e21, "e50": e50, "e200": e200,
        "ema9": ema9, "ema21": ema21, "ema50": ema50, "ema200": ema200,
        "atr_now": atr_now, "above_200": above_200,
        "ema_bullish": ema_bullish, "ema_bearish": ema_bearish,
        "vol_ratio": vol_ratio, "vp_60": vp_60,
        "bb_u": bb_u, "bb_l": bb_l, "bb_m": bb_m,
        "bb_upper": bb_upper, "bb_lower": bb_lower, "bb_mid": bb_mid,
        "bb_width": bb_width, "avg_bb_width": avg_bb_width, "is_squeeze": is_squeeze,
        "divergence": divergence,
        "nearest_support": nearest_support, "nearest_resistance": nearest_resistance,
        "supports": supports, "resistances": resistances,
        "recent_high": recent_high, "recent_low": recent_low,
        "five_day_low": five_day_low, "five_day_high": five_day_high,
        "prev_low": prev_low, "prev_high": prev_high,
        "roc_10": roc_10, "down_days": down_days, "up_days": up_days,
        "body_prev": body_prev, "body_today": body_today,
        "bullish_engulf": bullish_engulf, "bearish_engulf": bearish_engulf,
    }


# ══════════════════════════════════════════════════════════════════════════
# ALL STRATEGY DEFINITIONS
# Each returns a list of signal dicts with entry/target/stop/title/tf/trailing
# ══════════════════════════════════════════════════════════════════════════

def strat_rsi_bb_mean_revert(ind, params):
    """A1: RSI oversold at lower Bollinger Band — mean reversion to mid BB."""
    rsi_thresh = params.get("rsi_thresh", 35)
    stop_atr = params.get("stop_atr", 2.0)
    min_rr = params.get("min_rr", 1.8)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 15)

    cur = ind["current"]
    if cur > ind["bb_l"] * 1.01 or ind["rsi_now"] >= rsi_thresh or not ind["above_200"]:
        return []
    target = ind["bb_m"]
    stop = ind["bb_l"] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "RSI BB Mean Reversion", "timeframe": max_hold,
             "trailing": trailing, "score": 80}]


def strat_rsi_oversold_support(ind, params):
    """A2: RSI deeply oversold at a strong support level."""
    rsi_thresh = params.get("rsi_thresh", 30)
    stop_atr = params.get("stop_atr", 1.5)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 15)
    min_touches = params.get("min_touches", 2)

    cur = ind["current"]
    if ind["rsi_now"] > rsi_thresh or not ind["above_200"]: return []
    ns = ind["nearest_support"]
    if not ns or ns[1] < min_touches: return []
    if (cur - ns[0]) / cur * 100 > 4: return []
    target = ind["e21"] if ind["e21"] > cur * 1.03 else ind["e50"]
    target = max(target, cur * 1.05)
    stop = ns[0] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "RSI Oversold at Support", "timeframe": max_hold,
             "trailing": trailing, "score": 82}]


def strat_vp_val_bounce(ind, params):
    """A3: Volume Profile Value Area Low bounce."""
    rsi_thresh = params.get("rsi_thresh", 45)
    stop_atr = params.get("stop_atr", 1.5)
    min_rr = params.get("min_rr", 1.8)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 20)
    val_pct = params.get("val_pct", 1.02)  # how close to VAL

    cur = ind["current"]
    vp = ind["vp_60"]
    if not vp or not ind["above_200"]: return []
    val, poc, vah = vp
    if cur > val * val_pct or ind["rsi_now"] >= rsi_thresh: return []
    target = vah
    stop = val - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "VP Value Area Low Bounce", "timeframe": max_hold,
             "trailing": trailing, "score": 78}]


def strat_power_trend_pullback(ind, params):
    """B1: 21 EMA pullback in power trend (9>21>50>200)."""
    rsi_lo = params.get("rsi_lo", 40)
    rsi_hi = params.get("rsi_hi", 60)
    ema_pct = params.get("ema_pct", 1.5)
    stop_atr = params.get("stop_atr", 0.3)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", False)
    max_hold = params.get("max_hold", 10)

    cur = ind["current"]
    if not (ind["ema_bullish"] and ind["above_200"]): return []
    if not (rsi_lo <= ind["rsi_now"] <= rsi_hi): return []
    if abs(cur - ind["e21"]) / cur * 100 > ema_pct: return []
    if cur < ind["e21"] * 0.99: return []
    if ind["lw"][-1] > ind["e21"] * 1.005: return []
    target = ind["recent_high"]
    stop = ind["e50"] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "Power Trend 21 EMA Pullback", "timeframe": max_hold,
             "trailing": trailing, "score": 82}]


def strat_50ema_pullback(ind, params):
    """B2: 50 EMA pullback — deeper pullback in uptrend."""
    rsi_thresh = params.get("rsi_thresh", 45)
    stop_atr = params.get("stop_atr", 0.5)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 20)

    cur = ind["current"]
    if not ind["above_200"]: return []
    if ind["e50"] is None or ind["e200"] is None: return []
    if ind["e50"] <= ind["e200"]: return []  # 50 must be above 200
    if ind["rsi_now"] > rsi_thresh: return []
    # Price near 50 EMA
    if abs(cur - ind["e50"]) / cur * 100 > 2.0: return []
    if cur < ind["e50"] * 0.98: return []
    if ind["lw"][-1] > ind["e50"] * 1.01: return []
    target = ind["recent_high"]
    stop = ind["e200"] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "50 EMA Pullback in Uptrend", "timeframe": max_hold,
             "trailing": trailing, "score": 78}]


def strat_macd_momentum(ind, params):
    """B3: MACD bullish cross with price above 200 EMA."""
    stop_atr = params.get("stop_atr", 1.0)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", False)
    max_hold = params.get("max_hold", 20)
    rsi_max = params.get("rsi_max", 65)

    cur = ind["current"]
    if not ind["macd_bull_cross"] or not ind["above_200"]: return []
    if ind["rsi_now"] > rsi_max: return []
    target = ind["recent_high"] * 1.02
    stop = cur - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "MACD Bullish Cross Momentum", "timeframe": max_hold,
             "trailing": trailing, "score": 76}]


def strat_bb_squeeze_breakout(ind, params):
    """C1: Bollinger Band squeeze then breakout above upper band."""
    stop_atr = params.get("stop_atr", 0.5)
    min_rr = params.get("min_rr", 1.8)
    trailing = params.get("trailing", False)
    max_hold = params.get("max_hold", 20)
    vol_min = params.get("vol_min", 1.3)
    rsi_max = params.get("rsi_max", 75)

    cur = ind["current"]
    if not ind["is_squeeze"] or cur <= ind["bb_u"]: return []
    if not ind["above_200"]: return []
    if ind["vol_ratio"] < vol_min: return []
    if ind["rsi_now"] > rsi_max or ind["rsi_now"] < 50: return []
    band_w = ind["bb_u"] - ind["bb_l"]
    target = cur + band_w * 1.5
    stop = ind["bb_m"] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "BB Squeeze Breakout", "timeframe": max_hold,
             "trailing": trailing, "score": 84}]


def strat_resistance_breakout(ind, params):
    """C2: Breaking above resistance with volume confirmation."""
    stop_atr = params.get("stop_atr", 0.8)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", False)
    max_hold = params.get("max_hold", 20)
    vol_min = params.get("vol_min", 1.8)

    cur = ind["current"]
    nr = ind["nearest_resistance"]
    if not nr or cur <= nr[0]: return []
    if not ind["above_200"] or not ind["ema_bullish"]: return []
    if ind["vol_ratio"] < vol_min: return []
    if not (50 <= ind["rsi_now"] <= 70): return []
    r_price, r_touches = nr
    move = r_price - ind["recent_low"]
    target = r_price + move * 0.8
    stop = r_price - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "Resistance Breakout on Volume", "timeframe": max_hold,
             "trailing": trailing, "score": 80}]


def strat_swing_failure_buy(ind, params):
    """E1: Swing failure — false breakdown then reclaim."""
    stop_atr = params.get("stop_atr", 0.5)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 15)
    require_200 = params.get("require_200", True)

    cur = ind["current"]; n = ind["n"]
    if n < 10: return []
    if require_200 and not ind["above_200"]: return []
    if not (ind["five_day_low"] < ind["prev_low"] * 0.998): return []
    if cur <= ind["prev_low"]: return []
    if ind["cl"][-1] <= ind["cl"][-2]: return []
    if ind["rsi_now"] >= 50 or ind["rsi_now"] <= ind["rsi_prev"]: return []
    target = ind["recent_high"]
    stop = ind["five_day_low"] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "Swing Failure False Breakdown", "timeframe": max_hold,
             "trailing": trailing, "score": 85}]


def strat_engulfing_reversal(ind, params):
    """E2: Bullish engulfing candle at oversold levels."""
    rsi_thresh = params.get("rsi_thresh", 40)
    stop_atr = params.get("stop_atr", 1.0)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 15)

    cur = ind["current"]
    if not ind["bullish_engulf"]: return []
    if not ind["above_200"]: return []
    if ind["rsi_now"] > rsi_thresh: return []
    target = ind["e21"] if ind["e21"] > cur * 1.03 else ind["recent_high"] * 0.98
    target = max(target, cur * 1.04)
    stop = ind["lw"][-1] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "Bullish Engulfing Reversal", "timeframe": max_hold,
             "trailing": trailing, "score": 78}]


def strat_oversold_bounce_3down(ind, params):
    """E3: Three consecutive down days + RSI oversold = bounce."""
    rsi_thresh = params.get("rsi_thresh", 40)
    min_down = params.get("min_down", 3)
    stop_atr = params.get("stop_atr", 1.5)
    min_rr = params.get("min_rr", 1.8)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 10)

    cur = ind["current"]
    if not ind["above_200"]: return []
    if ind["down_days"] < min_down: return []
    if ind["rsi_now"] > rsi_thresh: return []
    target = ind["bb_m"]
    stop = cur - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "Oversold 3-Day Down Bounce", "timeframe": max_hold,
             "trailing": trailing, "score": 76}]


def strat_rsi_divergence_buy(ind, params):
    """F1: Bullish RSI divergence at oversold + above 200."""
    rsi_thresh = params.get("rsi_thresh", 40)
    stop_atr = params.get("stop_atr", 1.5)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 20)

    cur = ind["current"]
    if ind["divergence"] != "bullish": return []
    if not ind["above_200"]: return []
    if ind["rsi_now"] > rsi_thresh: return []
    target = ind["e21"] if ind["e21"] > cur * 1.03 else ind["bb_m"]
    target = max(target, cur * 1.05)
    stop = ind["recent_low"] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "Bullish RSI Divergence", "timeframe": max_hold,
             "trailing": trailing, "score": 82}]


def strat_roc_momentum(ind, params):
    """F2: Rate of change momentum — 10-bar ROC positive after reset."""
    roc_min = params.get("roc_min", 2.0)
    rsi_lo = params.get("rsi_lo", 45)
    rsi_hi = params.get("rsi_hi", 65)
    stop_atr = params.get("stop_atr", 1.0)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", False)
    max_hold = params.get("max_hold", 15)

    cur = ind["current"]
    if not ind["above_200"]: return []
    if ind["roc_10"] < roc_min: return []
    if not (rsi_lo <= ind["rsi_now"] <= rsi_hi): return []
    if ind["vol_ratio"] < 1.2: return []
    target = cur * (1 + ind["roc_10"] / 100)  # project same move
    stop = cur - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "ROC Momentum Continuation", "timeframe": max_hold,
             "trailing": trailing, "score": 76}]


def strat_200ema_bounce(ind, params):
    """B4: Price bounces off 200 EMA in broad uptrend."""
    rsi_thresh = params.get("rsi_thresh", 45)
    stop_atr = params.get("stop_atr", 1.0)
    min_rr = params.get("min_rr", 2.0)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 20)

    cur = ind["current"]
    if ind["e200"] is None: return []
    # Price within 1.5% of 200 EMA and above it
    if abs(cur - ind["e200"]) / cur * 100 > 1.5: return []
    if cur < ind["e200"] * 0.985: return []
    if ind["rsi_now"] > rsi_thresh: return []
    # 200 EMA must be rising
    e200_arr = ind["ema200"]
    if len(e200_arr) < 22 or e200_arr[-1] is None or e200_arr[-21] is None: return []
    if e200_arr[-1] <= e200_arr[-21]: return []  # 200 EMA must be rising
    if ind["lw"][-1] > ind["e200"] * 1.01: return []
    target = ind["recent_high"]
    target = max(target, cur * 1.05)
    stop = ind["e200"] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "200 EMA Bounce", "timeframe": max_hold,
             "trailing": trailing, "score": 80}]


def strat_gap_down_reversal(ind, params):
    """E4: Gap down reversal — opens significantly lower but recovers."""
    min_gap = params.get("min_gap", -2.0)  # minimum gap down %
    stop_atr = params.get("stop_atr", 1.5)
    min_rr = params.get("min_rr", 1.8)
    trailing = params.get("trailing", True)
    max_hold = params.get("max_hold", 10)

    cur = ind["current"]; n = ind["n"]
    if n < 3 or not ind["above_200"]: return []
    # Today's open approximated by yesterday's close → today's low gap
    prev_close = ind["cl"][-2]
    today_open_approx = ind["lw"][-1] if ind["lw"][-1] < prev_close else prev_close
    gap_pct = (today_open_approx - prev_close) / prev_close * 100
    if gap_pct > min_gap: return []  # not enough gap
    if cur <= prev_close * 0.99: return []  # must have recovered
    if ind["rsi_now"] > 50: return []
    target = ind["bb_m"]
    target = max(target, prev_close * 1.02)
    stop = ind["lw"][-1] - ind["atr_now"] * stop_atr
    risk = cur - stop; reward = target - cur
    if risk <= 0 or reward <= 0 or reward / risk < min_rr: return []
    return [{"type": "BUY", "entry": cur, "target": target, "stop": stop,
             "title": "Gap Down Reversal", "timeframe": max_hold,
             "trailing": trailing, "score": 78}]


# ══════════════════════════════════════════════════════════════════════════
# TRADE SIMULATION
# ══════════════════════════════════════════════════════════════════════════

def simulate_trade(trade, closes, highs, lows, entry_idx):
    entry = trade["entry"]; target = trade["target"]; stop = trade["stop"]
    is_buy = trade["type"] == "BUY"
    max_hold = trade.get("timeframe", 20) if isinstance(trade.get("timeframe"), int) else 20
    trailing = trade.get("trailing", False)
    n = len(closes)
    if is_buy:
        if target <= entry or stop >= entry: return None
    else:
        if target >= entry or stop <= entry: return None

    be_trigger = entry + (target - entry) * 0.5 if is_buy else entry - (entry - target) * 0.5
    cur_stop = stop; trailed = False
    exit_price = None; exit_reason = None

    for i in range(entry_idx + 1, min(entry_idx + max_hold + 1, n)):
        if is_buy:
            if trailing and not trailed and highs[i] >= be_trigger:
                cur_stop = entry * 1.001; trailed = True
            if lows[i] <= cur_stop:
                exit_price = cur_stop; exit_reason = "stop"; break
            if highs[i] >= target:
                exit_price = target; exit_reason = "target"; break
        else:
            if trailing and not trailed and lows[i] <= be_trigger:
                cur_stop = entry * 0.999; trailed = True
            if highs[i] >= cur_stop:
                exit_price = cur_stop; exit_reason = "stop"; break
            if lows[i] <= target:
                exit_price = target; exit_reason = "target"; break

    if exit_price is None:
        last = min(entry_idx + max_hold, n - 1)
        exit_price = closes[last]; exit_reason = "expiry"

    pnl = (exit_price - entry) / entry * 100 if is_buy else (entry - exit_price) / entry * 100
    risk = abs(entry - stop)
    return {"pnl_pct": round(pnl, 2), "exit_reason": exit_reason, "is_win": pnl > 0,
            "title": trade["title"], "type": trade["type"], "trailed": trailed,
            "risk_pct": round(risk / entry * 100, 2)}


# ══════════════════════════════════════════════════════════════════════════
# TEST RUNNER
# ══════════════════════════════════════════════════════════════════════════

def run_strategy_test(stock_data, strat_func, params, warmup=252, label=None):
    """Run a single strategy with given params across all stocks."""
    all_trades = []
    for sym, sd in stock_data.items():
        c = sd["closes"]; h = sd["highs"]; lo = sd["lows"]; v = sd["volumes"]
        n = len(c)
        if n <= warmup + 20: continue
        last_idx = -999
        for bar_idx in range(warmup, n - 5):
            if bar_idx - last_idx < 10: continue  # 10-bar cooldown
            ind = compute_indicators(c, h, lo, v, bar_idx)
            if ind is None: continue
            sigs = strat_func(ind, params)
            for sig in sigs:
                result = simulate_trade(sig, c, h, lo, bar_idx)
                if result is None: continue
                last_idx = bar_idx
                result["symbol"] = sym
                all_trades.append(result)
    return all_trades


def analyze_trades(trades, label=""):
    if not trades:
        return {"label": label, "trades": 0, "wr": 0, "avg_pnl": 0, "total_pnl": 0,
                "tgt_pct": 0, "stp_pct": 0, "exp_pct": 0, "equity": 100000, "dd": 0, "trail_pct": 0}
    total = len(trades)
    wins = sum(1 for t in trades if t["is_win"])
    wr = wins / total * 100
    avg_pnl = sum(t["pnl_pct"] for t in trades) / total
    tot_pnl = sum(t["pnl_pct"] for t in trades)
    tgt = sum(1 for t in trades if t["exit_reason"] == "target") / total * 100
    stp = sum(1 for t in trades if t["exit_reason"] == "stop") / total * 100
    exp = sum(1 for t in trades if t["exit_reason"] == "expiry") / total * 100
    trail = sum(1 for t in trades if t.get("trailed")) / total * 100
    # Equity sim
    bal = 100000; peak = bal; max_dd = 0
    for t in trades:
        rp = t["risk_pct"]
        pos = (bal * 0.02) / (rp / 100) if rp > 0 else bal * 0.05
        pos = min(pos, bal * 0.25)
        bal += pos * (t["pnl_pct"] / 100)
        if bal > peak: peak = bal
        dd = (peak - bal) / peak * 100
        max_dd = max(max_dd, dd)
    return {"label": label, "trades": total, "wins": wins, "wr": round(wr, 1),
            "avg_pnl": round(avg_pnl, 2), "total_pnl": round(tot_pnl, 1),
            "tgt_pct": round(tgt, 1), "stp_pct": round(stp, 1), "exp_pct": round(exp, 1),
            "equity": round(bal), "dd": round(max_dd, 1), "trail_pct": round(trail, 1)}


def print_result(r):
    print(f"  {r['label']:<55} {r['trades']:>5} trades  WR:{r['wr']:>5.1f}%  "
          f"Avg:{r['avg_pnl']:>+6.2f}%  Tot:{r['total_pnl']:>+8.1f}%  "
          f"${r['equity']:>10,}  DD:{r['dd']:>5.1f}%  Tgt:{r['tgt_pct']:.0f}% Stp:{r['stp_pct']:.0f}% Exp:{r['exp_pct']:.0f}%")


# ══════════════════════════════════════════════════════════════════════════
# MAIN: RUN ALL TESTS
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.time()

    # Load stock data
    symbols = load_sp500_nasdaq()
    print(f"Found {len(symbols)} symbols from S&P500 + NASDAQ100")
    stock_data = download_data(symbols, years=2)

    results = []

    # ════════════ A. MEAN REVERSION STRATEGIES ════════════
    print("\n" + "="*120)
    print("A. MEAN REVERSION STRATEGIES")
    print("="*120)

    # A1: RSI + BB Mean Reversion — sweep stop widths and RSI thresholds
    for rsi in [30, 35, 40]:
        for stop in [1.0, 1.5, 2.0, 2.5]:
            for trail in [True, False]:
                for hold in [10, 15, 20]:
                    p = {"rsi_thresh": rsi, "stop_atr": stop, "trailing": trail, "max_hold": hold, "min_rr": 1.5}
                    label = f"A1 RSI-BB MeanRev  RSI<{rsi} Stop:{stop}ATR Trail:{trail} Hold:{hold}"
                    trades = run_strategy_test(stock_data, strat_rsi_bb_mean_revert, p, label=label)
                    r = analyze_trades(trades, label)
                    if r["trades"] >= 20: results.append(r); print_result(r)

    # A2: RSI Oversold at Support
    print()
    for rsi in [25, 30, 35]:
        for stop in [1.0, 1.5, 2.0]:
            for touch in [2, 3]:
                p = {"rsi_thresh": rsi, "stop_atr": stop, "min_touches": touch, "trailing": True, "max_hold": 15}
                label = f"A2 RSI Oversold@Supp  RSI<{rsi} Stop:{stop}ATR Tch>={touch}"
                trades = run_strategy_test(stock_data, strat_rsi_oversold_support, p, label=label)
                r = analyze_trades(trades, label)
                if r["trades"] >= 10: results.append(r); print_result(r)

    # A3: VP VAL Bounce
    print()
    for rsi in [40, 45, 50]:
        for stop in [1.0, 1.5, 2.0]:
            for trail in [True, False]:
                for val_pct in [1.01, 1.02, 1.03]:
                    p = {"rsi_thresh": rsi, "stop_atr": stop, "trailing": trail, "val_pct": val_pct, "max_hold": 20, "min_rr": 1.5}
                    label = f"A3 VP VAL Bounce  RSI<{rsi} Stop:{stop}ATR Trail:{trail} VAL*{val_pct}"
                    trades = run_strategy_test(stock_data, strat_vp_val_bounce, p, label=label)
                    r = analyze_trades(trades, label)
                    if r["trades"] >= 20: results.append(r); print_result(r)

    # ════════════ B. TREND FOLLOWING STRATEGIES ════════════
    print("\n" + "="*120)
    print("B. TREND FOLLOWING STRATEGIES")
    print("="*120)

    # B1: Power Trend 21 EMA
    for rsi_lo, rsi_hi in [(35, 55), (40, 60), (35, 60)]:
        for stop in [0.3, 0.5, 0.7, 1.0]:
            for trail in [True, False]:
                for hold in [10, 15, 20]:
                    for ema_pct in [1.5, 2.0]:
                        p = {"rsi_lo": rsi_lo, "rsi_hi": rsi_hi, "stop_atr": stop,
                             "trailing": trail, "max_hold": hold, "ema_pct": ema_pct, "min_rr": 1.8}
                        label = f"B1 PowerTrend  RSI:{rsi_lo}-{rsi_hi} Stp:{stop}ATR Tr:{trail} H:{hold} E:{ema_pct}%"
                        trades = run_strategy_test(stock_data, strat_power_trend_pullback, p, label=label)
                        r = analyze_trades(trades, label)
                        if r["trades"] >= 30: results.append(r); print_result(r)

    # B2: 50 EMA Pullback
    print()
    for rsi in [40, 45, 50]:
        for stop in [0.5, 1.0, 1.5]:
            for trail in [True, False]:
                p = {"rsi_thresh": rsi, "stop_atr": stop, "trailing": trail, "max_hold": 20}
                label = f"B2 50EMA Pullback  RSI<{rsi} Stp:{stop}ATR Tr:{trail}"
                trades = run_strategy_test(stock_data, strat_50ema_pullback, p, label=label)
                r = analyze_trades(trades, label)
                if r["trades"] >= 10: results.append(r); print_result(r)

    # B3: MACD Momentum
    print()
    for stop in [0.7, 1.0, 1.5]:
        for trail in [True, False]:
            for hold in [15, 20, 30]:
                p = {"stop_atr": stop, "trailing": trail, "max_hold": hold}
                label = f"B3 MACD Cross  Stp:{stop}ATR Tr:{trail} H:{hold}"
                trades = run_strategy_test(stock_data, strat_macd_momentum, p, label=label)
                r = analyze_trades(trades, label)
                if r["trades"] >= 20: results.append(r); print_result(r)

    # B4: 200 EMA Bounce
    print()
    for rsi in [40, 45, 50]:
        for stop in [0.5, 1.0, 1.5]:
            for trail in [True, False]:
                p = {"rsi_thresh": rsi, "stop_atr": stop, "trailing": trail, "max_hold": 20}
                label = f"B4 200EMA Bounce  RSI<{rsi} Stp:{stop}ATR Tr:{trail}"
                trades = run_strategy_test(stock_data, strat_200ema_bounce, p, label=label)
                r = analyze_trades(trades, label)
                if r["trades"] >= 10: results.append(r); print_result(r)

    # ════════════ C. BREAKOUT STRATEGIES ════════════
    print("\n" + "="*120)
    print("C. BREAKOUT STRATEGIES")
    print("="*120)

    # C1: BB Squeeze
    for stop in [0.3, 0.5, 1.0]:
        for vol in [1.0, 1.3, 1.5]:
            for trail in [True, False]:
                p = {"stop_atr": stop, "vol_min": vol, "trailing": trail, "max_hold": 20}
                label = f"C1 BB Squeeze  Stp:{stop}ATR Vol>{vol}x Tr:{trail}"
                trades = run_strategy_test(stock_data, strat_bb_squeeze_breakout, p, label=label)
                r = analyze_trades(trades, label)
                if r["trades"] >= 10: results.append(r); print_result(r)

    # C2: Resistance Breakout
    print()
    for stop in [0.5, 0.8, 1.2]:
        for vol in [1.5, 1.8, 2.5]:
            p = {"stop_atr": stop, "vol_min": vol, "trailing": False, "max_hold": 20}
            label = f"C2 Resistance Break  Stp:{stop}ATR Vol>{vol}x"
            trades = run_strategy_test(stock_data, strat_resistance_breakout, p, label=label)
            r = analyze_trades(trades, label)
            if r["trades"] >= 10: results.append(r); print_result(r)

    # ════════════ E. PATTERN STRATEGIES ════════════
    print("\n" + "="*120)
    print("E. PATTERN STRATEGIES")
    print("="*120)

    # E1: Swing Failure
    for stop in [0.3, 0.5, 0.7, 1.0]:
        for trail in [True, False]:
            for req200 in [True, False]:
                p = {"stop_atr": stop, "trailing": trail, "require_200": req200, "max_hold": 15}
                label = f"E1 SwingFail  Stp:{stop}ATR Tr:{trail} >200:{req200}"
                trades = run_strategy_test(stock_data, strat_swing_failure_buy, p, label=label)
                r = analyze_trades(trades, label)
                if r["trades"] >= 10: results.append(r); print_result(r)

    # E2: Engulfing
    print()
    for rsi in [35, 40, 45]:
        for stop in [0.5, 1.0, 1.5]:
            p = {"rsi_thresh": rsi, "stop_atr": stop, "trailing": True, "max_hold": 15}
            label = f"E2 Engulfing  RSI<{rsi} Stp:{stop}ATR"
            trades = run_strategy_test(stock_data, strat_engulfing_reversal, p, label=label)
            r = analyze_trades(trades, label)
            if r["trades"] >= 10: results.append(r); print_result(r)

    # E3: 3-Day Down Bounce
    print()
    for rsi in [35, 40, 45]:
        for down in [3, 4]:
            for stop in [1.0, 1.5, 2.0]:
                p = {"rsi_thresh": rsi, "min_down": down, "stop_atr": stop, "trailing": True, "max_hold": 10}
                label = f"E3 {down}-Down Bounce  RSI<{rsi} Stp:{stop}ATR"
                trades = run_strategy_test(stock_data, strat_oversold_bounce_3down, p, label=label)
                r = analyze_trades(trades, label)
                if r["trades"] >= 10: results.append(r); print_result(r)

    # E4: Gap Down Reversal
    print()
    for gap in [-1.5, -2.0, -3.0]:
        for stop in [1.0, 1.5, 2.0]:
            p = {"min_gap": gap, "stop_atr": stop, "trailing": True, "max_hold": 10}
            label = f"E4 Gap Down Rev  Gap<{gap}% Stp:{stop}ATR"
            trades = run_strategy_test(stock_data, strat_gap_down_reversal, p, label=label)
            r = analyze_trades(trades, label)
            if r["trades"] >= 10: results.append(r); print_result(r)

    # ════════════ F. MOMENTUM STRATEGIES ════════════
    print("\n" + "="*120)
    print("F. MOMENTUM STRATEGIES")
    print("="*120)

    # F1: RSI Divergence
    for rsi in [35, 40, 45]:
        for stop in [1.0, 1.5, 2.0]:
            p = {"rsi_thresh": rsi, "stop_atr": stop, "trailing": True, "max_hold": 20}
            label = f"F1 RSI Divergence  RSI<{rsi} Stp:{stop}ATR"
            trades = run_strategy_test(stock_data, strat_rsi_divergence_buy, p, label=label)
            r = analyze_trades(trades, label)
            if r["trades"] >= 10: results.append(r); print_result(r)

    # F2: ROC Momentum
    print()
    for roc in [2.0, 3.0, 5.0]:
        for stop in [0.7, 1.0, 1.5]:
            p = {"roc_min": roc, "stop_atr": stop, "trailing": False, "max_hold": 15}
            label = f"F2 ROC Momentum  ROC>{roc}% Stp:{stop}ATR"
            trades = run_strategy_test(stock_data, strat_roc_momentum, p, label=label)
            r = analyze_trades(trades, label)
            if r["trades"] >= 10: results.append(r); print_result(r)

    # ════════════ FINAL RANKINGS ════════════
    print("\n" + "="*120)
    print("FINAL RANKINGS — TOP 30 BY TOTAL P&L (minimum 30 trades)")
    print("="*120)
    ranked = [r for r in results if r["trades"] >= 30]
    ranked.sort(key=lambda x: x["total_pnl"], reverse=True)
    for i, r in enumerate(ranked[:30]):
        print(f"#{i+1:>2}", end="")
        print_result(r)

    print(f"\n{'='*120}")
    print("TOP 20 BY WIN RATE (minimum 50 trades)")
    print("="*120)
    ranked_wr = [r for r in results if r["trades"] >= 50]
    ranked_wr.sort(key=lambda x: x["wr"], reverse=True)
    for i, r in enumerate(ranked_wr[:20]):
        print(f"#{i+1:>2}", end="")
        print_result(r)

    print(f"\n{'='*120}")
    print("TOP 20 BY AVG P&L PER TRADE (minimum 30 trades)")
    print("="*120)
    ranked_avg = [r for r in results if r["trades"] >= 30]
    ranked_avg.sort(key=lambda x: x["avg_pnl"], reverse=True)
    for i, r in enumerate(ranked_avg[:20]):
        print(f"#{i+1:>2}", end="")
        print_result(r)

    print(f"\n{'='*120}")
    print("LOWEST DRAWDOWN (minimum 50 trades, positive total P&L only)")
    print("="*120)
    ranked_dd = [r for r in results if r["trades"] >= 50 and r["total_pnl"] > 0]
    ranked_dd.sort(key=lambda x: x["dd"])
    for i, r in enumerate(ranked_dd[:15]):
        print(f"#{i+1:>2}", end="")
        print_result(r)

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed/60:.1f} minutes")
    print(f"Total parameter combos tested: {len(results)}")
