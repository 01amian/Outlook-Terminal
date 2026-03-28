"""
MEGA Strategy Optimizer — AURA Edition
Goal: Find a strategy with ~70% WR and ~1:3 RR (or as close as possible).

Approach:
  1. Multi-factor CONFLUENCE scoring (require many signals to agree)
  2. Specialized high-WR pattern combos
  3. Test on S&P 500 only, NASDAQ only, and all stocks
  4. Tight stops for better RR, adaptive targets
  5. Thousands of parameter combos

Reuses mega_test_v2 infrastructure.
"""
import sys, os, math, logging, time, json
logging.basicConfig(level=logging.WARNING)
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "general"))

from mega_test_v2 import (
    load_sp500_nasdaq, download_data, precompute_stock, get_bar,
    simulate_trade, run_test, analyze, pfmt, sig, WARMUP,
)
from scanner import (
    _ema, _sma, _rsi, _macd, _atr,
    _find_support_resistance, _detect_divergence,
    _volume_profile_poc, _volume_profile_value_area, _bollinger_bands,
)
import requests
from bs4 import BeautifulSoup


# ══════════════════════════════════════════
# EXTENDED PRECOMPUTE  — adds more bar-level features
# ══════════════════════════════════════════

def precompute_stock_ext(sym, sd):
    """Extended precompute with extra features for Aura strategies."""
    c = sd["closes"]; h = sd["highs"]; lo = sd["lows"]; v = sd["volumes"]; op = sd["opens"]
    n = len(c)
    if n < WARMUP + 20:
        return None

    rsi_arr = _rsi(c, 14)
    macd_l, macd_s, macd_h = _macd(c)
    e9 = _ema(c, 9); e21 = _ema(c, 21); e50 = _ema(c, 50); e200 = _ema(c, 200)
    e5 = _ema(c, 5)
    sma20 = _sma(c, 20); sma50 = _sma(c, 50)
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

    # Hammer detection array (long lower wick, small body at top)
    hammer = [False] * n
    for i in range(1, n):
        body = abs(c[i] - op[i])
        full_range = h[i] - lo[i]
        if full_range <= 0:
            continue
        lower_wick = min(c[i], op[i]) - lo[i]
        upper_wick = h[i] - max(c[i], op[i])
        if lower_wick > body * 2 and upper_wick < body * 0.5 and full_range > 0:
            hammer[i] = True

    # Doji detection (very small body relative to range)
    doji = [False] * n
    for i in range(n):
        body = abs(c[i] - op[i])
        full_range = h[i] - lo[i]
        if full_range > 0 and body / full_range < 0.1:
            doji[i] = True

    # Morning star (3-bar pattern: big red, small body, big green)
    morning_star = [False] * n
    for i in range(2, n):
        r1 = h[i-2] - lo[i-2]
        b1 = c[i-2] - op[i-2]  # negative = red
        b2 = abs(c[i-1] - op[i-1])
        b3 = c[i] - op[i]  # positive = green
        r3 = h[i] - lo[i]
        if r1 > 0 and r3 > 0 and b1 < -r1 * 0.4 and b2 < r1 * 0.2 and b3 > r3 * 0.4:
            morning_star[i] = True

    # Three white soldiers (3 consecutive big green candles)
    three_white = [False] * n
    for i in range(2, n):
        g1 = c[i-2] > op[i-2] and (c[i-2] - op[i-2]) > (h[i-2] - lo[i-2]) * 0.5
        g2 = c[i-1] > op[i-1] and (c[i-1] - op[i-1]) > (h[i-1] - lo[i-1]) * 0.5
        g3 = c[i] > op[i] and (c[i] - op[i]) > (h[i] - lo[i]) * 0.5
        if g1 and g2 and g3 and c[i] > c[i-1] > c[i-2]:
            three_white[i] = True

    # ATR percentile (current ATR vs 100-bar ATR range)
    atr_pctile = [50.0] * n
    for i in range(100, n):
        if atr_arr[i] is None:
            continue
        window = [a for a in atr_arr[i-100:i] if a is not None]
        if not window:
            continue
        below = sum(1 for a in window if a <= atr_arr[i])
        atr_pctile[i] = below / len(window) * 100

    # Close position within day's range (0=low, 100=high)
    close_pos = [50.0] * n
    for i in range(n):
        rng = h[i] - lo[i]
        if rng > 0:
            close_pos[i] = (c[i] - lo[i]) / rng * 100

    # RSI slope (current vs 3 bars ago)
    rsi_slope = [0.0] * n
    for i in range(3, n):
        r_now = rsi_arr[i] if rsi_arr[i] is not None else 50
        r_prev = rsi_arr[i-3] if rsi_arr[i-3] is not None else 50
        rsi_slope[i] = r_now - r_prev

    return {
        "sym": sym, "c": c, "h": h, "lo": lo, "v": v, "op": op, "n": n,
        "rsi": rsi_arr, "macd_h": macd_h, "macd_l": macd_l, "macd_s": macd_s,
        "e5": e5, "e9": e9, "e21": e21, "e50": e50, "e200": e200,
        "sma20": sma20, "sma50": sma50,
        "atr": atr_arr, "bb_u": bb_u, "bb_m": bb_m, "bb_l": bb_l,
        "bb_width": bb_width, "vol_ratio": vol_ratio,
        "recent_hi": recent_hi, "recent_lo": recent_lo,
        "down_days": down_days, "up_days": up_days,
        "hammer": hammer, "doji": doji,
        "morning_star": morning_star, "three_white": three_white,
        "atr_pctile": atr_pctile, "close_pos": close_pos,
        "rsi_slope": rsi_slope,
    }


def get_bar_ext(pc, i):
    """Extended bar data with all the new features."""
    if i < WARMUP or i >= pc["n"]:
        return None
    cur = pc["c"][i]
    if cur <= 0:
        return None
    rsi = pc["rsi"][i] if pc["rsi"][i] is not None else 50
    rsi_prev = pc["rsi"][i-1] if i > 0 and pc["rsi"][i-1] is not None else rsi
    mh = pc["macd_h"][i] if pc["macd_h"][i] is not None else 0
    mh_prev = pc["macd_h"][i-1] if i > 0 and pc["macd_h"][i-1] is not None else 0
    e5 = pc["e5"][i] if pc["e5"][i] is not None else cur
    e9 = pc["e9"][i] if pc["e9"][i] is not None else cur
    e21 = pc["e21"][i] if pc["e21"][i] is not None else cur
    e50 = pc["e50"][i] if pc["e50"][i] is not None else cur
    e200 = pc["e200"][i] if pc["e200"][i] is not None else cur
    sma20 = pc["sma20"][i] if pc["sma20"][i] is not None else cur
    atr = pc["atr"][i] if pc["atr"][i] is not None else cur * 0.02
    bbu = pc["bb_u"][i] if pc["bb_u"][i] is not None else cur * 1.05
    bbm = pc["bb_m"][i] if pc["bb_m"][i] is not None else cur
    bbl = pc["bb_l"][i] if pc["bb_l"][i] is not None else cur * 0.95

    above_200 = cur > e200
    ema_bull = e9 > e21 > e50
    macd_bull_x = mh > 0 and mh_prev <= 0
    macd_rising = mh > mh_prev

    # BB squeeze
    bw = pc["bb_width"][i]
    avg_bw = sum(pc["bb_width"][max(0,i-20):i]) / 20 if i >= 20 else bw + 1
    is_squeeze = bw < avg_bw * 0.7 if avg_bw > 0 else False

    # 5-day low/high and prev 5-day
    fd_lo = min(pc["lo"][max(0,i-4):i+1])
    fd_hi = max(pc["h"][max(0,i-4):i+1])
    prev_lo = min(pc["lo"][max(0,i-9):max(1,i-4)]) if i >= 5 else fd_lo
    prev_hi = max(pc["h"][max(0,i-9):max(1,i-4)]) if i >= 5 else fd_hi

    body_today = (pc["c"][i] - pc["c"][i-1]) / pc["c"][i-1] * 100 if i > 0 and pc["c"][i-1] > 0 else 0
    body_prev = (pc["c"][i-1] - pc["c"][i-2]) / pc["c"][i-2] * 100 if i > 1 and pc["c"][i-2] > 0 else 0

    # Engulfing
    bullish_engulf = False
    if i >= 2:
        if (pc["c"][i-1] < pc["c"][i-2] and pc["c"][i] > pc["c"][i-1] and
                pc["h"][i] > pc["h"][i-1] and pc["lo"][i] < pc["lo"][i-1]):
            bullish_engulf = True

    roc10 = (cur - pc["c"][i-10]) / pc["c"][i-10] * 100 if i >= 10 and pc["c"][i-10] > 0 else 0
    gap_pct = (pc["op"][i] - pc["c"][i-1]) / pc["c"][i-1] * 100 if i > 0 and pc["c"][i-1] > 0 else 0

    # Green candle today
    green_today = pc["c"][i] > pc["op"][i]

    # Price relative to key levels (in %)
    dist_to_e21 = (cur - e21) / cur * 100
    dist_to_e50 = (cur - e50) / cur * 100
    dist_to_e200 = (cur - e200) / cur * 100
    dist_to_bbl = (cur - bbl) / cur * 100
    dist_to_bbm = (cur - bbm) / cur * 100

    return {
        "cur": cur, "rsi": rsi, "rsi_prev": rsi_prev,
        "mh": mh, "mh_prev": mh_prev, "macd_bull_x": macd_bull_x, "macd_rising": macd_rising,
        "e5": e5, "e9": e9, "e21": e21, "e50": e50, "e200": e200, "sma20": sma20,
        "above_200": above_200, "ema_bull": ema_bull,
        "atr": atr, "bbu": bbu, "bbm": bbm, "bbl": bbl,
        "bw": bw, "is_squeeze": is_squeeze,
        "vol_ratio": pc["vol_ratio"][i],
        "recent_hi": pc["recent_hi"][i], "recent_lo": pc["recent_lo"][i],
        "fd_lo": fd_lo, "fd_hi": fd_hi, "prev_lo": prev_lo, "prev_hi": prev_hi,
        "down_days": pc["down_days"][i], "up_days": pc["up_days"][i],
        "body_today": body_today, "body_prev": body_prev,
        "bullish_engulf": bullish_engulf,
        "roc10": roc10, "gap_pct": gap_pct,
        "lo_i": pc["lo"][i], "hi_i": pc["h"][i], "open_i": pc["op"][i],
        "hammer": pc["hammer"][i], "doji": pc["doji"][i],
        "morning_star": pc["morning_star"][i], "three_white": pc["three_white"][i],
        "atr_pctile": pc["atr_pctile"][i], "close_pos": pc["close_pos"][i],
        "rsi_slope": pc["rsi_slope"][i],
        "green_today": green_today,
        "dist_e21": dist_to_e21, "dist_e50": dist_to_e50, "dist_e200": dist_to_e200,
        "dist_bbl": dist_to_bbl, "dist_bbm": dist_to_bbm,
    }


# ══════════════════════════════════════════
# AURA STRATEGIES — MULTI-FACTOR CONFLUENCE
# ══════════════════════════════════════════

def _count_bullish_factors(b, p):
    """Count how many bullish factors are active. Returns (count, factor_list)."""
    factors = []

    # 1. Uptrend: above 200 EMA
    if b["above_200"]:
        factors.append("above_200")

    # 2. EMA stack bullish (9>21>50)
    if b["ema_bull"]:
        factors.append("ema_stack")

    # 3. 50 EMA rising (price > 50 EMA and 50 > 200)
    if b["e50"] > b["e200"]:
        factors.append("50_above_200")

    # 4. RSI oversold (below threshold)
    if b["rsi"] < p.get("rsi_thresh", 40):
        factors.append("rsi_oversold")

    # 5. RSI rising (slope positive)
    if b["rsi_slope"] > 0:
        factors.append("rsi_rising")

    # 6. RSI not extreme oversold (above 20)
    if 20 < b["rsi"] < 50:
        factors.append("rsi_bounce_zone")

    # 7. MACD histogram rising
    if b["macd_rising"]:
        factors.append("macd_rising")

    # 8. MACD bullish crossover
    if b["macd_bull_x"]:
        factors.append("macd_cross")

    # 9. Volume surge (above average)
    if b["vol_ratio"] >= p.get("vol_min", 1.3):
        factors.append("volume_surge")

    # 10. Green candle today
    if b["green_today"]:
        factors.append("green_candle")

    # 11. Bullish engulfing pattern
    if b["bullish_engulf"]:
        factors.append("engulfing")

    # 12. Hammer candle
    if b["hammer"]:
        factors.append("hammer")

    # 13. Morning star pattern
    if b["morning_star"]:
        factors.append("morning_star")

    # 14. Near BB lower band (within 1%)
    if b["dist_bbl"] < 1.0:
        factors.append("near_bb_low")

    # 15. Near 50 EMA support (within 2%)
    if abs(b["dist_e50"]) < 2.0 and b["cur"] >= b["e50"] * 0.98:
        factors.append("near_50ema")

    # 16. Near 200 EMA support (within 2%)
    if abs(b["dist_e200"]) < 2.0 and b["cur"] >= b["e200"] * 0.98:
        factors.append("near_200ema")

    # 17. Close in upper half of day's range
    if b["close_pos"] > 60:
        factors.append("close_high")

    # 18. Consecutive down days (mean reversion setup)
    if b["down_days"] >= 2:
        factors.append("multi_down")

    # 19. ATR low (low volatility = potential breakout)
    if b["atr_pctile"] < 30:
        factors.append("low_vol")

    # 20. Price holding above 21 EMA
    if b["cur"] >= b["e21"] * 0.99:
        factors.append("above_21ema")

    return len(factors), factors


# ── AURA C1: Multi-Factor Confluence ─────────────────────────────────
def S_aura_confluence(b, p):
    """Require N or more bullish factors to fire. Very selective."""
    min_factors = p["min_factors"]
    count, factors = _count_bullish_factors(b, p)
    if count < min_factors:
        return None

    # Must be above 200 EMA always
    if not b["above_200"]:
        return None

    # Target: adaptive — recent high or ATR-based, whichever is larger
    atr_target = b["cur"] + b["atr"] * p["tgt_atr"]
    rh_target = b["recent_hi"]
    target = max(atr_target, rh_target)

    # Stop: tight — ATR-based below entry
    stop_type = p.get("stop_type", "atr")
    if stop_type == "candle":
        stop = b["lo_i"] - b["atr"] * p["stop"]
    elif stop_type == "ema21":
        stop = b["e21"] - b["atr"] * p["stop"]
    elif stop_type == "ema50":
        stop = b["e50"] - b["atr"] * p["stop"]
    else:
        stop = b["cur"] - b["atr"] * p["stop"]

    return sig("BUY", b["cur"], target, stop,
               f"Aura C-{min_factors}f", p["hold"], p.get("trail", False))


# ── AURA C2: Confluence + Candlestick Pattern Required ──────────────
def S_aura_candle_confluence(b, p):
    """Require confluence + specific candlestick confirmation."""
    min_factors = p["min_factors"]
    count, factors = _count_bullish_factors(b, p)
    if count < min_factors:
        return None
    if not b["above_200"]:
        return None

    # Must have at least one candlestick pattern
    has_candle = (b["bullish_engulf"] or b["hammer"] or
                  b["morning_star"] or b["three_white"])
    if not has_candle:
        return None

    target = max(b["recent_hi"], b["cur"] + b["atr"] * p["tgt_atr"])
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               f"Aura CC-{min_factors}f", p["hold"], p.get("trail", False))


# ── AURA MR1: Mean Reversion at Support Cluster ─────────────────────
def S_aura_mean_rev(b, p):
    """Mean reversion: Price at BB lower + near EMA support + RSI oversold + green candle."""
    if not b["above_200"]:
        return None
    if b["dist_bbl"] > p.get("bb_dist", 1.5):
        return None
    if b["rsi"] > p.get("rsi", 40):
        return None
    if b["rsi"] < 15:
        return None
    if not b["green_today"]:
        return None

    # Must be near an EMA support (50 or 200)
    near_ema = (abs(b["dist_e50"]) < 3.0 or abs(b["dist_e200"]) < 3.0)
    if p.get("req_ema", True) and not near_ema:
        return None

    # RSI must be turning up
    if p.get("req_rsi_rising", True) and b["rsi_slope"] <= 0:
        return None

    target = b["bbm"] + (b["bbu"] - b["bbm"]) * p.get("tgt_bb_pct", 0.5)
    stop = b["bbl"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura MeanRev", p["hold"], p.get("trail", False))


# ── AURA MR2: Deep Oversold Bounce with Volume ──────────────────────
def S_aura_deep_oversold(b, p):
    """Deep oversold: 3+ down days, RSI < 30, volume confirming, green candle."""
    if not b["above_200"]:
        return None
    if b["down_days"] < p.get("min_down", 3):
        return None
    if b["rsi"] > p.get("rsi", 35):
        return None
    if b["rsi"] < 10:
        return None
    if not b["green_today"]:
        return None
    if p.get("req_vol", False) and b["vol_ratio"] < 1.3:
        return None
    if p.get("req_hammer", False) and not b["hammer"]:
        return None

    target = max(b["bbm"], b["e21"], b["cur"] * (1 + p.get("tgt_pct", 0.04)))
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura DeepOS", p["hold"], p.get("trail", False))


# ── AURA PT1: Power Trend Tight Pullback ────────────────────────────
def S_aura_power_trend(b, p):
    """Strong uptrend (EMA stack), tight pullback to 9 or 21 EMA with confirmation."""
    if not (b["ema_bull"] and b["above_200"]):
        return None

    # Pullback zone
    ema_level = b["e9"] if p.get("ema", 9) == 9 else b["e21"]
    if b["cur"] > ema_level * (1 + p.get("above_pct", 0.005)):
        return None
    if b["cur"] < ema_level * (1 - p.get("below_pct", 0.015)):
        return None

    if b["rsi"] < p.get("rsi_lo", 30) or b["rsi"] > p.get("rsi_hi", 55):
        return None

    # Confirmation
    if p.get("req_green", True) and not b["green_today"]:
        return None
    if p.get("req_vol", False) and b["vol_ratio"] < 1.2:
        return None

    target = max(b["recent_hi"], b["cur"] + b["atr"] * p.get("tgt_atr", 3.0))
    stop = ema_level - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               f"Aura PwrTr{p.get('ema',21)}", p["hold"], p.get("trail", False))


# ── AURA EB1: Engulfing at Support ──────────────────────────────────
def S_aura_engulf_support(b, p):
    """Bullish engulfing near EMA/BB support in uptrend."""
    if not b["bullish_engulf"]:
        return None
    if not b["above_200"]:
        return None
    if b["rsi"] > p.get("rsi", 45):
        return None

    near_support = (abs(b["dist_e50"]) < 3.0 or abs(b["dist_e200"]) < 3.0 or
                    b["dist_bbl"] < 2.0)
    if not near_support:
        return None

    if p.get("req_vol", False) and b["vol_ratio"] < 1.3:
        return None

    target = max(b["recent_hi"], b["cur"] + b["atr"] * p.get("tgt_atr", 3.0))
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura EngSupp", p["hold"], p.get("trail", False))


# ── AURA HM1: Hammer at Support ────────────────────────────────────
def S_aura_hammer_support(b, p):
    """Hammer candle at support level in uptrend."""
    if not b["hammer"]:
        return None
    if not b["above_200"]:
        return None
    if b["rsi"] > p.get("rsi", 45):
        return None

    near_support = (abs(b["dist_e50"]) < 3.0 or abs(b["dist_e200"]) < 3.0 or
                    b["dist_bbl"] < 2.0)
    if not near_support:
        return None

    target = max(b["recent_hi"], b["cur"] + b["atr"] * p.get("tgt_atr", 3.0))
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura Hammer", p["hold"], p.get("trail", False))


# ── AURA SQ1: BB Squeeze + EMA Stack Breakout ──────────────────────
def S_aura_squeeze_break(b, p):
    """BB squeeze releasing upward with EMA alignment."""
    if not b["is_squeeze"]:
        return None
    if not b["above_200"]:
        return None
    if b["cur"] <= b["bbu"]:
        return None  # must break above upper band
    if not b["ema_bull"]:
        return None
    if b["vol_ratio"] < p.get("vol_min", 1.3):
        return None

    band_w = b["bbu"] - b["bbl"]
    target = b["cur"] + band_w * p.get("tgt_mult", 1.5)
    stop = b["bbm"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura Squeeze", p["hold"], p.get("trail", False))


# ── AURA VR1: Volume Reversal at BB Lower ──────────────────────────
def S_aura_vol_reversal(b, p):
    """Big volume reversal candle near BB lower in uptrend."""
    if not b["above_200"]:
        return None
    if b["vol_ratio"] < p.get("vol_min", 1.5):
        return None
    if b["dist_bbl"] > p.get("bb_dist", 2.0):
        return None
    if not b["green_today"]:
        return None
    if b["rsi"] > p.get("rsi", 45):
        return None
    if b["close_pos"] < 50:
        return None  # must close in upper half

    target = max(b["bbm"], b["cur"] + b["atr"] * p.get("tgt_atr", 3.0))
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura VolRev", p["hold"], p.get("trail", False))


# ── AURA 3B1: Three-Bar Reversal ───────────────────────────────────
def S_aura_3bar_rev(b, p):
    """Three-bar reversal: 2+ down days then strong green candle at support."""
    if not b["above_200"]:
        return None
    if b["down_days"] < 2:
        return None
    if not b["green_today"]:
        return None
    if b["body_today"] < p.get("min_body", 0.5):
        return None
    if b["rsi"] > p.get("rsi", 40):
        return None
    if b["close_pos"] < 60:
        return None  # strong close in upper portion

    # Near some support
    near_support = (abs(b["dist_e50"]) < 3.0 or abs(b["dist_e200"]) < 3.0)
    if p.get("req_support", True) and not near_support:
        return None

    target = max(b["recent_hi"], b["cur"] + b["atr"] * p.get("tgt_atr", 3.0))
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura 3BarRev", p["hold"], p.get("trail", False))


# ── AURA GD1: Gap Down Recovery ─────────────────────────────────────
def S_aura_gap_recovery(b, p):
    """Gap down but recovers to close green, near support."""
    if not b["above_200"]:
        return None
    if b["gap_pct"] > p.get("gap_max", -1.0):
        return None  # need gap down of at least X%
    if not b["green_today"]:
        return None
    if b["close_pos"] < 50:
        return None
    if b["rsi"] > p.get("rsi", 50):
        return None

    target = max(b["recent_hi"], b["cur"] + b["atr"] * p.get("tgt_atr", 3.0))
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura GapRecov", p["hold"], p.get("trail", False))


# ── AURA DB1: Double Bottom with Volume Confirmation ────────────────
def S_aura_double_bottom(b, p):
    """Price near 20-bar low, RSI higher than previous low (divergence), green candle."""
    if not b["above_200"]:
        return None
    if b["cur"] > b["recent_lo"] * (1 + p.get("lo_pct", 0.01)):
        return None
    if b["rsi"] <= b["rsi_prev"]:
        return None  # RSI must be turning
    if b["rsi"] < 15 or b["rsi"] > p.get("rsi", 40):
        return None
    if not b["green_today"]:
        return None
    if p.get("req_vol", False) and b["vol_ratio"] < 1.3:
        return None

    target = max(b["bbm"], b["e21"], b["cur"] + b["atr"] * p.get("tgt_atr", 3.0))
    stop = b["recent_lo"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura DblBot", p["hold"], p.get("trail", False))


# ── AURA RD1: RSI Divergence + Support + Volume ────────────────────
def S_aura_rsi_div_support(b, p):
    """RSI divergence (price near low, RSI higher) + at EMA support + volume."""
    if not b["above_200"]:
        return None
    if b["cur"] > b["recent_lo"] * 1.02:
        return None
    if b["rsi"] <= b["rsi_prev"]:
        return None
    if b["rsi"] > p.get("rsi", 40):
        return None
    if b["rsi"] < 15:
        return None

    near_support = (abs(b["dist_e50"]) < 3.0 or abs(b["dist_e200"]) < 3.0)
    if not near_support:
        return None

    if p.get("req_green", True) and not b["green_today"]:
        return None
    if p.get("req_vol", False) and b["vol_ratio"] < 1.3:
        return None

    target = max(b["e21"], b["cur"] + b["atr"] * p.get("tgt_atr", 3.0))
    stop = b["recent_lo"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura RSIDiv", p["hold"], p.get("trail", False))


# ── AURA MS1: Morning Star at Support ──────────────────────────────
def S_aura_morning_star(b, p):
    """Morning star candlestick pattern at support level."""
    if not b["morning_star"]:
        return None
    if not b["above_200"]:
        return None
    if b["rsi"] > p.get("rsi", 45):
        return None
    near_support = (abs(b["dist_e50"]) < 3.0 or abs(b["dist_e200"]) < 3.0 or
                    b["dist_bbl"] < 2.0)
    if not near_support:
        return None

    target = max(b["recent_hi"], b["cur"] + b["atr"] * p.get("tgt_atr", 3.0))
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura MornStar", p["hold"], p.get("trail", False))


# ── AURA TW1: Three White Soldiers Continuation ────────────────────
def S_aura_three_white(b, p):
    """Three white soldiers pattern in uptrend = strong continuation."""
    if not b["three_white"]:
        return None
    if not b["above_200"]:
        return None
    if b["rsi"] > p.get("rsi", 65):
        return None  # not already overbought
    if b["rsi"] < 30:
        return None

    target = b["cur"] + b["atr"] * p.get("tgt_atr", 3.0)
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], target, stop,
               "Aura 3White", p["hold"], p.get("trail", False))


# ══════════════════════════════════════════
# EXTENDED TRADE SIMULATION — with partial target option
# ══════════════════════════════════════════

def simulate_trade_ext(sig_dict, c, h, lo, entry_idx):
    """Same as simulate_trade but also tracks actual RR achieved."""
    result = simulate_trade(sig_dict, c, h, lo, entry_idx)
    if result is None:
        return None
    # Compute actual reward/risk ratio achieved
    entry = sig_dict["entry"]
    stop = sig_dict["stop"]
    risk = abs(entry - stop)
    if risk > 0:
        actual_reward = result["pnl_pct"] / 100 * entry
        result["actual_rr"] = round(actual_reward / risk, 2) if risk > 0 else 0
    else:
        result["actual_rr"] = 0
    return result


# ══════════════════════════════════════════
# EXTENDED TEST RUNNER — uses ext bar data
# ══════════════════════════════════════════

def run_test_ext(precomputed_stocks, strat_func, params, step=5):
    """Run one strategy across all stocks using extended bar data."""
    all_trades = []
    for pc in precomputed_stocks:
        n = pc["n"]
        last_idx = -999
        for bar in range(WARMUP, n - 5, step):
            if bar - last_idx < 10:
                continue
            b = get_bar_ext(pc, bar)
            if b is None:
                continue
            s = strat_func(b, params)
            if s is None:
                continue
            result = simulate_trade_ext(s, pc["c"], pc["h"], pc["lo"], bar)
            if result is None:
                continue
            last_idx = bar
            result["symbol"] = pc["sym"]
            all_trades.append(result)
    return all_trades


# ══════════════════════════════════════════
# EXTENDED ANALYSIS — adds avg actual RR
# ══════════════════════════════════════════

def analyze_ext(trades, label=""):
    base = analyze(trades, label)
    if trades:
        avg_actual_rr = sum(t.get("actual_rr", 0) for t in trades) / len(trades)
        win_trades = [t for t in trades if t["is_win"]]
        avg_win_rr = sum(t.get("actual_rr", 0) for t in win_trades) / len(win_trades) if win_trades else 0
        base["avg_actual_rr"] = round(avg_actual_rr, 2)
        base["avg_win_rr"] = round(avg_win_rr, 2)
    else:
        base["avg_actual_rr"] = 0
        base["avg_win_rr"] = 0
    return base


def pfmt_ext(r):
    return (f"  {r['label']:<55} {r['trades']:>5} trd  WR:{r['wr']:>5.1f}%  "
            f"Avg:{r['avg_pnl']:>+6.2f}%  PF:{r['pf']:>4.1f}  DD:{r['dd']:>5.1f}%  "
            f"WinRR:{r.get('avg_win_rr', 0):>4.1f}  "
            f"${r['equity']:>10,}  Tgt:{r['tgt_pct']:.0f}% Stp:{r['stp_pct']:.0f}% Exp:{r['exp_pct']:.0f}%")


# ══════════════════════════════════════════
# AURA SCORE: Proximity to 70% WR + 1:3 RR
# ══════════════════════════════════════════

def aura_score(r):
    """Score how close a result is to the ideal (70% WR, 3:1 win RR, low DD).
    Higher = better. Requires at least 30 trades."""
    if r["trades"] < 30:
        return -999
    wr = r["wr"]
    win_rr = r.get("avg_win_rr", 0)
    dd = r["dd"]
    pf = r["pf"]
    avg_pnl = r["avg_pnl"]

    # Components (each 0-100 scale)
    wr_score = max(0, min(100, (wr / 70) * 100))  # 70% = 100 points
    rr_score = max(0, min(100, (win_rr / 3.0) * 100))  # 3.0 = 100 points
    dd_score = max(0, 100 - dd * 2)  # lower DD = better
    pf_score = max(0, min(100, (pf / 2.0) * 100))  # PF 2.0 = 100 points
    pnl_score = max(0, min(100, avg_pnl * 20))  # +5% avg = 100 points

    # Weighted composite
    return (wr_score * 0.35 + rr_score * 0.25 + pf_score * 0.20 +
            dd_score * 0.10 + pnl_score * 0.10)


# ══════════════════════════════════════════
# UNIVERSE SPLITTING
# ══════════════════════════════════════════

def load_sp500_only():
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
    except:
        pass
    return sorted(symbols)


def load_nasdaq100_only():
    symbols = set()
    try:
        r = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100",
                         timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(r.text, "html.parser")
        for table in soup.find_all("table", class_="wikitable"):
            ths = table.find_all("th")
            header = " ".join(h.text.strip() for h in ths[:8])
            if "Ticker" in header:
                idx = next((i for i, h in enumerate(ths) if "ticker" in h.text.strip().lower()), 0)
                for row in table.find_all("tr")[1:]:
                    cols = row.find_all("td")
                    if len(cols) > idx:
                        symbols.add(cols[idx].text.strip())
                break
    except:
        pass
    return sorted(symbols)


# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.time()

    # ── Load all universes ──────────────────────────────────────────
    sp500_syms = load_sp500_only()
    ndx100_syms = load_nasdaq100_only()
    all_syms = sorted(set(sp500_syms) | set(ndx100_syms))

    print(f"Universes: S&P500={len(sp500_syms)}, NDX100={len(ndx100_syms)}, Combined={len(all_syms)}")
    print("Downloading data...", flush=True)

    stock_data = download_data(all_syms, years=2)

    # Pre-compute extended indicators
    print("Pre-computing extended indicators...", flush=True)
    pc_start = time.time()
    pc_all = {}  # sym -> precomputed
    for sym, sd in stock_data.items():
        pc = precompute_stock_ext(sym, sd)
        if pc is not None:
            pc_all[sym] = pc
    print(f"Pre-computed {len(pc_all)} stocks in {time.time()-pc_start:.1f}s", flush=True)

    # Build universe-specific lists
    pc_sp500 = [pc for sym, pc in pc_all.items() if sym in set(sp500_syms)]
    pc_ndx100 = [pc for sym, pc in pc_all.items() if sym in set(ndx100_syms)]
    pc_combined = list(pc_all.values())

    universes = [
        ("SP500", pc_sp500),
        ("NDX100", pc_ndx100),
        ("ALL", pc_combined),
    ]

    results = []
    strat_count = 0

    def test(strat_fn, params, label, universe_name="ALL", pc_list=None):
        global strat_count
        strat_count += 1
        if pc_list is None:
            pc_list = pc_combined
        trades = run_test_ext(pc_list, strat_fn, params, step=5)
        if len(trades) < 15:
            return
        r = analyze_ext(trades, f"{universe_name}|{label}")
        r["aura_score"] = round(aura_score(r), 1)
        results.append(r)
        if strat_count % 100 == 0:
            elapsed = time.time() - t0
            print(f"  [{strat_count} combos tested, {len(results)} valid, {elapsed:.0f}s]", flush=True)

    # ══════════════════════════════════════════════════════════════════
    # PARAMETER SWEEPS — THOUSANDS OF COMBOS
    # ══════════════════════════════════════════════════════════════════

    print("\n" + "="*80)
    print("AURA MEGA TEST — SEARCHING FOR 70% WR, 1:3 RR")
    print("="*80 + "\n")

    # ── 1. Multi-Factor Confluence (main approach) ───────────────────
    # ~2,430 combos: 3 univ × 5 minf × 3 stop × 3 tgt × 3 hold × 3 rsi × 2 stype
    print("Testing CONFLUENCE strategies...", flush=True)
    for univ_name, pc_list in universes:
        for min_f in [5, 6, 7, 8, 9]:
            for stop in [0.3, 0.5, 1.0]:
                for tgt_atr in [3.0, 4.0, 5.0]:
                    for hold in [10, 15, 20]:
                        for rsi_thresh in [35, 40, 45]:
                            for stop_type in ["atr", "candle"]:
                                test(S_aura_confluence,
                                     {"min_factors": min_f, "stop": stop, "tgt_atr": tgt_atr,
                                      "hold": hold, "rsi_thresh": rsi_thresh,
                                      "stop_type": stop_type, "trail": False, "vol_min": 1.3},
                                     f"Conf-{min_f}f S:{stop} T:{tgt_atr} H:{hold} R:{rsi_thresh} ST:{stop_type}",
                                     univ_name, pc_list)

    print(f"After confluence: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 2. Confluence + Candlestick Confirmation ─────────────────────
    # ~540 combos
    print("Testing CANDLE CONFLUENCE strategies...", flush=True)
    for univ_name, pc_list in universes:
        for min_f in [3, 4, 5, 6]:
            for stop in [0.3, 0.5, 1.0]:
                for tgt_atr in [3.0, 4.0, 5.0]:
                    for hold in [10, 15, 20]:
                        for rsi_thresh in [35, 40, 45]:
                            test(S_aura_candle_confluence,
                                 {"min_factors": min_f, "stop": stop, "tgt_atr": tgt_atr,
                                  "hold": hold, "rsi_thresh": rsi_thresh, "vol_min": 1.3},
                                 f"CandConf-{min_f}f S:{stop} T:{tgt_atr} H:{hold} R:{rsi_thresh}",
                                 univ_name, pc_list)

    print(f"After candle confluence: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 3. Mean Reversion at Support Cluster ─────────────────────────
    # ~576 combos
    print("Testing MEAN REVERSION strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 1.0]:
            for rsi in [30, 35, 40]:
                for hold in [10, 15, 20]:
                    for bb_dist in [0.5, 1.0, 1.5]:
                        for req_ema in [True, False]:
                            for tgt_bb in [0.5, 0.7, 1.0]:
                                test(S_aura_mean_rev,
                                     {"stop": stop, "rsi": rsi, "hold": hold,
                                      "bb_dist": bb_dist, "req_ema": req_ema,
                                      "req_rsi_rising": True, "tgt_bb_pct": tgt_bb},
                                     f"MeanRev S:{stop} R:{rsi} H:{hold} BB:{bb_dist} E:{req_ema} T:{tgt_bb}",
                                     univ_name, pc_list)

    print(f"After mean reversion: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 4. Deep Oversold Bounce ──────────────────────────────────────
    # ~576 combos
    print("Testing DEEP OVERSOLD strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 0.7, 1.0]:
            for rsi in [25, 30, 35, 40]:
                for hold in [5, 10, 15]:
                    for min_down in [3, 4, 5]:
                        for tgt_pct in [0.04, 0.05, 0.07]:
                            for req_vol in [True, False]:
                                test(S_aura_deep_oversold,
                                     {"stop": stop, "rsi": rsi, "hold": hold,
                                      "min_down": min_down, "tgt_pct": tgt_pct,
                                      "req_vol": req_vol, "req_hammer": False},
                                     f"DeepOS S:{stop} R:{rsi} H:{hold} D:{min_down} T:{tgt_pct} V:{req_vol}",
                                     univ_name, pc_list)

    # Also test with hammer required
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 1.0]:
            for rsi in [30, 35, 40]:
                for hold in [10, 15]:
                    for min_down in [2, 3]:
                        for tgt_pct in [0.04, 0.06]:
                            test(S_aura_deep_oversold,
                                 {"stop": stop, "rsi": rsi, "hold": hold,
                                  "min_down": min_down, "tgt_pct": tgt_pct,
                                  "req_vol": False, "req_hammer": True},
                                 f"DeepOS+HM S:{stop} R:{rsi} H:{hold} D:{min_down} T:{tgt_pct}",
                                 univ_name, pc_list)

    print(f"After deep oversold: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 5. Power Trend Tight Pullback ────────────────────────────────
    # ~648 combos
    print("Testing POWER TREND strategies...", flush=True)
    for univ_name, pc_list in universes:
        for ema in [9, 21]:
            for stop in [0.3, 0.5, 1.0]:
                for tgt_atr in [3.0, 4.0, 5.0]:
                    for hold in [10, 15, 20]:
                        for rsi_lo in [25, 30]:
                            for rsi_hi in [50, 55, 60]:
                                for req_green in [True, False]:
                                    test(S_aura_power_trend,
                                         {"ema": ema, "stop": stop, "tgt_atr": tgt_atr,
                                          "hold": hold, "rsi_lo": rsi_lo, "rsi_hi": rsi_hi,
                                          "above_pct": 0.005, "below_pct": 0.015,
                                          "req_green": req_green, "req_vol": False},
                                         f"PwrTr{ema} S:{stop} T:{tgt_atr} H:{hold} R:{rsi_lo}-{rsi_hi} G:{req_green}",
                                         univ_name, pc_list)

    print(f"After power trend: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 6. Engulfing at Support ──────────────────────────────────────
    # ~360 combos
    print("Testing ENGULFING AT SUPPORT strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 0.7, 1.0]:
            for rsi in [35, 40, 45, 50]:
                for hold in [10, 15, 20]:
                    for tgt_atr in [3.0, 4.0, 5.0]:
                        for req_vol in [True, False]:
                            test(S_aura_engulf_support,
                                 {"stop": stop, "rsi": rsi, "hold": hold,
                                  "tgt_atr": tgt_atr, "req_vol": req_vol},
                                 f"EngSupp S:{stop} R:{rsi} H:{hold} T:{tgt_atr} V:{req_vol}",
                                 univ_name, pc_list)

    print(f"After engulfing: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 7. Hammer at Support ─────────────────────────────────────────
    # ~192 combos
    print("Testing HAMMER AT SUPPORT strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 0.7, 1.0]:
            for rsi in [35, 40, 45]:
                for hold in [10, 15, 20]:
                    for tgt_atr in [3.0, 4.0, 5.0]:
                        test(S_aura_hammer_support,
                             {"stop": stop, "rsi": rsi, "hold": hold, "tgt_atr": tgt_atr},
                             f"Hammer S:{stop} R:{rsi} H:{hold} T:{tgt_atr}",
                             univ_name, pc_list)

    print(f"After hammer: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 8. BB Squeeze Breakout ───────────────────────────────────────
    # ~192 combos
    print("Testing BB SQUEEZE strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.5, 0.7, 1.0]:
            for hold in [10, 15, 20]:
                for vol_min in [1.3, 1.5, 2.0]:
                    for tgt_mult in [1.5, 2.0, 2.5]:
                        for trail in [True, False]:
                            test(S_aura_squeeze_break,
                                 {"stop": stop, "hold": hold, "vol_min": vol_min,
                                  "tgt_mult": tgt_mult, "trail": trail},
                                 f"Squeeze S:{stop} H:{hold} V:{vol_min} T:{tgt_mult} Tr:{trail}",
                                 univ_name, pc_list)

    print(f"After squeeze: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 9. Volume Reversal at BB Lower ───────────────────────────────
    # ~576 combos
    print("Testing VOLUME REVERSAL strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 1.0]:
            for rsi in [35, 40, 45]:
                for hold in [10, 15, 20]:
                    for vol_min in [1.5, 2.0, 2.5]:
                        for bb_dist in [1.5, 2.0, 3.0]:
                            for tgt_atr in [3.0, 4.0, 5.0]:
                                test(S_aura_vol_reversal,
                                     {"stop": stop, "rsi": rsi, "hold": hold,
                                      "vol_min": vol_min, "bb_dist": bb_dist, "tgt_atr": tgt_atr},
                                     f"VolRev S:{stop} R:{rsi} H:{hold} V:{vol_min} BB:{bb_dist} T:{tgt_atr}",
                                     univ_name, pc_list)

    print(f"After volume reversal: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 10. Three-Bar Reversal ───────────────────────────────────────
    # ~384 combos
    print("Testing 3-BAR REVERSAL strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 1.0]:
            for rsi in [35, 40, 45]:
                for hold in [10, 15, 20]:
                    for tgt_atr in [3.0, 4.0, 5.0]:
                        for min_body in [0.3, 0.5]:
                            for req_support in [True, False]:
                                test(S_aura_3bar_rev,
                                     {"stop": stop, "rsi": rsi, "hold": hold,
                                      "tgt_atr": tgt_atr, "min_body": min_body,
                                      "req_support": req_support},
                                     f"3BarRev S:{stop} R:{rsi} H:{hold} T:{tgt_atr} B:{min_body} Sup:{req_support}",
                                     univ_name, pc_list)

    print(f"After 3-bar reversal: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 11. Gap Down Recovery ────────────────────────────────────────
    # ~480 combos
    print("Testing GAP RECOVERY strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 1.0]:
            for rsi in [40, 45, 50]:
                for hold in [10, 15, 20]:
                    for gap_max in [-1.0, -1.5, -2.0, -3.0]:
                        for tgt_atr in [3.0, 4.0, 5.0]:
                            test(S_aura_gap_recovery,
                                 {"stop": stop, "rsi": rsi, "hold": hold,
                                  "gap_max": gap_max, "tgt_atr": tgt_atr},
                                 f"GapRecov S:{stop} R:{rsi} H:{hold} G:{gap_max} T:{tgt_atr}",
                                 univ_name, pc_list)

    print(f"After gap recovery: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 12. Double Bottom ────────────────────────────────────────────
    # ~576 combos
    print("Testing DOUBLE BOTTOM strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 1.0]:
            for rsi in [30, 35, 40]:
                for hold in [10, 15, 20]:
                    for tgt_atr in [3.0, 4.0, 5.0]:
                        for lo_pct in [0.01, 0.015, 0.02]:
                            for req_vol in [True, False]:
                                test(S_aura_double_bottom,
                                     {"stop": stop, "rsi": rsi, "hold": hold,
                                      "tgt_atr": tgt_atr, "lo_pct": lo_pct, "req_vol": req_vol},
                                     f"DblBot S:{stop} R:{rsi} H:{hold} T:{tgt_atr} L:{lo_pct} V:{req_vol}",
                                     univ_name, pc_list)

    print(f"After double bottom: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 13. RSI Divergence + Support ─────────────────────────────────
    # ~432 combos
    print("Testing RSI DIVERGENCE strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 1.0]:
            for rsi in [30, 35, 40]:
                for hold in [10, 15, 20]:
                    for tgt_atr in [3.0, 4.0, 5.0]:
                        for req_green in [True, False]:
                            for req_vol in [True, False]:
                                test(S_aura_rsi_div_support,
                                     {"stop": stop, "rsi": rsi, "hold": hold,
                                      "tgt_atr": tgt_atr, "req_green": req_green, "req_vol": req_vol},
                                     f"RSIDiv S:{stop} R:{rsi} H:{hold} T:{tgt_atr} G:{req_green} V:{req_vol}",
                                     univ_name, pc_list)

    print(f"After RSI divergence: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 14. Morning Star at Support ──────────────────────────────────
    # ~192 combos
    print("Testing MORNING STAR strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 1.0]:
            for rsi in [35, 40, 45]:
                for hold in [10, 15, 20]:
                    for tgt_atr in [3.0, 4.0, 5.0]:
                        test(S_aura_morning_star,
                             {"stop": stop, "rsi": rsi, "hold": hold, "tgt_atr": tgt_atr},
                             f"MornStar S:{stop} R:{rsi} H:{hold} T:{tgt_atr}",
                             univ_name, pc_list)

    print(f"After morning star: {strat_count} combos, {len(results)} valid", flush=True)

    # ── 15. Three White Soldiers ─────────────────────────────────────
    # ~192 combos
    print("Testing THREE WHITE SOLDIERS strategies...", flush=True)
    for univ_name, pc_list in universes:
        for stop in [0.3, 0.5, 1.0]:
            for rsi in [55, 60, 65]:
                for hold in [10, 15, 20]:
                    for tgt_atr in [3.0, 4.0, 5.0]:
                        test(S_aura_three_white,
                             {"stop": stop, "rsi": rsi, "hold": hold, "tgt_atr": tgt_atr},
                             f"3White S:{stop} R:{rsi} H:{hold} T:{tgt_atr}",
                             univ_name, pc_list)

    print(f"After three white: {strat_count} combos, {len(results)} valid", flush=True)

    # ══════════════════════════════════════════════════════════════════
    # RESULTS ANALYSIS
    # ══════════════════════════════════════════════════════════════════

    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"AURA MEGA TEST COMPLETE — {strat_count} combos tested, "
          f"{len(results)} with 15+ trades, {elapsed/60:.1f} minutes")
    print(f"{'='*80}\n")

    valid = [r for r in results if r["trades"] >= 30]
    print(f"Results with 30+ trades: {len(valid)}")

    # ── TOP 50 by AURA SCORE (weighted WR + RR + PF + DD) ───────────
    print(f"\n{'─'*80}")
    print("TOP 50 BY AURA SCORE (optimized for 70% WR + 1:3 RR)")
    print(f"{'─'*80}")
    by_aura = sorted(valid, key=lambda r: r["aura_score"], reverse=True)[:50]
    for r in by_aura:
        print(f"  AURA:{r['aura_score']:>5.1f}  {pfmt_ext(r)}")

    # ── TOP 40 by WIN RATE (min 30 trades) ───────────────────────────
    print(f"\n{'─'*80}")
    print("TOP 40 BY WIN RATE (30+ trades)")
    print(f"{'─'*80}")
    by_wr = sorted(valid, key=lambda r: r["wr"], reverse=True)[:40]
    for r in by_wr:
        print(f"  AURA:{r['aura_score']:>5.1f}  {pfmt_ext(r)}")

    # ── TOP 40 by PROFIT FACTOR (min 30 trades) ─────────────────────
    print(f"\n{'─'*80}")
    print("TOP 40 BY PROFIT FACTOR (30+ trades)")
    print(f"{'─'*80}")
    pf_valid = [r for r in valid if r["pf"] < 50]
    by_pf = sorted(pf_valid, key=lambda r: r["pf"], reverse=True)[:40]
    for r in by_pf:
        print(f"  AURA:{r['aura_score']:>5.1f}  {pfmt_ext(r)}")

    # ── TOP 40 by AVG P&L ───────────────────────────────────────────
    print(f"\n{'─'*80}")
    print("TOP 40 BY AVERAGE P&L (30+ trades)")
    print(f"{'─'*80}")
    by_pnl = sorted(valid, key=lambda r: r["avg_pnl"], reverse=True)[:40]
    for r in by_pnl:
        print(f"  AURA:{r['aura_score']:>5.1f}  {pfmt_ext(r)}")

    # ── TOP 30 LOWEST DRAWDOWN ───────────────────────────────────────
    print(f"\n{'─'*80}")
    print("TOP 30 LOWEST DRAWDOWN (30+ trades, positive avg P&L)")
    print(f"{'─'*80}")
    profitable = [r for r in valid if r["avg_pnl"] > 0]
    by_dd = sorted(profitable, key=lambda r: r["dd"])[:30]
    for r in by_dd:
        print(f"  AURA:{r['aura_score']:>5.1f}  {pfmt_ext(r)}")

    # ── BEST PER UNIVERSE ────────────────────────────────────────────
    for univ in ["SP500", "NDX100", "ALL"]:
        print(f"\n{'─'*80}")
        print(f"TOP 20 AURA SCORE — {univ} UNIVERSE")
        print(f"{'─'*80}")
        univ_results = [r for r in valid if r["label"].startswith(univ + "|")]
        by_score = sorted(univ_results, key=lambda r: r["aura_score"], reverse=True)[:20]
        for r in by_score:
            print(f"  AURA:{r['aura_score']:>5.1f}  {pfmt_ext(r)}")

    # ── BEST PER STRATEGY FAMILY ─────────────────────────────────────
    print(f"\n{'─'*80}")
    print("BEST PER STRATEGY FAMILY (by AURA score)")
    print(f"{'─'*80}")
    families = {}
    for r in valid:
        parts = r["label"].split("|", 1)
        if len(parts) < 2:
            continue
        strat = parts[1].split(" ")[0]  # e.g. "Conf-6f", "MeanRev", "DeepOS"
        base = strat.split("-")[0]  # e.g. "Conf", "MeanRev", "DeepOS"
        if base not in families or r["aura_score"] > families[base]["aura_score"]:
            families[base] = r
    for name, r in sorted(families.items(), key=lambda x: x[1]["aura_score"], reverse=True):
        print(f"  {name:<15} AURA:{r['aura_score']:>5.1f}  {pfmt_ext(r)}")

    # ── HIGH WR ANALYSIS (>= 60% WR with 30+ trades) ────────────────
    print(f"\n{'─'*80}")
    print("STRATEGIES WITH >= 60% WIN RATE AND 30+ TRADES")
    print(f"{'─'*80}")
    high_wr = [r for r in valid if r["wr"] >= 60]
    high_wr.sort(key=lambda r: r["aura_score"], reverse=True)
    for r in high_wr[:40]:
        print(f"  AURA:{r['aura_score']:>5.1f}  {pfmt_ext(r)}")
    print(f"  Total with >=60% WR: {len(high_wr)}")

    # ── 70%+ WR ANALYSIS ────────────────────────────────────────────
    print(f"\n{'─'*80}")
    print("STRATEGIES WITH >= 70% WIN RATE (any trade count)")
    print(f"{'─'*80}")
    wr70 = [r for r in results if r["wr"] >= 70 and r["trades"] >= 15]
    wr70.sort(key=lambda r: (r["trades"], r["aura_score"]), reverse=True)
    for r in wr70[:40]:
        print(f"  AURA:{r['aura_score']:>5.1f}  {pfmt_ext(r)}")
    print(f"  Total with >=70% WR (15+ trades): {len(wr70)}")

    # ── SUMMARY ──────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"AURA MEGA TEST SUMMARY")
    print(f"{'='*80}")
    print(f"  Total combos tested: {strat_count}")
    print(f"  Results with 15+ trades: {len(results)}")
    print(f"  Results with 30+ trades: {len(valid)}")
    print(f"  Results with >=60% WR (30+ trd): {len(high_wr)}")
    print(f"  Results with >=70% WR (15+ trd): {len(wr70)}")
    if by_aura:
        print(f"  Best AURA score: {by_aura[0]['aura_score']} — {by_aura[0]['label']}")
    if by_wr:
        print(f"  Best WR: {by_wr[0]['wr']:.1f}% — {by_wr[0]['label']}")
    print(f"  Time: {elapsed/60:.1f} minutes")
    print()
