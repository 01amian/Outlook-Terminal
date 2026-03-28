"""
AURA V2 — Aggressive strategy search.
Goal: Find a PROFITABLE strategy with enough trades (50+/year).

Lessons from V1:
  - VolRev (volume + BB) was too restrictive → only 14 trades
  - Need to loosen filters, test many concepts, focus on profitability

New concepts tested:
  1. MACD Momentum Shift: MACD histogram crossing positive in uptrend
  2. BB Mean Reversion: Price below lower BB, green reversal
  3. EMA Ribbon Pullback: Price dips into 9-21 EMA zone with volume
  4. RSI Recovery: RSI crosses back above 30 from oversold
  5. Breakout Continuation: New 20-day high with volume confirmation
  6. Inside Bar Breakout: Inside bar followed by upside break
  7. Three-Bar Play: 2 reds + 1 strong green (reversal)
  8. Volume Spike Reversal: High volume down day → next day green
  9. Dip Buy at 21 EMA: Clean pullback to 21 EMA in trend
  10. Gap Recovery: Gap down open, closes above previous close
  11. BB Squeeze Pop: Tight BB then price explodes up
  12. RSI + MACD Double Signal: Both RSI oversold and MACD crossing up
  13. Morning Star at EMA: 3-bar reversal pattern at moving average
  14. Momentum Acceleration: RSI rising fast from 30-50 zone
  15. Wide Range Bar: Big green candle after decline
"""
import sys, os, math, logging, time
logging.basicConfig(level=logging.WARNING)
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "general"))

from mega_test_v2 import (
    load_sp500_nasdaq, download_data, precompute_stock, get_bar,
    simulate_trade, run_test, analyze, pfmt, sig, WARMUP,
)

# ══════════════════════════════════════════
# EXTENDED PRECOMPUTE — add opens, close_pos, RSI slope, hammer etc
# ══════════════════════════════════════════
from scanner import _ema, _rsi, _bollinger_bands, _atr

def precompute_ext(sym, sd):
    """Add extra fields to the standard precompute."""
    from mega_test_v2 import precompute_stock as pc_base
    pc = pc_base(sym, sd)
    if pc is None:
        return None

    c = sd["closes"]; h = sd["highs"]; lo = sd["lows"]; op = sd["opens"]; v = sd["volumes"]
    n = len(c)

    # Close position in day's range (0-100)
    close_pos = [50.0] * n
    for i in range(n):
        rng = h[i] - lo[i]
        if rng > 0:
            close_pos[i] = (c[i] - lo[i]) / rng * 100

    # Green/red candle
    green = [False] * n
    for i in range(n):
        green[i] = c[i] > op[i]

    # RSI slope (3-bar)
    rsi_arr = pc["rsi"]
    rsi_slope = [0.0] * n
    for i in range(3, n):
        r_now = rsi_arr[i] if rsi_arr[i] is not None else 50
        r_prev = rsi_arr[i-3] if rsi_arr[i-3] is not None else 50
        rsi_slope[i] = r_now - r_prev

    # RSI was below 30 in last 5 bars
    rsi_was_oversold = [False] * n
    for i in range(5, n):
        for j in range(max(0, i-5), i):
            r = rsi_arr[j] if rsi_arr[j] is not None else 50
            if r < 30:
                rsi_was_oversold[i] = True
                break

    # Inside bar (today's range inside yesterday's)
    inside_bar = [False] * n
    for i in range(1, n):
        if h[i] <= h[i-1] and lo[i] >= lo[i-1]:
            inside_bar[i] = True

    # Body size as % of price
    body_pct = [0.0] * n
    for i in range(n):
        if c[i] > 0:
            body_pct[i] = abs(c[i] - op[i]) / c[i] * 100

    # Prev day was inside bar
    prev_inside = [False] * n
    for i in range(2, n):
        prev_inside[i] = inside_bar[i-1]

    # MACD histogram previous 2 bars
    mh = pc["macd_h"]

    pc["close_pos"] = close_pos
    pc["green"] = green
    pc["rsi_slope"] = rsi_slope
    pc["rsi_was_oversold"] = rsi_was_oversold
    pc["inside_bar"] = inside_bar
    pc["prev_inside"] = prev_inside
    pc["body_pct"] = body_pct
    pc["op"] = op

    return pc


def get_bar_ext(pc, i):
    """Extended bar with all new fields."""
    from mega_test_v2 import get_bar as gb
    b = gb(pc, i)
    if b is None:
        return None

    b["close_pos"] = pc["close_pos"][i]
    b["green"] = pc["green"][i]
    b["rsi_slope"] = pc["rsi_slope"][i]
    b["rsi_was_oversold"] = pc["rsi_was_oversold"][i]
    b["inside_bar"] = pc["inside_bar"][i]
    b["prev_inside"] = pc["prev_inside"][i]
    b["body_pct"] = pc["body_pct"][i]

    # MACD hist 2 bars ago
    mh2 = pc["macd_h"][i-2] if i >= 2 and pc["macd_h"][i-2] is not None else 0
    b["mh_2ago"] = mh2

    # Previous day green
    b["prev_green"] = pc["green"][i-1] if i > 0 else False
    # Previous day vol ratio
    b["prev_vol"] = pc["vol_ratio"][i-1] if i > 0 else 1.0
    # Prev body pct
    b["prev_body_pct"] = pc["body_pct"][i-1] if i > 0 else 0

    # Gap pct (already in base but recalc for safety)
    if i > 0 and pc["c"][i-1] > 0:
        b["gap_pct"] = (pc["op"][i] - pc["c"][i-1]) / pc["c"][i-1] * 100
    else:
        b["gap_pct"] = 0

    # Dist to BBL %
    if b["cur"] > 0:
        b["dist_bbl"] = (b["cur"] - b["bbl"]) / b["cur"] * 100
    else:
        b["dist_bbl"] = 0

    # 10-bar min RSI (for recovery detection)
    min_rsi_10 = 50
    for j in range(max(0, i-10), i):
        r = pc["rsi"][j] if pc["rsi"][j] is not None else 50
        min_rsi_10 = min(min_rsi_10, r)
    b["min_rsi_10"] = min_rsi_10

    return b


# ══════════════════════════════════════════
# AURA V2 STRATEGIES
# ══════════════════════════════════════════

def A_macd_shift(b, p):
    """1. MACD histogram crosses positive in uptrend."""
    if not b["above_200"]:
        return None
    if not b["macd_bull_x"]:
        return None
    if b["rsi"] > p.get("rsi_max", 60):
        return None
    if b["rsi"] < p.get("rsi_min", 30):
        return None
    tgt = b["recent_hi"] if b["recent_hi"] > b["cur"] * 1.02 else b["cur"] + b["atr"] * p.get("tgt_atr", 3.0)
    stop = b["cur"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_bb_revert(b, p):
    """2. BB Mean Reversion — price near/below lower BB, green candle."""
    if not b["above_200"]:
        return None
    if b["dist_bbl"] > p.get("bb_dist", 1.0):
        return None
    if not b["green"]:
        return None
    if b["rsi"] > p.get("rsi", 40):
        return None
    if b["close_pos"] < p.get("min_cpos", 40):
        return None
    tgt = b["bbm"] if b["bbm"] > b["cur"] * 1.02 else b["cur"] + b["atr"] * p.get("tgt_atr", 2.5)
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_ema_ribbon(b, p):
    """3. EMA ribbon pullback — dip into 9-21 zone in strong trend."""
    if not b["ema_bull"]:
        return None
    if not b["above_200"]:
        return None
    # Price between 9 and 21 EMA (or near 9)
    if b["cur"] > b["e9"] * 1.005:
        return None
    if b["cur"] < b["e21"] * p.get("ema_low", 0.99):
        return None
    if b["rsi"] > p.get("rsi", 55) or b["rsi"] < 30:
        return None
    if b["green"]:
        pass  # prefer green but don't require
    tgt = b["recent_hi"]
    stop = b["e21"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_rsi_recovery(b, p):
    """4. RSI crosses back above threshold from oversold territory."""
    if not b["above_200"]:
        return None
    if not b["rsi_was_oversold"]:
        return None
    if b["rsi"] < p.get("rsi_min", 32) or b["rsi"] > p.get("rsi_max", 50):
        return None
    if b["rsi"] <= b["rsi_prev"]:
        return None  # RSI must be rising
    if not b["green"]:
        return None
    tgt = b["recent_hi"] if b["recent_hi"] > b["cur"] * 1.02 else b["cur"] + b["atr"] * p.get("tgt_atr", 3.0)
    stop = b["recent_lo"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_breakout(b, p):
    """5. Breakout to new 20-day high with volume."""
    if not b["above_200"]:
        return None
    if b["cur"] < b["recent_hi"] * p.get("hi_pct", 0.998):
        return None
    if b["vol_ratio"] < p.get("vol_min", 1.3):
        return None
    if b["rsi"] > p.get("rsi_max", 72) or b["rsi"] < 45:
        return None
    move = b["recent_hi"] - b["recent_lo"]
    tgt = b["cur"] + move * p.get("tgt_mult", 0.6)
    stop = b["cur"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_inside_break(b, p):
    """6. Inside bar breakout — yesterday was inside bar, today breaks out."""
    if not b["above_200"]:
        return None
    if not b["prev_inside"]:
        return None
    if not b["green"]:
        return None
    if b["body_pct"] < p.get("min_body", 0.5):
        return None
    if b["rsi"] > p.get("rsi_max", 65):
        return None
    tgt = b["recent_hi"] if b["recent_hi"] > b["cur"] * 1.02 else b["cur"] + b["atr"] * p.get("tgt_atr", 3.0)
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_three_bar(b, p):
    """7. Three-bar play: 2+ down days then strong green bar."""
    if not b["above_200"]:
        return None
    if b["down_days"] < p.get("min_down", 2):
        return None
    if not b["green"]:
        return None
    if b["body_pct"] < p.get("min_body", 0.5):
        return None
    if b["close_pos"] < p.get("min_cpos", 50):
        return None
    if b["rsi"] > p.get("rsi", 50):
        return None
    tgt = b["bbm"] if b["bbm"] > b["cur"] * 1.02 else b["recent_hi"]
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_vol_spike_rev(b, p):
    """8. Volume spike day reversal — prev day high vol + red, today green."""
    if not b["above_200"]:
        return None
    if b["prev_vol"] < p.get("vol_min", 1.8):
        return None
    if b["prev_green"]:
        return None  # prev day must be red
    if not b["green"]:
        return None
    if b["rsi"] > p.get("rsi", 50):
        return None
    if b["close_pos"] < p.get("min_cpos", 40):
        return None
    tgt = b["bbm"] if b["bbm"] > b["cur"] * 1.02 else b["cur"] + b["atr"] * p.get("tgt_atr", 3.0)
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_dip_21ema(b, p):
    """9. Dip buy at 21 EMA — clean pullback in trend."""
    if not b["above_200"]:
        return None
    if b["e21"] <= b["e50"]:
        return None
    # Price near 21 EMA
    dist = abs(b["cur"] - b["e21"]) / b["cur"] * 100
    if dist > p.get("ema_dist", 1.5):
        return None
    if b["cur"] < b["e21"] * p.get("ema_low", 0.985):
        return None
    if b["rsi"] > p.get("rsi", 50) or b["rsi"] < 25:
        return None
    tgt = b["recent_hi"]
    stop = b["e50"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_gap_recovery(b, p):
    """10. Gap down open but closes above previous close."""
    if not b["above_200"]:
        return None
    if b["gap_pct"] > p.get("gap_max", -1.0):
        return None  # need gap down of at least 1%
    if not b["green"]:
        return None
    if b["close_pos"] < p.get("min_cpos", 60):
        return None  # strong close
    if b["rsi"] > p.get("rsi", 55):
        return None
    tgt = b["recent_hi"] if b["recent_hi"] > b["cur"] * 1.02 else b["cur"] + b["atr"] * p.get("tgt_atr", 3.0)
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_squeeze_pop(b, p):
    """11. BB Squeeze pop — tight bands, then breakout above upper BB."""
    if not b["above_200"]:
        return None
    if not b["is_squeeze"]:
        return None
    if b["cur"] <= b["bbu"]:
        return None  # must break above upper BB
    if b["vol_ratio"] < p.get("vol_min", 1.2):
        return None
    if b["rsi"] > 75 or b["rsi"] < p.get("rsi_min", 45):
        return None
    band_w = b["bbu"] - b["bbl"]
    tgt = b["cur"] + band_w * p.get("tgt_mult", 1.0)
    stop = b["bbm"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_double_signal(b, p):
    """12. RSI oversold + MACD crossing up — double confirmation."""
    if not b["above_200"]:
        return None
    if b["rsi"] > p.get("rsi", 40):
        return None
    if not (b["mh"] > b["mh_prev"]):
        return None  # MACD rising
    if not b["green"]:
        return None
    tgt = b["bbm"] if b["bbm"] > b["cur"] * 1.02 else b["recent_hi"]
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_momentum_accel(b, p):
    """14. Momentum acceleration — RSI rising fast from 30-50 zone."""
    if not b["above_200"]:
        return None
    if b["rsi_slope"] < p.get("slope_min", 8):
        return None
    if b["rsi"] > p.get("rsi_max", 55) or b["rsi"] < p.get("rsi_min", 32):
        return None
    if not b["green"]:
        return None
    tgt = b["recent_hi"] if b["recent_hi"] > b["cur"] * 1.02 else b["cur"] + b["atr"] * p.get("tgt_atr", 3.0)
    stop = b["cur"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


def A_wide_range(b, p):
    """15. Wide range green bar after decline — reversal candle."""
    if not b["above_200"]:
        return None
    if b["down_days"] < 1:
        return None  # must have had at least 1 down day recently
    if not b["green"]:
        return None
    if b["body_pct"] < p.get("min_body", 1.5):
        return None  # need a BIG candle
    if b["close_pos"] < p.get("min_cpos", 60):
        return None
    if b["rsi"] > p.get("rsi", 55):
        return None
    if b["vol_ratio"] < p.get("vol_min", 1.0):
        return None
    tgt = b["recent_hi"] if b["recent_hi"] > b["cur"] * 1.02 else b["cur"] + b["atr"] * p.get("tgt_atr", 3.0)
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop, "Aura", p["hold"], p.get("trail", False))


# ══════════════════════════════════════════
# PARAMETER SWEEPS
# ══════════════════════════════════════════

SWEEPS = []

# 1. MACD Momentum Shift
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for rsi_max in [55, 60, 65]:
            for trail in [True, False]:
                for tgt_atr in [2.5, 3.5]:
                    SWEEPS.append((A_macd_shift, {"stop": stop, "hold": hold, "rsi_max": rsi_max, "rsi_min": 30, "tgt_atr": tgt_atr, "trail": trail},
                                   f"MACDShift s:{stop} h:{hold} r:{rsi_max} t:{tgt_atr} tr:{trail}"))

# 2. BB Mean Reversion
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for rsi in [35, 40, 45]:
            for bb_dist in [0.5, 1.0, 2.0]:
                for min_cpos in [30, 50]:
                    SWEEPS.append((A_bb_revert, {"stop": stop, "hold": hold, "rsi": rsi, "bb_dist": bb_dist, "min_cpos": min_cpos, "tgt_atr": 2.5},
                                   f"BBRevert s:{stop} h:{hold} r:{rsi} bb:{bb_dist} cp:{min_cpos}"))

# 3. EMA Ribbon Pullback
for stop in [0.3, 0.5, 1.0]:
    for hold in [10, 15, 20]:
        for rsi in [50, 55, 60]:
            for trail in [True, False]:
                SWEEPS.append((A_ema_ribbon, {"stop": stop, "hold": hold, "rsi": rsi, "ema_low": 0.99, "trail": trail},
                               f"EMARibbon s:{stop} h:{hold} r:{rsi} tr:{trail}"))

# 4. RSI Recovery
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for rsi_min in [30, 35]:
            for rsi_max in [45, 50, 55]:
                for tgt_atr in [2.5, 3.5]:
                    SWEEPS.append((A_rsi_recovery, {"stop": stop, "hold": hold, "rsi_min": rsi_min, "rsi_max": rsi_max, "tgt_atr": tgt_atr},
                                   f"RSIRecov s:{stop} h:{hold} r:{rsi_min}-{rsi_max} t:{tgt_atr}"))

# 5. Breakout Continuation
for stop in [1.0, 1.5, 2.0]:
    for hold in [10, 15, 20]:
        for vol_min in [1.3, 1.5, 2.0]:
            for tgt_mult in [0.5, 0.8]:
                for trail in [True, False]:
                    SWEEPS.append((A_breakout, {"stop": stop, "hold": hold, "vol_min": vol_min, "tgt_mult": tgt_mult, "trail": trail, "rsi_max": 72},
                                   f"Breakout s:{stop} h:{hold} v:{vol_min} tm:{tgt_mult} tr:{trail}"))

# 6. Inside Bar Breakout
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for min_body in [0.3, 0.5, 0.8]:
            for tgt_atr in [2.5, 3.5]:
                SWEEPS.append((A_inside_break, {"stop": stop, "hold": hold, "min_body": min_body, "tgt_atr": tgt_atr, "rsi_max": 65},
                               f"InsideBreak s:{stop} h:{hold} b:{min_body} t:{tgt_atr}"))

# 7. Three-Bar Play
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for min_down in [2, 3]:
            for rsi in [40, 50]:
                for min_body in [0.3, 0.5, 1.0]:
                    for min_cpos in [40, 50, 60]:
                        SWEEPS.append((A_three_bar, {"stop": stop, "hold": hold, "min_down": min_down, "rsi": rsi, "min_body": min_body, "min_cpos": min_cpos},
                                       f"3BarPlay s:{stop} h:{hold} d:{min_down} r:{rsi} b:{min_body} cp:{min_cpos}"))

# 8. Volume Spike Reversal
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for vol_min in [1.5, 2.0, 2.5]:
            for rsi in [40, 50]:
                for min_cpos in [30, 50]:
                    for tgt_atr in [2.5, 3.5]:
                        SWEEPS.append((A_vol_spike_rev, {"stop": stop, "hold": hold, "vol_min": vol_min, "rsi": rsi, "min_cpos": min_cpos, "tgt_atr": tgt_atr},
                                       f"VolSpikeRev s:{stop} h:{hold} v:{vol_min} r:{rsi} cp:{min_cpos} t:{tgt_atr}"))

# 9. Dip Buy at 21 EMA
for stop in [0.3, 0.5, 1.0]:
    for hold in [10, 15, 20]:
        for rsi in [45, 50, 55]:
            for ema_dist in [1.0, 1.5, 2.0]:
                for trail in [True, False]:
                    SWEEPS.append((A_dip_21ema, {"stop": stop, "hold": hold, "rsi": rsi, "ema_dist": ema_dist, "trail": trail},
                                   f"Dip21EMA s:{stop} h:{hold} r:{rsi} ed:{ema_dist} tr:{trail}"))

# 10. Gap Recovery
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for gap_max in [-0.5, -1.0, -1.5, -2.0]:
            for rsi in [45, 55]:
                for min_cpos in [50, 60]:
                    SWEEPS.append((A_gap_recovery, {"stop": stop, "hold": hold, "gap_max": gap_max, "rsi": rsi, "min_cpos": min_cpos, "tgt_atr": 3.0},
                                   f"GapRecov s:{stop} h:{hold} g:{gap_max} r:{rsi} cp:{min_cpos}"))

# 11. Squeeze Pop
for stop in [0.5, 1.0]:
    for hold in [10, 15, 20]:
        for vol_min in [1.0, 1.3, 1.5]:
            for tgt_mult in [0.8, 1.0, 1.5]:
                for trail in [True, False]:
                    SWEEPS.append((A_squeeze_pop, {"stop": stop, "hold": hold, "vol_min": vol_min, "tgt_mult": tgt_mult, "trail": trail, "rsi_min": 45},
                                   f"SqzPop s:{stop} h:{hold} v:{vol_min} tm:{tgt_mult} tr:{trail}"))

# 12. Double Signal (RSI + MACD)
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for rsi in [35, 40, 45]:
            for trail in [True, False]:
                SWEEPS.append((A_double_signal, {"stop": stop, "hold": hold, "rsi": rsi, "trail": trail},
                               f"DblSignal s:{stop} h:{hold} r:{rsi} tr:{trail}"))

# 14. Momentum Acceleration
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for slope_min in [5, 8, 12]:
            for rsi_min in [30, 35]:
                for rsi_max in [50, 55]:
                    SWEEPS.append((A_momentum_accel, {"stop": stop, "hold": hold, "slope_min": slope_min, "rsi_min": rsi_min, "rsi_max": rsi_max, "tgt_atr": 3.0},
                                   f"MomAccel s:{stop} h:{hold} sl:{slope_min} r:{rsi_min}-{rsi_max}"))

# 15. Wide Range Bar
for stop in [0.5, 1.0, 1.5]:
    for hold in [10, 15, 20]:
        for min_body in [1.0, 1.5, 2.0]:
            for rsi in [45, 55]:
                for vol_min in [1.0, 1.3, 1.5]:
                    SWEEPS.append((A_wide_range, {"stop": stop, "hold": hold, "min_body": min_body, "rsi": rsi, "vol_min": vol_min, "min_cpos": 55, "tgt_atr": 3.0},
                                   f"WideRange s:{stop} h:{hold} b:{min_body} r:{rsi} v:{vol_min}"))

print(f"Total parameter combos: {len(SWEEPS)}", flush=True)


# ══════════════════════════════════════════
# RUN TEST (uses extended precompute + extended bar)
# ══════════════════════════════════════════

def run_test_ext(precomputed_stocks, strat_func, params, step=5):
    """Same as run_test but uses get_bar_ext."""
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
            result = simulate_trade(s, pc["c"], pc["h"], pc["lo"], bar)
            if result is None:
                continue
            last_idx = bar
            result["symbol"] = pc["sym"]
            all_trades.append(result)
    return all_trades


# ══════════════════════════════════════════
# SCORING
# ══════════════════════════════════════════

def aura_score(r):
    """Composite score: prioritize profitability + enough trades."""
    if r["trades"] < 20:
        return 0
    pf = min(r["pf"], 5.0)
    wr = r["wr"]
    avg = r["avg_pnl"]
    dd = r["dd"]
    trades = r["trades"]

    # Profitability score (PF is king)
    pf_score = min(pf / 2.0, 1.0) * 30

    # Win rate score
    wr_score = min(wr / 60.0, 1.0) * 20

    # Average P&L score
    avg_score = min(max(avg, 0) / 1.5, 1.0) * 20

    # Drawdown penalty
    dd_score = max(0, 1.0 - dd / 20.0) * 15

    # Trade frequency bonus (more trades = more reliable)
    trade_score = min(trades / 200, 1.0) * 15

    return round(pf_score + wr_score + avg_score + dd_score + trade_score, 1)


# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.time()

    symbols = load_sp500_nasdaq()
    print(f"Found {len(symbols)} symbols", flush=True)
    stock_data = download_data(symbols, years=2)

    print("Pre-computing extended indicators...", flush=True)
    pc_start = time.time()
    precomputed = []
    for sym, sd in stock_data.items():
        pc = precompute_ext(sym, sd)
        if pc is not None:
            precomputed.append(pc)
    print(f"Pre-computed {len(precomputed)} stocks in {time.time()-pc_start:.1f}s", flush=True)

    results = []
    total = len(SWEEPS)
    print(f"\nRunning {total} strategy combos across {len(precomputed)} stocks...\n", flush=True)

    for i, (strat_fn, params, label) in enumerate(SWEEPS):
        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            pct = (i + 1) / total * 100
            eta = elapsed / (i + 1) * (total - i - 1) / 60
            print(f"  [{i+1}/{total}] {pct:.0f}% done, ETA: {eta:.1f}m", flush=True)

        trades = run_test_ext(precomputed, strat_fn, params, step=5)
        r = analyze(trades, label)
        r["aura"] = aura_score(r)
        results.append(r)

    # Filter to meaningful results
    good = [r for r in results if r["trades"] >= 30 and r["avg_pnl"] > 0]
    decent = [r for r in results if r["trades"] >= 20 and r["avg_pnl"] > 0]

    elapsed = (time.time() - t0) / 60

    print(f"\n{'='*80}")
    print(f"AURA V2 MEGA TEST COMPLETE — {elapsed:.1f} minutes")
    print(f"{'='*80}")
    print(f"Total combos: {total}")
    print(f"With 30+ trades & positive avg: {len(good)}")
    print(f"With 20+ trades & positive avg: {len(decent)}")

    # Sort by aura score
    good.sort(key=lambda r: r["aura"], reverse=True)
    decent.sort(key=lambda r: r["aura"], reverse=True)

    print(f"\n{'─'*80}")
    print(f"TOP 40 BY AURA SCORE (30+ trades, positive P&L)")
    print(f"{'─'*80}")
    for r in good[:40]:
        print(f"  AURA:{r['aura']:>5.1f}  " + pfmt(r)[2:])

    # Sort by PF
    good_pf = sorted(good, key=lambda r: r["pf"], reverse=True)
    print(f"\n{'─'*80}")
    print(f"TOP 30 BY PROFIT FACTOR (30+ trades)")
    print(f"{'─'*80}")
    for r in good_pf[:30]:
        print(f"  PF:{r['pf']:>5.2f}  " + pfmt(r)[2:])

    # Sort by WR
    good_wr = sorted(good, key=lambda r: r["wr"], reverse=True)
    print(f"\n{'─'*80}")
    print(f"TOP 30 BY WIN RATE (30+ trades)")
    print(f"{'─'*80}")
    for r in good_wr[:30]:
        print(f"  WR:{r['wr']:>5.1f}%  " + pfmt(r)[2:])

    # Sort by avg P&L
    good_avg = sorted(good, key=lambda r: r["avg_pnl"], reverse=True)
    print(f"\n{'─'*80}")
    print(f"TOP 30 BY AVG P&L (30+ trades)")
    print(f"{'─'*80}")
    for r in good_avg[:30]:
        print(f"  AVG:{r['avg_pnl']:>+5.2f}%  " + pfmt(r)[2:])

    # Sort by equity
    good_eq = sorted(good, key=lambda r: r["equity"], reverse=True)
    print(f"\n{'─'*80}")
    print(f"TOP 20 BY ENDING EQUITY (30+ trades)")
    print(f"{'─'*80}")
    for r in good_eq[:20]:
        print(f"  ${r['equity']:>10,}  " + pfmt(r)[2:])

    # Best per strategy family
    families = {}
    for r in decent:
        fam = r["label"].split(" ")[0]
        if fam not in families or r["aura"] > families[fam]["aura"]:
            families[fam] = r
    print(f"\n{'─'*80}")
    print(f"BEST PER STRATEGY FAMILY (20+ trades)")
    print(f"{'─'*80}")
    for fam in sorted(families.keys()):
        r = families[fam]
        print(f"  {fam:<16} AURA:{r['aura']:>5.1f}  " + pfmt(r)[2:])

    # 50%+ WR with 30+ trades
    high_wr = [r for r in good if r["wr"] >= 50]
    high_wr.sort(key=lambda r: r["aura"], reverse=True)
    print(f"\n{'─'*80}")
    print(f"STRATEGIES WITH >= 50% WIN RATE AND 30+ TRADES ({len(high_wr)} found)")
    print(f"{'─'*80}")
    for r in high_wr[:30]:
        print(f"  AURA:{r['aura']:>5.1f}  " + pfmt(r)[2:])

    # Summary
    print(f"\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    if good:
        best = good[0]
        print(f"  Best AURA score: {best['aura']} — {best['label']}")
        print(f"    {best['trades']} trades, {best['wr']}% WR, {best['avg_pnl']:+.2f}% avg, PF:{best['pf']}, DD:{best['dd']}%")
    if high_wr:
        best_wr = high_wr[0]
        print(f"  Best 50%+ WR: {best_wr['wr']}% — {best_wr['label']}")
        print(f"    {best_wr['trades']} trades, {best_wr['avg_pnl']:+.2f}% avg, PF:{best_wr['pf']}, DD:{best_wr['dd']}%")
    print(f"  Time: {elapsed:.1f} minutes")
    print(flush=True)
