"""
Outlook Terminal — Backtesting Engine.

Walks through historical daily data and applies the same signal logic
from scanner.py at each date. Tracks every trade to its target, stop,
or time expiry, then computes comprehensive performance metrics.

Usage (from app.py):
    from backtest import run_backtest, get_backtest_status, get_backtest_results
"""

import yfinance as yf
import threading
import logging
import math
import time
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
import pytz

from scanner import (
    _ema, _sma, _rsi, _macd, _atr,
    _find_support_resistance, _detect_divergence,
    _volume_profile_poc, _volume_profile_value_area, _bollinger_bands,
    _fetch_sp500, _fetch_nasdaq100, _safe_float,
)

CST = pytz.timezone("US/Central")
logger = logging.getLogger("backtest")

# ── State ─────────────────────────────────────────────────────────────────────
_lock = threading.Lock()
_state: Dict = {
    "running": False,
    "progress": 0,           # 0-100
    "progress_msg": "",
    "results": None,
    "error": None,
}
_cancel = threading.Event()


def get_backtest_status() -> dict:
    with _lock:
        return {
            "running": _state["running"],
            "progress": _state["progress"],
            "progress_msg": _state["progress_msg"],
            "has_results": _state["results"] is not None,
            "error": _state["error"],
        }


def get_backtest_results() -> Optional[dict]:
    with _lock:
        return _state["results"]


def _set_progress(pct: int, msg: str):
    with _lock:
        _state["progress"] = pct
        _state["progress_msg"] = msg


def stop_backtest():
    """Cancel a running backtest and force-reset state."""
    _cancel.set()
    with _lock:
        was_running = _state["running"]
        _state["running"] = False
        _state["error"] = "Cancelled by user" if was_running else _state["error"]
        _state["progress_msg"] = "Cancelled"
        _state["progress"] = 0
    return True  # always return True so UI can reset


def force_reset():
    """Hard reset — clears everything so a new backtest can start."""
    _cancel.set()
    with _lock:
        _state["running"] = False
        _state["progress"] = 0
        _state["progress_msg"] = ""
        _state["error"] = None


def _empty_results(period_years):
    """Return a minimal empty results dict for cancelled/aborted runs."""
    return {
        "stats": {
            "total_trades": 0, "total_buys": 0, "total_sells": 0,
            "win_rate": 0, "avg_win_pct": 0, "avg_loss_pct": 0,
            "avg_pnl_pct": 0, "profit_factor": 0, "expectancy": 0,
            "best_trade_pct": 0, "worst_trade_pct": 0,
            "avg_rr_planned": 0, "avg_rr_actual": 0, "avg_hold_days": 0,
            "max_win_streak": 0, "max_loss_streak": 0,
            "target_exits": 0, "stop_exits": 0, "expiry_exits": 0,
            "starting_balance": 100000, "ending_balance": 100000,
            "total_return_pct": 0, "max_drawdown_pct": 0,
        },
        "equity_curve": [], "monthly": [], "by_signal": [],
        "top_winners": [], "top_losers": [], "all_trades": [],
        "config": {"period_years": period_years, "num_stocks": 0, "total_trades": 0},
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CORE BACKTESTING LOGIC
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_signals_at_date(closes, highs, lows, volumes, idx, opens=None):
    """
    Optimized v5 signal engine — mirrors scanner.py.
    11 BUY strategies including Strategy Lab winner:
      1) 50 EMA Pullback in Uptrend    (69.7% WR, +1.44% avg, PF:2.0)
      2) VP Value Area Low Bounce       (50.7% WR, +0.86% avg, PF:1.4)
      3) Bullish Engulfing Reversal     (71.8% WR, +2.07% avg, PF:3.1)
      4) RSI Oversold at 50 EMA Support (+0.77% avg, PF:2.9, DD:2.1%)
      5) Bullish RSI Divergence         (57.4% WR, +1.16% avg, PF:1.8)
      6) Swing Failure False Breakdown  (55.9% WR, +0.53% avg)
      7) Oversold Multi-Day Down Bounce (54.1% WR, +0.36% avg)
      8) Power Trend 21 EMA Pullback    (29.8% WR, PF:1.3)
      9) 200 EMA Bounce                 (PF:1.6, DD:10.8%)
     10) Volume Surge Reversal           (54.3% WR, PF:1.3)
     11) Nexus — Multi-Factor Confluence  (Lab: 60% WR, PF:4.83 w/double-bottom)
    """
    if idx < 200:
        return []

    c = closes[:idx + 1]
    h = highs[:idx + 1]
    lo = lows[:idx + 1]
    v = volumes[:idx + 1]
    n = len(c)
    current = c[-1]
    if current <= 0:
        return []

    rsi_vals = _rsi(c, 14)
    rsi_now = rsi_vals[-1] if rsi_vals[-1] is not None else 50
    rsi_prev = rsi_vals[-2] if len(rsi_vals) >= 2 and rsi_vals[-2] is not None else rsi_now

    macd_line, macd_signal, macd_hist = _macd(c)
    macd_now = macd_hist[-1] if macd_hist[-1] is not None else 0

    ema9 = _ema(c, 9); ema21 = _ema(c, 21)
    ema50 = _ema(c, 50); ema200 = _ema(c, 200)

    atr_vals = _atr(h, lo, c, 14)
    atr_now = atr_vals[-1] if atr_vals[-1] is not None else current * 0.02

    supports, resistances = _find_support_resistance(h, lo, c)
    avg_vol_20 = sum(v[-21:-1]) / 20 if len(v) >= 21 and sum(v[-21:-1]) > 0 else max(v[-1], 1)
    vol_ratio = v[-1] / avg_vol_20 if avg_vol_20 > 0 else 1

    vp_60 = _volume_profile_value_area(c[-60:], v[-60:])
    bb_upper, bb_mid, bb_lower = _bollinger_bands(c, 20, 2.0)
    bb_l = bb_lower[-1] if bb_lower[-1] is not None else current * 0.95
    bb_m = bb_mid[-1] if bb_mid[-1] is not None else current
    bb_u = bb_upper[-1] if bb_upper[-1] is not None else current * 1.05
    divergence = _detect_divergence(c, rsi_vals, 20)

    e9 = ema9[-1] if ema9[-1] is not None else current
    e21 = ema21[-1] if ema21[-1] is not None else current
    e50 = ema50[-1] if ema50[-1] is not None else current
    e200 = ema200[-1] if ema200[-1] is not None else current

    above_200 = current > e200

    nearest_support = None
    for s_price, s_strength, s_idx in supports:
        if s_price < current * 0.995:
            if nearest_support is None or s_price > nearest_support[0]:
                nearest_support = (s_price, s_strength)

    recent_high = max(h[-20:]) if len(h) >= 20 else max(h)
    recent_low = min(lo[-20:]) if len(lo) >= 20 else min(lo)

    # Consecutive down days
    down_days = 0
    for i in range(len(c)-1, max(len(c)-8, 0), -1):
        if c[i] < c[i-1]: down_days += 1
        else: break

    # 5-day low and prev 5-day low
    five_day_low = min(lo[-5:]) if n >= 5 else lo[-1]
    prev_low = min(lo[-10:-5]) if n >= 10 else five_day_low

    # Bullish engulfing
    bullish_engulf = (n >= 3 and c[-2] < c[-3] and c[-1] > c[-2] and
                      h[-1] > h[-2] and lo[-1] < lo[-2])

    # EMA bullish stack (for Power Trend)
    ema_bullish = e9 > e21 > e50

    def _check_rr(entry, target, stop, direction="BUY", min_rr=2.0):
        if direction == "BUY":
            risk = entry - stop; reward = target - entry
        else:
            risk = stop - entry; reward = entry - target
        return risk > 0 and reward > 0 and reward / risk >= min_rr

    signals = []

    # ── BUY #1: 50 EMA Pullback in Uptrend (69.7% WR, PF:2.0) ──────
    if (above_200 and e50 > e200 and rsi_now < 40 and
        abs(current - e50) / current * 100 <= 2.0 and
        current >= e50 * 0.98 and lo[-1] <= e50 * 1.01):
        target = recent_high
        stop = e200 - atr_now * 1.5
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 88
            if divergence == "bullish": score += 5
            if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3: score += 3
            signals.append({
                "type": "BUY", "score": min(96, score), "entry": current,
                "target": target, "stop": stop,
                "title": "50 EMA Pullback in Uptrend",
                "timeframe": "2-4 weeks", "trailing": True,
            })

    # ── BUY #2: VP Value Area Low Bounce (50.7% WR, PF:1.4) ─────────
    if vp_60 and above_200:
        val, vp_poc, vah = vp_60
        if current <= val * 1.03 and rsi_now < 45:
            target = vah
            stop = bb_l - atr_now * 2.0
            if _check_rr(current, target, stop, "BUY", 1.5):
                score = 82
                if vol_ratio >= 1.3: score += 5
                if divergence == "bullish": score += 8
                if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3: score += 5
                if rsi_now < 35: score += 3
                signals.append({
                    "type": "BUY", "score": min(95, score), "entry": current,
                    "target": target, "stop": stop,
                    "title": "VP Value Area Low Bounce",
                    "timeframe": "2-4 weeks", "trailing": False,
                })

    # ── BUY #3: Bullish Engulfing Reversal (71.8% WR, PF:3.1) ───────
    if bullish_engulf and above_200 and rsi_now < 40:
        target = max(e21 if e21 > current * 1.03 else recent_high * 0.98, current * 1.04)
        stop = lo[-1] - atr_now * 1.5
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 90
            if divergence == "bullish": score += 5
            if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3: score += 3
            signals.append({
                "type": "BUY", "score": min(98, score), "entry": current,
                "target": target, "stop": stop,
                "title": "Bullish Engulfing Reversal",
                "timeframe": "1-3 weeks", "trailing": False,
            })

    # ── BUY #4: RSI Oversold at 50 EMA Support (PF:2.9, DD:2.1%) ────
    if (above_200 and e50 > e200 and rsi_now < 40 and
        abs(current - e50) / current * 100 <= 2.5 and
        current >= e50 * 0.975):
        target = max(recent_high, current * 1.05)
        stop = e50 - atr_now * 0.5
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 85
            if divergence == "bullish": score += 5
            signals.append({
                "type": "BUY", "score": min(95, score), "entry": current,
                "target": target, "stop": stop,
                "title": "RSI Oversold at 50 EMA Support",
                "timeframe": "2-3 weeks", "trailing": False,
            })

    # ── BUY #5: Bullish RSI Divergence (57.4% WR, PF:1.8) ───────────
    if (above_200 and rsi_now < 40 and
        current <= recent_low * 1.01 and
        rsi_now > rsi_prev and rsi_now >= 20):
        target = max(e21, current * 1.05)
        stop = recent_low - atr_now * 2.0
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 84
            if divergence == "bullish": score += 8
            if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3: score += 4
            signals.append({
                "type": "BUY", "score": min(96, score), "entry": current,
                "target": target, "stop": stop,
                "title": "Bullish RSI Divergence",
                "timeframe": "2-4 weeks", "trailing": False,
            })

    # ── BUY #6: Swing Failure False Breakdown (55.9% WR, trail) ──────
    if (five_day_low < prev_low * 0.998 and
        current > prev_low and
        c[-1] > c[-2] and
        rsi_now < 50 and rsi_now > rsi_prev):
        target = recent_high
        stop = five_day_low - atr_now * 0.3
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 83
            if divergence == "bullish": score += 5
            if vol_ratio >= 1.5: score += 3
            signals.append({
                "type": "BUY", "score": min(95, score), "entry": current,
                "target": target, "stop": stop,
                "title": "Swing Failure False Breakdown",
                "timeframe": "1-3 weeks", "trailing": True,
            })

    # ── BUY #7: Oversold Multi-Day Down Bounce (54.1% WR) ───────────
    if above_200 and down_days >= 3 and rsi_now < 40:
        target = bb_m
        stop = current - atr_now * 2.0
        if _check_rr(current, target, stop, "BUY", 1.8):
            score = 78
            if divergence == "bullish": score += 8
            if down_days >= 5: score += 4
            if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3: score += 4
            signals.append({
                "type": "BUY", "score": min(94, score), "entry": current,
                "target": target, "stop": stop,
                "title": "Oversold Multi-Day Down Bounce",
                "timeframe": "1-2 weeks", "trailing": False,
            })

    # ── BUY #8: Power Trend 21 EMA Pullback (29.8% WR, PF:1.3) ──────
    if (ema_bullish and above_200 and
        current <= e21 * 1.005 and current >= e50 * 0.99 and
        lo[-1] <= e21 * 1.01 and
        30 <= rsi_now <= 55):
        target = recent_high
        stop = e21 - atr_now * 1.0
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 80
            if vol_ratio >= 1.3: score += 3
            if divergence == "bullish": score += 5
            signals.append({
                "type": "BUY", "score": min(93, score), "entry": current,
                "target": target, "stop": stop,
                "title": "Power Trend 21 EMA Pullback",
                "timeframe": "1-3 weeks", "trailing": False,
            })

    # ── BUY #9: 200 EMA Bounce (PF:1.6, DD:10.8%) ───────────────────
    if (abs(current - e200) / current * 100 <= 1.5 and
        current >= e200 * 0.985 and
        rsi_now < 50 and rsi_now > 25):
        target = max(recent_high, current * 1.05)
        stop = e200 - atr_now * 0.5
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 82
            if divergence == "bullish": score += 5
            if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3: score += 4
            if vol_ratio >= 1.3: score += 3
            signals.append({
                "type": "BUY", "score": min(94, score), "entry": current,
                "target": target, "stop": stop,
                "title": "200 EMA Bounce",
                "timeframe": "2-4 weeks", "trailing": False,
            })

    # ── BUY #10: Volume Surge Reversal (54.3% WR, PF:1.3) ───────────
    if (above_200 and vol_ratio >= 1.5 and
        rsi_now < 50 and c[-1] > c[-2]):
        target = recent_high
        stop = lo[-1] - atr_now * 1.5
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 79
            if divergence == "bullish": score += 5
            if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3: score += 4
            if vol_ratio >= 2.0: score += 3
            signals.append({
                "type": "BUY", "score": min(92, score), "entry": current,
                "target": target, "stop": stop,
                "title": "Volume Surge Reversal",
                "timeframe": "2-4 weeks", "trailing": False,
            })

    # ── BUY #11: Nexus — Lab-Proven Double Bottom + Confluence ──────
    # Exact lab winner: lookback=40, tol=3%, rsi<50, stop=1.5 ATR,
    # RR>=1.5, max hold 25 days → 67.5% WR, PF 4.83, 68% target hit
    day_range_a = h[-1] - lo[-1]
    strong_close_a = (current - lo[-1]) / day_range_a >= 0.5 if day_range_a > 0 else False
    if (n >= 40 and c[-1] > c[-2] and rsi_now < 50 and
        current > e200 * 0.95 and strong_close_a and vol_ratio >= 1.0):
        db_seg_a = lo[-40:]
        db_low1_a = min(db_seg_a[:20])
        db_low2_a = min(db_seg_a[20:])
        db_neckline_a = max(h[-40:])
        if (db_low1_a > 0 and
            abs(db_low1_a - db_low2_a) / db_low1_a * 100 <= 3.0 and
            current <= db_low2_a * 1.03):
            target = min(db_neckline_a, current * 1.08)
            stop = min(db_low1_a, db_low2_a) - atr_now * 1.5
            if _check_rr(current, target, stop, "BUY", 1.5):
                nexus_score = 3  # base
                if rsi_now < 40: nexus_score += 1
                near_e21 = abs(current - e21) / current * 100 <= 2.0 and current >= e21 * 0.98
                near_e50 = abs(current - e50) / current * 100 <= 2.0 and current >= e50 * 0.98
                if near_e21: nexus_score += 1
                if near_e50: nexus_score += 1
                if vol_ratio >= 1.2: nexus_score += 1
                if divergence == "bullish": nexus_score += 2
                if above_200: nexus_score += 1
                if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3: nexus_score += 1
                macd_prev_a = macd_hist[-2] if len(macd_hist) >= 2 and macd_hist[-2] is not None else 0
                if macd_now > macd_prev_a: nexus_score += 1
                signals.append({
                    "type": "BUY", "score": min(70 + nexus_score * 3, 99),
                    "entry": current, "target": target, "stop": stop,
                    "title": "Nexus",
                    "timeframe": "2-6 weeks", "trailing": False,
                })

    # ── BUY #12: IntraDay — VP Value Area Bounce ───────────────
    # V4: 31,104 combos, 100-stock validation: PF 1.42, 50.2% WR, 38% DD
    if n >= 200:
        vp_9m_b = _volume_profile_value_area(c[-189:], v[-189:]) if n >= 189 else None
        vp_6m_b = _volume_profile_value_area(c[-126:], v[-126:]) if n >= 126 else None
        vp_pri = vp_9m_b or vp_6m_b
        if vp_pri:
            id_val_b, id_poc_b, id_vah_b = vp_pri
            va_rng = id_vah_b - id_val_b
            if va_rng > 0:
                ep = (current - id_val_b) / va_rng
                if ep <= 0.30:
                    id_dr = h[-1] - lo[-1]
                    id_sc = (current - lo[-1]) / id_dr >= 0.4 if id_dr > 0 else False
                    if c[-1] > c[-2] and rsi_now < 40 and id_sc and vol_ratio >= 0.8:
                        swing20 = min(lo[max(0, n - 20):])
                        id_stop_b = swing20 - atr_now * 1.0
                        id_target_b = current + atr_now * 2.5
                        risk = current - id_stop_b
                        reward = id_target_b - current
                        if risk > 0 and reward > 0 and reward / risk >= 1.5:
                            signals.append({
                                "type": "BUY",
                                "score": 80,
                                "entry": current,
                                "target": id_target_b,
                                "stop": id_stop_b,
                                "title": "IntraDay",
                                "timeframe": "1-3 weeks",
                                "trailing": False,
                            })

    return signals


# Map timeframe strings to trading day counts for max hold
_TF_DAYS = {
    "1-5 days": 5,
    "3-10 days": 10,
    "1-2 weeks": 10,
    "1-3 weeks": 15,
    "2-4 weeks": 20,
    "1-4 weeks": 20,
    "2-6 weeks": 30,
}


def _simulate_trade(trade, closes, highs, lows, entry_idx):
    """
    Simulate a single trade forward in time from entry_idx.
    Supports trailing stop: moves stop to breakeven when price reaches
    50% of the way to target.
    """
    entry = trade["entry"]
    target = trade["target"]
    stop = trade["stop"]
    is_buy = trade["type"] == "BUY"
    max_hold = _TF_DAYS.get(trade.get("timeframe", "2-4 weeks"), 20)
    trailing = trade.get("trailing", False)
    n = len(closes)

    if is_buy:
        if target <= entry or stop >= entry:
            return None
    else:
        if target >= entry or stop <= entry:
            return None

    # Trailing stop: breakeven trigger at 50% of target distance
    if is_buy:
        breakeven_trigger = entry + (target - entry) * 0.5
    else:
        breakeven_trigger = entry - (entry - target) * 0.5
    current_stop = stop
    trailed = False

    exit_price = None
    exit_reason = None
    exit_idx = None

    for i in range(entry_idx + 1, min(entry_idx + max_hold + 1, n)):
        bar_high = highs[i]
        bar_low = lows[i]

        if is_buy:
            # Check trailing trigger
            if trailing and not trailed and bar_high >= breakeven_trigger:
                current_stop = entry * 1.001  # move to breakeven + tiny buffer
                trailed = True
            # Check stop hit
            if bar_low <= current_stop:
                exit_price = current_stop
                exit_reason = "stop"
                exit_idx = i
                break
            # Check target hit
            if bar_high >= target:
                exit_price = target
                exit_reason = "target"
                exit_idx = i
                break
        else:  # SELL (short)
            if trailing and not trailed and bar_low <= breakeven_trigger:
                current_stop = entry * 0.999
                trailed = True
            if bar_high >= current_stop:
                exit_price = current_stop
                exit_reason = "stop"
                exit_idx = i
                break
            if bar_low <= target:
                exit_price = target
                exit_reason = "target"
                exit_idx = i
                break

    # Time expiry
    if exit_price is None:
        last_idx = min(entry_idx + max_hold, n - 1)
        exit_price = closes[last_idx]
        exit_reason = "expiry"
        exit_idx = last_idx

    if is_buy:
        pnl_pct = (exit_price - entry) / entry * 100
    else:
        pnl_pct = (entry - exit_price) / entry * 100

    risk = abs(entry - stop)
    reward = abs(exit_price - entry)
    planned_reward = abs(target - entry)
    rr_actual = reward / risk if risk > 0 else 0
    rr_planned = planned_reward / risk if risk > 0 else 0

    return {
        "entry_price": round(entry, 2),
        "exit_price": round(exit_price, 2),
        "target_price": round(target, 2),
        "stop_price": round(stop, 2),
        "pnl_pct": round(pnl_pct, 2),
        "exit_reason": exit_reason,
        "is_win": pnl_pct > 0,
        "hold_days": exit_idx - entry_idx,
        "rr_actual": round(rr_actual, 2),
        "rr_planned": round(rr_planned, 2),
        "risk_pct": round(risk / entry * 100, 2),
    }


def _run_backtest(period_years: float = 1.0, num_stocks: int = 100, strategy_filter: str = "all"):
    """
    Full backtest execution.

    1. Fetch S&P500 + NASDAQ100 tickers
    2. Download historical data  (period_years + 1 year for indicator warmup)
    3. Walk through each trading day in the test window
    4. Generate signals, simulate trades
    5. Compute stats and equity curve

    strategy_filter: "all" or one of the strategy titles to test only that strategy.
    """
    _set_progress(2, "Fetching stock lists...")

    sp500 = _fetch_sp500()
    nasdaq100 = _fetch_nasdaq100()

    ticker_info = {}
    for t in sp500:
        ticker_info[t["symbol"]] = {"name": t["name"], "sector": t["sector"]}
    for t in nasdaq100:
        if t["symbol"] not in ticker_info:
            ticker_info[t["symbol"]] = {"name": t["name"], "sector": t["sector"]}

    # Pick a diverse sample to keep runtime reasonable
    all_syms = sorted(ticker_info.keys())
    # Use a deterministic sample: take every Nth to spread across alphabet
    step = max(1, len(all_syms) // num_stocks)
    sample_syms = all_syms[::step][:num_stocks]

    _set_progress(5, f"Downloading data for {len(sample_syms)} stocks...")

    # Download extra year for indicator warmup (200 EMA needs ~200 bars)
    total_years = period_years + 1.0
    period_str = f"{int(math.ceil(total_years))}y"
    if total_years > 5:
        period_str = "max"

    if _cancel.is_set():
        return _empty_results(period_years)

    data = yf.download(
        sample_syms,
        period=period_str,
        interval="1d",
        auto_adjust=True,
        threads=True,
        progress=False,
    )

    if _cancel.is_set():
        return _empty_results(period_years)

    if data.empty:
        raise ValueError("No data returned from yfinance")

    import pandas as pd
    multi = isinstance(data.columns, pd.MultiIndex)

    def _col(metric, sym):
        if multi:
            try:
                return data[metric][sym].dropna()
            except KeyError:
                return pd.Series(dtype=float)
        else:
            return data[metric].dropna()

    _set_progress(20, "Processing price data...")

    # Convert to per-symbol arrays
    stock_data = {}
    for sym in sample_syms:
        try:
            closes_s = _col("Close", sym)
            if len(closes_s) < 260:  # need at least 1 year of data
                continue
            highs_s = _col("High", sym)
            lows_s = _col("Low", sym)
            vols_s = _col("Volume", sym)
            opens_s = _col("Open", sym)
            dates_raw = closes_s.index

            stock_data[sym] = {
                "closes": [float(x) for x in closes_s.values],
                "highs": [float(x) for x in highs_s.values],
                "lows": [float(x) for x in lows_s.values],
                "volumes": [float(x) for x in vols_s.values],
                "opens": [float(x) for x in opens_s.values],
                "dates": [d.strftime("%Y-%m-%d") for d in dates_raw],
            }
        except Exception:
            continue

    if not stock_data:
        raise ValueError("No valid stock data after filtering")

    _set_progress(30, f"Running backtest on {len(stock_data)} stocks...")

    # Determine test window: skip first ~252 bars (1 year) for indicator warmup
    warmup_bars = 252
    all_trades = []
    total_stocks = len(stock_data)
    stocks_done = 0

    for sym, sd in stock_data.items():
        if _cancel.is_set():
            return _empty_results(period_years)

        closes = sd["closes"]
        highs_arr = sd["highs"]
        lows_arr = sd["lows"]
        vols = sd["volumes"]
        dates = sd["dates"]
        n = len(closes)

        if n <= warmup_bars + 20:
            stocks_done += 1
            continue

        # Walk from warmup point to second-to-last bar
        # Only check every 5 trading days to avoid duplicate signals on same stock
        last_signal_idx = {}  # type -> last index we generated signal

        for bar_idx in range(warmup_bars, n - 5):
            # Generate signals at this date
            opens_arr = sd.get("opens", [])
            signals = _generate_signals_at_date(closes, highs_arr, lows_arr, vols, bar_idx, opens_arr)

            for sig in signals:
                # Apply strategy filter
                if strategy_filter != "all" and sig["title"] != strategy_filter:
                    continue
                sig_key = f"{sig['type']}_{sig['title']}"
                # Don't repeat the same signal type within 10 bars
                if sig_key in last_signal_idx and bar_idx - last_signal_idx[sig_key] < 10:
                    continue

                # Simulate the trade
                result = _simulate_trade(sig, closes, highs_arr, lows_arr, bar_idx)
                if result is None:
                    continue

                last_signal_idx[sig_key] = bar_idx

                result.update({
                    "symbol": sym,
                    "name": ticker_info.get(sym, {}).get("name", sym),
                    "sector": ticker_info.get(sym, {}).get("sector", ""),
                    "signal_type": sig["type"],
                    "signal_title": sig["title"],
                    "signal_score": sig["score"],
                    "signal_timeframe": sig.get("timeframe", ""),
                    "entry_date": dates[bar_idx] if bar_idx < len(dates) else "",
                    "exit_date": dates[result["hold_days"] + bar_idx] if (result["hold_days"] + bar_idx) < len(dates) else "",
                })
                all_trades.append(result)

        stocks_done += 1
        pct = 30 + int(60 * stocks_done / total_stocks)
        _set_progress(min(pct, 90), f"Processed {stocks_done}/{total_stocks} stocks ({len(all_trades)} trades)...")

    _set_progress(92, f"Computing statistics on {len(all_trades)} trades...")

    # ── Compute comprehensive stats ───────────────────────────────────
    stats = _compute_stats(all_trades)

    # ── Build equity curve ────────────────────────────────────────────
    equity_curve = _build_equity_curve(all_trades)

    # ── Monthly breakdown ─────────────────────────────────────────────
    monthly = _monthly_breakdown(all_trades)

    # ── By signal type breakdown ──────────────────────────────────────
    by_signal = _by_signal_breakdown(all_trades)

    # ── Top trades (best and worst) ───────────────────────────────────
    sorted_by_pnl = sorted(all_trades, key=lambda t: t["pnl_pct"], reverse=True)
    top_winners = sorted_by_pnl[:20]
    top_losers = sorted_by_pnl[-20:]

    _set_progress(100, "Done")

    return {
        "stats": stats,
        "equity_curve": equity_curve,
        "monthly": monthly,
        "by_signal": by_signal,
        "top_winners": top_winners,
        "top_losers": top_losers,
        "all_trades": all_trades,  # full trade log
        "config": {
            "period_years": period_years,
            "num_stocks": len(stock_data),
            "total_trades": len(all_trades),
        },
    }


def _compute_stats(trades: List[dict]) -> dict:
    """Compute comprehensive performance statistics."""
    if not trades:
        return {"total_trades": 0}

    total = len(trades)
    wins = [t for t in trades if t["is_win"]]
    losses = [t for t in trades if not t["is_win"]]
    buys = [t for t in trades if t["signal_type"] == "BUY"]
    sells = [t for t in trades if t["signal_type"] == "SELL"]

    win_pnls = [t["pnl_pct"] for t in wins]
    loss_pnls = [t["pnl_pct"] for t in losses]
    all_pnls = [t["pnl_pct"] for t in trades]

    avg_win = sum(win_pnls) / len(win_pnls) if win_pnls else 0
    avg_loss = sum(loss_pnls) / len(loss_pnls) if loss_pnls else 0
    avg_pnl = sum(all_pnls) / total
    median_pnl = sorted(all_pnls)[total // 2]

    # Profit factor = gross profits / gross losses
    gross_profit = sum(p for p in all_pnls if p > 0)
    gross_loss = abs(sum(p for p in all_pnls if p < 0))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Simulated account balance (starting $100,000, risk 2% per trade)
    starting_balance = 100000
    balance = starting_balance
    peak = balance
    max_dd = 0
    max_dd_pct = 0

    for t in sorted(trades, key=lambda x: x.get("entry_date", "")):
        # Risk 2% of account per trade
        risk_amount = balance * 0.02
        risk_pct_trade = t["risk_pct"]
        if risk_pct_trade > 0:
            position_size = risk_amount / (risk_pct_trade / 100)
        else:
            position_size = balance * 0.05  # fallback 5%
        position_size = min(position_size, balance * 0.25)  # max 25% per trade

        dollar_pnl = position_size * (t["pnl_pct"] / 100)
        balance += dollar_pnl

        if balance > peak:
            peak = balance
        dd = peak - balance
        dd_pct = dd / peak * 100 if peak > 0 else 0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
            max_dd = dd

    total_return = (balance - starting_balance) / starting_balance * 100

    # Average hold time
    avg_hold = sum(t["hold_days"] for t in trades) / total
    avg_rr_planned = sum(t["rr_planned"] for t in trades) / total
    avg_rr_actual = sum(t["rr_actual"] for t in trades) / total

    # Exit reason breakdown
    target_exits = sum(1 for t in trades if t["exit_reason"] == "target")
    stop_exits = sum(1 for t in trades if t["exit_reason"] == "stop")
    expiry_exits = sum(1 for t in trades if t["exit_reason"] == "expiry")

    # Expectancy = (win% * avg_win) + (loss% * avg_loss)
    win_rate = len(wins) / total * 100
    expectancy = (win_rate / 100 * avg_win) + ((100 - win_rate) / 100 * avg_loss)

    # Best/worst streaks
    streak_w = 0
    streak_l = 0
    max_streak_w = 0
    max_streak_l = 0
    for t in sorted(trades, key=lambda x: x.get("entry_date", "")):
        if t["is_win"]:
            streak_w += 1
            streak_l = 0
        else:
            streak_l += 1
            streak_w = 0
        max_streak_w = max(max_streak_w, streak_w)
        max_streak_l = max(max_streak_l, streak_l)

    return {
        "total_trades": total,
        "total_buys": len(buys),
        "total_sells": len(sells),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(win_rate, 1),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "avg_pnl_pct": round(avg_pnl, 2),
        "median_pnl_pct": round(median_pnl, 2),
        "best_trade_pct": round(max(all_pnls), 2),
        "worst_trade_pct": round(min(all_pnls), 2),
        "profit_factor": round(profit_factor, 2),
        "expectancy": round(expectancy, 2),
        "gross_profit_pct": round(gross_profit, 2),
        "gross_loss_pct": round(gross_loss, 2),
        "avg_hold_days": round(avg_hold, 1),
        "avg_rr_planned": round(avg_rr_planned, 2),
        "avg_rr_actual": round(avg_rr_actual, 2),
        "starting_balance": starting_balance,
        "ending_balance": round(balance, 2),
        "total_return_pct": round(total_return, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_dollar": round(max_dd, 2),
        "target_exits": target_exits,
        "stop_exits": stop_exits,
        "expiry_exits": expiry_exits,
        "max_win_streak": max_streak_w,
        "max_loss_streak": max_streak_l,
    }


def _build_equity_curve(trades: List[dict]) -> List[dict]:
    """Build a day-by-day equity curve from sorted trades."""
    if not trades:
        return []

    starting = 100000
    balance = starting
    peak = balance

    sorted_trades = sorted(trades, key=lambda x: x.get("entry_date", ""))

    # Group by entry date
    by_date = {}
    for t in sorted_trades:
        d = t.get("entry_date", "")
        if d:
            if d not in by_date:
                by_date[d] = []
            by_date[d].append(t)

    curve = []
    for date_str in sorted(by_date.keys()):
        for t in by_date[date_str]:
            risk_amount = balance * 0.02
            risk_pct_trade = t["risk_pct"]
            if risk_pct_trade > 0:
                position_size = risk_amount / (risk_pct_trade / 100)
            else:
                position_size = balance * 0.05
            position_size = min(position_size, balance * 0.25)
            dollar_pnl = position_size * (t["pnl_pct"] / 100)
            balance += dollar_pnl

        if balance > peak:
            peak = balance
        dd = (peak - balance) / peak * 100 if peak > 0 else 0

        curve.append({
            "date": date_str,
            "balance": round(balance, 2),
            "drawdown": round(dd, 2),
        })

    return curve


def _monthly_breakdown(trades: List[dict]) -> List[dict]:
    """Group trades by month and compute stats."""
    months = {}
    for t in trades:
        d = t.get("entry_date", "")
        if not d:
            continue
        month_key = d[:7]  # YYYY-MM
        if month_key not in months:
            months[month_key] = []
        months[month_key].append(t)

    result = []
    for month_key in sorted(months.keys()):
        trades_in_month = months[month_key]
        total = len(trades_in_month)
        wins = sum(1 for t in trades_in_month if t["is_win"])
        pnls = [t["pnl_pct"] for t in trades_in_month]
        avg_pnl = sum(pnls) / total if total else 0
        total_pnl = sum(pnls)
        result.append({
            "month": month_key,
            "trades": total,
            "wins": wins,
            "losses": total - wins,
            "win_rate": round(wins / total * 100, 1) if total else 0,
            "avg_pnl": round(avg_pnl, 2),
            "total_pnl": round(total_pnl, 2),
        })
    return result


def _by_signal_breakdown(trades: List[dict]) -> List[dict]:
    """Break down stats by signal type/title."""
    groups = {}
    for t in trades:
        key = t.get("signal_title", "Unknown")
        if key not in groups:
            groups[key] = []
        groups[key].append(t)

    result = []
    for key in sorted(groups.keys()):
        grp = groups[key]
        total = len(grp)
        wins = sum(1 for t in grp if t["is_win"])
        pnls = [t["pnl_pct"] for t in grp]
        avg_pnl = sum(pnls) / total if total else 0
        avg_rr = sum(t["rr_actual"] for t in grp) / total if total else 0
        result.append({
            "signal": key,
            "type": grp[0]["signal_type"],
            "trades": total,
            "wins": wins,
            "losses": total - wins,
            "win_rate": round(wins / total * 100, 1) if total else 0,
            "avg_pnl": round(avg_pnl, 2),
            "total_pnl": round(sum(pnls), 2),
            "avg_rr": round(avg_rr, 2),
        })

    result.sort(key=lambda x: x["total_pnl"], reverse=True)
    return result


# ── Public API ────────────────────────────────────────────────────────────────

def run_backtest(period_years: float = 1.0, num_stocks: int = 100, strategy_filter: str = "all"):
    """
    Start a backtest in a background thread.
    Returns immediately; poll get_backtest_status() for progress.
    strategy_filter: "all" or a specific strategy title.
    """
    with _lock:
        if _state["running"]:
            # Force-kill if a zombie is stuck
            _cancel.set()
            import time as _t
            _t.sleep(0.1)
            _state["running"] = False
        # Reset everything for a fresh start
        _state["running"] = True
        _state["progress"] = 0
        _state["progress_msg"] = "Starting..."
        _state["error"] = None
        _state["results"] = None

    _cancel.clear()

    def _worker():
        try:
            results = _run_backtest(period_years, num_stocks, strategy_filter)
            with _lock:
                if not _cancel.is_set():
                    _state["results"] = results
                _state["running"] = False
        except Exception as e:
            logger.error(f"Backtest failed: {e}")
            with _lock:
                _state["error"] = str(e)
                _state["running"] = False

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return True
