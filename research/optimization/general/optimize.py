"""
Quick optimization script — runs backtests with different parameters
to find which strategies actually work and which to tune/remove.
"""
import sys
import os
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
import math
import logging
logging.basicConfig(level=logging.WARNING)

# Suppress yfinance noise
import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from scanner import (
    _ema, _sma, _rsi, _macd, _atr,
    _find_support_resistance, _detect_divergence,
    _volume_profile_poc, _volume_profile_value_area, _bollinger_bands,
)

def download_test_data(symbols, years=2):
    """Download data for testing."""
    print(f"Downloading {years}y data for {len(symbols)} stocks...")
    data = yf.download(symbols, period=f"{years}y", interval="1d",
                       auto_adjust=True, threads=True, progress=False)
    multi = isinstance(data.columns, pd.MultiIndex)
    
    stock_data = {}
    for sym in symbols:
        try:
            if multi:
                closes_s = data["Close"][sym].dropna()
                highs_s = data["High"][sym].dropna()
                lows_s = data["Low"][sym].dropna()
                vols_s = data["Volume"][sym].dropna()
            else:
                closes_s = data["Close"].dropna()
                highs_s = data["High"].dropna()
                lows_s = data["Low"].dropna()
                vols_s = data["Volume"].dropna()
            
            if len(closes_s) < 300:
                continue
            
            stock_data[sym] = {
                "closes": [float(x) for x in closes_s.values],
                "highs": [float(x) for x in highs_s.values],
                "lows": [float(x) for x in lows_s.values],
                "volumes": [float(x) for x in vols_s.values],
                "dates": [d.strftime("%Y-%m-%d") for d in closes_s.index],
            }
        except Exception as e:
            continue
    print(f"Got data for {len(stock_data)} stocks")
    return stock_data


def generate_signals_v2(c, h, lo, v, idx):
    """Current V2 signal engine from backtest.py."""
    if idx < 100:
        return []
    
    cl = c[:idx+1]
    hi = h[:idx+1]
    lw = lo[:idx+1]
    vl = v[:idx+1]
    n = len(cl)
    current = cl[-1]
    if current <= 0:
        return []
    
    rsi_vals = _rsi(cl, 14)
    rsi_now = rsi_vals[-1] if rsi_vals[-1] is not None else 50
    rsi_prev = rsi_vals[-2] if len(rsi_vals) >= 2 and rsi_vals[-2] is not None else rsi_now
    
    macd_line, macd_signal, macd_hist = _macd(cl)
    macd_now = macd_hist[-1] if macd_hist[-1] is not None else 0
    macd_prev = macd_hist[-2] if len(macd_hist) >= 2 and macd_hist[-2] is not None else 0
    
    ema9 = _ema(cl, 9)
    ema21 = _ema(cl, 21)
    ema50 = _ema(cl, 50)
    ema200 = _ema(cl, 200)
    
    atr_vals = _atr(hi, lw, cl, 14)
    atr_now = atr_vals[-1] if atr_vals[-1] is not None else current * 0.02
    
    supports, resistances = _find_support_resistance(hi, lw, cl)
    avg_vol_20 = sum(vl[-21:-1]) / 20 if len(vl) >= 21 and sum(vl[-21:-1]) > 0 else max(vl[-1], 1)
    vol_ratio = vl[-1] / avg_vol_20 if avg_vol_20 > 0 else 1
    
    vp_60 = _volume_profile_value_area(cl[-60:], vl[-60:])
    bb_upper, bb_mid, bb_lower = _bollinger_bands(cl, 20, 2.0)
    bb_u = bb_upper[-1] if bb_upper[-1] is not None else current * 1.05
    bb_l = bb_lower[-1] if bb_lower[-1] is not None else current * 0.95
    divergence = _detect_divergence(cl, rsi_vals, 20)
    
    e9 = ema9[-1] if ema9[-1] is not None else current
    e21 = ema21[-1] if ema21[-1] is not None else current
    e50 = ema50[-1] if ema50[-1] is not None else current
    e200 = ema200[-1] if ema200[-1] is not None else current
    
    above_200 = current > e200
    ema_bullish = e9 > e21 > e50
    ema_bearish = e9 < e21 < e50
    
    prev_close = cl[-2] if len(cl) >= 2 else current
    change_1d = (current - prev_close) / prev_close * 100 if prev_close else 0
    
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
    
    macd_bull_cross = macd_now > 0 and macd_prev <= 0
    macd_bear_cross = macd_now < 0 and macd_prev >= 0
    recent_high = max(hi[-20:]) if len(hi) >= 20 else max(hi)
    recent_low = min(lw[-20:]) if len(lw) >= 20 else min(lw)
    
    five_day_low = min(lw[-5:]) if n >= 5 else lw[-1]
    five_day_high = max(hi[-5:]) if n >= 5 else hi[-1]
    prev_low = min(lw[-10:-5]) if n >= 10 else five_day_low
    prev_high = max(hi[-10:-5]) if n >= 10 else five_day_high
    
    def _check_rr(entry, target, stop, direction="BUY", min_rr=2.0):
        if direction == "BUY":
            risk = entry - stop
            reward = target - entry
        else:
            risk = stop - entry
            reward = entry - target
        return risk > 0 and reward > 0 and reward / risk >= min_rr
    
    signals = []
    
    # BUY #1: Value Area Low Bounce
    if vp_60 and above_200:
        val, vp_poc, vah = vp_60
        if current <= val * 1.01 and rsi_now < 40:
            target = vp_poc + (vah - vp_poc) * 0.5 if vah > vp_poc else vp_poc
            stop = val - atr_now * 1.2
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 78
                if vol_ratio >= 1.3: score += 5
                if divergence == "bullish": score += 8
                signals.append({"type": "BUY", "score": min(95, score), "entry": current,
                    "target": target, "stop": stop, "title": "Value Area Low Bounce", "timeframe": "1-3 weeks"})
    
    # BUY #2: Multi-Confirmation Breakout
    if (nearest_resistance and current > nearest_resistance[0] and
        vol_ratio >= 1.8 and 50 <= rsi_now <= 70 and ema_bullish and above_200):
        r_price, r_touches = nearest_resistance
        move_dist = r_price - recent_low
        target = r_price + move_dist * 0.8
        stop = r_price - atr_now * 0.8
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 80
            if r_touches >= 3: score += 5
            signals.append({"type": "BUY", "score": min(95, score), "entry": current,
                "target": target, "stop": stop, "title": "Breakout on Volume", "timeframe": "2-4 weeks"})
    
    # BUY #3: Oversold RSI at Strong Support
    if rsi_now <= 30 and nearest_support and above_200:
        support_price, support_touches = nearest_support
        if support_touches >= 2 and (current - support_price) / current * 100 <= 3:
            target = e21 if e21 > current * 1.04 else e50
            stop = support_price - atr_now * 1.0
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 80
                if support_touches >= 3: score += 5
                if divergence == "bullish": score += 8
                signals.append({"type": "BUY", "score": min(98, score), "entry": current,
                    "target": target, "stop": stop, "title": "Oversold at Support", "timeframe": "1-3 weeks"})
    
    # BUY #4: Power Trend 21 EMA Pullback
    if (ema_bullish and above_200 and 40 <= rsi_now <= 60 and
        abs(current - e21) / current * 100 <= 1.5 and
        current >= e21 * 0.99 and lw[-1] <= e21 * 1.005):
        target = recent_high
        stop = e50 - atr_now * 0.3
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 82
            if macd_now > 0: score += 3
            signals.append({"type": "BUY", "score": min(92, score), "entry": current,
                "target": target, "stop": stop, "title": "Power Trend 21 EMA Pullback", "timeframe": "1-2 weeks"})
    
    # BUY #5: Swing Failure False Breakdown
    if (n >= 10 and five_day_low < prev_low and current > prev_low and
        cl[-1] > cl[-2] and rsi_now < 45 and rsi_now > rsi_prev):
        target = e21 if e21 > current else recent_high * 0.98
        stop = five_day_low - atr_now * 0.5
        if _check_rr(current, target, stop, "BUY", 2.0):
            score = 82
            if vol_ratio >= 1.3: score += 4
            if above_200: score += 3
            signals.append({"type": "BUY", "score": min(95, score), "entry": current,
                "target": target, "stop": stop, "title": "Swing Failure False Breakdown", "timeframe": "1-3 weeks"})
    
    # SELL #1: Value Area High Rejection
    if vp_60:
        val, vp_poc, vah = vp_60
        if current >= vah * 0.99 and rsi_now > 65:
            target = vp_poc
            stop = vah + atr_now * 1.2
            if _check_rr(current, target, stop, "SELL", 2.0):
                score = 76
                if rsi_now >= 70: score += 5
                if divergence == "bearish": score += 8
                signals.append({"type": "SELL", "score": min(95, score), "entry": current,
                    "target": target, "stop": stop, "title": "Value Area High Rejection", "timeframe": "1-3 weeks"})
    
    # SELL #2: Breakdown Below Support
    if (nearest_support and current < nearest_support[0] and
        vol_ratio >= 1.8 and not above_200 and ema_bearish):
        s_price, s_touches = nearest_support
        move_dist = recent_high - s_price
        target = s_price - move_dist * 0.8
        stop = s_price + atr_now * 0.8
        if target > 0 and _check_rr(current, target, stop, "SELL", 2.0):
            score = 80
            if s_touches >= 3: score += 5
            signals.append({"type": "SELL", "score": min(95, score), "entry": current,
                "target": target, "stop": stop, "title": "Breakdown on Volume", "timeframe": "2-4 weeks"})
    
    # SELL #3: Overbought at Resistance
    if rsi_now >= 70 and nearest_resistance:
        r_price, r_touches = nearest_resistance
        if r_touches >= 2 and (r_price - current) / current * 100 <= 2:
            target = e21 if e21 < current * 0.96 else e50
            stop = r_price + atr_now * 1.0
            if _check_rr(current, target, stop, "SELL", 2.0):
                score = 80
                if r_touches >= 3: score += 5
                if divergence == "bearish": score += 8
                signals.append({"type": "SELL", "score": min(98, score), "entry": current,
                    "target": target, "stop": stop, "title": "Overbought at Resistance", "timeframe": "1-3 weeks"})
    
    # SELL #4: Downtrend 21 EMA Rejection
    if (ema_bearish and not above_200 and 55 <= rsi_now <= 65 and
        abs(current - e21) / current * 100 <= 1.5 and
        current <= e21 * 1.01 and hi[-1] >= e21 * 0.995):
        target = recent_low
        stop = e50 + atr_now * 0.3
        if _check_rr(current, target, stop, "SELL", 2.0):
            score = 80
            if macd_now < 0: score += 3
            signals.append({"type": "SELL", "score": min(92, score), "entry": current,
                "target": target, "stop": stop, "title": "Downtrend 21 EMA Rejection", "timeframe": "1-2 weeks"})
    
    # SELL #5: Swing Failure False Breakout
    if (n >= 10 and five_day_high > prev_high and current < prev_high and
        cl[-1] < cl[-2] and rsi_now > 55 and rsi_now < rsi_prev):
        target = e21 if e21 < current else recent_low * 1.02
        stop = five_day_high + atr_now * 0.5
        if _check_rr(current, target, stop, "SELL", 2.0):
            score = 82
            if vol_ratio >= 1.3: score += 4
            signals.append({"type": "SELL", "score": min(95, score), "entry": current,
                "target": target, "stop": stop, "title": "Swing Failure False Breakout", "timeframe": "1-3 weeks"})
    
    return signals


TF_DAYS = {
    "1-5 days": 5, "3-10 days": 10, "1-2 weeks": 10,
    "1-3 weeks": 15, "2-4 weeks": 20, "1-4 weeks": 20, "2-6 weeks": 30,
}

def simulate_trade(trade, closes, highs, lows, entry_idx):
    entry = trade["entry"]
    target = trade["target"]
    stop = trade["stop"]
    is_buy = trade["type"] == "BUY"
    max_hold = TF_DAYS.get(trade.get("timeframe", "2-4 weeks"), 20)
    n = len(closes)
    
    if is_buy:
        if target <= entry or stop >= entry: return None
    else:
        if target >= entry or stop <= entry: return None
    
    exit_price = None
    exit_reason = None
    
    for i in range(entry_idx + 1, min(entry_idx + max_hold + 1, n)):
        if is_buy:
            if lows[i] <= stop:
                exit_price = stop; exit_reason = "stop"; break
            if highs[i] >= target:
                exit_price = target; exit_reason = "target"; break
        else:
            if highs[i] >= stop:
                exit_price = stop; exit_reason = "stop"; break
            if lows[i] <= target:
                exit_price = target; exit_reason = "target"; break
    
    if exit_price is None:
        last_idx = min(entry_idx + max_hold, n - 1)
        exit_price = closes[last_idx]
        exit_reason = "expiry"
    
    if is_buy:
        pnl_pct = (exit_price - entry) / entry * 100
    else:
        pnl_pct = (entry - exit_price) / entry * 100
    
    risk = abs(entry - stop)
    return {
        "pnl_pct": round(pnl_pct, 2),
        "exit_reason": exit_reason,
        "is_win": pnl_pct > 0,
        "hold_days": min(max_hold, n - entry_idx - 1),
        "risk_pct": round(risk / entry * 100, 2),
        "title": trade["title"],
        "type": trade["type"],
    }


def run_test(stock_data, warmup=252):
    """Run full backtest and return per-strategy stats."""
    all_trades = []
    
    for sym_i, (sym, sd) in enumerate(stock_data.items()):
        c = sd["closes"]; h = sd["highs"]; lo = sd["lows"]; v = sd["volumes"]
        n = len(c)
        if n <= warmup + 20: continue
        
        last_sig = {}
        for bar_idx in range(warmup, n - 5):
            signals = generate_signals_v2(c, h, lo, v, bar_idx)
            for sig in signals:
                key = f"{sig['type']}_{sig['title']}"
                if key in last_sig and bar_idx - last_sig[key] < 10:
                    continue
                result = simulate_trade(sig, c, h, lo, bar_idx)
                if result is None: continue
                last_sig[key] = bar_idx
                result["symbol"] = sym
                all_trades.append(result)
        
        if (sym_i + 1) % 10 == 0:
            print(f"  {sym_i + 1}/{len(stock_data)} stocks... ({len(all_trades)} trades)")
    
    return all_trades


def analyze(trades):
    """Print per-strategy breakdown."""
    # Group by title
    by_strat = {}
    for t in trades:
        key = t["title"]
        if key not in by_strat:
            by_strat[key] = []
        by_strat[key].append(t)
    
    print(f"\n{'='*80}")
    print(f"TOTAL: {len(trades)} trades")
    if trades:
        wins = [t for t in trades if t["is_win"]]
        print(f"Overall Win Rate: {len(wins)/len(trades)*100:.1f}%")
        print(f"Avg P&L: {sum(t['pnl_pct'] for t in trades)/len(trades):.2f}%")
        targets = sum(1 for t in trades if t['exit_reason'] == 'target')
        stops = sum(1 for t in trades if t['exit_reason'] == 'stop')
        expiry = sum(1 for t in trades if t['exit_reason'] == 'expiry')
        print(f"Exits: {targets} target, {stops} stop, {expiry} expiry")
    
    print(f"\n{'='*80}")
    print(f"{'Strategy':<35} {'Trades':>7} {'Wins':>5} {'WR':>6} {'AvgPnL':>8} {'TotPnL':>9} {'Tgt%':>6} {'Stp%':>6} {'Exp%':>6}")
    print(f"{'-'*35} {'-'*7} {'-'*5} {'-'*6} {'-'*8} {'-'*9} {'-'*6} {'-'*6} {'-'*6}")
    
    for strat, strades in sorted(by_strat.items(), key=lambda x: sum(t['pnl_pct'] for t in x[1]), reverse=True):
        total = len(strades)
        wins = sum(1 for t in strades if t['is_win'])
        wr = wins / total * 100 if total else 0
        avg_pnl = sum(t['pnl_pct'] for t in strades) / total if total else 0
        tot_pnl = sum(t['pnl_pct'] for t in strades)
        tgt = sum(1 for t in strades if t['exit_reason'] == 'target') / total * 100
        stp = sum(1 for t in strades if t['exit_reason'] == 'stop') / total * 100
        exp = sum(1 for t in strades if t['exit_reason'] == 'expiry') / total * 100
        
        print(f"{strat:<35} {total:>7} {wins:>5} {wr:>5.1f}% {avg_pnl:>+7.2f}% {tot_pnl:>+8.1f}% {tgt:>5.1f}% {stp:>5.1f}% {exp:>5.1f}%")


if __name__ == "__main__":
    # Test on a diverse set of 50 major stocks across sectors
    test_symbols = [
        # Mega-cap Tech
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "ORCL", "CRM",
        # Finance
        "JPM", "BAC", "GS", "MS", "WFC", "BRK-B", "V", "MA", "AXP", "C",
        # Healthcare
        "UNH", "JNJ", "PFE", "ABBV", "LLY", "MRK", "TMO", "ABT",
        # Consumer
        "WMT", "COST", "HD", "MCD", "NKE", "SBUX", "TGT", "PG",
        # Energy/Industrial
        "XOM", "CVX", "OXY", "BA", "CAT", "GE", "UPS", "RTX",
        # Other
        "DIS", "NFLX", "AMD", "INTC", "QCOM", "PYPL",
    ]
    
    stock_data = download_test_data(test_symbols, years=3)
    trades = run_test(stock_data)
    analyze(trades)
