"""
V4 optimization — targeted fixes based on V3 results + trailing stop.

V3 Results (baseline to beat):
  871 trades, 37.9% WR, +0.13% avg, +115.1% total, $100K→$123.9K
  RSI Mean Reversion: 72 trades, 47.2% WR, +110.1%  ← STAR
  VP VAL Bounce:      183 trades, 35.5% WR, +38.2%  ← Solid
  BB Squeeze:         31 trades, 38.7% WR, +8.6%    ← Decent
  Power Trend:        353 trades, 36.3% WR, +4.2%   ← Crashed (stop too wide)
  Golden Cross:       4 trades, 0% WR, -13.8%       ← REMOVE
  Overbought:         5 trades, 20% WR, -15.6%      ← REMOVE
  Swing Failure:      223 trades, 40.4% WR, -16.5%  ← Fix

V4 Changes:
  1. Power Trend stop: 1.0→0.5 ATR (V2 was 0.3, too tight; V3 was 1.0, too wide)
  2. Swing Failure: add above_200 requirement, tighten stop to 0.7 ATR
  3. Remove: Golden Cross, Overbought, Volume Climax, Oversold at Support (0 trades)
  4. Add trailing stop: move to breakeven when price goes 50% towards target
  5. VAL Bounce stop: 2.0→1.5 ATR
"""
import sys, os, math, logging
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
logging.basicConfig(level=logging.WARNING)
import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
from scanner import (
    _ema, _sma, _rsi, _macd, _atr,
    _find_support_resistance, _detect_divergence,
    _volume_profile_poc, _volume_profile_value_area, _bollinger_bands,
)


def download_test_data(symbols, years=3):
    print(f"Downloading {years}y data for {len(symbols)} stocks...")
    data = yf.download(symbols, period=f"{years}y", interval="1d",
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
            if len(cs) < 300: continue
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


def generate_signals_v4(c, h, lo, v, idx):
    """V4 signal engine — 5 strategies, trailing stop, optimized parameters."""
    if idx < 200:
        return []

    cl = c[:idx+1]; hi = h[:idx+1]; lw = lo[:idx+1]; vl = v[:idx+1]
    n = len(cl); current = cl[-1]
    if current <= 0:
        return []

    # ── Indicators ──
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
    poc = _volume_profile_poc(cl[-60:], vl[-60:])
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

    nearest_support = None
    for s_price, s_strength, s_idx in supports:
        if s_price < current * 0.995:
            if nearest_support is None or s_price > nearest_support[0]:
                nearest_support = (s_price, s_strength)

    recent_high = max(hi[-20:]) if len(hi) >= 20 else max(hi)
    recent_low = min(lw[-20:]) if len(lw) >= 20 else min(lw)
    five_day_low = min(lw[-5:]) if n >= 5 else lw[-1]
    five_day_high = max(hi[-5:]) if n >= 5 else hi[-1]
    prev_low = min(lw[-10:-5]) if n >= 10 else five_day_low
    prev_high = max(hi[-10:-5]) if n >= 10 else five_day_high

    # Bollinger squeeze detection
    bb_width = (bb_u - bb_l) / bb_m * 100 if bb_m > 0 else 5
    bb_widths = []
    for i in range(max(0, len(cl)-20), len(cl)):
        if bb_upper[i] is not None and bb_lower[i] is not None and bb_mid[i] is not None and bb_mid[i] > 0:
            bb_widths.append((bb_upper[i] - bb_lower[i]) / bb_mid[i] * 100)
    avg_bb_width = sum(bb_widths) / len(bb_widths) if bb_widths else bb_width
    is_squeeze = bb_width < avg_bb_width * 0.7

    def _check_rr(entry, target, stop, direction="BUY", min_rr=1.8):
        if direction == "BUY":
            risk = entry - stop; reward = target - entry
        else:
            risk = stop - entry; reward = entry - target
        return risk > 0 and reward > 0 and reward / risk >= min_rr

    signals = []

    # ═══════════════════════════════════════════════════════════
    # BUY #1: RSI Mean Reversion at BB Low  (STAR: 47.2% WR, +110%)
    # KEEP EXACTLY AS V3 — it's the top performer
    # ═══════════════════════════════════════════════════════════
    if current <= bb_l * 1.01 and rsi_now < 35 and above_200:
        target = bb_m
        stop = bb_l - atr_now * 2.0
        if _check_rr(current, target, stop, "BUY", 1.8):
            score = 80
            if divergence == "bullish": score += 8
            if vol_ratio >= 1.5: score += 4
            if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3:
                score += 5
            signals.append({"type": "BUY", "score": min(95, score), "entry": current,
                "target": target, "stop": stop,
                "title": "RSI Mean Reversion at BB Low", "timeframe": "1-3 weeks",
                "trailing": True})

    # ═══════════════════════════════════════════════════════════
    # BUY #2: VP Value Area Low Bounce  (Solid: 35.5% WR, +38%)
    # Tighten stop from 2.0→1.5 ATR to reduce loss magnitude
    # ═══════════════════════════════════════════════════════════
    if vp_60 and above_200:
        val, vp_poc, vah = vp_60
        if current <= val * 1.02 and rsi_now < 45:
            target = vah
            stop = val - atr_now * 1.5  # V3 was 2.0, tighten to 1.5
            if _check_rr(current, target, stop, "BUY", 1.8):
                score = 78
                if vol_ratio >= 1.3: score += 5
                if divergence == "bullish": score += 8
                if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3:
                    score += 5
                if rsi_now < 35: score += 3
                signals.append({"type": "BUY", "score": min(95, score), "entry": current,
                    "target": target, "stop": stop,
                    "title": "VP Value Area Low Bounce", "timeframe": "2-4 weeks",
                    "trailing": True})

    # ═══════════════════════════════════════════════════════════
    # BUY #3: Power Trend 21 EMA Pullback  (Was +87% in V2, +4% in V3)
    # Stop 1.0 ATR was too wide. Go to 0.5 ATR (between V2=0.3 and V3=1.0)
    # ═══════════════════════════════════════════════════════════
    if (ema_bullish and above_200 and
        35 <= rsi_now <= 60 and
        abs(current - e21) / current * 100 <= 2.0 and
        current >= e21 * 0.985 and
        min(lw[-2:]) <= e21 * 1.01):
        ema_dist = e21 - e50
        target = recent_high + ema_dist * 0.5 if ema_dist > 0 else recent_high
        target = max(target, recent_high * 1.02)
        stop = e50 - atr_now * 0.5  # V3 was 1.0, tighten to 0.5
        if _check_rr(current, target, stop, "BUY", 1.8):
            score = 82
            if macd_now > 0: score += 3
            if vol_ratio < 1.2: score += 2
            if rsi_now < 45: score += 3
            signals.append({"type": "BUY", "score": min(95, score), "entry": current,
                "target": target, "stop": stop,
                "title": "Power Trend 21 EMA Pullback", "timeframe": "2-4 weeks",
                "trailing": True})

    # ═══════════════════════════════════════════════════════════
    # BUY #4: BB Squeeze Breakout  (Decent: 38.7% WR, +8.6%)
    # Keep as V3 — it works
    # ═══════════════════════════════════════════════════════════
    if (is_squeeze and current > bb_u and vol_ratio >= 1.3 and above_200 and
        rsi_now >= 50 and rsi_now <= 75):
        band_width_price = bb_u - bb_l
        target = current + band_width_price * 1.5
        stop = bb_m - atr_now * 0.5
        if _check_rr(current, target, stop, "BUY", 1.8):
            score = 84
            if ema_bullish: score += 5
            if vol_ratio >= 2.0: score += 4
            if macd_now > 0 and macd_now > macd_prev: score += 3
            signals.append({"type": "BUY", "score": min(95, score), "entry": current,
                "target": target, "stop": stop,
                "title": "BB Squeeze Breakout", "timeframe": "2-4 weeks",
                "trailing": False})

    # ═══════════════════════════════════════════════════════════
    # BUY #5: Swing Failure False Breakdown  (40.4% WR but -16.5%)
    # Problem: too many low-quality trades. Tighten conditions:
    #   - Require above_200 (uptrend context)
    #   - Tighten stop to 0.7 ATR
    #   - More convincing reversal: close > prev_low * 1.005
    # ═══════════════════════════════════════════════════════════
    if (n >= 10 and above_200 and  # added above_200
        five_day_low < prev_low * 0.998 and
        current > prev_low * 1.005 and  # stronger reclaim (was just > prev_low)
        cl[-1] > cl[-2] and
        rsi_now < 50 and rsi_now > rsi_prev):
        target = recent_high
        stop = five_day_low - atr_now * 0.7  # tighter: V3 was 1.0
        if _check_rr(current, target, stop, "BUY", 1.8):
            score = 85
            if vol_ratio >= 1.3: score += 4
            if nearest_support and abs(five_day_low - nearest_support[0]) / current * 100 < 3:
                score += 5
            if divergence == "bullish": score += 5
            signals.append({"type": "BUY", "score": min(95, score), "entry": current,
                "target": target, "stop": stop,
                "title": "Swing Failure Pattern", "timeframe": "2-4 weeks",
                "trailing": True})

    return signals


TF_DAYS = {
    "1-5 days": 5, "3-10 days": 10, "1-2 weeks": 10,
    "1-3 weeks": 15, "2-4 weeks": 20, "1-4 weeks": 20,
    "2-6 weeks": 30, "3-6 weeks": 30,
}


def simulate_trade_v4(trade, closes, highs, lows, entry_idx):
    """Simulate trade with optional TRAILING STOP (move to breakeven at 50% to target)."""
    entry = trade["entry"]
    target = trade["target"]
    stop = trade["stop"]
    is_buy = trade["type"] == "BUY"
    max_hold = TF_DAYS.get(trade.get("timeframe", "2-4 weeks"), 20)
    trailing = trade.get("trailing", False)
    n = len(closes)

    if is_buy:
        if target <= entry or stop >= entry: return None
    else:
        if target >= entry or stop <= entry: return None

    # Trailing stop: when price reaches 50% of the way to target, move stop to breakeven
    breakeven_trigger = entry + (target - entry) * 0.5 if is_buy else entry - (entry - target) * 0.5
    current_stop = stop
    trailed = False

    exit_price = None
    exit_reason = None

    for i in range(entry_idx + 1, min(entry_idx + max_hold + 1, n)):
        if is_buy:
            # Check trailing stop trigger FIRST (on close of previous bar or high)
            if trailing and not trailed and highs[i] >= breakeven_trigger:
                current_stop = entry * 1.001  # move stop to breakeven + tiny buffer
                trailed = True
            # Check stop
            if lows[i] <= current_stop:
                exit_price = current_stop; exit_reason = "stop"; break
            # Check target
            if highs[i] >= target:
                exit_price = target; exit_reason = "target"; break
        else:
            if trailing and not trailed and lows[i] <= breakeven_trigger:
                current_stop = entry * 0.999
                trailed = True
            if highs[i] >= current_stop:
                exit_price = current_stop; exit_reason = "stop"; break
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
        "trailed": trailed,
    }


def run_test(stock_data, warmup=252):
    all_trades = []
    for sym_i, (sym, sd) in enumerate(stock_data.items()):
        c = sd["closes"]; h = sd["highs"]; lo = sd["lows"]; v = sd["volumes"]
        n = len(c)
        if n <= warmup + 20: continue
        last_sig = {}
        for bar_idx in range(warmup, n - 5):
            signals = generate_signals_v4(c, h, lo, v, bar_idx)
            for sig in signals:
                key = f"{sig['type']}_{sig['title']}"
                if key in last_sig and bar_idx - last_sig[key] < 10: continue
                result = simulate_trade_v4(sig, c, h, lo, bar_idx)
                if result is None: continue
                last_sig[key] = bar_idx
                result["symbol"] = sym
                all_trades.append(result)
        if (sym_i + 1) % 10 == 0:
            print(f"  {sym_i + 1}/{len(stock_data)} stocks... ({len(all_trades)} trades)")
    return all_trades


def analyze(trades):
    by_strat = {}
    for t in trades:
        key = t["title"]
        if key not in by_strat: by_strat[key] = []
        by_strat[key].append(t)

    print(f"\n{'='*90}")
    print(f"TOTAL: {len(trades)} trades")
    if trades:
        wins = [t for t in trades if t["is_win"]]
        print(f"Overall Win Rate: {len(wins)/len(trades)*100:.1f}%")
        avg = sum(t['pnl_pct'] for t in trades) / len(trades)
        print(f"Avg P&L: {avg:.2f}%")
        tot = sum(t['pnl_pct'] for t in trades)
        print(f"Total P&L: {tot:+.1f}%")
        targets = sum(1 for t in trades if t['exit_reason'] == 'target')
        stops = sum(1 for t in trades if t['exit_reason'] == 'stop')
        expiry = sum(1 for t in trades if t['exit_reason'] == 'expiry')
        trailed = sum(1 for t in trades if t.get('trailed', False))
        print(f"Exits: {targets} target ({targets/len(trades)*100:.0f}%), "
              f"{stops} stop ({stops/len(trades)*100:.0f}%), "
              f"{expiry} expiry ({expiry/len(trades)*100:.0f}%)")
        print(f"Trailing stop activated: {trailed}/{len(trades)} ({trailed/len(trades)*100:.1f}%)")

        # Simulated equity
        balance = 100000; peak = balance; max_dd = 0
        for t in sorted(trades, key=lambda x: x.get("symbol", "")):
            risk_amt = balance * 0.02
            rp = t["risk_pct"]
            pos = risk_amt / (rp / 100) if rp > 0 else balance * 0.05
            pos = min(pos, balance * 0.25)
            balance += pos * (t["pnl_pct"] / 100)
            if balance > peak: peak = balance
            dd = (peak - balance) / peak * 100
            max_dd = max(max_dd, dd)
        print(f"\nEquity: $100K → ${balance:,.0f} ({(balance-100000)/1000:.1f}% return)")
        print(f"Max Drawdown: {max_dd:.1f}%")

    print(f"\n{'Strategy':<35} {'Trades':>7} {'Wins':>5} {'WR':>6} {'AvgPnL':>8} "
          f"{'TotPnL':>9} {'Tgt%':>6} {'Stp%':>6} {'Exp%':>6} {'Trail%':>7}")
    print(f"{'-'*35} {'-'*7} {'-'*5} {'-'*6} {'-'*8} {'-'*9} {'-'*6} {'-'*6} {'-'*6} {'-'*7}")

    for strat, strades in sorted(by_strat.items(),
                                   key=lambda x: sum(t['pnl_pct'] for t in x[1]), reverse=True):
        total = len(strades)
        wins = sum(1 for t in strades if t['is_win'])
        wr = wins / total * 100 if total else 0
        avg_pnl = sum(t['pnl_pct'] for t in strades) / total if total else 0
        tot_pnl = sum(t['pnl_pct'] for t in strades)
        tgt = sum(1 for t in strades if t['exit_reason'] == 'target') / total * 100
        stp = sum(1 for t in strades if t['exit_reason'] == 'stop') / total * 100
        exp = sum(1 for t in strades if t['exit_reason'] == 'expiry') / total * 100
        trail = sum(1 for t in strades if t.get('trailed', False)) / total * 100
        print(f"{strat:<35} {total:>7} {wins:>5} {wr:>5.1f}% {avg_pnl:>+7.2f}% "
              f"{tot_pnl:>+8.1f}% {tgt:>5.1f}% {stp:>5.1f}% {exp:>5.1f}% {trail:>6.1f}%")


if __name__ == "__main__":
    test_symbols = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "ORCL", "CRM",
        "JPM", "BAC", "GS", "MS", "WFC", "BRK-B", "V", "MA", "AXP", "C",
        "UNH", "JNJ", "PFE", "ABBV", "LLY", "MRK", "TMO", "ABT",
        "WMT", "COST", "HD", "MCD", "NKE", "SBUX", "TGT", "PG",
        "XOM", "CVX", "OXY", "BA", "CAT", "GE", "UPS", "RTX",
        "DIS", "NFLX", "AMD", "INTC", "QCOM", "PYPL",
    ]
    stock_data = download_test_data(test_symbols, years=3)
    trades = run_test(stock_data)
    analyze(trades)
