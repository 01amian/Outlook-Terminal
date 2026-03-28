#!/usr/bin/env python3
"""
IntraDay Parameter Optimization Sweep.
Tests combinations of entry zone, stop distance, target, filters.
Writes best results to a file.
"""
import sys
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")

import yfinance as yf
import math
import itertools
from collections import defaultdict

from scanner import (
    _ema, _sma, _rsi, _macd, _atr,
    _find_support_resistance, _detect_divergence,
    _volume_profile_poc, _volume_profile_value_area, _bollinger_bands,
    _fetch_sp500, _fetch_nasdaq100, _safe_float,
)

OUTPUT = "/Users/ahmedmian/Desktop/outlookStocks/results/intraday_optimize_results.txt"

lines = []
def p(s=""):
    lines.append(s)
    print(s)

# ════════════════════════════════════════════════════════════════
# PARAMETER GRID
# ════════════════════════════════════════════════════════════════
PARAMS = {
    "entry_zone_pct": [0.10, 0.15, 0.20, 0.25],      # % of VA range from bottom
    "stop_atr_mult":  [0.5, 1.0, 1.5, 2.0],           # ATR multiplier below VAL
    "target_pct":     [0.50, 0.70, 1.00],              # Fraction of distance to POC
    "min_rr":         [1.0, 1.5, 2.0],                 # Min risk:reward
    "require_fib":    [True, False],                    # Require fib confluence
    "min_vol_ratio":  [0.8, 1.0, 1.3],                 # Min volume ratio
    "rsi_max":        [40, 50],                         # RSI threshold
    "min_score":      [3, 4, 5],                        # Min signal score
    "strong_close":   [0.4, 0.5, 0.6],                 # Min close position in day range
    "max_hold":       [10, 15, 20],                     # Max hold days
}

# ════════════════════════════════════════════════════════════════
# DATA FETCH (1 year + warmup, 100 S&P500 stocks)
# ════════════════════════════════════════════════════════════════
p("Fetching stock lists...")
sp500 = _fetch_sp500()
ticker_info = {t["symbol"]: t for t in sp500}
all_syms = sorted(ticker_info.keys())
step = max(1, len(all_syms) // 100)
sample_syms = all_syms[::step][:100]

p(f"Downloading data for {len(sample_syms)} stocks...")
data = yf.download(sample_syms, period="2y", interval="1d", auto_adjust=True, threads=True, progress=False)

import pandas as pd
multi = isinstance(data.columns, pd.MultiIndex)

def _col(metric, sym):
    if multi:
        try:
            return data[metric][sym].dropna()
        except KeyError:
            return pd.Series(dtype=float)
    return data[metric].dropna()

p("Processing price data...")
stock_data = {}
for sym in sample_syms:
    try:
        closes_s = _col("Close", sym)
        if len(closes_s) < 260:
            continue
        stock_data[sym] = {
            "closes": [float(x) for x in closes_s.values],
            "highs": [float(x) for x in _col("High", sym).values],
            "lows": [float(x) for x in _col("Low", sym).values],
            "volumes": [float(x) for x in _col("Volume", sym).values],
            "opens": [float(x) for x in _col("Open", sym).values],
            "dates": [d.strftime("%Y-%m-%d") for d in closes_s.index],
        }
    except Exception:
        continue

p(f"Loaded {len(stock_data)} stocks")

# ════════════════════════════════════════════════════════════════
# PRE-COMPUTE SIGNALS AT EACH BAR (expensive only once)
# ════════════════════════════════════════════════════════════════
p("Pre-computing signals at every bar...")

# For each stock, at each bar, compute the raw signal data
# Store all possible signal candidates with their features
all_candidates = []
warmup = 252

for si, (sym, sd) in enumerate(stock_data.items()):
    c = sd["closes"]
    h = sd["highs"]
    lo = sd["lows"]
    v = sd["volumes"]
    dates = sd["dates"]
    n = len(c)
    
    if n <= warmup + 20:
        continue
    
    last_sig_idx = -100  # throttle: 1 signal per 10 bars per stock
    
    for idx in range(warmup, n - 5):
        if idx - last_sig_idx < 10:
            continue
        
        current = c[idx]
        if current <= 0:
            continue
        
        nn = idx + 1  # slice length
        cc = c[:nn]
        hh = h[:nn]
        ll = lo[:nn]
        vv = v[:nn]
        
        if nn < 130:
            continue
        
        # RSI
        rsi_vals = _rsi(cc, 14)
        rsi_now = rsi_vals[-1] if rsi_vals[-1] is not None else 50
        
        # ATR
        atr_vals = _atr(hh, ll, cc, 14)
        atr_now = atr_vals[-1] if atr_vals and atr_vals[-1] else 0
        if atr_now <= 0:
            continue
        
        # Volume ratio
        vol_avg = sum(vv[-20:]) / 20 if len(vv) >= 20 else 1
        vol_ratio = vv[-1] / vol_avg if vol_avg > 0 else 0
        
        # VP
        vp_3m = _volume_profile_value_area(cc[-63:], vv[-63:])
        vp_6m = _volume_profile_value_area(cc[-126:], vv[-126:]) if nn >= 126 else None
        vp_pri = vp_6m or vp_3m
        
        if not vp_pri:
            continue
        
        val_b, poc_b, vah_b = vp_pri
        va_rng = vah_b - val_b
        if va_rng <= 0:
            continue
        
        # Where in VA is the entry? (normalized 0=VAL, 1=VAH)
        entry_pos = (current - val_b) / va_rng if va_rng > 0 else 999
        
        # Must be near bottom of VA
        if entry_pos > 0.30 or entry_pos < -0.01:
            continue
        
        # Green candle
        if cc[-1] <= cc[-2]:
            continue
        
        # Day range and strong close
        dr = hh[-1] - ll[-1]
        close_pos = (current - ll[-1]) / dr if dr > 0 else 0
        
        # Fib check
        fib_hit = False
        if nn >= 60:
            sw_h = max(hh[-60:])
            sw_l = min(ll[-60:])
            sw_d = sw_h - sw_l
            if sw_d > 0:
                for fl in [0.618, 0.5, 0.382]:
                    fp = sw_h - fl * sw_d
                    if abs(current - fp) / fp * 100 <= 1.5:
                        fib_hit = True
                        break
        
        # OB check
        ob_hit = False
        for jj in range(max(1, nn - 100), nn - 3):
            if cc[jj] < cc[jj - 1]:
                ob_mv = (max(hh[jj+1:jj+4]) - cc[jj]) / cc[jj] * 100
                if ob_mv >= 2.0 and ll[jj] * 0.99 <= current <= hh[jj] * 1.01:
                    ob_hit = True
                    break
        
        # FVG check
        fvg_hit = False
        for jj in range(max(1, nn - 80), nn - 1):
            if ll[jj+1] > hh[jj-1]:
                fvg_g = (ll[jj+1] - hh[jj-1]) / hh[jj-1] * 100
                if fvg_g >= 0.2 and hh[jj-1] * 0.995 <= current <= ll[jj+1] * 1.005:
                    fvg_hit = True
                    break
        
        # Historical support
        supports, resistances = _find_support_resistance(hh, ll, cc)
        nearest_sup = None
        for lvl in supports:
            if lvl[0] <= current and (nearest_sup is None or lvl[0] > nearest_sup[0]):
                nearest_sup = lvl
        hist_hit = nearest_sup is not None and abs(current - nearest_sup[0]) / current * 100 < 2.0
        
        # Divergence
        macd_line, signal_line, macd_hist = _macd(cc)
        divergence = _detect_divergence(cc, rsi_vals)
        
        # VP overlap score
        vp_ov = 0
        if vp_3m:
            v3v, v3p, v3h = vp_3m
            if v3v * 0.99 <= current <= v3v + (v3h - v3v) * 0.25:
                vp_ov += 1
        if vp_6m:
            v6v, v6p, v6h = vp_6m
            if v6v * 0.99 <= current <= v6v + (v6h - v6v) * 0.25:
                vp_ov += 1
        
        # Score components
        score = 0
        if vp_ov >= 1: score += 1
        if fib_hit: score += 2
        if ob_hit: score += 1
        if fvg_hit: score += 1
        if hist_hit: score += 1
        if rsi_now < 35: score += 1
        if vol_ratio >= 1.3: score += 1
        if divergence == "bullish": score += 2
        
        # Store forward price data for simulation
        future_highs = hh[idx+1:min(idx+21, n)]
        future_lows = ll[idx+1:min(idx+21, n)]
        future_closes = cc[idx+1:min(idx+21, n)]
        
        # Recent swing low for alternative stop
        swing_low = min(ll[max(0, idx-10):idx+1])
        
        candidate = {
            "sym": sym,
            "date": dates[idx],
            "entry": current,
            "val": val_b,
            "poc": poc_b,
            "vah": vah_b,
            "atr": atr_now,
            "rsi": rsi_now,
            "vol_ratio": vol_ratio,
            "entry_pos": entry_pos,  # position in VA (0=VAL, 1=VAH)
            "close_pos": close_pos,  # position in day range
            "fib": fib_hit,
            "ob": ob_hit,
            "fvg": fvg_hit,
            "hist": hist_hit,
            "divergence": divergence == "bullish",
            "vp_ov": vp_ov,
            "score": score,
            "swing_low": swing_low,
            "future_highs": future_highs,
            "future_lows": future_lows,
            "future_closes": future_closes,
        }
        
        all_candidates.append(candidate)
        last_sig_idx = idx
    
    if (si + 1) % 10 == 0:
        p(f"  {si+1}/{len(stock_data)} stocks scanned, {len(all_candidates)} candidates")

p(f"\nTotal candidates: {len(all_candidates)}")

# ════════════════════════════════════════════════════════════════
# SIMULATE TRADES FOR EACH PARAMETER COMBO
# ════════════════════════════════════════════════════════════════

def simulate(cand, entry_zone_pct, stop_atr_mult, target_pct, min_rr,
             require_fib, min_vol_ratio, rsi_max, min_score, strong_close, max_hold):
    """Return (pnl_pct, is_win, hold_days, exit_reason) or None if filtered out."""
    # Filters
    if cand["entry_pos"] > entry_zone_pct:
        return None
    if cand["close_pos"] < strong_close:
        return None
    if cand["rsi"] >= rsi_max:
        return None
    if cand["vol_ratio"] < min_vol_ratio:
        return None
    if require_fib and not cand["fib"]:
        return None
    if cand["score"] < min_score:
        return None
    
    entry = cand["entry"]
    stop = cand["val"] - stop_atr_mult * cand["atr"]
    target = entry + (cand["poc"] - entry) * target_pct
    
    risk = entry - stop
    reward = target - entry
    if risk <= 0 or reward <= 0:
        return None
    if reward / risk < min_rr:
        return None
    
    # Simulate forward
    fh = cand["future_highs"]
    fl = cand["future_lows"]
    fc = cand["future_closes"]
    
    for d in range(min(max_hold, len(fh))):
        # Check stop first
        if fl[d] <= stop:
            pnl = (stop - entry) / entry * 100
            return (pnl, False, d + 1, "stop")
        # Check target
        if fh[d] >= target:
            pnl = (target - entry) / entry * 100
            return (pnl, True, d + 1, "target")
    
    # Expiry
    if len(fc) > 0:
        exit_p = fc[min(max_hold - 1, len(fc) - 1)]
        pnl = (exit_p - entry) / entry * 100
        return (pnl, pnl > 0, min(max_hold, len(fc)), "expiry")
    
    return None


p("\n" + "=" * 70)
p("FULL OPTIMIZATION SWEEP")
p("=" * 70)

# Full sweep over ALL parameter combos
all_results = []
combo_count = 0

entry_zones = [0.10, 0.15, 0.20, 0.25]
stop_mults = [0.5, 1.0, 1.5, 2.0]
target_pcts = [0.50, 0.70, 1.00]
min_rrs = [1.0, 1.5, 2.0]
fibs = [True, False]
vol_ratios = [0.8, 1.0, 1.3]
rsi_maxes = [40, 50]
min_scores = [2, 3, 4, 5]
strong_closes = [0.4, 0.5, 0.6]
max_holds = [10, 15, 20]

# Total: 4*4*3*3*2*3*2*4*3*3 = 62,208 combos — need to be smart
# Pre-filter candidates once per (entry_zone, fib, vol, rsi, score, sc) combo
# then iterate stop/target/rr/hold on the filtered set

for ez in entry_zones:
    for fib in fibs:
        for mvr in vol_ratios:
            for rmax in rsi_maxes:
                for msc in min_scores:
                    for sc in strong_closes:
                        # Pre-filter candidates
                        filtered_cands = []
                        for cand in all_candidates:
                            if cand["entry_pos"] > ez: continue
                            if cand["close_pos"] < sc: continue
                            if cand["rsi"] >= rmax: continue
                            if cand["vol_ratio"] < mvr: continue
                            if fib and not cand["fib"]: continue
                            if cand["score"] < msc: continue
                            filtered_cands.append(cand)
                        
                        if len(filtered_cands) < 5:
                            continue
                        
                        for sa in stop_mults:
                            for tp in target_pcts:
                                for mr in min_rrs:
                                    for mh in max_holds:
                                        combo_count += 1
                                        results = []
                                        for cand in filtered_cands:
                                            entry = cand["entry"]
                                            stop = cand["val"] - sa * cand["atr"]
                                            target = entry + (cand["poc"] - entry) * tp
                                            risk = entry - stop
                                            reward = target - entry
                                            if risk <= 0 or reward <= 0: continue
                                            if reward / risk < mr: continue
                                            
                                            fh = cand["future_highs"]
                                            fl = cand["future_lows"]
                                            fc = cand["future_closes"]
                                            
                                            exit_found = False
                                            for d in range(min(mh, len(fh))):
                                                if fl[d] <= stop:
                                                    pnl = (stop - entry) / entry * 100
                                                    results.append((pnl, False, d+1))
                                                    exit_found = True
                                                    break
                                                if fh[d] >= target:
                                                    pnl = (target - entry) / entry * 100
                                                    results.append((pnl, True, d+1))
                                                    exit_found = True
                                                    break
                                            if not exit_found and len(fc) > 0:
                                                exit_p = fc[min(mh-1, len(fc)-1)]
                                                pnl = (exit_p - entry) / entry * 100
                                                results.append((pnl, pnl > 0, min(mh, len(fc))))
                                        
                                        if len(results) < 5:
                                            continue
                                        
                                        n = len(results)
                                        wins = sum(1 for r in results if r[1])
                                        wr = wins / n * 100
                                        gw = sum(r[0] for r in results if r[1])
                                        gl = abs(sum(r[0] for r in results if not r[1]))
                                        pf = gw / gl if gl > 0 else 999
                                        avg = sum(r[0] for r in results) / n
                                        pareto = pf * (n ** 0.5)
                                        
                                        all_results.append({
                                            "ez": ez, "sa": sa, "tp": tp, "mr": mr,
                                            "fib": fib, "mvr": mvr, "rmax": rmax,
                                            "msc": msc, "sc": sc, "mh": mh,
                                            "n": n, "wr": wr, "pf": pf, "avg": avg,
                                            "total_pnl": sum(r[0] for r in results),
                                            "pareto": pareto,
                                        })
    
    p(f"  EZ={ez:.2f} done. {combo_count} combos tested, {len(all_results)} viable")

p(f"\nTotal combos tested: {combo_count}")
p(f"Viable combos (>=5 trades): {len(all_results)}")

# ── TOP BY PROFIT FACTOR (min 10 trades) ──
pf_results = [r for r in all_results if r["n"] >= 10]
pf_results.sort(key=lambda x: x["pf"], reverse=True)
p(f"\n{'=' * 120}")
p(f"TOP 30 BY PROFIT FACTOR (min 10 trades):")
p(f"{'EZ':>5} {'Stop':>5} {'Tgt':>5} {'RR':>5} {'Fib':>4} {'Vol':>5} {'RSI':>4} {'Scr':>4} {'SC':>4} {'Hold':>5}"
  f" {'Trades':>7} {'WR%':>7} {'PF':>7} {'AvgPnL':>8} {'TotalPnL':>10}")
for r in pf_results[:30]:
    p(f"{r['ez']:>5.2f} {r['sa']:>5.1f} {r['tp']:>5.2f} {r['mr']:>5.1f}"
      f" {'Y' if r['fib'] else 'N':>4} {r['mvr']:>5.1f} {r['rmax']:>4} {r['msc']:>4} {r['sc']:>4.1f} {r['mh']:>5}"
      f" {r['n']:>7} {r['wr']:>7.1f} {r['pf']:>7.2f} {r['avg']:>8.2f} {r['total_pnl']:>10.1f}")

# ── TOP BY PARETO (PF * sqrt(trades)) ──
all_results.sort(key=lambda x: x["pareto"], reverse=True)
p(f"\n{'=' * 120}")
p(f"TOP 30 BY PARETO SCORE (PF * sqrt(trades)):")
p(f"{'EZ':>5} {'Stop':>5} {'Tgt':>5} {'RR':>5} {'Fib':>4} {'Vol':>5} {'RSI':>4} {'Scr':>4} {'SC':>4} {'Hold':>5}"
  f" {'Trades':>7} {'WR%':>7} {'PF':>7} {'AvgPnL':>8} {'Pareto':>8}")
for r in all_results[:30]:
    p(f"{r['ez']:>5.2f} {r['sa']:>5.1f} {r['tp']:>5.2f} {r['mr']:>5.1f}"
      f" {'Y' if r['fib'] else 'N':>4} {r['mvr']:>5.1f} {r['rmax']:>4} {r['msc']:>4} {r['sc']:>4.1f} {r['mh']:>5}"
      f" {r['n']:>7} {r['wr']:>7.1f} {r['pf']:>7.2f} {r['avg']:>8.2f} {r['pareto']:>8.1f}")

# ── TOP BY WIN RATE (min 15 trades) ──
wr_results = [r for r in all_results if r["n"] >= 15]
wr_results.sort(key=lambda x: x["wr"], reverse=True)
p(f"\n{'=' * 120}")
p(f"TOP 30 BY WIN RATE (min 15 trades):")
p(f"{'EZ':>5} {'Stop':>5} {'Tgt':>5} {'RR':>5} {'Fib':>4} {'Vol':>5} {'RSI':>4} {'Scr':>4} {'SC':>4} {'Hold':>5}"
  f" {'Trades':>7} {'WR%':>7} {'PF':>7} {'AvgPnL':>8} {'TotalPnL':>10}")
for r in wr_results[:30]:
    p(f"{r['ez']:>5.2f} {r['sa']:>5.1f} {r['tp']:>5.2f} {r['mr']:>5.1f}"
      f" {'Y' if r['fib'] else 'N':>4} {r['mvr']:>5.1f} {r['rmax']:>4} {r['msc']:>4} {r['sc']:>4.1f} {r['mh']:>5}"
      f" {r['n']:>7} {r['wr']:>7.1f} {r['pf']:>7.2f} {r['avg']:>8.2f} {r['total_pnl']:>10.1f}")

# ── TOP BY TOTAL RETURN (min 15 trades) ──
ret_results = [r for r in all_results if r["n"] >= 15]
ret_results.sort(key=lambda x: x["total_pnl"], reverse=True)
p(f"\n{'=' * 120}")
p(f"TOP 30 BY TOTAL RETURN (min 15 trades):")
p(f"{'EZ':>5} {'Stop':>5} {'Tgt':>5} {'RR':>5} {'Fib':>4} {'Vol':>5} {'RSI':>4} {'Scr':>4} {'SC':>4} {'Hold':>5}"
  f" {'Trades':>7} {'WR%':>7} {'PF':>7} {'AvgPnL':>8} {'TotalPnL':>10}")
for r in ret_results[:30]:
    p(f"{r['ez']:>5.2f} {r['sa']:>5.1f} {r['tp']:>5.2f} {r['mr']:>5.1f}"
      f" {'Y' if r['fib'] else 'N':>4} {r['mvr']:>5.1f} {r['rmax']:>4} {r['msc']:>4} {r['sc']:>4.1f} {r['mh']:>5}"
      f" {r['n']:>7} {r['wr']:>7.1f} {r['pf']:>7.2f} {r['avg']:>8.2f} {r['total_pnl']:>10.1f}")

# Write all results
with open(OUTPUT, "w") as f:
    f.write("\n".join(lines))
p(f"\nDone! Results written to {OUTPUT}")
