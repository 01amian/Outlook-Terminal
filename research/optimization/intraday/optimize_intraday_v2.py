#!/usr/bin/env python3
"""
IntraDay Optimization V2 — Correct approach.
Instead of pre-filtering candidates, collect ALL bars that pass the basic VP check,
then let the simulate function do all filtering.
"""
import sys
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")

import yfinance as yf
import math
from collections import defaultdict

from scanner import (
    _ema, _sma, _rsi, _atr,
    _find_support_resistance, _detect_divergence,
    _volume_profile_value_area, _macd,
    _fetch_sp500, _safe_float,
)

OUTPUT = "/Users/ahmedmian/Desktop/outlookStocks/results/intraday_opt_v2_results.txt"

lines = []
def p(s=""):
    lines.append(s)
    print(s)

# ════════════════════════════════════════════════════
# DATA FETCH
# ════════════════════════════════════════════════════
p("Fetching stock lists...")
sp500 = _fetch_sp500()
all_syms = sorted(t["symbol"] for t in sp500)
step = max(1, len(all_syms) // 100)
sample_syms = all_syms[::step][:100]

p(f"Downloading data for {len(sample_syms)} stocks...")
data = yf.download(sample_syms, period="2y", interval="1d", auto_adjust=True, threads=True, progress=False)

import pandas as pd
multi = isinstance(data.columns, pd.MultiIndex)

def _col(metric, sym):
    if multi:
        try: return data[metric][sym].dropna()
        except KeyError: return pd.Series(dtype=float)
    return data[metric].dropna()

stock_data = {}
for sym in sample_syms:
    try:
        closes_s = _col("Close", sym)
        if len(closes_s) < 260: continue
        stock_data[sym] = {
            "closes": [float(x) for x in closes_s.values],
            "highs": [float(x) for x in _col("High", sym).values],
            "lows": [float(x) for x in _col("Low", sym).values],
            "volumes": [float(x) for x in _col("Volume", sym).values],
        }
    except: continue

p(f"Loaded {len(stock_data)} stocks")

# ════════════════════════════════════════════════════
# PRE-COMPUTE: Collect ALL bar data with VP zone info
# No filtering here — just raw feature computation
# ════════════════════════════════════════════════════
p("Pre-computing bar features...")

all_bars = []
warmup = 252

for si, (sym, sd) in enumerate(stock_data.items()):
    c, h, lo, v = sd["closes"], sd["highs"], sd["lows"], sd["volumes"]
    n = len(c)
    
    if n <= warmup + 20:
        continue
    
    last_idx = -100
    
    for idx in range(warmup, n - 5):
        # Throttle: 1 signal per 5 bars per stock
        if idx - last_idx < 5:
            continue
        
        current = c[idx]
        if current <= 0 or idx + 1 < 130:
            continue
        
        nn = idx + 1
        cc, hh, ll, vv = c[:nn], h[:nn], lo[:nn], v[:nn]
        
        # VP (required for this strategy)
        vp_6m = _volume_profile_value_area(cc[-126:], vv[-126:]) if nn >= 126 else None
        vp_3m = _volume_profile_value_area(cc[-63:], vv[-63:])
        vp = vp_6m or vp_3m
        if not vp: continue
        
        val, poc, vah = vp
        va_rng = vah - val
        if va_rng <= 0: continue
        
        entry_pos = (current - val) / va_rng
        # Allow any position within or slightly below VA (up to 40%)
        if entry_pos > 0.40 or entry_pos < -0.02:
            continue
        
        # Basic computations
        rsi_vals = _rsi(cc, 14)
        rsi_now = rsi_vals[-1] if rsi_vals[-1] is not None else 50
        
        atr_vals = _atr(hh, ll, cc, 14)
        atr_now = atr_vals[-1] if atr_vals and atr_vals[-1] else 0
        if atr_now <= 0: continue
        
        vol_avg = sum(vv[-20:]) / 20 if len(vv) >= 20 else 1
        vol_ratio = vv[-1] / vol_avg if vol_avg > 0 else 0
        
        dr = hh[-1] - ll[-1]
        close_pos = (current - ll[-1]) / dr if dr > 0 else 0
        
        green = cc[-1] > cc[-2]
        
        # Fib
        fib = False
        if nn >= 60:
            sw_h, sw_l = max(hh[-60:]), min(ll[-60:])
            sw_d = sw_h - sw_l
            if sw_d > 0:
                for fl in [0.618, 0.5, 0.382]:
                    fp = sw_h - fl * sw_d
                    if abs(current - fp) / fp * 100 <= 1.5:
                        fib = True
                        break
        
        # OB
        ob = False
        for jj in range(max(1, nn - 100), nn - 3):
            if cc[jj] < cc[jj-1]:
                ob_mv = (max(hh[jj+1:jj+4]) - cc[jj]) / cc[jj] * 100
                if ob_mv >= 2.0 and ll[jj] * 0.99 <= current <= hh[jj] * 1.01:
                    ob = True
                    break
        
        # FVG
        fvg = False
        for jj in range(max(1, nn - 80), nn - 1):
            if ll[jj+1] > hh[jj-1]:
                fvg_g = (ll[jj+1] - hh[jj-1]) / hh[jj-1] * 100
                if fvg_g >= 0.2 and hh[jj-1] * 0.995 <= current <= ll[jj+1] * 1.005:
                    fvg = True
                    break
        
        # Historical support
        supports, _ = _find_support_resistance(hh, ll, cc)
        nearest_sup = None
        for lvl in supports:
            if lvl[0] <= current and (nearest_sup is None or lvl[0] > nearest_sup[0]):
                nearest_sup = lvl
        hist = nearest_sup is not None and abs(current - nearest_sup[0]) / current * 100 < 2.0
        
        # Divergence
        divergence = _detect_divergence(cc, rsi_vals) == "bullish"
        
        # VP overlap
        vp_ov = 0
        if vp_3m:
            v3v, v3p, v3h = vp_3m
            if v3v * 0.99 <= current <= v3v + (v3h - v3v) * 0.25: vp_ov += 1
        if vp_6m:
            v6v, v6p, v6h = vp_6m
            if v6v * 0.99 <= current <= v6v + (v6h - v6v) * 0.25: vp_ov += 1
        
        # Score
        score = 0
        if vp_ov >= 1: score += 1
        if fib: score += 2
        if ob: score += 1
        if fvg: score += 1
        if hist: score += 1
        if rsi_now < 35: score += 1
        if vol_ratio >= 1.3: score += 1
        if divergence: score += 2
        
        swing_low = min(ll[max(0, idx-10):idx+1])
        
        # Future price data for simulation
        future_h = hh[idx+1:min(idx+21, n)]
        future_l = ll[idx+1:min(idx+21, n)]
        future_c = cc[idx+1:min(idx+21, n)]
        
        all_bars.append({
            "entry": current, "val": val, "poc": poc, "vah": vah,
            "atr": atr_now, "rsi": rsi_now, "vol_ratio": vol_ratio,
            "entry_pos": entry_pos, "close_pos": close_pos,
            "green": green, "fib": fib, "ob": ob, "fvg": fvg,
            "hist": hist, "divergence": divergence, "vp_ov": vp_ov,
            "score": score, "swing_low": swing_low,
            "fh": future_h, "fl": future_l, "fc": future_c,
        })
        
        last_idx = idx
    
    if (si + 1) % 20 == 0:
        p(f"  {si+1}/{len(stock_data)} stocks, {len(all_bars)} bars")

p(f"\nTotal bars collected: {len(all_bars)}")

# Distribution
p("\nBAR FEATURE DISTRIBUTION:")
p(f"  green candle: {sum(1 for b in all_bars if b['green'])}")
p(f"  RSI < 50: {sum(1 for b in all_bars if b['rsi'] < 50)}")
p(f"  RSI < 40: {sum(1 for b in all_bars if b['rsi'] < 40)}")
p(f"  vol >= 0.8: {sum(1 for b in all_bars if b['vol_ratio'] >= 0.8)}")
p(f"  vol >= 1.0: {sum(1 for b in all_bars if b['vol_ratio'] >= 1.0)}")
p(f"  strong close >= 0.5: {sum(1 for b in all_bars if b['close_pos'] >= 0.5)}")
p(f"  strong close >= 0.4: {sum(1 for b in all_bars if b['close_pos'] >= 0.4)}")
p(f"  fib: {sum(1 for b in all_bars if b['fib'])}")
p(f"  OB: {sum(1 for b in all_bars if b['ob'])}")
p(f"  FVG: {sum(1 for b in all_bars if b['fvg'])}")
p(f"  hist: {sum(1 for b in all_bars if b['hist'])}")
p(f"  EP <= 0.10: {sum(1 for b in all_bars if b['entry_pos'] <= 0.10)}")
p(f"  EP <= 0.15: {sum(1 for b in all_bars if b['entry_pos'] <= 0.15)}")
p(f"  EP <= 0.20: {sum(1 for b in all_bars if b['entry_pos'] <= 0.20)}")
p(f"  EP <= 0.25: {sum(1 for b in all_bars if b['entry_pos'] <= 0.25)}")
p(f"  score >= 2: {sum(1 for b in all_bars if b['score'] >= 2)}")
p(f"  score >= 3: {sum(1 for b in all_bars if b['score'] >= 3)}")
p(f"  score >= 4: {sum(1 for b in all_bars if b['score'] >= 4)}")

# ════════════════════════════════════════════════════
# OPTIMIZATION: Systematic sweep
# ════════════════════════════════════════════════════
p("\n" + "=" * 70)
p("OPTIMIZATION")
p("=" * 70)

results_list = []
combo_count = 0

for ez in [0.10, 0.15, 0.20, 0.25, 0.30]:
    for sa in [0.5, 1.0, 1.5, 2.0]:
        for tp in [0.40, 0.60, 0.80, 1.00]:
            for mr in [1.0, 1.5]:
                for mh in [10, 15]:
                    for green_req in [True]:
                        for rmax in [40, 50]:
                            for mvr in [0.5, 0.8]:
                                for msc in [0, 1, 2, 3]:
                                    for sc in [0.0, 0.3, 0.5]:
                                        combo_count += 1
                                        trades = []
                                        
                                        for b in all_bars:
                                            if b["entry_pos"] > ez: continue
                                            if green_req and not b["green"]: continue
                                            if b["rsi"] >= rmax: continue
                                            if b["vol_ratio"] < mvr: continue
                                            if b["close_pos"] < sc: continue
                                            if b["score"] < msc: continue
                                            
                                            entry = b["entry"]
                                            stop = b["val"] - sa * b["atr"]
                                            target = entry + (b["poc"] - entry) * tp
                                            risk = entry - stop
                                            reward = target - entry
                                            if risk <= 0 or reward <= 0: continue
                                            if reward / risk < mr: continue
                                            
                                            # Simulate
                                            fh, fl, fc = b["fh"], b["fl"], b["fc"]
                                            pnl = None
                                            is_win = False
                                            for d in range(min(mh, len(fh))):
                                                if fl[d] <= stop:
                                                    pnl = (stop - entry) / entry * 100
                                                    break
                                                if fh[d] >= target:
                                                    pnl = (target - entry) / entry * 100
                                                    is_win = True
                                                    break
                                            if pnl is None and len(fc) > 0:
                                                exit_p = fc[min(mh-1, len(fc)-1)]
                                                pnl = (exit_p - entry) / entry * 100
                                                is_win = pnl > 0
                                            if pnl is None:
                                                continue
                                            
                                            trades.append((pnl, is_win))
                                        
                                        nt = len(trades)
                                        if nt < 5: continue
                                        
                                        wins = sum(1 for t in trades if t[1])
                                        wr = wins / nt * 100
                                        gw = sum(t[0] for t in trades if t[1])
                                        gl = abs(sum(t[0] for t in trades if not t[1]))
                                        pf = gw / gl if gl > 0 else 999
                                        avg = sum(t[0] for t in trades) / nt
                                        total_pnl = sum(t[0] for t in trades)
                                        
                                        results_list.append({
                                            "ez": ez, "sa": sa, "tp": tp, "mr": mr,
                                            "mh": mh, "green": green_req, "rmax": rmax,
                                            "mvr": mvr, "msc": msc, "sc": sc,
                                            "n": nt, "wr": wr, "pf": pf,
                                            "avg": avg, "total_pnl": total_pnl,
                                            "pareto": pf * (nt ** 0.5),
                                        })
    
    p(f"  EZ={ez:.2f} done. {combo_count} combos, {len(results_list)} viable")

p(f"\nTotal combos: {combo_count}")
p(f"Viable (>=5 trades): {len(results_list)}")

# ── TOP BY PROFIT FACTOR (min 10 trades, PF > 1.0) ──
def fmt(r):
    return (f"{r['ez']:>5.2f} {r['sa']:>5.1f} {r['tp']:>5.2f} {r['mr']:>5.1f}"
            f" {r['mh']:>4} {'Y' if r['green'] else 'N':>2} {r['rmax']:>4}"
            f" {r['mvr']:>5.1f} {r['msc']:>4} {r['sc']:>4.1f}"
            f" {r['n']:>7} {r['wr']:>7.1f} {r['pf']:>7.2f}"
            f" {r['avg']:>8.2f} {r['total_pnl']:>10.1f}")

header = (f"{'EZ':>5} {'Stop':>5} {'Tgt':>5} {'RR':>5} {'MH':>4} {'G':>2} {'RSI':>4}"
          f" {'Vol':>5} {'Scr':>4} {'SC':>4}"
          f" {'Trades':>7} {'WR%':>7} {'PF':>7} {'AvgPnL':>8} {'TotalPnL':>10}")

# --- PF ranking ---
pf_top = [r for r in results_list if r["n"] >= 10 and r["pf"] > 1.0]
pf_top.sort(key=lambda x: x["pf"], reverse=True)
p(f"\n{'='*110}")
p(f"TOP 40 BY PROFIT FACTOR (min 10 trades, PF>1.0):")
p(header)
for r in pf_top[:40]:
    p(fmt(r))

# --- Win Rate ranking ---
wr_top = [r for r in results_list if r["n"] >= 15 and r["pf"] > 1.0]
wr_top.sort(key=lambda x: x["wr"], reverse=True)
p(f"\n{'='*110}")
p(f"TOP 40 BY WIN RATE (min 15 trades, PF>1.0):")
p(header)
for r in wr_top[:40]:
    p(fmt(r))

# --- Pareto ranking ---
pareto_top = [r for r in results_list if r["n"] >= 10]
pareto_top.sort(key=lambda x: x["pareto"], reverse=True)
p(f"\n{'='*110}")
p(f"TOP 40 BY PARETO (PF * sqrt(trades)):")
p(header)
for r in pareto_top[:40]:
    p(fmt(r))

# --- Total Return ranking ---
ret_top = [r for r in results_list if r["n"] >= 15]
ret_top.sort(key=lambda x: x["total_pnl"], reverse=True)
p(f"\n{'='*110}")
p(f"TOP 40 BY TOTAL RETURN (min 15 trades):")
p(header)
for r in ret_top[:40]:
    p(fmt(r))

# --- GOLDEN ZONE: PF > 1.5 AND WR > 40% AND trades >= 10 ---
golden = [r for r in results_list if r["pf"] > 1.5 and r["wr"] > 40 and r["n"] >= 10]
golden.sort(key=lambda x: x["pf"], reverse=True)
p(f"\n{'='*110}")
p(f"GOLDEN ZONE (PF>1.5, WR>40%, N>=10): {len(golden)} combos")
p(header)
for r in golden[:40]:
    p(fmt(r))

with open(OUTPUT, "w") as f:
    f.write("\n".join(lines))
p(f"\nDone! Written to {OUTPUT}")
