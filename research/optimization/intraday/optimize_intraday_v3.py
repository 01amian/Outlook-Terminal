#!/usr/bin/env python3
"""
IntraDay Optimization V3 — Fixed trade mechanics.
Key fixes:
1. Stop = max(swing_low - 0.5*ATR, entry - N*ATR) — below recent low, not VAL
2. Target = multiple options: POC, VAH, Fib extension, entry + N*ATR 
3. Proper RR filtering
"""
import sys
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")

import yfinance as yf
from collections import defaultdict

from scanner import (
    _rsi, _atr, _find_support_resistance, _detect_divergence,
    _volume_profile_value_area, _macd, _fetch_sp500,
)

OUTPUT = "/Users/ahmedmian/Desktop/outlookStocks/results/intraday_opt_v3_results.txt"

lines = []
def p(s=""):
    lines.append(s)
    print(s)

# ════════════════════════════════════════════════════
# DATA
# ════════════════════════════════════════════════════
p("Fetching stocks...")
sp500 = _fetch_sp500()
all_syms = sorted(t["symbol"] for t in sp500)
step = max(1, len(all_syms) // 100)
sample_syms = all_syms[::step][:100]

p(f"Downloading {len(sample_syms)} stocks...")
data = yf.download(sample_syms, period="2y", interval="1d", auto_adjust=True, threads=True, progress=False)

import pandas as pd
multi = isinstance(data.columns, pd.MultiIndex)

def _col(m, s):
    if multi:
        try: return data[m][s].dropna()
        except: return pd.Series(dtype=float)
    return data[m].dropna()

stock_data = {}
for sym in sample_syms:
    try:
        cs = _col("Close", sym)
        if len(cs) < 300: continue
        stock_data[sym] = {
            "c": [float(x) for x in cs.values],
            "h": [float(x) for x in _col("High", sym).values],
            "l": [float(x) for x in _col("Low", sym).values],
            "v": [float(x) for x in _col("Volume", sym).values],
        }
    except: continue

p(f"Loaded {len(stock_data)} stocks")

# ════════════════════════════════════════════════════
# COLLECT CANDIDATES
# ════════════════════════════════════════════════════
p("Collecting candidates...")
candidates = []
warmup = 252

for si, (sym, sd) in enumerate(stock_data.items()):
    c, h, lo, v = sd["c"], sd["h"], sd["l"], sd["v"]
    n = len(c)
    if n <= warmup + 20: continue
    
    last_idx = -20
    for idx in range(warmup, n - 5):
        if idx - last_idx < 5: continue
        
        current = c[idx]
        nn = idx + 1
        if nn < 130 or current <= 0: continue
        
        cc, hh, ll, vv = c[:nn], h[:nn], lo[:nn], v[:nn]
        
        # VP
        vp = _volume_profile_value_area(cc[-126:], vv[-126:]) if nn >= 126 else None
        vp3 = _volume_profile_value_area(cc[-63:], vv[-63:])
        vpri = vp or vp3
        if not vpri: continue
        
        val, poc, vah = vpri
        va_rng = vah - val
        if va_rng <= 0: continue
        
        # Entry position in VA
        ep = (current - val) / va_rng
        
        # Only consider entries in bottom half of VA or below VA
        if ep > 0.50: continue
        
        # RSI
        rsi_v = _rsi(cc, 14)
        rsi = rsi_v[-1] if rsi_v[-1] is not None else 50
        
        # ATR
        atr_v = _atr(hh, ll, cc, 14)
        atr = atr_v[-1] if atr_v and atr_v[-1] else 0
        if atr <= 0: continue
        
        # Volume
        vol_avg = sum(vv[-20:]) / 20 if len(vv) >= 20 else 1
        vol_r = vv[-1] / vol_avg if vol_avg > 0 else 0
        
        # Day range position (strong close)
        dr = hh[-1] - ll[-1]
        sc = (current - ll[-1]) / dr if dr > 0 else 0
        
        green = cc[-1] > cc[-2]
        
        # Fib
        fib = False
        if nn >= 60:
            sw_h, sw_l = max(hh[-60:]), min(ll[-60:])
            sw_d = sw_h - sw_l
            if sw_d > 0:
                for fl in [0.618, 0.5, 0.382]:
                    if abs(current - (sw_h - fl * sw_d)) / current * 100 <= 1.5:
                        fib = True
                        break
        
        # OB, FVG, hist
        ob = any(
            cc[j] < cc[j-1] and 
            (max(hh[j+1:j+4]) - cc[j]) / cc[j] * 100 >= 2.0 and
            ll[j] * 0.99 <= current <= hh[j] * 1.01
            for j in range(max(1, nn-100), nn-3)
        )
        
        fvg = False
        for j in range(max(1, nn-80), nn-1):
            if ll[j+1] > hh[j-1]:
                if (ll[j+1] - hh[j-1]) / hh[j-1] * 100 >= 0.2:
                    if hh[j-1] * 0.995 <= current <= ll[j+1] * 1.005:
                        fvg = True
                        break
        
        sups, _ = _find_support_resistance(hh, ll, cc)
        nearest_sup = max((s for s in sups if s[0] <= current), key=lambda s: s[0], default=None)
        hist = nearest_sup is not None and abs(current - nearest_sup[0]) / current * 100 < 2.0
        
        # Divergence
        div = _detect_divergence(cc, rsi_v) == "bullish"
        
        # VP overlap
        vp_ov = 0
        if vp3:
            v3v, _, v3h = vp3
            if v3v * 0.99 <= current <= v3v + (v3h - v3v) * 0.30: vp_ov += 1
        if vp:
            v6v, _, v6h = vp
            if v6v * 0.99 <= current <= v6v + (v6h - v6v) * 0.30: vp_ov += 1
        
        # Score
        score = 0
        if vp_ov >= 1: score += 1
        if fib: score += 2
        if ob: score += 1
        if fvg: score += 1
        if hist: score += 1
        if rsi < 35: score += 1
        if vol_r >= 1.3: score += 1
        if div: score += 2
        
        # Key levels for stop/target
        swing_low = min(ll[max(0, idx-10):idx+1])
        swing_low_20 = min(ll[max(0, idx-20):idx+1])
        
        # Future data
        fh = hh[idx+1:min(idx+21, n)]
        fl = ll[idx+1:min(idx+21, n)]
        fc = cc[idx+1:min(idx+21, n)]
        
        candidates.append({
            "sym": sym, "entry": current, "val": val, "poc": poc, "vah": vah,
            "atr": atr, "rsi": rsi, "vol_r": vol_r, "ep": ep, "sc": sc,
            "green": green, "fib": fib, "ob": ob, "fvg": fvg, "hist": hist,
            "div": div, "vp_ov": vp_ov, "score": score,
            "swing_low": swing_low, "swing_low_20": swing_low_20,
            "fh": fh, "fl": fl, "fc": fc,
        })
        last_idx = idx
    
    if (si + 1) % 20 == 0:
        p(f"  {si+1}/{len(stock_data)}: {len(candidates)} candidates")

p(f"\nTotal candidates: {len(candidates)}")

# Distribution
p(f"  green: {sum(1 for c in candidates if c['green'])}")
p(f"  RSI<50: {sum(1 for c in candidates if c['rsi']<50)}")
p(f"  fib: {sum(1 for c in candidates if c['fib'])}")
p(f"  ob: {sum(1 for c in candidates if c['ob'])}")
p(f"  EP<=0.20: {sum(1 for c in candidates if c['ep']<=0.20)}")
p(f"  EP<=0.30: {sum(1 for c in candidates if c['ep']<=0.30)}")
p(f"  EP<=0.50: {sum(1 for c in candidates if c['ep']<=0.50)}")
p(f"  score>=2: {sum(1 for c in candidates if c['score']>=2)}")
p(f"  score>=3: {sum(1 for c in candidates if c['score']>=3)}")

# ════════════════════════════════════════════════════
# OPTIMIZATION
# ════════════════════════════════════════════════════

p("\n" + "=" * 70)
p("OPTIMIZATION")
p("=" * 70)

all_results = []
combos = 0

# Stop types:
# "swing10" = swing_low(10) - mult*ATR
# "swing20" = swing_low(20) - mult*ATR  
# "entry_atr" = entry - mult*ATR
# "val_atr" = val - mult*ATR (original)

# Target types:
# "poc" = POC (or fraction)
# "vah" = VAH (or fraction of distance)
# "atr_mult" = entry + N*ATR

stop_types = ["swing10", "swing20", "entry_atr"]
stop_mults = [0.3, 0.5, 1.0]
target_types = ["poc", "vah", "atr_mult"]
target_mults = [0.6, 0.8, 1.0, 1.5]  # for poc/vah: fraction of distance; for atr: multiplier
entry_zones = [0.15, 0.25, 0.35, 0.50]
min_rrs = [1.0, 1.5, 2.0]
max_holds = [10, 15]
green_reqs = [True]
rsi_maxes = [50]
vol_mins = [0.5, 0.8]
score_mins = [0, 1, 2, 3]
sc_mins = [0.0, 0.4]

for ez in entry_zones:
    for green_req in green_reqs:
        for rmax in rsi_maxes:
            for vmin in vol_mins:
                for scmin in sc_mins:
                    for smin in score_mins:
                        # Pre-filter
                        filt = [c for c in candidates
                                if c["ep"] <= ez
                                and (not green_req or c["green"])
                                and c["rsi"] < rmax
                                and c["vol_r"] >= vmin
                                and c["sc"] >= scmin
                                and c["score"] >= smin]
                        
                        if len(filt) < 3:
                            continue
                        
                        for st in stop_types:
                            for sm in stop_mults:
                                for tt in target_types:
                                    for tm in target_mults:
                                        for mr in min_rrs:
                                            for mh in max_holds:
                                                combos += 1
                                                trades = []
                                                
                                                for c in filt:
                                                    entry = c["entry"]
                                                    
                                                    # Stop
                                                    if st == "swing10":
                                                        stop = c["swing_low"] - sm * c["atr"]
                                                    elif st == "swing20":
                                                        stop = c["swing_low_20"] - sm * c["atr"]
                                                    else:  # entry_atr
                                                        stop = entry - sm * c["atr"]
                                                    
                                                    # Target
                                                    if tt == "poc":
                                                        target = entry + (c["poc"] - entry) * tm
                                                    elif tt == "vah":
                                                        target = entry + (c["vah"] - entry) * tm
                                                    else:  # atr_mult
                                                        target = entry + tm * c["atr"]
                                                    
                                                    risk = entry - stop
                                                    reward = target - entry
                                                    if risk <= 0 or reward <= 0: continue
                                                    if reward / risk < mr: continue
                                                    
                                                    fh, fl, fc = c["fh"], c["fl"], c["fc"]
                                                    pnl = None
                                                    win = False
                                                    for d in range(min(mh, len(fh))):
                                                        if fl[d] <= stop:
                                                            pnl = (stop - entry) / entry * 100
                                                            break
                                                        if fh[d] >= target:
                                                            pnl = (target - entry) / entry * 100
                                                            win = True
                                                            break
                                                    if pnl is None and len(fc) > 0:
                                                        exit_p = fc[min(mh-1, len(fc)-1)]
                                                        pnl = (exit_p - entry) / entry * 100
                                                        win = pnl > 0
                                                    if pnl is None: continue
                                                    
                                                    trades.append((pnl, win))
                                                
                                                nt = len(trades)
                                                if nt < 5: continue
                                                
                                                w = sum(1 for t in trades if t[1])
                                                wr = w / nt * 100
                                                gw = sum(t[0] for t in trades if t[1])
                                                gl = abs(sum(t[0] for t in trades if not t[1]))
                                                pf = gw / gl if gl > 0 else 999
                                                avg = sum(t[0] for t in trades) / nt
                                                tp_sum = sum(t[0] for t in trades)
                                                
                                                all_results.append({
                                                    "ez": ez, "g": green_req, "rmax": rmax,
                                                    "vmin": vmin, "scmin": scmin, "smin": smin,
                                                    "st": st, "sm": sm, "tt": tt, "tm": tm,
                                                    "mr": mr, "mh": mh,
                                                    "n": nt, "wr": wr, "pf": pf, "avg": avg,
                                                    "total": tp_sum,
                                                    "pareto": pf * (nt ** 0.5),
                                                })
    
    p(f"  EZ={ez:.2f} done. {combos} combos, {len(all_results)} viable")

p(f"\nTotal combos: {combos}")
p(f"Viable: {len(all_results)}")

# ── RANKINGS ──
def fmt(r):
    return (f" {r['ez']:>4.2f} {r['st']:>8s} {r['sm']:>4.1f} {r['tt']:>8s} {r['tm']:>4.1f}"
            f" {r['mr']:>4.1f} {r['mh']:>3}"
            f" {r['vmin']:>4.1f} {r['smin']:>3} {r['scmin']:>4.1f}"
            f" {r['n']:>5} {r['wr']:>6.1f} {r['pf']:>6.2f} {r['avg']:>7.2f} {r['total']:>9.1f}")

hdr = (f" {'EZ':>4} {'StpTyp':>8} {'SM':>4} {'TgtTyp':>8} {'TM':>4}"
       f" {'RR':>4} {'MH':>3}"
       f" {'Vol':>4} {'Scr':>3} {'SC':>4}"
       f" {'N':>5} {'WR%':>6} {'PF':>6} {'AvgPnL':>7} {'Total':>9}")

# PF ranking (min 10 trades)
top_pf = sorted([r for r in all_results if r["n"] >= 10], key=lambda x: -x["pf"])[:40]
p(f"\n{'='*100}")
p(f"TOP 40 BY PROFIT FACTOR (min 10 trades):")
p(hdr)
for r in top_pf: p(fmt(r))

# WR ranking (min 15 trades, PF > 1)
top_wr = sorted([r for r in all_results if r["n"] >= 15 and r["pf"] > 1.0], key=lambda x: -x["wr"])[:40]
p(f"\n{'='*100}")
p(f"TOP 40 BY WIN RATE (min 15 trades, PF>1):")
p(hdr)
for r in top_wr: p(fmt(r))

# Return ranking (min 10)
top_ret = sorted([r for r in all_results if r["n"] >= 10], key=lambda x: -x["total"])[:40]
p(f"\n{'='*100}")
p(f"TOP 40 BY TOTAL RETURN (min 10 trades):")
p(hdr)
for r in top_ret: p(fmt(r))

# Pareto
top_par = sorted([r for r in all_results if r["n"] >= 10], key=lambda x: -x["pareto"])[:40]
p(f"\n{'='*100}")
p(f"TOP 40 BY PARETO (min 10 trades):")
p(hdr)
for r in top_par: p(fmt(r))

# Golden: PF > 1.5, WR > 40%, N >= 10
golden = sorted([r for r in all_results if r["pf"] > 1.5 and r["wr"] > 40 and r["n"] >= 10], key=lambda x: -x["pf"])[:40]
p(f"\n{'='*100}")
p(f"GOLDEN ZONE (PF>1.5, WR>40%, N>=10): {len(golden)}")
p(hdr)
for r in golden: p(fmt(r))

with open(OUTPUT, "w") as f:
    f.write("\n".join(lines))
p(f"\nDone! -> {OUTPUT}")
