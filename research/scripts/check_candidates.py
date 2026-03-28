#!/usr/bin/env python3
"""Quick check on candidate features distribution."""
import sys
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")

import yfinance as yf
from scanner import (
    _ema, _sma, _rsi, _atr,
    _find_support_resistance, _detect_divergence,
    _volume_profile_value_area, _macd,
    _fetch_sp500, _safe_float,
)

OUTPUT = "/Users/ahmedmian/Desktop/outlookStocks/intraday_candidates_analysis.txt"

sp500 = _fetch_sp500()
ticker_info = {t["symbol"]: t for t in sp500}
all_syms = sorted(ticker_info.keys())
step = max(1, len(all_syms) // 100)
sample_syms = all_syms[::step][:100]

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

# Quick pass: count how many candidates pass each filter
total_bars = 0
pass_vp = 0
pass_ez20 = 0
pass_green = 0
pass_rsi50 = 0
pass_vol08 = 0
pass_vol10 = 0
pass_sc05 = 0
pass_fib = 0
pass_ob = 0
pass_fvg = 0
pass_hist = 0
pass_all_basic = 0  # VP + EZ0.20 + green + RSI<50
pass_score3 = 0
pass_score4 = 0
fib_and_basic = 0

warmup = 252
for sym, sd in stock_data.items():
    c, h, lo, v = sd["closes"], sd["highs"], sd["lows"], sd["volumes"]
    n = len(c)
    
    for idx in range(warmup, n - 5, 10):
        total_bars += 1
        current = c[idx]
        if current <= 0: continue
        
        nn = idx + 1
        cc, hh, ll, vv = c[:nn], h[:nn], lo[:nn], v[:nn]
        if nn < 130: continue
        
        vp_6m = _volume_profile_value_area(cc[-126:], vv[-126:]) if nn >= 126 else None
        vp_3m = _volume_profile_value_area(cc[-63:], vv[-63:])
        vp = vp_6m or vp_3m
        if not vp: continue
        pass_vp += 1
        
        val, poc, vah = vp
        va_rng = vah - val
        if va_rng <= 0: continue
        
        ep = (current - val) / va_rng
        if ep <= 0.20: pass_ez20 += 1
        else: continue  # only count further stats for EZ candidates
        
        green = cc[-1] > cc[-2]
        if green: pass_green += 1
        
        rsi_vals = _rsi(cc, 14)
        rsi_now = rsi_vals[-1] if rsi_vals[-1] is not None else 50
        if rsi_now < 50: pass_rsi50 += 1
        
        vol_avg = sum(vv[-20:]) / 20
        vol_ratio = vv[-1] / vol_avg if vol_avg > 0 else 0
        if vol_ratio >= 0.8: pass_vol08 += 1
        if vol_ratio >= 1.0: pass_vol10 += 1
        
        dr = hh[-1] - ll[-1]
        cp = (current - ll[-1]) / dr if dr > 0 else 0
        if cp >= 0.5: pass_sc05 += 1
        
        basic = green and rsi_now < 50
        if basic: pass_all_basic += 1
        
        fib = False
        if nn >= 60:
            sw_h = max(hh[-60:])
            sw_l = min(ll[-60:])
            sw_d = sw_h - sw_l
            if sw_d > 0:
                for fl in [0.618, 0.5, 0.382]:
                    fp = sw_h - fl * sw_d
                    if abs(current - fp) / fp * 100 <= 1.5:
                        fib = True
                        break
        if fib: pass_fib += 1
        if fib and basic: fib_and_basic += 1
        
        # Score calc
        score = 0
        if vp_3m:
            v3v, v3p, v3h = vp_3m
            if v3v * 0.99 <= current <= v3v + (v3h - v3v) * 0.25: score += 1
        if vp_6m:
            v6v, v6p, v6h = vp_6m
            if v6v * 0.99 <= current <= v6v + (v6h - v6v) * 0.25: score += 1
        if fib: score += 2
        if rsi_now < 35: score += 1
        if vol_ratio >= 1.3: score += 1
        if score >= 3: pass_score3 += 1
        if score >= 4: pass_score4 += 1

lines = [
    f"Total bars checked: {total_bars}",
    f"Pass VP: {pass_vp}",
    f"Pass EZ<=0.20: {pass_ez20}",
    f"  + green candle: {pass_green}",
    f"  + RSI<50: {pass_rsi50}",
    f"  + vol>=0.8: {pass_vol08}",
    f"  + vol>=1.0: {pass_vol10}",
    f"  + strong close>=0.5: {pass_sc05}",
    f"  + green AND RSI<50: {pass_all_basic}",
    f"  + fib hit: {pass_fib}",
    f"  + fib AND basic: {fib_and_basic}",
    f"  + score>=3: {pass_score3}",
    f"  + score>=4: {pass_score4}",
]
with open(OUTPUT, "w") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
