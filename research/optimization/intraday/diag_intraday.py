#!/usr/bin/env python3
"""Quick diagnostic: why does v3 produce zero trades?"""
import sys
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
from scanner import _rsi, _atr, _volume_profile_value_area, _fetch_sp500
import yfinance as yf, pandas as pd

sp500 = _fetch_sp500()
all_syms = sorted(t["symbol"] for t in sp500)
step = max(1, len(all_syms) // 100)
sample = all_syms[::step][:10]

data = yf.download(sample, period="2y", interval="1d", auto_adjust=True, threads=True, progress=False)
multi = isinstance(data.columns, pd.MultiIndex)

def _col(m, s):
    if multi:
        try: return data[m][s].dropna()
        except: return pd.Series(dtype=float)
    return data[m].dropna()

# Find first valid candidate and trace through the simulation
found = 0
wins = 0
losses = 0
expiry_w = 0
expiry_l = 0
total_pnl = 0.0

for sym in sample:
    cs = _col("Close", sym)
    if len(cs) < 300: continue
    c = [float(x) for x in cs.values]
    h = [float(x) for x in _col("High", sym).values]
    lo = [float(x) for x in _col("Low", sym).values]
    v = [float(x) for x in _col("Volume", sym).values]
    op = [float(x) for x in _col("Open", sym).values]
    
    for idx in range(200, len(c) - 20):
        nn = idx + 1
        if nn < 130: continue
        current = c[idx]
        cc, hh, ll, vv = c[:nn], h[:nn], lo[:nn], v[:nn]
        
        vp = _volume_profile_value_area(cc[-126:], vv[-126:])
        if not vp: continue
        val, poc, vah = vp
        va_rng = vah - val
        if va_rng <= 0: continue
        
        ep = (current - val) / va_rng
        if ep > 0.25: continue
        if not cc[-1] > cc[-2]: continue  # green candle
        
        atr_v = _atr(hh, ll, cc, 14)
        atr = atr_v[-1] if atr_v and atr_v[-1] else 0
        if atr <= 0: continue
        
        swing10 = min(ll[max(0, idx-10):idx+1])
        stop = swing10 - 0.5 * atr
        target = current + 2.0 * atr  # simple ATR target
        
        risk = current - stop
        reward = target - current
        if risk <= 0 or reward <= 0 or reward / risk < 1.0: continue
        
        # simulate
        hit = None
        for d in range(min(15, len(c) - idx - 1)):
            if lo[idx+1+d] <= stop:
                pnl = (stop - current)/current*100
                hit = ("STOP", pnl, d+1)
                break
            if h[idx+1+d] >= target:
                pnl = (target - current)/current*100
                hit = ("TARGET", pnl, d+1)
                break
        if hit is None and idx + 16 < len(c):
            exit_p = c[min(idx+15, len(c)-1)]
            pnl = (exit_p - current)/current*100
            hit = ("EXPIRY", pnl, 15)
        
        if hit is None: continue
        
        found += 1
        total_pnl += hit[1]
        if hit[0] == "TARGET": wins += 1
        elif hit[0] == "STOP": losses += 1
        elif hit[1] > 0: expiry_w += 1
        else: expiry_l += 1
        
        if found <= 10:
            print(f"{sym} idx={idx} px={current:.2f} EP={ep:.3f} stop={stop:.2f} tgt={target:.2f} risk={risk:.2f}({risk/current*100:.1f}%) RR={reward/risk:.2f} => {hit[0]} pnl={hit[1]:.2f}% day={hit[2]}")

print(f"\n=== SUMMARY (10 stocks, swing10-0.5ATR stop, 2ATR target, EP<=0.25, green) ===")
print(f"Candidates: {found}")
print(f"Wins (target): {wins}  Losses (stop): {losses}  Expiry+: {expiry_w}  Expiry-: {expiry_l}")
wr = (wins + expiry_w) / found * 100 if found else 0
print(f"Win rate: {wr:.1f}%  Total PnL: {total_pnl:.2f}%  Avg PnL: {total_pnl/found:.2f}%" if found else "No trades")
