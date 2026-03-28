#!/usr/bin/env python3
"""Debug: understand why the optimizer gets 0 trades."""
import sys
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
from scanner import _rsi, _atr, _volume_profile_value_area, _fetch_sp500
import yfinance as yf
import pandas as pd

sp500 = _fetch_sp500()
all_syms = sorted(t["symbol"] for t in sp500)
step = max(1, len(all_syms) // 100)
sample_syms = all_syms[::step][:20]  # Just 20 stocks for speed

data = yf.download(sample_syms, period="2y", interval="1d", auto_adjust=True, threads=True, progress=False)
multi = isinstance(data.columns, pd.MultiIndex)

def _col(m, s):
    if multi:
        try: return data[m][s].dropna()
        except: return pd.Series(dtype=float)
    return data[m].dropna()

# Check entry conditions for bars that pass green + VP bottom
total_checked = 0
pass_vp = 0
pass_ep = 0
pass_green_and_ep = 0
pass_rr_check = 0
trade_count = 0

for sym in sample_syms:
    cs = _col("Close", sym)
    if len(cs) < 300: continue
    c = [float(x) for x in cs.values]
    h = [float(x) for x in _col("High", sym).values]
    lo = [float(x) for x in _col("Low", sym).values]
    v = [float(x) for x in _col("Volume", sym).values]
    
    for idx in range(252, len(c) - 5, 5):
        total_checked += 1
        nn = idx + 1
        if nn < 130: continue
        
        cc, hh, ll, vv = c[:nn], h[:nn], lo[:nn], v[:nn]
        current = c[idx]
        if current <= 0: continue
        
        vp = _volume_profile_value_area(cc[-126:], vv[-126:]) if nn >= 126 else None
        if not vp: continue
        pass_vp += 1
        
        val, poc, vah = vp
        va_rng = vah - val
        if va_rng <= 0: continue
        
        ep = (current - val) / va_rng
        if ep <= 0.25:
            pass_ep += 1
        else:
            continue
        
        green = cc[-1] > cc[-2]
        if green:
            pass_green_and_ep += 1
        else:
            continue
        
        atr_vals = _atr(hh, ll, cc, 14)
        atr_now = atr_vals[-1] if atr_vals and atr_vals[-1] else 0
        if atr_now <= 0: continue
        
        # Check RR for various stop/target combos
        for sa in [0.5, 1.0, 1.5, 2.0]:
            for tp in [0.40, 0.60, 0.80, 1.00]:
                stop = val - sa * atr_now
                target = current + (poc - current) * tp
                risk = current - stop
                reward = target - current
                
                if risk > 0 and reward > 0 and reward / risk >= 1.0:
                    pass_rr_check += 1
                    
                    # Simulate
                    fh = hh[idx+1:min(idx+16, len(hh))]
                    fl = ll[idx+1:min(idx+16, len(ll))]
                    fc = cc[idx+1:min(idx+16, len(cc))]
                    
                    for d in range(min(15, len(fh))):
                        if fl[d] <= stop:
                            trade_count += 1
                            break
                        if fh[d] >= target:
                            trade_count += 1
                            break
                    else:
                        if len(fc) > 0:
                            trade_count += 1
                    
                    break  # Found at least one valid combo
            else:
                continue
            break

print(f"Total bars checked: {total_checked}")
print(f"Pass VP: {pass_vp}")
print(f"Pass EP <= 0.25: {pass_ep}")
print(f"Pass green + EP: {pass_green_and_ep}")
print(f"Pass RR check: {pass_rr_check}")
print(f"Simulated trades: {trade_count}")

# Show a few examples
print("\nSample entries that pass VP + EP + green:")
count = 0
for sym in sample_syms:
    cs = _col("Close", sym)
    if len(cs) < 300: continue
    c = [float(x) for x in cs.values]
    h = [float(x) for x in _col("High", sym).values]
    lo = [float(x) for x in _col("Low", sym).values]
    v = [float(x) for x in _col("Volume", sym).values]
    
    for idx in range(252, len(c) - 5, 10):
        nn = idx + 1
        if nn < 130: continue
        cc, hh, ll, vv = c[:nn], h[:nn], lo[:nn], v[:nn]
        current = c[idx]
        if current <= 0: continue
        
        vp = _volume_profile_value_area(cc[-126:], vv[-126:]) if nn >= 126 else None
        if not vp: continue
        val, poc, vah = vp
        va_rng = vah - val
        if va_rng <= 0: continue
        ep = (current - val) / va_rng
        if ep > 0.25 or not cc[-1] > cc[-2]: continue
        
        atr_vals = _atr(hh, ll, cc, 14)
        atr_now = atr_vals[-1] if atr_vals and atr_vals[-1] else 0
        if atr_now <= 0: continue
        
        stop = val - 1.0 * atr_now
        target = current + (poc - current) * 0.60
        risk = current - stop
        reward = target - current
        rr = reward / risk if risk > 0 else 0
        
        print(f"  {sym:6s} px={current:.2f} VAL={val:.2f} POC={poc:.2f} VAH={vah:.2f}"
              f" EP={ep:.2f} risk={risk:.2f}({risk/current*100:.1f}%) rew={reward:.2f}({reward/current*100:.1f}%) RR={rr:.2f}")
        count += 1
        if count >= 10:
            break
    if count >= 10:
        break
