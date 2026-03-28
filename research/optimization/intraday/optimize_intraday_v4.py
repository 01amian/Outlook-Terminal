#!/usr/bin/env python3
"""
IntraDay V4 Optimizer: Brute-force parameter sweep using simple, working trade mechanics.
Key insight: swing-low stop + ATR-based target works (46.8% WR on 10 stocks).
Now sweep across more stocks with parameter grid.
"""
import sys, time, itertools
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
from scanner import _rsi, _atr, _volume_profile_value_area, _fetch_sp500, _find_support_resistance
import yfinance as yf, pandas as pd, numpy as np

print("Fetching SP500 symbols...")
sp500 = _fetch_sp500()
all_syms = sorted(t["symbol"] for t in sp500)
# Use 50 stocks for meaningful sample
step = max(1, len(all_syms) // 50)
sample = all_syms[::step][:50]
print(f"Using {len(sample)} stocks")

print("Downloading data...")
data = yf.download(sample, period="5y", interval="1d", auto_adjust=True, threads=True, progress=False)
multi = isinstance(data.columns, pd.MultiIndex)

def _col(m, s):
    if multi:
        try: return data[m][s].dropna()
        except: return pd.Series(dtype=float)
    return data[m].dropna()

# Pre-compute all stock data
stocks = {}
for sym in sample:
    cs = _col("Close", sym)
    if len(cs) < 400: continue
    stocks[sym] = {
        "c": [float(x) for x in cs.values],
        "h": [float(x) for x in _col("High", sym).values],
        "l": [float(x) for x in _col("Low", sym).values],
        "v": [float(x) for x in _col("Volume", sym).values],
        "o": [float(x) for x in _col("Open", sym).values],
    }
print(f"Loaded {len(stocks)} stocks with enough data")

# Pre-compute candidates for each stock
# Candidate: bar index where VP entry zone is met
print("Pre-computing candidates (all bars with VP)...")
t0 = time.time()

# VP periods to test
VP_PERIODS = [63, 126, 189]  # 3m, 6m, 9m

candidates = {}  # (sym, vp_period) -> list of (idx, val, poc, vah, atr, rsi, swing10, swing20, close, vol_avg)
for sym, sd in stocks.items():
    c, h, l, v = sd["c"], sd["h"], sd["l"], sd["v"]
    n = len(c)
    
    for vp_per in VP_PERIODS:
        key = (sym, vp_per)
        cands = []
        
        for idx in range(max(252, vp_per), n - 20):
            nn = idx + 1
            cc, hh, ll, vv = c[:nn], h[:nn], l[:nn], v[:nn]
            
            vp = _volume_profile_value_area(cc[-vp_per:], vv[-vp_per:])
            if not vp: continue
            val, poc, vah = vp
            va_rng = vah - val
            if va_rng <= 0: continue
            
            ep = (c[idx] - val) / va_rng
            atr_v = _atr(hh, ll, cc, 14)
            atr = atr_v[-1] if atr_v and atr_v[-1] else 0
            if atr <= 0: continue
            
            rsi_v = _rsi(cc, 14)
            rsi = rsi_v[-1] if rsi_v else 50
            
            swing10 = min(ll[max(0, idx-10):idx+1])
            swing20 = min(ll[max(0, idx-20):idx+1])
            
            vol_avg = np.mean(vv[-20:]) if len(vv) >= 20 else 0
            vol_ratio = vv[-1] / vol_avg if vol_avg > 0 else 0
            
            green = c[idx] > c[idx-1]
            strong_close = (c[idx] - l[idx]) / (h[idx] - l[idx]) if h[idx] != l[idx] else 0
            
            cands.append({
                "idx": idx, "ep": ep, "val": val, "poc": poc, "vah": vah,
                "atr": atr, "rsi": rsi, "swing10": swing10, "swing20": swing20,
                "close": c[idx], "green": green, "strong_close": strong_close,
                "vol_ratio": vol_ratio,
            })
        
        if cands:
            candidates[key] = cands

total_cands = sum(len(v) for v in candidates.values())
print(f"Pre-computed {total_cands} candidate bars across {len(candidates)} (sym, vp_period) pairs in {time.time()-t0:.1f}s")

# Parameter grid
EP_THRESHOLDS = [0.10, 0.20, 0.30]
STOP_TYPES = ["swing10", "swing20"]
STOP_MULTS = [0.3, 0.5, 1.0]
TARGET_MULTS = [1.5, 2.0, 2.5, 3.0]
HOLD_DAYS = [10, 15, 20]
RSI_FILTERS = [None, 50, 40]
GREEN_REQ = [True, False]
STRONG_CLOSE_REQ = [0.0, 0.4]
VOL_REQ = [0.0, 0.8]
MIN_RR = [1.0, 1.5]

combos = list(itertools.product(
    VP_PERIODS, EP_THRESHOLDS, STOP_TYPES, STOP_MULTS, TARGET_MULTS,
    HOLD_DAYS, RSI_FILTERS, GREEN_REQ, STRONG_CLOSE_REQ, VOL_REQ, MIN_RR
))
print(f"\nParameter grid: {len(combos)} combos")

results = []
t0 = time.time()
checked = 0

for combo in combos:
    vp_per, ep_thresh, stop_type, stop_mult, tgt_mult, hold, rsi_filt, green_req, sc_req, vol_req, min_rr = combo
    
    trades_pnl = []
    
    for sym, sd in stocks.items():
        c, h, l = sd["c"], sd["h"], sd["l"]
        key = (sym, vp_per)
        if key not in candidates: continue
        
        last_entry = -999
        for cand in candidates[key]:
            idx = cand["idx"]
            if idx - last_entry < 5: continue  # min gap between entries
            
            if cand["ep"] > ep_thresh: continue
            if green_req and not cand["green"]: continue
            if rsi_filt and cand["rsi"] >= rsi_filt: continue
            if cand["strong_close"] < sc_req: continue
            if cand["vol_ratio"] < vol_req: continue
            
            entry = cand["close"]
            atr = cand["atr"]
            
            if stop_type == "swing10":
                stop = cand["swing10"] - stop_mult * atr
            else:
                stop = cand["swing20"] - stop_mult * atr
            
            target = entry + tgt_mult * atr
            risk = entry - stop
            reward = target - entry
            
            if risk <= 0 or reward <= 0 or reward / risk < min_rr:
                continue
            
            # Simulate
            hit = None
            for d in range(min(hold, len(c) - idx - 1)):
                if l[idx+1+d] <= stop:
                    hit = (stop - entry) / entry * 100
                    break
                if h[idx+1+d] >= target:
                    hit = (target - entry) / entry * 100
                    break
            if hit is None and idx + hold + 1 < len(c):
                exit_p = c[min(idx + hold, len(c)-1)]
                hit = (exit_p - entry) / entry * 100
            
            if hit is not None:
                trades_pnl.append(hit)
                last_entry = idx
    
    checked += 1
    if checked % 1000 == 0:
        print(f"  {checked}/{len(combos)} combos checked ({time.time()-t0:.0f}s)")
    
    if len(trades_pnl) < 10: continue
    
    wins = sum(1 for p in trades_pnl if p > 0)
    losses = sum(1 for p in trades_pnl if p <= 0)
    wr = wins / len(trades_pnl) * 100
    
    gross_profit = sum(p for p in trades_pnl if p > 0)
    gross_loss = abs(sum(p for p in trades_pnl if p <= 0))
    pf = gross_profit / gross_loss if gross_loss > 0 else 99
    
    total_ret = sum(trades_pnl)
    avg_win = gross_profit / wins if wins else 0
    avg_loss = gross_loss / losses if losses else 0
    
    # Max drawdown (simple)
    equity = 0
    peak = 0
    dd = 0
    for p in trades_pnl:
        equity += p
        peak = max(peak, equity)
        dd = max(dd, peak - equity)
    
    if pf >= 1.3 and wr >= 35:
        results.append({
            "combo": combo,
            "trades": len(trades_pnl),
            "wr": wr,
            "pf": pf,
            "total_ret": total_ret,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "dd": dd,
        })

elapsed = time.time() - t0
print(f"\nDone! {len(combos)} combos in {elapsed:.0f}s")
print(f"Viable results (PF>=1.3, WR>=35%): {len(results)}")

# Sort by PF
results.sort(key=lambda x: x["pf"], reverse=True)

# Show top 30
print(f"\n{'='*120}")
print(f"{'VP':>4} {'EP':>5} {'Stop':>7} {'SMult':>5} {'TMult':>5} {'Hold':>4} {'RSI':>4} {'Grn':>4} {'SC':>4} {'Vol':>4} {'RR':>4} | {'Trades':>6} {'WR%':>6} {'PF':>6} {'TotRet':>8} {'AvgW':>6} {'AvgL':>6} {'DD':>6}")
print(f"{'-'*120}")

for r in results[:30]:
    vp_per, ep_thresh, stop_type, stop_mult, tgt_mult, hold, rsi_filt, green_req, sc_req, vol_req, min_rr = r["combo"]
    print(f"{vp_per:>4} {ep_thresh:>5.2f} {stop_type:>7} {stop_mult:>5.1f} {tgt_mult:>5.1f} {hold:>4} {str(rsi_filt):>4} {str(green_req):>4} {sc_req:>4.1f} {vol_req:>4.1f} {min_rr:>4.1f} | {r['trades']:>6} {r['wr']:>6.1f} {r['pf']:>6.2f} {r['total_ret']:>8.1f} {r['avg_win']:>6.2f} {r['avg_loss']:>6.2f} {r['dd']:>6.1f}")

# Save all results
with open("intraday_v4_results.txt", "w") as f:
    f.write(f"IntraDay V4 Optimizer Results\n")
    f.write(f"{'='*120}\n")
    f.write(f"Stocks: {len(stocks)}, Combos: {len(combos)}, Viable: {len(results)}\n\n")
    
    f.write(f"{'VP':>4} {'EP':>5} {'Stop':>7} {'SMult':>5} {'TMult':>5} {'Hold':>4} {'RSI':>4} {'Grn':>4} {'SC':>4} {'Vol':>4} {'RR':>4} | {'Trades':>6} {'WR%':>6} {'PF':>6} {'TotRet':>8} {'AvgW':>6} {'AvgL':>6} {'DD':>6}\n")
    f.write(f"{'-'*120}\n")
    
    for r in results:
        vp_per, ep_thresh, stop_type, stop_mult, tgt_mult, hold, rsi_filt, green_req, sc_req, vol_req, min_rr = r["combo"]
        f.write(f"{vp_per:>4} {ep_thresh:>5.2f} {stop_type:>7} {stop_mult:>5.1f} {tgt_mult:>5.1f} {hold:>4} {str(rsi_filt):>4} {str(green_req):>4} {sc_req:>4.1f} {vol_req:>4.1f} {min_rr:>4.1f} | {r['trades']:>6} {r['wr']:>6.1f} {r['pf']:>6.2f} {r['total_ret']:>8.1f} {r['avg_win']:>6.2f} {r['avg_loss']:>6.2f} {r['dd']:>6.1f}\n")

print(f"\nResults saved to intraday_v4_results.txt")
