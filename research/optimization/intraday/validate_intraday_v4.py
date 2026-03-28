#!/usr/bin/env python3
"""
IntraDay V4 Full Validation: Run the top parameter set across 100 SP500 stocks, 5 years.
Parameters from optimization: VP 189, EP<=0.30, swing20, stop_mult=1.0, target=2.5*ATR,
hold=10, RSI<40, green=True, strong_close>=0.4, min_rr=1.5
"""
import sys, time
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
from scanner import _rsi, _atr, _volume_profile_value_area, _fetch_sp500
import yfinance as yf, pandas as pd, numpy as np

print("Fetching SP500 symbols...")
sp500 = _fetch_sp500()
all_syms = sorted(t["symbol"] for t in sp500)

# 100 stocks
step = max(1, len(all_syms) // 100)
sample = all_syms[::step][:100]
print(f"Using {len(sample)} stocks")

print("Downloading 5y data...")
data = yf.download(sample, period="5y", interval="1d", auto_adjust=True, threads=True, progress=False)
multi = isinstance(data.columns, pd.MultiIndex)

def _col(m, s):
    if multi:
        try: return data[m][s].dropna()
        except: return pd.Series(dtype=float)
    return data[m].dropna()

# Top parameter sets to validate
CONFIGS = [
    # Name, VP, EP, stop_type, stop_mult, tgt_mult, hold, rsi_filt, green, sc, vol, min_rr
    ("Best_PF_Robust", 189, 0.30, "swing20", 1.0, 2.5, 10, 40, True, 0.4, 0.0, 1.5),
    ("Best_PF_HighVol", 189, 0.30, "swing20", 1.0, 2.5, 10, 40, True, 0.4, 0.8, 1.5),
    ("Wider_EP_10d", 189, 0.30, "swing20", 1.0, 2.5, 10, 40, True, 0.0, 0.8, 1.5),
    ("Hold_15d", 189, 0.30, "swing20", 1.0, 2.5, 15, 40, True, 0.4, 0.0, 1.5),
    ("Hold_20d", 189, 0.30, "swing20", 1.0, 2.5, 20, 40, True, 0.4, 0.0, 1.5),
    ("2ATR_tgt", 189, 0.30, "swing20", 1.0, 2.0, 10, 40, True, 0.4, 0.0, 1.5),
    ("3ATR_tgt", 189, 0.30, "swing20", 1.0, 3.0, 10, 40, True, 0.4, 0.0, 1.5),
    ("NoRSI_filter", 189, 0.30, "swing20", 1.0, 2.5, 10, None, True, 0.4, 0.0, 1.5),
    ("EP_0.20", 189, 0.20, "swing20", 1.0, 2.5, 10, 40, True, 0.4, 0.0, 1.5),
    ("VP_126", 126, 0.30, "swing20", 1.0, 2.5, 10, 40, True, 0.4, 0.0, 1.5),
    ("Swing10", 189, 0.30, "swing10", 1.0, 2.5, 10, 40, True, 0.4, 0.0, 1.5),
]

for config in CONFIGS:
    name, vp_per, ep_thresh, stop_type, stop_mult, tgt_mult, hold, rsi_filt, green_req, sc_req, vol_req, min_rr = config
    
    trades = []
    sym_counts = {}
    monthly_pnl = {}
    
    for sym in sample:
        cs = _col("Close", sym)
        if len(cs) < 400: continue
        c = [float(x) for x in cs.values]
        h = [float(x) for x in _col("High", sym).values]
        l = [float(x) for x in _col("Low", sym).values]
        v = [float(x) for x in _col("Volume", sym).values]
        dates = cs.index
        
        last_entry = -999
        
        for idx in range(max(252, vp_per), len(c) - 20):
            if idx - last_entry < 5: continue
            nn = idx + 1
            cc, hh, ll, vv = c[:nn], h[:nn], l[:nn], v[:nn]
            
            # Green candle
            if green_req and c[idx] <= c[idx-1]: continue
            
            # Strong close
            rng = h[idx] - l[idx]
            if rng > 0 and (c[idx] - l[idx]) / rng < sc_req: continue
            
            # Volume
            if vol_req > 0:
                vol_avg = np.mean(vv[-20:]) if len(vv) >= 20 else 0
                if vol_avg > 0 and vv[-1] / vol_avg < vol_req: continue
            
            # RSI
            if rsi_filt:
                rsi_v = _rsi(cc, 14)
                if rsi_v and rsi_v[-1] >= rsi_filt: continue
            
            # VP
            vp = _volume_profile_value_area(cc[-vp_per:], vv[-vp_per:])
            if not vp: continue
            val, poc, vah = vp
            va_rng = vah - val
            if va_rng <= 0: continue
            
            ep = (c[idx] - val) / va_rng
            if ep > ep_thresh: continue
            
            # ATR
            atr_v = _atr(hh, ll, cc, 14)
            atr = atr_v[-1] if atr_v and atr_v[-1] else 0
            if atr <= 0: continue
            
            # Stop & Target
            if stop_type == "swing10":
                swing = min(ll[max(0, idx-10):idx+1])
            else:
                swing = min(ll[max(0, idx-20):idx+1])
            
            stop = swing - stop_mult * atr
            target = c[idx] + tgt_mult * atr
            risk = c[idx] - stop
            reward = target - c[idx]
            
            if risk <= 0 or reward <= 0 or reward / risk < min_rr: continue
            
            # Simulate
            entry = c[idx]
            hit = None
            exit_day = 0
            for d in range(min(hold, len(c) - idx - 1)):
                if l[idx+1+d] <= stop:
                    pnl = (stop - entry) / entry * 100
                    hit = ("STOP", pnl)
                    exit_day = d + 1
                    break
                if h[idx+1+d] >= target:
                    pnl = (target - entry) / entry * 100
                    hit = ("TARGET", pnl)
                    exit_day = d + 1
                    break
            if hit is None and idx + hold + 1 < len(c):
                exit_p = c[min(idx + hold, len(c)-1)]
                pnl = (exit_p - entry) / entry * 100
                hit = ("EXPIRY", pnl)
                exit_day = hold
            
            if hit is None: continue
            
            trades.append({
                "sym": sym, "date": str(dates[idx].date()) if hasattr(dates[idx], 'date') else str(dates[idx]),
                "entry": entry, "stop": stop, "target": target,
                "risk_pct": risk/entry*100, "rr": reward/risk,
                "exit_type": hit[0], "pnl": hit[1], "exit_day": exit_day
            })
            
            # Track by month
            dt = dates[idx]
            ym = f"{dt.year}-{dt.month:02d}"
            monthly_pnl.setdefault(ym, []).append(hit[1])
            
            sym_counts[sym] = sym_counts.get(sym, 0) + 1
            last_entry = idx
    
    # Stats
    if not trades:
        print(f"\n{name}: NO TRADES")
        continue
    
    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    
    wr = len(wins) / len(pnls) * 100
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = gp / gl if gl > 0 else 99
    avg_w = np.mean(wins) if wins else 0
    avg_l = np.mean([abs(p) for p in losses]) if losses else 0
    
    # Equity curve & DD
    equity = np.cumsum(pnls)
    peak = np.maximum.accumulate(equity)
    dd_curve = peak - equity
    max_dd = np.max(dd_curve)
    
    # Exit type breakdown
    stop_exits = sum(1 for t in trades if t["exit_type"] == "STOP")
    tgt_exits = sum(1 for t in trades if t["exit_type"] == "TARGET")
    exp_exits = sum(1 for t in trades if t["exit_type"] == "EXPIRY")
    
    # Monthly consistency
    monthly_rets = {k: sum(v) for k, v in monthly_pnl.items()}
    pos_months = sum(1 for v in monthly_rets.values() if v > 0)
    neg_months = sum(1 for v in monthly_rets.values() if v <= 0)
    
    # Avg holding period
    avg_hold = np.mean([t["exit_day"] for t in trades])
    
    # Top/bottom stocks
    sym_pnl = {}
    for t in trades:
        sym_pnl.setdefault(t["sym"], []).append(t["pnl"])
    sym_total = {s: sum(ps) for s, ps in sym_pnl.items()}
    
    print(f"\n{'='*80}")
    print(f"CONFIG: {name}")
    print(f"Params: VP={vp_per} EP<={ep_thresh} {stop_type} sm={stop_mult} tm={tgt_mult} hold={hold} RSI<{rsi_filt} green={green_req} SC>={sc_req} vol>={vol_req} RR>={min_rr}")
    print(f"{'='*80}")
    print(f"Trades: {len(trades)} ({len(sym_counts)} stocks)")
    print(f"Win Rate: {wr:.1f}%  PF: {pf:.2f}  Total Return: {sum(pnls):.1f}%")
    print(f"Avg Win: +{avg_w:.2f}%  Avg Loss: -{avg_l:.2f}%  EV: {np.mean(pnls):.2f}%")
    print(f"Max DD: {max_dd:.1f}%  Avg Hold: {avg_hold:.1f} days")
    print(f"Exits: TARGET={tgt_exits}({tgt_exits/len(trades)*100:.0f}%) STOP={stop_exits}({stop_exits/len(trades)*100:.0f}%) EXPIRY={exp_exits}({exp_exits/len(trades)*100:.0f}%)")
    print(f"Monthly: {pos_months}+ / {neg_months}- ({pos_months/(pos_months+neg_months)*100:.0f}% positive)" if pos_months + neg_months > 0 else "")
    
    top3 = sorted(sym_total.items(), key=lambda x: x[1], reverse=True)[:3]
    bot3 = sorted(sym_total.items(), key=lambda x: x[1])[:3]
    print(f"Top stocks: {', '.join(f'{s}({p:.1f}%)' for s, p in top3)}")
    print(f"Bottom stocks: {', '.join(f'{s}({p:.1f}%)' for s, p in bot3)}")
