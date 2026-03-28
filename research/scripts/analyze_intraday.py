#!/usr/bin/env python3
"""Analyze intraday_lab.db results."""
import sqlite3, json, numpy as np

conn = sqlite3.connect("intraday_lab.db")

print("=" * 70)
print("  INTRADAY LAB — DEEP ANALYSIS")
print("=" * 70)

# 1. Top by return
print("\n  TOP 10 BY TOTAL RETURN (min 20 trades):")
rows = conn.execute("""
    SELECT family, params, total_trades, win_rate, profit_factor,
           avg_pnl, total_return, max_drawdown, target_exits, stop_exits, expiry_exits
    FROM strategies WHERE total_trades >= 20
    ORDER BY total_return DESC LIMIT 10
""").fetchall()
for i, r in enumerate(rows, 1):
    p = json.loads(r[1])
    vps = "/".join(str(m) for m in p["vps"])
    filt = []
    if p.get("require_ob"): filt.append("OB")
    if p.get("require_fvg"): filt.append("FVG")
    if p.get("fib_level"): filt.append(f"Fib{p['fib_level']}")
    if p.get("require_hist"): filt.append("Hist")
    fs = "+".join(filt) if filt else "none"
    print(f"  #{i} {r[0]} VP:{vps} EZ:{p['ez']} Stop:{p['stop_pct']}% Hold:{p['mh']} +{fs}")
    print(f"      T:{r[2]} WR:{r[3]:.1f}% PF:{r[4]:.2f} AvgPnL:{r[5]:+.2f}% Ret:{r[6]:+.1f}% DD:{r[7]:.1f}% T/S/E:{r[8]}/{r[9]}/{r[10]}")

# 2. Best return/DD ratio
print("\n  TOP 10 BY RETURN/DRAWDOWN (min 20 trades, DD>0.1):")
rows = conn.execute("""
    SELECT family, params, total_trades, win_rate, profit_factor,
           avg_pnl, total_return, max_drawdown
    FROM strategies WHERE total_trades >= 20 AND max_drawdown > 0.1
    ORDER BY (total_return / max_drawdown) DESC LIMIT 10
""").fetchall()
for i, r in enumerate(rows, 1):
    p = json.loads(r[1])
    vps = "/".join(str(m) for m in p["vps"])
    ratio = r[6] / r[7] if r[7] > 0 else 0
    print(f"  #{i} {r[0]} VP:{vps} EZ:{p['ez']} Stop:{p['stop_pct']}%")
    print(f"      T:{r[2]} WR:{r[3]:.1f}% PF:{r[4]:.2f} Ret:{r[6]:+.1f}% DD:{r[7]:.1f}% Ratio:{ratio:.1f}")

# 3. Family averages
print("\n  FAMILY STATS:")
fams = conn.execute("""
    SELECT family, COUNT(*), ROUND(AVG(total_trades),0),
           ROUND(AVG(profit_factor),3), ROUND(AVG(win_rate),1),
           ROUND(AVG(total_return),2), ROUND(MAX(profit_factor),3),
           ROUND(MAX(total_return),2)
    FROM strategies WHERE total_trades >= 10
    GROUP BY family ORDER BY AVG(profit_factor) DESC
""").fetchall()
for f in fams:
    print(f"  {f[0]:15s} N={f[1]:3d} AvgT={f[2]:5.0f} AvgPF={f[3]:.2f} "
          f"AvgWR={f[4]:.1f}% AvgRet={f[5]:+.2f}% MaxPF={f[6]:.2f} MaxRet={f[7]:+.2f}%")

# 4. VP period analysis
print("\n  VP PERIOD ANALYSIS:")
rows = conn.execute("""
    SELECT params, profit_factor, total_return
    FROM strategies WHERE total_trades >= 10 AND profit_factor > 1.0
""").fetchall()
from collections import defaultdict
ps = defaultdict(lambda: {"pf": [], "ret": []})
for r in rows:
    p = json.loads(r[0])
    key = "/".join(str(m) for m in p["vps"])
    ps[key]["pf"].append(r[1])
    ps[key]["ret"].append(r[2])
for k, v in sorted(ps.items(), key=lambda x: -np.mean(x[1]["pf"])):
    print(f"  VP {k:12s}m: N={len(v['pf']):3d}  AvgPF={np.mean(v['pf']):.2f}  AvgRet={np.mean(v['ret']):+.2f}%")

# 5. Best win rate
print("\n  TOP 10 BY WIN RATE (min 30 trades, PF>1.0):")
rows = conn.execute("""
    SELECT family, params, total_trades, win_rate, profit_factor,
           total_return, max_drawdown
    FROM strategies WHERE total_trades >= 30 AND profit_factor > 1.0
    ORDER BY win_rate DESC LIMIT 10
""").fetchall()
for i, r in enumerate(rows, 1):
    p = json.loads(r[1])
    vps = "/".join(str(m) for m in p["vps"])
    print(f"  #{i} {r[0]} VP:{vps} EZ:{p['ez']} Stop:{p['stop_pct']}%")
    print(f"      T:{r[2]} WR:{r[3]:.1f}% PF:{r[4]:.2f} Ret:{r[5]:+.1f}% DD:{r[6]:.1f}%")

# 6. Stop pct analysis
print("\n  STOP % ANALYSIS:")
for sp in [0.5, 1.0, 1.5]:
    rows = conn.execute("""
        SELECT COUNT(*), ROUND(AVG(profit_factor),3), ROUND(AVG(win_rate),1),
               ROUND(AVG(total_return),2)
        FROM strategies WHERE total_trades >= 10
    """ + f" AND params LIKE '%\"stop_pct\": {sp}%'").fetchone()
    if rows:
        print(f"  Stop {sp}%: N={rows[0]}  AvgPF={rows[1]:.2f}  AvgWR={rows[2]:.1f}%  AvgRet={rows[3]:+.2f}%")

# 7. Partial vs no partial
print("\n  PARTIAL EXIT ANALYSIS:")
for part in [True, False]:
    tag = "true" if part else "false"
    rows = conn.execute(f"""
        SELECT COUNT(*), ROUND(AVG(profit_factor),3), ROUND(AVG(win_rate),1),
               ROUND(AVG(total_return),2)
        FROM strategies WHERE total_trades >= 10
        AND params LIKE '%"partial": {tag}%'
    """).fetchone()
    if rows:
        print(f"  Partial={part}: N={rows[0]}  AvgPF={rows[1]:.2f}  AvgWR={rows[2]:.1f}%  AvgRet={rows[3]:+.2f}%")

# 8. Trade-level analysis for top strategy
print("\n  TRADE-LEVEL ANALYSIS (Top PF strategy):")
top = conn.execute("""
    SELECT id, params FROM strategies
    WHERE total_trades >= 20 AND profit_factor > 1.5
    ORDER BY profit_factor DESC LIMIT 1
""").fetchone()
if top:
    sid = top[0]
    trades = conn.execute(
        "SELECT pnl, reason, bars, win FROM trades WHERE strategy_id=?",
        (sid,)).fetchall()
    pnls = [t[0] for t in trades]
    wins = [t[0] for t in trades if t[3]]
    losses = [t[0] for t in trades if not t[3]]
    reasons = {}
    for t in trades:
        reasons[t[1]] = reasons.get(t[1], 0) + 1
    print(f"  Strategy: {json.loads(top[1])['family']}")
    print(f"  Trades: {len(trades)}")
    print(f"  Avg Win: {np.mean(wins):+.2f}%  Avg Loss: {np.mean(losses):+.2f}%")
    print(f"  Win PnL dist: median={np.median(wins):+.2f}% p25={np.percentile(wins,25):+.2f}% p75={np.percentile(wins,75):+.2f}%")
    print(f"  Loss PnL dist: median={np.median(losses):+.2f}%")
    print(f"  Exit reasons: {reasons}")
    print(f"  Avg hold: {np.mean([t[2] for t in trades]):.0f} bars")

conn.close()
