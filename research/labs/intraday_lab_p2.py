#!/usr/bin/env python3
"""
IntraDay Lab — Phase 2: Focused optimization of winning concepts.

Phase 1 found:
  - VP_Fib (6m VP + Fib 0.382) has PF 2.21 (41 trades, 39% WR)
  - VP_Bottom (3/6m overlay) has +31% return (3053 trades)
  - Multi (FVG + Fib 0.618) has PF 2.03 (53 trades)
  - 6-month VP dominates, 0.5% stop is best, partial exits help PF

Phase 2 tests finer variations around these winners with:
  - More granular entry zones (5% increments)
  - RSI thresholds
  - Strong close filter
  - Volume confirmation levels
  - Tighter fib levels
  - Combined multi-signal scoring
"""

import sqlite3, json, numpy as np, time, sys, os
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # labs/ for intraday_lab

# Reuse Phase 1's infrastructure
from intraday_lab import (
    fetch_sp500, download_hourly, precompute, get_vp,
    check_vp_entry, check_ob, check_fvg, check_fib, check_hist,
    check_node_retrace, sim_trade, VP_LOOKBACKS
)

DB2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intraday_lab_p2.db")
NUM_STOCKS = 100


def init_db():
    conn = sqlite3.connect(DB2)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS strategies (
        id INTEGER PRIMARY KEY, family TEXT, params TEXT,
        total_trades INT, win_rate REAL, profit_factor REAL,
        avg_pnl REAL, total_return REAL, max_drawdown REAL,
        avg_bars REAL, target_exits INT, stop_exits INT, expiry_exits INT,
        best REAL, worst REAL, win_streak INT, loss_streak INT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS trades (
        strategy_id INT, pnl REAL, reason TEXT, bars INT, win INT)""")
    conn.commit()
    return conn


def save(conn, strat, trades):
    if not trades:
        return
    wins = [t for t in trades if t['win']]
    losses = [t for t in trades if not t['win']]
    nt = len(trades)
    wr = len(wins) / nt * 100
    pnls = [t['pnl'] for t in trades]
    gp = sum(t['pnl'] for t in wins) if wins else 0
    gl = abs(sum(t['pnl'] for t in losses)) if losses else 0.001
    pf = gp / gl if gl > 0 else 0
    eq = 100000
    peak = eq
    mdd = 0
    for t in trades:
        eq *= (1 + t['pnl'] / 100 * 0.02)
        if eq > peak: peak = eq
        dd = (peak - eq) / peak * 100
        if dd > mdd: mdd = dd
    ret = (eq - 100000) / 1000
    mws = mls = cw = cl = 0
    for t in trades:
        if t['win']: cw += 1; cl = 0
        else: cl += 1; cw = 0
        mws = max(mws, cw); mls = max(mls, cl)
    te = sum(1 for t in trades if t['reason'] == 'target')
    se = sum(1 for t in trades if t['reason'] == 'stop')
    ee = sum(1 for t in trades if t['reason'] == 'expiry')
    conn.execute("INSERT INTO strategies VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 (strat['id'], strat['family'], json.dumps(strat),
                  nt, round(wr, 2), round(pf, 3), round(np.mean(pnls), 4),
                  round(ret, 2), round(mdd, 2),
                  round(np.mean([t['bars'] for t in trades]), 1),
                  te, se, ee, round(max(pnls), 2), round(min(pnls), 2),
                  mws, mls))
    for t in trades:
        conn.execute("INSERT INTO trades VALUES (?,?,?,?,?)",
                     (strat['id'], t['pnl'], t['reason'], t['bars'], int(t['win'])))


def test_phase2(sd, p):
    """Enhanced strategy test with RSI, strong close, volume filters."""
    n = sd['n']
    trades = []
    max_lb = max(VP_LOOKBACKS.get(m, 450) for m in p['vps'])
    start = max(max_lb + 50, 250)
    busy_until = 0

    for bar in range(start, n - 1):
        if bar <= busy_until:
            continue
        price = sd['c'][bar]
        rsi_v = sd['rsi'][bar]
        atr_v = sd['atr'][bar]
        vol_v = sd['v'][bar]
        avgv = sd['avg_vol'][bar]

        if np.isnan(rsi_v) or np.isnan(atr_v) or atr_v <= 0:
            continue

        # Green candle
        if sd['c'][bar] <= sd['o'][bar]:
            continue

        # RSI filter
        rsi_max = p.get('rsi_max', 55)
        if rsi_v > rsi_max:
            continue

        # Volume filter
        vol_min = p.get('vol_min', 0.8)
        if not np.isnan(avgv) and avgv > 0 and vol_v < avgv * vol_min:
            continue

        # Strong close filter
        if p.get('strong_close', False):
            day_range = sd['h'][bar] - sd['lo'][bar]
            if day_range > 0 and (price - sd['lo'][bar]) / day_range < 0.5:
                continue

        entry = price

        # VP entry
        found, avg_val, avg_poc, avg_vah = check_vp_entry(
            sd['vp'], bar, price, p['vps'], p.get('ovlp', 1), p['ez'])
        if not found:
            continue

        # Confluence filters
        if p.get('require_ob') and not check_ob(sd['obs'], bar, price):
            continue
        if p.get('require_fvg') and not check_fvg(sd['fvgs'], bar, price):
            continue
        if p.get('fib_level') and not check_fib(
                sd['sh'], sd['sl'], bar, price, p['fib_level']):
            continue
        if p.get('require_hist') and not check_hist(sd['hist'], bar, price):
            continue

        # Multi-signal scoring
        min_score = p.get('min_score', 0)
        if min_score > 0:
            score = 0
            if check_ob(sd['obs'], bar, price): score += 1
            if check_fvg(sd['fvgs'], bar, price): score += 1
            if check_hist(sd['hist'], bar, price): score += 1
            for fib_l in [0.382, 0.5, 0.618]:
                if check_fib(sd['sh'], sd['sl'], bar, price, fib_l):
                    score += 1
                    break
            if rsi_v < 35: score += 1
            if not np.isnan(avgv) and avgv > 0 and vol_v > avgv * 1.3: score += 1
            if score < min_score:
                continue

        stop = avg_val - atr_v * p['stop_pct']
        if stop >= entry:
            continue

        risk = entry - stop
        reward = avg_poc - entry
        min_rr = p.get('min_rr', 1.0)
        if reward <= 0 or reward / risk < min_rr:
            continue

        if p.get('partial', True):
            t3 = avg_vah + (avg_vah - avg_val) * 0.15
            targets = [avg_poc, avg_vah, t3]
            portions = [0.34, 0.33, 0.33]
        else:
            targets = [avg_poc]
            portions = [1.0]

        result = sim_trade(entry, stop, targets, portions,
                           sd['c'], sd['h'], sd['lo'], bar, p['mh'])
        if result:
            trades.append(result)
            busy_until = bar + result['bars']

    return trades


def gen_phase2():
    strats = []
    sid = 0

    def add(family, **kw):
        nonlocal sid
        sid += 1
        kw['id'] = sid
        kw['family'] = family
        strats.append(kw)

    # ── A: VP_Fib refinement (top PF performer) ─────────────────
    for fib in [0.382, 0.5, 0.618]:
        for ez in [0.10, 0.15, 0.20, 0.25, 0.30]:
            for sp in [0.3, 0.5, 0.75, 1.0, 1.5]:
                for rsi in [40, 45, 50, 55]:
                    for sc in [True, False]:
                        for mh in [100, 200, 400]:
                            add('VPFib_v2', vps=[6], ez=ez, stop_pct=sp,
                                fib_level=fib, rsi_max=rsi, strong_close=sc,
                                partial=True, mh=mh)

    # ── B: VP Bottom with quality filters ───────────────────────
    for ez in [0.10, 0.15, 0.20]:
        for sp in [0.3, 0.5, 0.75]:
            for rsi in [40, 45, 50]:
                for vm in [0.8, 1.0, 1.2]:
                    for sc in [True, False]:
                        for mh in [200, 400]:
                            add('VPBot_v2', vps=[3, 6], ovlp=1, ez=ez,
                                stop_pct=sp, rsi_max=rsi, vol_min=vm,
                                strong_close=sc, partial=True, mh=mh)

    # ── C: Multi-signal scoring ─────────────────────────────────
    for vps in [[6], [3, 6]]:
        for ez in [0.15, 0.20, 0.25, 0.30]:
            for sp in [0.3, 0.5, 1.0]:
                for ms in [2, 3, 4]:
                    for rsi in [45, 50, 55]:
                        for mh in [100, 200]:
                            add('Scored', vps=vps, ez=ez, stop_pct=sp,
                                min_score=ms, rsi_max=rsi, partial=True, mh=mh)

    # ── D: VP + Fib + OB triple confluence ──────────────────────
    for fib in [0.382, 0.5, 0.618]:
        for ez in [0.15, 0.20, 0.30]:
            for sp in [0.5, 1.0]:
                for rsi in [45, 50]:
                    for mh in [100, 200]:
                        add('Triple', vps=[6], ez=ez, stop_pct=sp,
                            fib_level=fib, require_ob=True, rsi_max=rsi,
                            partial=True, mh=mh)

    # ── E: VP + Historical + strong close (value reversal) ──────
    for ez in [0.15, 0.20, 0.25]:
        for sp in [0.3, 0.5, 1.0]:
            for rsi in [40, 45, 50]:
                for vm in [1.0, 1.2]:
                    for mh in [200, 400]:
                        add('ValRev', vps=[6], ez=ez, stop_pct=sp,
                            require_hist=True, rsi_max=rsi, vol_min=vm,
                            strong_close=True, partial=True, mh=mh)

    # ── F: RR optimization on VPFib winner ──────────────────────
    for rr in [1.0, 1.5, 2.0, 2.5]:
        for ez in [0.15, 0.20, 0.25]:
            for sp in [0.5, 1.0, 1.5]:
                for mh in [100, 200]:
                    add('VPFib_RR', vps=[6], ez=ez, stop_pct=sp,
                        fib_level=0.382, rsi_max=50, min_rr=rr,
                        partial=True, mh=mh)

    return strats


def run():
    t0 = time.time()
    print("=" * 70)
    print("  INTRADAY LAB — PHASE 2 (Focused Optimization)")
    print("=" * 70)

    syms = fetch_sp500()
    dfs = download_hourly(syms, NUM_STOCKS)

    print(f"\n  Precomputing indicators for {len(dfs)} stocks...")
    pre = {}
    for i, (sym, df) in enumerate(dfs.items()):
        try:
            pre[sym] = precompute(df)
            if (i + 1) % 20 == 0:
                print(f"    {i + 1}/{len(dfs)} done...")
        except Exception as e:
            print(f"    {sym} error: {e}")
    print(f"    {len(pre)} stocks ready")

    strats = gen_phase2()
    print(f"\n  Testing {len(strats)} Phase 2 variants...")

    conn = init_db()
    conn.execute("DELETE FROM strategies")
    conn.execute("DELETE FROM trades")
    conn.commit()

    saved = 0
    total_t = 0
    for i, s in enumerate(strats):
        all_trades = []
        for sym, sd in pre.items():
            all_trades.extend(test_phase2(sd, s))
        total_t += len(all_trades)
        if len(all_trades) >= 5:
            save(conn, s, all_trades)
            saved += 1
        if (i + 1) % 200 == 0:
            conn.commit()
            print(f"    {i + 1}/{len(strats)} tested | "
                  f"{saved} viable | {total_t:,} trades | "
                  f"{time.time() - t0:.0f}s")
    conn.commit()

    # Print results
    print(f"\n{'=' * 70}")
    print(f"  PHASE 2 COMPLETE  ({time.time() - t0:.0f}s)")
    print(f"{'=' * 70}")
    print(f"  Strategies tested:  {len(strats)}")
    print(f"  Viable (5+ trades): {saved}")
    print(f"  Total trades:       {total_t:,}")

    # Top 25 by PF
    print(f"\n{'=' * 70}")
    print(f"  TOP 25 BY PROFIT FACTOR (min 15 trades)")
    print(f"{'=' * 70}")
    rows = conn.execute("""
        SELECT family, params, total_trades, win_rate, profit_factor,
               avg_pnl, total_return, max_drawdown,
               target_exits, stop_exits, expiry_exits,
               best, worst
        FROM strategies WHERE total_trades >= 15 AND profit_factor > 1.0
        ORDER BY profit_factor DESC LIMIT 25
    """).fetchall()
    for rank, row in enumerate(rows, 1):
        fam, pj, nt, wr, pf, ap, ret, dd, te, se, ee, bst, wst = row
        p = json.loads(pj)
        extras = []
        if p.get('fib_level'): extras.append(f"Fib{p['fib_level']}")
        if p.get('require_ob'): extras.append("OB")
        if p.get('require_fvg'): extras.append("FVG")
        if p.get('require_hist'): extras.append("Hist")
        if p.get('min_score'): extras.append(f"S>={p['min_score']}")
        if p.get('strong_close'): extras.append("SC")
        ex = "+".join(extras) if extras else "—"
        print(f"\n  #{rank}  {fam} VP:{'/'.join(str(m) for m in p['vps'])}m "
              f"EZ:{p['ez']} Stop:{p['stop_pct']}% RSI<{p.get('rsi_max', 55)} "
              f"Hold:{p['mh']} +{ex}")
        print(f"       T:{nt}  WR:{wr:.1f}%  PF:{pf:.2f}  "
              f"AvgPnL:{ap:+.2f}%  Ret:{ret:+.1f}%  DD:{dd:.1f}%  "
              f"T/S/E:{te}/{se}/{ee}")

    # Top by return
    print(f"\n{'=' * 70}")
    print(f"  TOP 10 BY RETURN (min 50 trades)")
    print(f"{'=' * 70}")
    rows = conn.execute("""
        SELECT family, params, total_trades, win_rate, profit_factor,
               avg_pnl, total_return, max_drawdown,
               target_exits, stop_exits, expiry_exits
        FROM strategies WHERE total_trades >= 50
        ORDER BY total_return DESC LIMIT 10
    """).fetchall()
    for rank, row in enumerate(rows, 1):
        fam, pj, nt, wr, pf, ap, ret, dd, te, se, ee = row
        p = json.loads(pj)
        print(f"  #{rank} {fam} T:{nt} WR:{wr:.1f}% PF:{pf:.2f} "
              f"Ret:{ret:+.1f}% DD:{dd:.1f}%")

    # Best per family
    print(f"\n{'=' * 70}")
    print(f"  BEST PER FAMILY (by PF, min 15 trades)")
    print(f"{'=' * 70}")
    fams = conn.execute(
        "SELECT DISTINCT family FROM strategies WHERE total_trades >= 15"
    ).fetchall()
    for (fam,) in fams:
        row = conn.execute("""
            SELECT params, total_trades, win_rate, profit_factor,
                   avg_pnl, total_return, max_drawdown
            FROM strategies WHERE family=? AND total_trades>=15 AND profit_factor>0
            ORDER BY profit_factor DESC LIMIT 1
        """, (fam,)).fetchone()
        if row:
            pj, nt, wr, pf, ap, ret, dd = row
            p = json.loads(pj)
            vps = "/".join(str(m) for m in p["vps"])
            extras = []
            if p.get('fib_level'): extras.append(f"Fib{p['fib_level']}")
            if p.get('require_ob'): extras.append("OB")
            if p.get('require_hist'): extras.append("Hist")
            if p.get('strong_close'): extras.append("SC")
            if p.get('min_score'): extras.append(f"S>={p['min_score']}")
            ex = "+".join(extras) if extras else "—"
            print(f"\n  {fam}")
            print(f"    VP:{vps}m EZ:{p['ez']} Stop:{p['stop_pct']}% "
                  f"RSI<{p.get('rsi_max',55)} +{ex}")
            print(f"    T:{nt}  WR:{wr:.1f}%  PF:{pf:.2f}  "
                  f"Ret:{ret:+.1f}%  DD:{dd:.1f}%")

    conn.close()
    print(f"\n  Results saved to {DB2}")
    print("=" * 70)


if __name__ == "__main__":
    run()
