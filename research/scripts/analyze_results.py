"""Deep analysis of strategy lab results to extract winning parameters."""
import sqlite3, json

conn = sqlite3.connect('strategy_lab.db')
conn.row_factory = sqlite3.Row

print("="*100)
print("STRATEGY LAB — COMPLETE ANALYSIS")
print(f"Total strategies tested: {conn.execute('SELECT total_strategies_tested FROM progress').fetchone()[0]}")
print(f"Total trades simulated: {conn.execute('SELECT total_trades_simulated FROM progress').fetchone()[0]}")
print("="*100)

# 1. Family-level summary
print("\n" + "="*100)
print("STRATEGY FAMILY PERFORMANCE (sp500 only, min 20 trades)")
print(f"{'Family':25s} {'Runs':>6s} {'AvgWR':>7s} {'MaxWR':>7s} {'AvgPF':>7s} {'MaxPF':>7s} {'AvgRet':>8s} {'MaxRet':>8s} {'AvgDD':>7s} {'MinDD':>7s}")
print("-"*100)
rows = conn.execute("""
    SELECT s.family,
           COUNT(*) as runs,
           ROUND(AVG(r.win_rate),1) as avg_wr,
           ROUND(MAX(r.win_rate),1) as max_wr,
           ROUND(AVG(r.profit_factor),2) as avg_pf,
           ROUND(MAX(r.profit_factor),2) as max_pf,
           ROUND(AVG(r.total_return_pct),1) as avg_ret,
           ROUND(MAX(r.total_return_pct),1) as max_ret,
           ROUND(AVG(r.max_drawdown_pct),1) as avg_dd,
           ROUND(MIN(r.max_drawdown_pct),1) as min_dd,
           SUM(r.total_trades) as total_trades
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20 AND r.universe='sp500'
    GROUP BY s.family
    ORDER BY avg_pf DESC
""").fetchall()
for r in rows:
    print(f"{r['family']:25s} {r['runs']:6d} {r['avg_wr']:6.1f}% {r['max_wr']:6.1f}% "
          f"{r['avg_pf']:7.2f} {r['max_pf']:7.2f} {r['avg_ret']:7.1f}% {r['max_ret']:7.1f}% "
          f"{r['avg_dd']:6.1f}% {r['min_dd']:6.1f}%")

# 2. Top 30 overall winners
print("\n" + "="*100)
print("TOP 30 STRATEGIES OVERALL (sp500, min 20 trades, sorted by PF)")
print(f"{'Name':25s} {'Trades':>6s} {'WR':>6s} {'PF':>6s} {'Ret':>8s} {'DD':>6s} {'Exp':>6s} {'Sharpe':>7s} {'Params'}")
print("-"*100)
rows = conn.execute("""
    SELECT s.name, s.params, r.total_trades, r.win_rate, r.profit_factor,
           r.total_return_pct, r.max_drawdown_pct, r.expectancy, r.sharpe_ratio,
           r.avg_pnl_pct, r.target_exits, r.stop_exits, r.expiry_exits
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20 AND r.universe='sp500'
    ORDER BY r.profit_factor DESC LIMIT 30
""").fetchall()
for r in rows:
    p = json.loads(r['params'])
    short_params = ", ".join(f"{k}={v}" for k,v in sorted(p.items()))
    print(f"{r['name']:25s} {r['total_trades']:6d} {r['win_rate']:5.1f}% {r['profit_factor']:6.2f} "
          f"{r['total_return_pct']:7.1f}% {r['max_drawdown_pct']:5.1f}% {r['expectancy']:5.2f} "
          f"{r['sharpe_ratio']:7.3f}  {short_params[:80]}")

# 3. Top strategies with >= 50 trades (more statistically significant)
print("\n" + "="*100)
print("TOP 20 HIGH-VOLUME STRATEGIES (sp500, min 50 trades, sorted by PF)")
print(f"{'Name':25s} {'Trades':>6s} {'WR':>6s} {'PF':>6s} {'Ret':>8s} {'DD':>6s} {'Exp':>6s} {'TgtEx':>5s} {'StpEx':>5s}")
print("-"*100)
rows = conn.execute("""
    SELECT s.name, s.params, r.total_trades, r.win_rate, r.profit_factor,
           r.total_return_pct, r.max_drawdown_pct, r.expectancy,
           r.target_exits, r.stop_exits, r.expiry_exits
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 50 AND r.universe='sp500'
    ORDER BY r.profit_factor DESC LIMIT 20
""").fetchall()
for r in rows:
    print(f"{r['name']:25s} {r['total_trades']:6d} {r['win_rate']:5.1f}% {r['profit_factor']:6.2f} "
          f"{r['total_return_pct']:7.1f}% {r['max_drawdown_pct']:5.1f}% {r['expectancy']:5.2f} "
          f"{r['target_exits']:5d} {r['stop_exits']:5d}")

# 4. Winning parameter analysis for Double Bottom
print("\n" + "="*100)
print("DOUBLE BOTTOM — PARAMETER ANALYSIS (top 20 by PF, sp500, min 20 trades)")
print("-"*100)
rows = conn.execute("""
    SELECT s.params, r.total_trades, r.win_rate, r.profit_factor,
           r.total_return_pct, r.max_drawdown_pct, r.expectancy, r.avg_pnl_pct
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20 AND r.universe='sp500'
      AND s.family='double_bottom'
    ORDER BY r.profit_factor DESC LIMIT 20
""").fetchall()
for r in rows:
    p = json.loads(r['params'])
    print(f"  T:{r['total_trades']:3d} WR:{r['win_rate']:5.1f}% PF:{r['profit_factor']:5.2f} "
          f"Ret:{r['total_return_pct']:7.1f}% DD:{r['max_drawdown_pct']:5.1f}% "
          f"AvgPnl:{r['avg_pnl_pct']:5.2f}% | "
          f"lookback={p.get('lookback')} tol={p.get('tolerance_pct')} rsi<{p.get('rsi_max')} "
          f"stop_m={p.get('stop_mult')} rr>={p.get('min_rr')} hold<={p.get('max_hold')}")

# 5. Best sector performance
print("\n" + "="*100)
print("BEST STRATEGIES BY SECTOR (min 20 trades, top per sector)")
print("-"*100)
sectors = conn.execute("""
    SELECT DISTINCT r.universe FROM backtest_runs r
    WHERE r.universe LIKE 'sector:%' AND r.status='done' AND r.total_trades >= 20
    ORDER BY r.universe
""").fetchall()
for sec in sectors:
    best = conn.execute("""
        SELECT s.name, s.family, r.total_trades, r.win_rate, r.profit_factor,
               r.total_return_pct, r.max_drawdown_pct
        FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
        WHERE r.status='done' AND r.total_trades >= 20 AND r.universe=?
        ORDER BY r.profit_factor DESC LIMIT 3
    """, (sec['universe'],)).fetchall()
    if best:
        print(f"\n  {sec['universe']}:")
        for b in best:
            print(f"    {b['name']:25s} T:{b['total_trades']:4d} WR:{b['win_rate']:5.1f}% "
                  f"PF:{b['profit_factor']:5.2f} Ret:{b['total_return_pct']:7.1f}% DD:{b['max_drawdown_pct']:5.1f}%")

# 6. Strategies meeting the 65% WR, 1:3 RR target
print("\n" + "="*100)
print("STRATEGIES MEETING TARGET: WR>=55% AND PF>=2.0 AND min 20 trades")
print("-"*100)
rows = conn.execute("""
    SELECT s.name, s.family, s.params, r.universe, r.total_trades, r.win_rate,
           r.profit_factor, r.total_return_pct, r.max_drawdown_pct, r.expectancy,
           r.avg_pnl_pct, r.sharpe_ratio
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20 AND r.win_rate >= 55 AND r.profit_factor >= 2.0
    ORDER BY r.profit_factor DESC
""").fetchall()
print(f"Found: {len(rows)} strategies meeting criteria")
for r in rows[:40]:
    p = json.loads(r['params'])
    print(f"  {r['name']:25s} {r['universe']:25s} T:{r['total_trades']:4d} "
          f"WR:{r['win_rate']:5.1f}% PF:{r['profit_factor']:5.2f} "
          f"Ret:{r['total_return_pct']:7.1f}% DD:{r['max_drawdown_pct']:5.1f}% "
          f"Exp:{r['expectancy']:5.2f}")

conn.close()
