"""Extract winning parameters for the top families."""
import sqlite3, json

conn = sqlite3.connect('strategy_lab.db')
conn.row_factory = sqlite3.Row

# RSI Oversold EMA top performers
print("RSI OVERSOLD EMA — TOP 10 (sp500, min 20 trades)")
print("="*100)
rows = conn.execute("""
    SELECT s.params, r.total_trades, r.win_rate, r.profit_factor,
           r.total_return_pct, r.max_drawdown_pct, r.avg_pnl_pct, r.expectancy,
           r.target_exits, r.stop_exits, r.expiry_exits
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20 AND r.universe='sp500'
      AND s.family='rsi_oversold_ema'
    ORDER BY r.profit_factor DESC LIMIT 10
""").fetchall()
for r in rows:
    p = json.loads(r['params'])
    print(f"  T:{r['total_trades']:3d} WR:{r['win_rate']:5.1f}% PF:{r['profit_factor']:5.2f} "
          f"Ret:{r['total_return_pct']:7.1f}% DD:{r['max_drawdown_pct']:5.1f}% "
          f"AvgPnl:{r['avg_pnl_pct']:5.2f}% Tgt:{r['target_exits']} Stp:{r['stop_exits']} Exp:{r['expiry_exits']} | "
          f"ema={p.get('ema_key')} rsi<{p.get('rsi_max')} prox={p.get('proximity_pct')} "
          f"stop_m={p.get('stop_mult')} rr>={p.get('min_rr')} hold<={p.get('max_hold')}")

# Power Trend with most trades/best performance
print("\nPOWER TREND — TOP 10 (sp500, min 20 trades)")
print("="*100)
rows = conn.execute("""
    SELECT s.params, r.total_trades, r.win_rate, r.profit_factor,
           r.total_return_pct, r.max_drawdown_pct, r.avg_pnl_pct,
           r.target_exits, r.stop_exits, r.expiry_exits
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20 AND r.universe='sp500'
      AND s.family='power_trend'
    ORDER BY r.profit_factor DESC LIMIT 10
""").fetchall()
for r in rows:
    p = json.loads(r['params'])
    print(f"  T:{r['total_trades']:3d} WR:{r['win_rate']:5.1f}% PF:{r['profit_factor']:5.2f} "
          f"Ret:{r['total_return_pct']:7.1f}% DD:{r['max_drawdown_pct']:5.1f}% "
          f"Tgt:{r['target_exits']} Stp:{r['stop_exits']} Exp:{r['expiry_exits']} | "
          f"fast={p.get('fast_ema')} mid={p.get('mid_ema')} rsi={p.get('rsi_min')}-{p.get('rsi_max')} "
          f"stop_m={p.get('stop_mult')} rr>={p.get('min_rr')} hold<={p.get('max_hold')}")

# EMA Pullback best performers  
print("\nEMA PULLBACK — TOP 10 (sp500, min 20 trades)")
print("="*100)
rows = conn.execute("""
    SELECT s.params, r.total_trades, r.win_rate, r.profit_factor,
           r.total_return_pct, r.max_drawdown_pct, r.avg_pnl_pct,
           r.target_exits, r.stop_exits, r.expiry_exits
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20 AND r.universe='sp500'
      AND s.family='ema_pullback'
    ORDER BY r.profit_factor DESC LIMIT 10
""").fetchall()
for r in rows:
    p = json.loads(r['params'])
    print(f"  T:{r['total_trades']:3d} WR:{r['win_rate']:5.1f}% PF:{r['profit_factor']:5.2f} "
          f"Ret:{r['total_return_pct']:7.1f}% DD:{r['max_drawdown_pct']:5.1f}% "
          f"Tgt:{r['target_exits']} Stp:{r['stop_exits']} Exp:{r['expiry_exits']} | "
          f"fast={p.get('fast_ema')} slow={p.get('slow_ema')} rsi<{p.get('rsi_max')} "
          f"prox={p.get('proximity_pct')} stop_m={p.get('stop_mult')} rr>={p.get('min_rr')} "
          f"trail={p.get('trail')} hold<={p.get('max_hold')}")

# Top Double Bottom individual trades analysis
print("\nDOUBLE BOTTOM (BEST VARIANT) — SAMPLE TRADES")
print("="*100)
# Get the run_id for the best double bottom
best_run = conn.execute("""
    SELECT r.id FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20 AND r.universe='sp500'
      AND s.family='double_bottom'
    ORDER BY r.profit_factor DESC LIMIT 1
""").fetchone()
if best_run:
    trades = conn.execute("""
        SELECT symbol, entry_date, exit_date, ROUND(entry_price,2) as entry,
               ROUND(exit_price,2) as exit, ROUND(pnl_pct,2) as pnl, exit_reason, hold_days
        FROM trades WHERE run_id=?
        ORDER BY entry_date
    """, (best_run['id'],)).fetchall()
    for t in trades:
        pnl_str = f"+{t['pnl']:.2f}%" if t['pnl'] > 0 else f"{t['pnl']:.2f}%"
        print(f"  {t['symbol']:6s} {t['entry_date']} -> {t['exit_date']} "
              f"${t['entry']:8.2f} -> ${t['exit']:8.2f} {pnl_str:>8s} "
              f"({t['exit_reason']}, {t['hold_days']}d)")

conn.close()
