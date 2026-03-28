import sqlite3
conn = sqlite3.connect('strategy_lab.db')
conn.row_factory = sqlite3.Row

print('='*90)
print('TOP 15 STRATEGIES BY PROFIT FACTOR (min 20 trades)')
print('='*90)
rows = conn.execute("""
    SELECT s.name, s.family, r.universe, r.total_trades, r.wins, r.win_rate,
           r.profit_factor, r.total_return_pct, r.max_drawdown_pct, r.expectancy
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20
    ORDER BY r.profit_factor DESC LIMIT 15
""").fetchall()
for r in rows:
    print(f"{r['name']:25s} {r['family']:18s} {r['universe']:25s} "
          f"T:{r['total_trades']:4d} WR:{r['win_rate']:5.1f}% PF:{r['profit_factor']:6.2f} "
          f"Ret:{r['total_return_pct']:7.1f}% DD:{r['max_drawdown_pct']:5.1f}%")

print()
print('TOP 10 BY WIN RATE (min 20 trades)')
print('='*90)
rows2 = conn.execute("""
    SELECT s.name, s.family, r.universe, r.total_trades, r.win_rate,
           r.profit_factor, r.total_return_pct, r.max_drawdown_pct
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20
    ORDER BY r.win_rate DESC LIMIT 10
""").fetchall()
for r in rows2:
    print(f"{r['name']:25s} {r['family']:18s} {r['universe']:25s} "
          f"T:{r['total_trades']:4d} WR:{r['win_rate']:5.1f}% PF:{r['profit_factor']:6.2f} "
          f"Ret:{r['total_return_pct']:7.1f}% DD:{r['max_drawdown_pct']:5.1f}%")

print()
print('STRATEGIES WITH WR >= 60% AND PF >= 1.5 AND min 20 trades')
print('='*90)
rows3 = conn.execute("""
    SELECT s.name, s.family, r.universe, r.total_trades, r.win_rate,
           r.profit_factor, r.total_return_pct, r.max_drawdown_pct, r.expectancy
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 20 AND r.win_rate >= 60 AND r.profit_factor >= 1.5
    ORDER BY r.profit_factor DESC LIMIT 20
""").fetchall()
print(f"Found: {len(rows3)} strategies meeting criteria")
for r in rows3:
    print(f"{r['name']:25s} {r['family']:18s} {r['universe']:25s} "
          f"T:{r['total_trades']:4d} WR:{r['win_rate']:5.1f}% PF:{r['profit_factor']:6.2f} "
          f"Ret:{r['total_return_pct']:7.1f}% DD:{r['max_drawdown_pct']:5.1f}% E:{r['expectancy']:5.2f}")

print()
print('OVERALL PROGRESS')
print('='*90)
p = conn.execute("SELECT * FROM progress WHERE id=1").fetchone()
if p:
    print(f"Status: {p['status']}")
    print(f"Strategies tested: {p['total_strategies_tested']}")
    print(f"Trades simulated: {p['total_trades_simulated']}")
    print(f"Currently: {p['current_strategy']}")

conn.close()
