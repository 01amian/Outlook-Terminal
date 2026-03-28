#!/usr/bin/env python3
"""Test IntraDay strategy backtest."""
import sys
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
from backtest import _run_backtest, _cancel

print("Running IntraDay backtest (1 year, 100 stocks)...")
_cancel.clear()
results = _run_backtest(period_years=1.0, num_stocks=100, strategy_filter="IntraDay")

by_signal = results.get("by_signal", [])
summary = next((s for s in by_signal if s.get("signal") == "IntraDay"), {})

trades = results.get("all_trades", [])
stats = results.get("stats", {})
config = results.get("config", {})

print(f"\n{'=' * 70}")
print(f"INTRADAY BACKTEST RESULTS")
print(f"{'=' * 70}")
print(f"Total Trades:    {stats.get('total_trades', len(trades))}")
print(f"Win Rate:        {stats.get('win_rate', 0):.1f}%")
print(f"Avg Win:         {stats.get('avg_win_pct', 0):+.2f}%")
print(f"Avg Loss:        {stats.get('avg_loss_pct', 0):+.2f}%")
print(f"Avg PnL:         {stats.get('avg_pnl_pct', 0):+.2f}%")
print(f"Profit Factor:   {stats.get('profit_factor', 0):.2f}")
print(f"Expectancy:      {stats.get('expectancy', 0):+.2f}%")
print(f"Best Trade:      {stats.get('best_trade_pct', 0):+.2f}%")
print(f"Worst Trade:     {stats.get('worst_trade_pct', 0):+.2f}%")
print(f"Avg Hold Days:   {stats.get('avg_hold_days', 0):.1f}")

te = sum(1 for t in trades if t.get('exit_reason') == 'target')
se = sum(1 for t in trades if t.get('exit_reason') == 'stop')
ee = sum(1 for t in trades if t.get('exit_reason') in ('expiry_win', 'expiry_loss'))
print(f"Target Exits:    {te}")
print(f"Stop Exits:      {se}")
print(f"Expiry Exits:    {ee}")

print(f"Starting:        $100,000")
print(f"Ending:          ${stats.get('ending_balance', 100000):,.2f}")
print(f"Total Return:    {stats.get('total_return_pct', 0):+.2f}%")
print(f"Max Drawdown:    {stats.get('max_drawdown_pct', 0):.1f}%")
print(f"Max Win Streak:  {stats.get('max_win_streak', 0)}")
print(f"Max Loss Streak: {stats.get('max_loss_streak', 0)}")

if summary:
    print(f"\nBy-Signal Summary: {summary.get('trades',0)} trades, "
          f"{summary.get('win_rate',0):.1f}% WR, "
          f"{summary.get('avg_pnl',0):+.2f}% avg PnL, "
          f"{summary.get('total_pnl',0):+.2f}% total PnL")

if trades:
    target_t = [t for t in trades if t.get('exit_reason') == 'target']
    stop_t = [t for t in trades if t.get('exit_reason') == 'stop']
    exp_w = [t for t in trades if t.get('exit_reason') == 'expiry_win']
    exp_l = [t for t in trades if t.get('exit_reason') == 'expiry_loss']

    for label, group in [("TARGET EXITS", target_t), ("STOP EXITS", stop_t),
                          ("EXPIRY WINS", exp_w), ("EXPIRY LOSSES", exp_l)]:
        print(f"\n  {label} ({len(group)} trades):")
        for t in sorted(group, key=lambda x: -x.get('pnl_pct', 0)):
            print(f"    {t['symbol']:6s} {t.get('entry_date','?')} -> {t.get('exit_date','?')} "
                  f"{t.get('pnl_pct',0):+.2f}% ({t.get('hold_days',0):.0f}d)")
