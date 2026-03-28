#!/usr/bin/env python3
"""Run the official backtest engine for IntraDay V4 — 100 stocks, 5yr."""
import sys, os, signal
signal.signal(signal.SIGINT, signal.SIG_IGN)
os.chdir("/Users/ahmedmian/Desktop/outlookStocks")
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
import backtest

backtest._cancel.clear()
sys.stderr.write("Starting backtest (100 stocks, 5yr)...\n")
sys.stderr.flush()
r = backtest._run_backtest(period_years=5, num_stocks=100, strategy_filter="IntraDay")
sys.stderr.write("Backtest complete.\n")
sys.stderr.flush()

stats = r.get("stats", {})
by_sig = r.get("by_signal", [])
sig = next((s for s in by_sig if s.get("signal") == "IntraDay"), {})

lines = []
lines.append("=== BACKTEST RESULTS (IntraDay V4) — 100 stocks, 5yr ===")
lines.append(f"Total trades: {stats.get('total_trades', 0)}")
lines.append(f"Win rate: {stats.get('win_rate', 0):.1f}%")
lines.append(f"Profit factor: {stats.get('profit_factor', 0):.2f}")
lines.append(f"Total return: {stats.get('total_return_pct', 0):.1f}%")
lines.append(f"Max DD: {stats.get('max_drawdown_pct', 0):.1f}%")
lines.append(f"Avg win: +{stats.get('avg_win_pct', 0):.2f}%")
lines.append(f"Avg loss: {stats.get('avg_loss_pct', 0):.2f}%")
lines.append(f"Avg hold: {stats.get('avg_hold_days', 0):.1f} days")
lines.append(f"Expectancy: {stats.get('expectancy', 0):.2f}%")
lines.append(f"Target exits: {stats.get('target_exits', 0)}")
lines.append(f"Stop exits: {stats.get('stop_exits', 0)}")
lines.append(f"Expiry exits: {stats.get('expiry_exits', 0)}")
lines.append(f"Best trade: +{stats.get('best_trade_pct', 0):.2f}%")
lines.append(f"Worst trade: {stats.get('worst_trade_pct', 0):.2f}%")
lines.append(f"Win streak: {stats.get('max_win_streak', 0)}")
lines.append(f"Loss streak: {stats.get('max_loss_streak', 0)}")
if sig:
    lines.append(f"\nIntraDay signal breakdown:")
    lines.append(f"  Trades: {sig.get('trades', 0)}")
    lines.append(f"  WR: {sig.get('win_rate', 0):.1f}%")
    lines.append(f"  Avg PnL: {sig.get('avg_pnl', 0):.2f}%")
    lines.append(f"  Total PnL: {sig.get('total_pnl', 0):.1f}%")
    lines.append(f"  Avg RR: {sig.get('avg_rr', 0):.2f}")
else:
    lines.append(f"\nNo IntraDay signal found")
    lines.append(f"Signals: {[s.get('signal') for s in by_sig]}")

output = "\n".join(lines)
with open("/Users/ahmedmian/Desktop/outlookStocks/results/bt_v4_final.txt", "w") as f:
    f.write(output + "\n")
print(output)
