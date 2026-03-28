#!/usr/bin/env python3
"""Quick backtest of IntraDay V4 using the backtest engine with 30 stocks."""
import sys, os, signal
signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ignore Ctrl-C
os.chdir("/Users/ahmedmian/Desktop/outlookStocks")
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
import backtest

backtest._cancel.clear()
sys.stderr.write("Starting backtest (30 stocks, 5yr)...\n")
sys.stderr.flush()
r = backtest._run_backtest(period_years=5, num_stocks=30, strategy_filter="IntraDay")
sys.stderr.write("Backtest complete.\n")
sys.stderr.flush()

stats = r.get("stats", {})
by_sig = r.get("by_signal", [])
sig = next((s for s in by_sig if s.get("signal") == "IntraDay"), {})

lines = []
lines.append("=== BACKTEST RESULTS (IntraDay V4) ===")
lines.append(f"Total trades: {stats.get('total_trades', 0)}")
lines.append(f"Win rate: {stats.get('win_rate', 0):.1f}%")
lines.append(f"Profit factor: {stats.get('profit_factor', 0):.2f}")
lines.append(f"Total return: {stats.get('total_return', 0):.1f}%")
lines.append(f"Max DD: {stats.get('max_drawdown', 0):.1f}%")
lines.append(f"Avg win: {stats.get('avg_win', 0):.2f}%")
lines.append(f"Avg loss: {stats.get('avg_loss', 0):.2f}%")
if sig:
    lines.append(f"\nIntraDay signal breakdown:")
    lines.append(f"  Trades: {sig.get('trades', 0)}")
    lines.append(f"  WR: {sig.get('win_rate', 0):.1f}%")
    lines.append(f"  PF: {sig.get('profit_factor', 0):.2f}")
    lines.append(f"  Return: {sig.get('total_return', 0):.1f}%")
else:
    lines.append(f"\nNo IntraDay signal found")
    lines.append(f"Signals: {[s.get('signal') for s in by_sig]}")

output = "\n".join(lines)
with open("/Users/ahmedmian/Desktop/outlookStocks/results/bt_v4_final.txt", "w") as f:
    f.write(output + "\n")
print(output)
