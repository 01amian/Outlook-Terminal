#!/usr/bin/env python3
"""Run the official backtest engine for IntraDay V4."""
import sys, os
os.chdir("/Users/ahmedmian/Desktop/outlookStocks")
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
import backtest

backtest._cancel.clear()
print("Starting backtest...", flush=True)
r = backtest._run_backtest(period_years=5, num_stocks=100, strategy_filter="IntraDay")
print("Backtest complete.", flush=True)
stats = r.get("stats", {})
by_sig = r.get("by_signal", [])
sig = next((s for s in by_sig if s.get("signal") == "IntraDay"), {})

with open("bt_v4_results.txt", "w") as f:
    f.write("=== BACKTEST RESULTS (IntraDay V4) ===\n")
    f.write(f"Total trades: {stats.get('total_trades', 0)}\n")
    f.write(f"Win rate: {stats.get('win_rate', 0):.1f}%\n")
    f.write(f"Profit factor: {stats.get('profit_factor', 0):.2f}\n")
    f.write(f"Total return: {stats.get('total_return', 0):.1f}%\n")
    f.write(f"Max DD: {stats.get('max_drawdown', 0):.1f}%\n")
    f.write(f"Avg win: {stats.get('avg_win', 0):.2f}%\n")
    f.write(f"Avg loss: {stats.get('avg_loss', 0):.2f}%\n")
    if sig:
        f.write(f"\nIntraDay signal breakdown:\n")
        f.write(f"  Trades: {sig.get('trades', 0)}\n")
        f.write(f"  WR: {sig.get('win_rate', 0):.1f}%\n")
        f.write(f"  PF: {sig.get('profit_factor', 0):.2f}\n")
        f.write(f"  Return: {sig.get('total_return', 0):.1f}%\n")
    else:
        f.write(f"\nNo IntraDay signal found in by_signal list\n")
        f.write(f"by_signal entries: {[s.get('signal') for s in by_sig]}\n")

print("Results written to bt_v4_results.txt", flush=True)
# Also print to stdout
with open("bt_v4_results.txt") as f:
    print(f.read())
