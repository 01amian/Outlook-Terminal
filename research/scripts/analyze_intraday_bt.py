#!/usr/bin/env python3
"""Analyze IntraDay backtest results in detail."""
import sys, os
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")

OUTPUT = "/Users/ahmedmian/Desktop/outlookStocks/intraday_analysis_results.txt"

from backtest import _run_backtest, _cancel
from collections import defaultdict

_cancel.clear()

lines = []
def p(s=""):
    lines.append(s)

p("Running IntraDay backtest...")
results = _run_backtest(period_years=1.0, num_stocks=100, strategy_filter="IntraDay")
trades = results["all_trades"]
stats = results["stats"]

p(f"Total: {len(trades)} trades")
p(f"WR: {stats['win_rate']}%  PF: {stats['profit_factor']}")
p(f"Avg win: {stats['avg_win_pct']:+.2f}%  Avg loss: {stats['avg_loss_pct']:+.2f}%")
p(f"Return: {stats['total_return_pct']:+.2f}%  DD: {stats['max_drawdown_pct']:.1f}%")
p()

# By score
by_score = defaultdict(list)
for t in trades:
    by_score[t["signal_score"]].append(t)

p("BY SCORE:")
for score in sorted(by_score.keys()):
    grp = by_score[score]
    total = len(grp)
    wins = sum(1 for t in grp if t["is_win"])
    wr = wins / total * 100 if total else 0
    avg_pnl = sum(t["pnl_pct"] for t in grp) / total if total else 0
    gross_w = sum(t["pnl_pct"] for t in grp if t["is_win"])
    gross_l = abs(sum(t["pnl_pct"] for t in grp if not t["is_win"]))
    pf = gross_w / gross_l if gross_l > 0 else 999
    p(f"  Score {score}: {total:3d} trades, WR={wr:5.1f}%, AvgPnL={avg_pnl:+.2f}%, PF={pf:.2f}")

# Risk/reward stats
p()
risks = [(t["entry_price"] - t["stop_price"]) / t["entry_price"] * 100 for t in trades]
rewards = [(t["target_price"] - t["entry_price"]) / t["entry_price"] * 100 for t in trades]
p(f"Avg risk (stop dist): {sum(risks)/len(risks):.2f}%")
p(f"Avg reward (target dist): {sum(rewards)/len(rewards):.2f}%")
p(f"Avg planned RR: {stats.get('avg_rr_planned', 0):.2f}")
p(f"Median risk: {sorted(risks)[len(risks)//2]:.2f}%")

# Exit reasons
exits = defaultdict(int)
for t in trades:
    exits[t["exit_reason"]] += 1
p()
p("EXIT REASONS:")
for reason, count in sorted(exits.items(), key=lambda x: -x[1]):
    pct = count / len(trades) * 100
    grp = [t for t in trades if t["exit_reason"] == reason]
    avg = sum(t["pnl_pct"] for t in grp) / len(grp)
    p(f"  {reason:15s}: {count:3d} ({pct:5.1f}%)  avg PnL={avg:+.2f}%")

# Winning trades characteristics
p()
winners = [t for t in trades if t["is_win"]]
losers = [t for t in trades if not t["is_win"]]
p(f"WINNERS ({len(winners)}):")
p(f"  Avg PnL: {sum(t['pnl_pct'] for t in winners)/len(winners):+.2f}%")
p(f"  Avg hold: {sum(t['hold_days'] for t in winners)/len(winners):.1f} days")
p(f"  Avg score: {sum(t['signal_score'] for t in winners)/len(winners):.0f}")

p(f"LOSERS ({len(losers)}):")
p(f"  Avg PnL: {sum(t['pnl_pct'] for t in losers)/len(losers):+.2f}%")
p(f"  Avg hold: {sum(t['hold_days'] for t in losers)/len(losers):.1f} days")
p(f"  Avg score: {sum(t['signal_score'] for t in losers)/len(losers):.0f}")

# Score threshold sweep
p()
p("SCORE THRESHOLD SWEEP:")
for min_score_raw in range(70, 100, 4):
    filtered = [t for t in trades if t["signal_score"] >= min_score_raw]
    if not filtered:
        continue
    n = len(filtered)
    w = sum(1 for t in filtered if t["is_win"])
    wr = w / n * 100
    gw = sum(t["pnl_pct"] for t in filtered if t["is_win"])
    gl = abs(sum(t["pnl_pct"] for t in filtered if not t["is_win"]))
    pf = gw / gl if gl > 0 else 999
    avg = sum(t["pnl_pct"] for t in filtered) / n
    p(f"  Score >= {min_score_raw}: {n:3d} trades, WR={wr:5.1f}%, PF={pf:.2f}, AvgPnL={avg:+.2f}%")

# Write results
with open(OUTPUT, "w") as f:
    f.write("\n".join(lines))
print(f"Results written to {OUTPUT}")
