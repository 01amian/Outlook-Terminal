"""Run Aura-only backtest and print results."""
import sys, os
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")

from backtest import _run_backtest, _set_progress, _cancel, _lock, _state

# Reset state
_cancel.clear()
with _lock:
    _state["running"] = True
    _state["progress"] = 0
    _state["error"] = None
    _state["results"] = None

print("Running Aura backtest (1 year, 100 stocks)...")
results = _run_backtest(period_years=1.0, num_stocks=100, strategy_filter="Aura")

if results and results.get("stats"):
    s = results["stats"]
    print(f"\n{'='*70}")
    print(f"AURA BACKTEST RESULTS")
    print(f"{'='*70}")
    print(f"Total Trades:    {s['total_trades']}")
    print(f"Win Rate:        {s['win_rate']:.1f}%")
    print(f"Avg Win:         +{s['avg_win_pct']:.2f}%")
    print(f"Avg Loss:        {s['avg_loss_pct']:.2f}%")
    print(f"Avg PnL:         {s['avg_pnl_pct']:+.2f}%")
    print(f"Profit Factor:   {s['profit_factor']:.2f}")
    print(f"Expectancy:      {s['expectancy']:+.2f}%")
    print(f"Best Trade:      +{s['best_trade_pct']:.2f}%")
    print(f"Worst Trade:     {s['worst_trade_pct']:.2f}%")
    print(f"Avg Hold Days:   {s['avg_hold_days']:.1f}")
    print(f"Target Exits:    {s['target_exits']}")
    print(f"Stop Exits:      {s['stop_exits']}")
    print(f"Expiry Exits:    {s['expiry_exits']}")
    print(f"Starting:        ${s['starting_balance']:,.0f}")
    print(f"Ending:          ${s['ending_balance']:,.2f}")
    print(f"Total Return:    {s['total_return_pct']:+.2f}%")
    print(f"Max Drawdown:    {s['max_drawdown_pct']:.1f}%")
    print(f"Max Win Streak:  {s['max_win_streak']}")
    print(f"Max Loss Streak: {s['max_loss_streak']}")

    # Show individual trades
    trade_keys = [k for k in results.keys() if k != 'stats']
    print(f"\nResult keys: {trade_keys}")
    if results.get("trades"):
        print(f"Trade count: {len(results['trades'])}")
        if results['trades']:
            print(f"Trade keys: {results['trades'][0].keys()}")
    elif results.get("all_trades"):
        print(f"all_trades count: {len(results['all_trades'])}")
        if results['all_trades']:
            print(f"Trade keys: {results['all_trades'][0].keys()}")
            by_pnl = sorted(results["all_trades"], key=lambda t: t.get("pnl_pct", 0), reverse=True)
        targets = [t for t in by_pnl if t.get("exit_reason") == "target"]
        stops = [t for t in by_pnl if t.get("exit_reason") == "stop"]
        expiry_wins = [t for t in by_pnl if t.get("exit_reason") == "expiry" and t.get("pnl_pct",0) > 0]
        expiry_loss = [t for t in by_pnl if t.get("exit_reason") == "expiry" and t.get("pnl_pct",0) <= 0]
        print(f"\n  TARGET EXITS ({len(targets)} trades):")
        for t in targets:
            print(f"    {t.get('symbol',''):6s} {t.get('entry_date','')} -> {t.get('exit_date','')} "
                  f"+{t.get('pnl_pct',0):.2f}% ({t.get('hold_days',0)}d)")
        print(f"\n  STOP EXITS ({len(stops)} trades):")
        for t in stops:
            print(f"    {t.get('symbol',''):6s} {t.get('entry_date','')} -> {t.get('exit_date','')} "
                  f"{t.get('pnl_pct',0):.2f}% ({t.get('hold_days',0)}d)")
        print(f"\n  EXPIRY WINS ({len(expiry_wins)} trades):")
        for t in expiry_wins:
            print(f"    {t.get('symbol',''):6s} {t.get('entry_date','')} -> {t.get('exit_date','')} "
                  f"+{t.get('pnl_pct',0):.2f}% ({t.get('hold_days',0)}d)")
        print(f"\n  EXPIRY LOSSES ({len(expiry_loss)} trades):")
        for t in expiry_loss:
            print(f"    {t.get('symbol',''):6s} {t.get('entry_date','')} -> {t.get('exit_date','')} "
                  f"{t.get('pnl_pct',0):.2f}% ({t.get('hold_days',0)}d)")
else:
    print("No results returned!")
