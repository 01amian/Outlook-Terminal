"""
Deep trade-level analysis: what conditions make a trade WIN vs LOSE?
Analyze every single trade from the top strategies to find the edge.
"""
import sqlite3, json, statistics

conn = sqlite3.connect('strategy_lab.db')
conn.row_factory = sqlite3.Row

# Get ALL trades from top 50 double_bottom strategies (sp500)
print("="*100)
print("DEEP TRADE ANALYSIS — What makes a Double Bottom trade WIN vs LOSE?")
print("="*100)

top_runs = conn.execute("""
    SELECT r.id, s.params, r.win_rate, r.profit_factor, r.total_trades
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 10 AND r.universe='sp500'
      AND s.family='double_bottom'
    ORDER BY r.profit_factor DESC LIMIT 20
""").fetchall()

print(f"\nAnalyzing trades from top {len(top_runs)} Double Bottom variants...\n")

# Collect all trades
all_wins = []
all_losses = []
all_expiry = []
all_trades = []

for run in top_runs:
    trades = conn.execute("""
        SELECT symbol, entry_date, exit_date, entry_price, exit_price,
               pnl_pct, exit_reason, hold_days
        FROM trades WHERE run_id=?
    """, (run['id'],)).fetchall()
    for t in trades:
        trade = dict(t)
        trade['params'] = json.loads(run['params'])
        all_trades.append(trade)
        if t['pnl_pct'] > 0:
            all_wins.append(trade)
        else:
            all_losses.append(trade)
        if t['exit_reason'] == 'expiry':
            all_expiry.append(trade)

# Deduplicate by (symbol, entry_date) to avoid counting same trade from similar params
seen = set()
unique_wins = []
unique_losses = []
unique_expiry = []
unique_all = []
for t in all_trades:
    key = (t['symbol'], t['entry_date'])
    if key not in seen:
        seen.add(key)
        unique_all.append(t)
        if t['pnl_pct'] > 0:
            unique_wins.append(t)
        else:
            unique_losses.append(t)
        if t['exit_reason'] == 'expiry':
            unique_expiry.append(t)

print(f"Unique trades: {len(unique_all)} ({len(unique_wins)} wins, {len(unique_losses)} losses)")
print(f"Expiry exits: {len(unique_expiry)} ({len(unique_expiry)/max(len(unique_all),1)*100:.0f}%)")

# Exit reason breakdown
targets = [t for t in unique_all if t['exit_reason'] == 'target']
stops = [t for t in unique_all if t['exit_reason'] == 'stop']
expiry = [t for t in unique_all if t['exit_reason'] == 'expiry']
print(f"\nExit breakdown: {len(targets)} target ({len(targets)/max(len(unique_all),1)*100:.0f}%), "
      f"{len(stops)} stop ({len(stops)/max(len(unique_all),1)*100:.0f}%), "
      f"{len(expiry)} expiry ({len(expiry)/max(len(unique_all),1)*100:.0f}%)")

# Avg PnL by exit reason
if targets:
    print(f"  Target exits avg PnL: +{statistics.mean([t['pnl_pct'] for t in targets]):.2f}%")
if stops:
    print(f"  Stop exits avg PnL: {statistics.mean([t['pnl_pct'] for t in stops]):.2f}%")
if expiry:
    print(f"  Expiry exits avg PnL: {statistics.mean([t['pnl_pct'] for t in expiry]):.2f}%")

# Hold days analysis
print(f"\n--- HOLD DAYS ANALYSIS ---")
win_holds = [t['hold_days'] for t in unique_wins]
loss_holds = [t['hold_days'] for t in unique_losses]
if win_holds:
    print(f"  Winners avg hold: {statistics.mean(win_holds):.1f} days (median {statistics.median(win_holds):.0f})")
if loss_holds:
    print(f"  Losers avg hold:  {statistics.mean(loss_holds):.1f} days (median {statistics.median(loss_holds):.0f})")

# Which symbols win the most?
print(f"\n--- SYMBOL ANALYSIS (which stocks win?) ---")
from collections import Counter
win_syms = Counter(t['symbol'] for t in unique_wins)
loss_syms = Counter(t['symbol'] for t in unique_losses)
# Combined win rate per symbol
sym_stats = {}
for t in unique_all:
    s = t['symbol']
    if s not in sym_stats:
        sym_stats[s] = {'wins': 0, 'losses': 0, 'total_pnl': 0}
    if t['pnl_pct'] > 0:
        sym_stats[s]['wins'] += 1
    else:
        sym_stats[s]['losses'] += 1
    sym_stats[s]['total_pnl'] += t['pnl_pct']

# Top winning symbols
top_win_syms = sorted(sym_stats.items(), key=lambda x: x[1]['total_pnl'], reverse=True)[:15]
print("  Best symbols (by total PnL):")
for s, st in top_win_syms:
    total = st['wins'] + st['losses']
    wr = st['wins'] / total * 100 if total > 0 else 0
    print(f"    {s:6s}: {total} trades, {wr:.0f}% WR, total PnL: +{st['total_pnl']:.1f}%")

# Bottom symbols
bottom_syms = sorted(sym_stats.items(), key=lambda x: x[1]['total_pnl'])[:10]
print("  Worst symbols (by total PnL):")
for s, st in bottom_syms:
    total = st['wins'] + st['losses']
    wr = st['wins'] / total * 100 if total > 0 else 0
    print(f"    {s:6s}: {total} trades, {wr:.0f}% WR, total PnL: {st['total_pnl']:.1f}%")

# Entry month analysis
print(f"\n--- SEASONALITY (which months win?) ---")
from collections import defaultdict
month_stats = defaultdict(lambda: {'wins': 0, 'losses': 0, 'pnl': []})
for t in unique_all:
    try:
        month = t['entry_date'][:7]  # YYYY-MM
        if t['pnl_pct'] > 0:
            month_stats[month]['wins'] += 1
        else:
            month_stats[month]['losses'] += 1
        month_stats[month]['pnl'].append(t['pnl_pct'])
    except:
        pass

for month in sorted(month_stats.keys()):
    s = month_stats[month]
    total = s['wins'] + s['losses']
    wr = s['wins'] / total * 100 if total > 0 else 0
    avg = statistics.mean(s['pnl']) if s['pnl'] else 0
    print(f"  {month}: {total:3d} trades, {wr:5.1f}% WR, avg PnL: {avg:+.2f}%")

# ====================================================================
# Now analyze ALL families to find what CONDITIONS lead to good trades
# ====================================================================
print("\n" + "="*100)
print("CROSS-STRATEGY ANALYSIS — Which families actually work in backtest?")
print("="*100)

families = conn.execute("""
    SELECT s.family,
           COUNT(*) as cnt,
           AVG(r.win_rate) as avg_wr,
           AVG(r.profit_factor) as avg_pf,
           AVG(r.total_return_pct) as avg_ret,
           MAX(r.profit_factor) as max_pf,
           MAX(r.total_return_pct) as max_ret,
           AVG(r.total_trades) as avg_trades,
           AVG(r.target_exits*1.0/NULLIF(r.total_trades,0)) as avg_target_pct,
           AVG(r.stop_exits*1.0/NULLIF(r.total_trades,0)) as avg_stop_pct,
           AVG(r.expiry_exits*1.0/NULLIF(r.total_trades,0)) as avg_expiry_pct
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 15 AND r.universe='sp500'
    GROUP BY s.family
    ORDER BY avg_pf DESC
""").fetchall()

print(f"\n{'Family':<20} {'AvgPF':>6} {'AvgWR':>6} {'AvgRet':>8} {'MaxPF':>6} "
      f"{'AvgTrades':>9} {'%Target':>7} {'%Stop':>6} {'%Expiry':>7}")
print("-"*90)
for f in families:
    print(f"{f['family']:<20} {f['avg_pf']:6.2f} {f['avg_wr']:5.1f}% {f['avg_ret']:+7.1f}% "
          f"{f['max_pf']:6.2f} {f['avg_trades']:8.0f} "
          f"{f['avg_target_pct']*100:6.1f}% {f['avg_stop_pct']*100:5.1f}% {f['avg_expiry_pct']*100:6.1f}%")

# Find the BEST single strategy variants across ALL families
print("\n" + "="*100)
print("TOP 20 STRATEGIES ACROSS ALL FAMILIES (min 30 trades, sp500)")
print("="*100)
top_all = conn.execute("""
    SELECT s.family, s.params, r.total_trades, r.win_rate, r.profit_factor,
           r.total_return_pct, r.max_drawdown_pct, r.avg_pnl_pct, r.expectancy,
           r.target_exits, r.stop_exits, r.expiry_exits,
           r.target_exits*1.0/r.total_trades as target_rate
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 30 AND r.universe='sp500'
    ORDER BY r.profit_factor DESC LIMIT 20
""").fetchall()
for i, r in enumerate(top_all, 1):
    p = json.loads(r['params'])
    pstr = ", ".join(f"{k}={v}" for k,v in p.items())
    print(f"\n  #{i} [{r['family']}] T:{r['total_trades']} WR:{r['win_rate']:.1f}% "
          f"PF:{r['profit_factor']:.2f} Ret:{r['total_return_pct']:+.1f}% DD:{r['max_drawdown_pct']:.1f}% "
          f"AvgPnl:{r['avg_pnl_pct']:+.2f}% "
          f"Tgt:{r['target_exits']}({r['target_rate']*100:.0f}%) Stp:{r['stop_exits']} Exp:{r['expiry_exits']}")
    print(f"       {pstr}")

# Now look at strategies with HIGH TARGET EXIT RATE (meaning the strategy 
# consistently hits its target, not expiring)
print("\n" + "="*100)
print("HIGHEST TARGET HIT RATE (min 30 trades) — Smart entries")
print("="*100)
smart = conn.execute("""
    SELECT s.family, s.params, r.total_trades, r.win_rate, r.profit_factor,
           r.total_return_pct, r.max_drawdown_pct,
           r.target_exits, r.stop_exits, r.expiry_exits,
           r.target_exits*1.0/r.total_trades as target_rate,
           r.stop_exits*1.0/r.total_trades as stop_rate,
           r.expiry_exits*1.0/r.total_trades as expiry_rate
    FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 30 AND r.universe='sp500'
      AND r.profit_factor >= 1.0
    ORDER BY target_rate DESC LIMIT 20
""").fetchall()
for i, r in enumerate(smart, 1):
    p = json.loads(r['params'])
    pstr = ", ".join(f"{k}={v}" for k,v in p.items())
    print(f"\n  #{i} [{r['family']}] T:{r['total_trades']} WR:{r['win_rate']:.1f}% "
          f"PF:{r['profit_factor']:.2f} Ret:{r['total_return_pct']:+.1f}% "
          f"Target:{r['target_rate']*100:.0f}% Stop:{r['stop_rate']*100:.0f}% Expiry:{r['expiry_rate']*100:.0f}%")
    print(f"       {pstr}")

# Volume analysis — do high-volume entries perform better?
print("\n" + "="*100)
print("DOUBLE BOTTOM: PER-TRADE PnL DISTRIBUTION")
print("="*100)
# Get trades from the best variant
best = conn.execute("""
    SELECT r.id FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 15 AND r.universe='sp500'
      AND s.family='double_bottom'
    ORDER BY r.total_return_pct DESC LIMIT 1
""").fetchone()
if best:
    trades = conn.execute("SELECT * FROM trades WHERE run_id=? ORDER BY pnl_pct DESC", (best['id'],)).fetchall()
    pnls = [t['pnl_pct'] for t in trades]
    print(f"  N={len(pnls)}")
    if pnls:
        print(f"  Mean: {statistics.mean(pnls):+.2f}%")
        print(f"  Median: {statistics.median(pnls):+.2f}%")
        print(f"  StdDev: {statistics.stdev(pnls):.2f}%")
        print(f"  Max win: +{max(pnls):.2f}%")
        print(f"  Max loss: {min(pnls):.2f}%")
        # Buckets
        buckets = {'big_win(>5%)': 0, 'med_win(2-5%)': 0, 'small_win(0-2%)': 0,
                   'small_loss(0 to -2%)': 0, 'med_loss(-2 to -5%)': 0, 'big_loss(<-5%)': 0}
        for p in pnls:
            if p > 5: buckets['big_win(>5%)'] += 1
            elif p > 2: buckets['med_win(2-5%)'] += 1
            elif p > 0: buckets['small_win(0-2%)'] += 1
            elif p > -2: buckets['small_loss(0 to -2%)'] += 1
            elif p > -5: buckets['med_loss(-2 to -5%)'] += 1
            else: buckets['big_loss(<-5%)'] += 1
        print("  Distribution:")
        for bucket, count in buckets.items():
            pct = count / len(pnls) * 100
            bar = '█' * int(pct / 2)
            print(f"    {bucket:<22} {count:3d} ({pct:5.1f}%) {bar}")

# Look at RSI Oversold EMA trades too (2nd best)
print("\n" + "="*100)
print("RSI OVERSOLD EMA: TRADE-LEVEL ANALYSIS")
print("="*100)
rsi_best = conn.execute("""
    SELECT r.id, s.params FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.total_trades >= 50 AND r.universe='sp500'
      AND s.family='rsi_oversold_ema'
    ORDER BY r.profit_factor DESC LIMIT 1
""").fetchone()
if rsi_best:
    trades = conn.execute("SELECT * FROM trades WHERE run_id=? ORDER BY pnl_pct DESC", (rsi_best['id'],)).fetchall()
    wins_rsi = [t for t in trades if t['pnl_pct'] > 0]
    losses_rsi = [t for t in trades if t['pnl_pct'] <= 0]
    print(f"  Params: {rsi_best['params']}")
    print(f"  Total: {len(trades)}, Wins: {len(wins_rsi)}, Losses: {len(losses_rsi)}")
    if wins_rsi:
        print(f"  Avg WIN: +{statistics.mean([t['pnl_pct'] for t in wins_rsi]):.2f}% "
              f"(avg hold {statistics.mean([t['hold_days'] for t in wins_rsi]):.0f}d)")
    if losses_rsi:
        print(f"  Avg LOSS: {statistics.mean([t['pnl_pct'] for t in losses_rsi]):.2f}% "
              f"(avg hold {statistics.mean([t['hold_days'] for t in losses_rsi]):.0f}d)")
    print("\n  Top 10 wins:")
    for t in trades[:10]:
        print(f"    {t['symbol']:6s} {t['entry_date']} +{t['pnl_pct']:.2f}% ({t['exit_reason']}, {t['hold_days']}d)")
    print("  Bottom 10 losses:")
    for t in trades[-10:]:
        print(f"    {t['symbol']:6s} {t['entry_date']} {t['pnl_pct']:.2f}% ({t['exit_reason']}, {t['hold_days']}d)")

# What about confluence? Which strategies fire on the SAME stock/date?
print("\n" + "="*100)
print("CONFLUENCE ANALYSIS — Multiple strategies firing on same stock/date")
print("="*100)
# Get all profitable runs
profitable_runs = conn.execute("""
    SELECT r.id, s.family, s.params FROM backtest_runs r JOIN strategies s ON r.strategy_id = s.id
    WHERE r.status='done' AND r.universe='sp500' AND r.profit_factor >= 1.5
""").fetchall()

# Build map of (symbol, entry_date) -> list of families
confluence_map = defaultdict(set)
confluence_trades = defaultdict(list)
for run in profitable_runs:
    trades = conn.execute("SELECT symbol, entry_date, pnl_pct, exit_reason FROM trades WHERE run_id=?",
                          (run['id'],)).fetchall()
    for t in trades:
        key = (t['symbol'], t['entry_date'])
        confluence_map[key].add(run['family'])
        confluence_trades[key].append({'pnl': t['pnl_pct'], 'family': run['family'], 'reason': t['exit_reason']})

# Trades with 2+ different family signals
multi_signal = {k: v for k, v in confluence_map.items() if len(v) >= 2}
print(f"  Trades with 2+ DIFFERENT strategy families firing: {len(multi_signal)}")

# Win rate for multi-signal vs single-signal
multi_pnls = []
single_pnls = []
for key, families_set in confluence_map.items():
    avg_pnl = statistics.mean([t['pnl'] for t in confluence_trades[key]])
    if len(families_set) >= 2:
        multi_pnls.append(avg_pnl)
    else:
        single_pnls.append(avg_pnl)

if multi_pnls:
    multi_wr = sum(1 for p in multi_pnls if p > 0) / len(multi_pnls) * 100
    print(f"  Multi-family signal: {len(multi_pnls)} trades, {multi_wr:.1f}% WR, "
          f"avg PnL: {statistics.mean(multi_pnls):+.2f}%")
if single_pnls:
    single_wr = sum(1 for p in single_pnls if p > 0) / len(single_pnls) * 100
    print(f"  Single-family signal: {len(single_pnls)} trades, {single_wr:.1f}% WR, "
          f"avg PnL: {statistics.mean(single_pnls):+.2f}%")

# Show the multi-signal trades
if multi_signal:
    print(f"\n  Examples of high-confluence trades:")
    sorted_multi = sorted(multi_signal.items(), key=lambda x: len(x[1]), reverse=True)
    for (sym, date), fams in sorted_multi[:20]:
        avg_pnl = statistics.mean([t['pnl'] for t in confluence_trades[(sym, date)]])
        print(f"    {sym:6s} {date} avg PnL:{avg_pnl:+.2f}% families: {', '.join(sorted(fams))}")

conn.close()
