#!/usr/bin/env python3
"""
IntraDay Strategy Lab — Volume Profile + AMT + Smart Money Concepts

Downloads 1-hour data for S&P 500 stocks, computes volume profiles
(3/6/9/12 month overlays), order blocks, fair value gaps, fibonacci
retracements, and historical bounce levels. Tests ~1,000 strategy
combinations with partial exit (AMT) support to find the optimal
intraday setup.

Usage: python3 intraday_lab.py
Results saved to intraday_lab.db
"""

import yfinance as yf
import numpy as np
import sqlite3
import requests
from bs4 import BeautifulSoup
import time
import json
import sys
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intraday_lab.db")
NUM_STOCKS = 100
MIN_BARS = 800  # need enough for 6-month VP lookback + test period

# Hourly bars per month (approx): 21 trading days × 7 bars/day ≈ 147
BARS_PER_MONTH = 147
VP_LOOKBACKS = {3: 441, 6: 882, 9: 1323, 12: 1764}
VP_UPDATE_EVERY = 35  # recompute VP every ~1 week


# ═══════════════════════════════════════════════════════════════════
# DATA ACQUISITION
# ═══════════════════════════════════════════════════════════════════

def fetch_sp500():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", {"id": "constituents"})
    if not table:
        table = soup.find("table", class_="wikitable")
    if not table:
        return []
    syms = []
    for row in table.find_all("tr")[1:]:
        cells = row.find_all("td")
        if len(cells) >= 1:
            sym = cells[0].text.strip().replace(".", "-")
            if sym:
                syms.append(sym)
    return syms


def download_hourly(symbols, max_stocks=NUM_STOCKS):
    print(f"\n  Downloading 1h data for up to {max_stocks} S&P 500 stocks...")
    data = {}
    skip = 0
    for i, sym in enumerate(symbols):
        if len(data) >= max_stocks:
            break
        try:
            df = yf.download(sym, period="730d", interval="1h",
                             progress=False, timeout=10)
            if df is not None and len(df) >= MIN_BARS:
                if hasattr(df.columns, 'droplevel'):
                    try: df.columns = df.columns.droplevel(1)
                    except: pass
                data[sym] = df
                if len(data) % 20 == 0:
                    print(f"    {len(data)}/{max_stocks} downloaded...")
            else:
                skip += 1
        except Exception:
            skip += 1
        if (i + 1) % 5 == 0:
            time.sleep(0.3)
    print(f"    Done: {len(data)} stocks ({skip} skipped)")
    return data


# ═══════════════════════════════════════════════════════════════════
# INDICATORS
# ═══════════════════════════════════════════════════════════════════

def compute_volume_profile(highs, lows, volumes, n_bins=50, va_pct=0.70):
    if len(highs) < 20:
        return None
    pmin, pmax = np.min(lows), np.max(highs)
    if pmax <= pmin:
        return None
    bsize = (pmax - pmin) / n_bins
    profile = np.zeros(n_bins)
    for i in range(len(highs)):
        bl = max(0, int((lows[i] - pmin) / bsize))
        bh = min(n_bins - 1, int((highs[i] - pmin) / bsize))
        if bh < bl: bl, bh = bh, bl
        nb = bh - bl + 1
        vpb = volumes[i] / nb if nb > 0 else 0
        profile[bl:bh + 1] += vpb

    poc_idx = np.argmax(profile)
    poc = pmin + (poc_idx + 0.5) * bsize

    # Value area — expand from POC until va_pct of total volume
    total = np.sum(profile)
    target = total * va_pct
    lo_i, hi_i = poc_idx, poc_idx
    cur = profile[poc_idx]
    while cur < target:
        dv = profile[lo_i - 1] if lo_i > 0 else 0
        uv = profile[hi_i + 1] if hi_i < n_bins - 1 else 0
        if dv >= uv and lo_i > 0:
            lo_i -= 1; cur += profile[lo_i]
        elif hi_i < n_bins - 1:
            hi_i += 1; cur += profile[hi_i]
        elif lo_i > 0:
            lo_i -= 1; cur += profile[lo_i]
        else:
            break
    val = pmin + lo_i * bsize
    vah = pmin + (hi_i + 1) * bsize

    # High-volume nodes
    mean_v = np.mean(profile)
    std_v = np.std(profile)
    thr = mean_v + 0.5 * std_v
    nodes = []
    in_n = False
    ns = 0
    for i in range(n_bins):
        if profile[i] > thr and not in_n:
            in_n = True; ns = i
        elif profile[i] <= thr and in_n:
            in_n = False
            nl = pmin + ns * bsize
            nh = pmin + i * bsize
            nodes.append({'low': nl, 'high': nh, 'mid': (nl + nh) / 2,
                          'vol': float(np.sum(profile[ns:i]))})
    if in_n:
        nl = pmin + ns * bsize
        nh = pmax
        nodes.append({'low': nl, 'high': nh, 'mid': (nl + nh) / 2,
                      'vol': float(np.sum(profile[ns:]))})

    return {'poc': poc, 'vah': vah, 'val': val,
            'high': pmax, 'low': pmin, 'nodes': nodes}


def detect_order_blocks(opens, closes, highs, lows, min_move=1.5):
    obs = []
    n = len(closes)
    for i in range(1, n - 3):
        # Bullish OB: bearish candle → strong move up
        if closes[i] < opens[i]:
            fh = max(highs[i + 1:i + 4])
            move = (fh - closes[i]) / closes[i] * 100
            if move >= min_move:
                obs.append({'type': 'bull', 'high': highs[i], 'low': lows[i],
                            'mid': (highs[i] + lows[i]) / 2, 'idx': i, 'str': move})
        # Bearish OB: bullish candle → strong move down
        if closes[i] > opens[i]:
            fl = min(lows[i + 1:i + 4])
            move = (closes[i] - fl) / closes[i] * 100
            if move >= min_move:
                obs.append({'type': 'bear', 'high': highs[i], 'low': lows[i],
                            'mid': (highs[i] + lows[i]) / 2, 'idx': i, 'str': move})
    return obs


def detect_fvgs(highs, lows, min_gap=0.15):
    fvgs = []
    n = len(highs)
    for i in range(1, n - 1):
        # Bullish FVG
        if lows[i + 1] > highs[i - 1]:
            gap = (lows[i + 1] - highs[i - 1]) / highs[i - 1] * 100
            if gap >= min_gap:
                fvgs.append({'type': 'bull', 'high': lows[i + 1],
                             'low': highs[i - 1], 'mid': (lows[i + 1] + highs[i - 1]) / 2,
                             'idx': i, 'gap': gap})
        # Bearish FVG
        if highs[i + 1] < lows[i - 1]:
            gap = (lows[i - 1] - highs[i + 1]) / lows[i - 1] * 100
            if gap >= min_gap:
                fvgs.append({'type': 'bear', 'high': lows[i - 1],
                             'low': highs[i + 1], 'mid': (lows[i - 1] + highs[i + 1]) / 2,
                             'idx': i, 'gap': gap})
    return fvgs


def find_swings(highs, lows, order=7):
    n = len(highs)
    sh, sl = [], []
    for i in range(order, n - order):
        if highs[i] == max(highs[i - order:i + order + 1]):
            sh.append((i, highs[i]))
        if lows[i] == min(lows[i - order:i + order + 1]):
            sl.append((i, lows[i]))
    return sh, sl


def find_historical_levels(closes, highs, lows, swing_lows, min_bounce=3.0):
    levels = []
    for idx, price in swing_lows:
        future = closes[idx:min(idx + 500, len(closes))]
        if len(future) < 20:
            continue
        bounce = (max(future) - price) / price * 100
        if bounce >= min_bounce:
            levels.append({'price': price, 'bounce': bounce, 'idx': idx})
    return levels


def _ema(vals, p):
    r = np.full(len(vals), np.nan)
    if len(vals) < p: return r
    k = 2.0 / (p + 1)
    r[p - 1] = np.mean(vals[:p])
    for i in range(p, len(vals)):
        r[i] = vals[i] * k + r[i - 1] * (1 - k)
    return r


def _rsi(closes, p=14):
    n = len(closes)
    r = np.full(n, np.nan)
    if n < p + 1: return r
    d = np.diff(closes)
    g = np.where(d > 0, d, 0)
    l = np.where(d < 0, -d, 0)
    ag = np.mean(g[:p])
    al = np.mean(l[:p])
    for i in range(p, n - 1):
        ag = (ag * (p - 1) + g[i]) / p
        al = (al * (p - 1) + l[i]) / p
        r[i + 1] = 100 if al == 0 else 100 - 100 / (1 + ag / al)
    return r


def _atr(highs, lows, closes, p=14):
    n = len(closes)
    r = np.full(n, np.nan)
    if n < p + 1: return r
    tr = np.zeros(n)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]),
                     abs(lows[i] - closes[i - 1]))
    r[p] = np.mean(tr[1:p + 1])
    for i in range(p + 1, n):
        r[i] = (r[i - 1] * (p - 1) + tr[i]) / p
    return r


# ═══════════════════════════════════════════════════════════════════
# PRECOMPUTE ALL INDICATORS FOR A STOCK
# ═══════════════════════════════════════════════════════════════════

def precompute(df):
    c = df['Close'].values.astype(float)
    h = df['High'].values.astype(float)
    lo = df['Low'].values.astype(float)
    v = df['Volume'].values.astype(float)
    o = df['Open'].values.astype(float)
    n = len(c)

    rsi = _rsi(c)
    atr = _atr(h, lo, c)
    ema20 = _ema(c, 20)
    ema50 = _ema(c, 50)

    # Avg volume (20-bar)
    avg_vol = np.full(n, np.nan)
    for i in range(20, n):
        avg_vol[i] = np.mean(v[i - 20:i])

    # Volume profiles at multiple timeframes (recomputed periodically)
    vp = {}
    for months, lookback in VP_LOOKBACKS.items():
        vp[months] = {}
        for bar in range(lookback, n, VP_UPDATE_EVERY):
            s = max(0, bar - lookback)
            result = compute_volume_profile(h[s:bar], lo[s:bar], v[s:bar])
            if result:
                vp[months][bar] = result

    obs = detect_order_blocks(o, c, h, lo)
    fvgs = detect_fvgs(h, lo)
    sh, sl = find_swings(h, lo)
    hist = find_historical_levels(c, h, lo, sl)

    return {'c': c, 'h': h, 'lo': lo, 'o': o, 'v': v, 'n': n,
            'rsi': rsi, 'atr': atr, 'ema20': ema20, 'ema50': ema50,
            'avg_vol': avg_vol, 'vp': vp, 'obs': obs, 'fvgs': fvgs,
            'sh': sh, 'sl': sl, 'hist': hist}


def get_vp(vp_data, months, bar):
    if months not in vp_data:
        return None
    keys = [k for k in vp_data[months] if k <= bar]
    return vp_data[months][max(keys)] if keys else None


# ═══════════════════════════════════════════════════════════════════
# SIGNAL CHECKS
# ═══════════════════════════════════════════════════════════════════

def check_vp_entry(vp_data, bar, price, periods, overlap_req, zone_pct):
    """Is price in the bottom zone_pct of value areas from multiple VP periods?"""
    vals, pocs, vahs = [], [], []
    for m in periods:
        vp = get_vp(vp_data, m, bar)
        if not vp:
            continue
        va_range = vp['vah'] - vp['val']
        if va_range <= 0:
            continue
        ceiling = vp['val'] + va_range * zone_pct
        if vp['val'] * 0.995 <= price <= ceiling:
            vals.append(vp['val'])
            pocs.append(vp['poc'])
            vahs.append(vp['vah'])
    if len(vals) >= overlap_req:
        return True, np.mean(vals), np.mean(pocs), np.mean(vahs)
    return False, 0, 0, 0


def check_ob(obs, bar, price, lookback=150, tol=1.0):
    for ob in obs:
        if ob['type'] != 'bull': continue
        if ob['idx'] >= bar or ob['idx'] < bar - lookback: continue
        if ob['low'] * (1 - tol / 100) <= price <= ob['high'] * (1 + tol / 100):
            return True
    return False


def check_fvg(fvgs, bar, price, lookback=150, tol=0.5):
    for fg in fvgs:
        if fg['type'] != 'bull': continue
        if fg['idx'] >= bar or fg['idx'] < bar - lookback: continue
        if fg['low'] * (1 - tol / 100) <= price <= fg['high'] * (1 + tol / 100):
            return True
    return False


def check_fib(sh, sl, bar, price, level, lookback=300, tol=1.0):
    recent_h = [(i, p) for i, p in sh if bar - lookback < i < bar]
    recent_l = [(i, p) for i, p in sl if bar - lookback < i < bar]
    if not recent_h or not recent_l:
        return False
    best_h = max(recent_h, key=lambda x: x[1])
    best_l = min(recent_l, key=lambda x: x[1])
    if best_h[0] <= best_l[0]:
        return False
    diff = best_h[1] - best_l[1]
    fib_price = best_h[1] - level * diff
    return abs(price - fib_price) / fib_price * 100 <= tol


def check_hist(hist, bar, price, lookback=800, tol=2.0):
    for lv in hist:
        if lv['idx'] >= bar or lv['idx'] < bar - lookback: continue
        if abs(price - lv['price']) / lv['price'] * 100 <= tol:
            return True
    return False


def check_node_retrace(vp_data, bar, closes, price, months, retrace_pct):
    vp = get_vp(vp_data, months, bar)
    if not vp:
        return False, None
    for node in vp['nodes']:
        nr = node['high'] - node['low']
        if nr <= 0: continue
        ceil = node['low'] + nr * retrace_pct
        if node['low'] <= price <= ceil:
            lb = min(30, bar)
            if lb > 0:
                recent = closes[bar - lb:bar]
                if len(recent) > 0 and max(recent) > node['mid']:
                    return True, node
    return False, None


# ═══════════════════════════════════════════════════════════════════
# TRADE SIMULATION (supports partial exits)
# ═══════════════════════════════════════════════════════════════════

def sim_trade(entry, stop, targets, portions, closes, highs, lows, idx, max_hold):
    n = len(closes)
    rem_p = list(portions)
    rem_t = list(targets)
    pnl = 0.0
    partials = []
    cur_stop = stop

    for i in range(idx + 1, min(idx + max_hold + 1, n)):
        # Stop check
        if lows[i] <= cur_stop:
            for port in rem_p:
                p = (cur_stop - entry) / entry * 100
                pnl += p * port
                partials.append(('stop', p))
            rem_p = []
            return {'pnl': round(pnl, 4), 'reason': 'stop',
                    'bars': i - idx, 'win': pnl > 0, 'parts': partials}

        # Target checks
        while rem_t and rem_p:
            if highs[i] >= rem_t[0]:
                t = rem_t.pop(0)
                port = rem_p.pop(0)
                p = (t - entry) / entry * 100
                pnl += p * port
                partials.append(('target', p))
                # Move stop to breakeven after first partial
                if cur_stop < entry:
                    cur_stop = entry
            else:
                break

        if not rem_p:
            return {'pnl': round(pnl, 4), 'reason': 'target',
                    'bars': i - idx, 'win': True, 'parts': partials}

    # Expiry
    exit_p = closes[min(idx + max_hold, n - 1)]
    for port in rem_p:
        p = (exit_p - entry) / entry * 100
        pnl += p * port
        partials.append(('expiry', p))
    return {'pnl': round(pnl, 4), 'reason': 'expiry',
            'bars': max_hold, 'win': pnl > 0, 'parts': partials}


# ═══════════════════════════════════════════════════════════════════
# STRATEGY PARAMETER GENERATION
# ═══════════════════════════════════════════════════════════════════

def gen_strategies():
    strats = []
    sid = 0

    def add(family, **kw):
        nonlocal sid
        sid += 1
        kw['id'] = sid
        kw['family'] = family
        kw.setdefault('require_ob', False)
        kw.setdefault('require_fvg', False)
        kw.setdefault('fib_level', None)
        kw.setdefault('require_hist', False)
        kw.setdefault('node_retrace', False)
        kw.setdefault('partial', True)
        kw.setdefault('green', True)
        strats.append(kw)

    # Family 1: VP Bottom AMT
    for vps in [[3], [6], [3, 6], [3, 6, 9], [6, 12], [3, 6, 9, 12]]:
        for ovlp in ([1] if len(vps) == 1 else [1, 2]):
            for ez in [0.10, 0.20, 0.30]:
                for sp in [0.5, 1.0, 1.5]:
                    for part in [True, False]:
                        for mh in [100, 200, 400]:
                            add('VP_Bottom', vps=vps, ovlp=ovlp, ez=ez,
                                stop_pct=sp, partial=part, mh=mh)

    # Family 2: VP + Order Block
    for vps in [[3], [6], [3, 6], [6, 12]]:
        for ez in [0.15, 0.25]:
            for sp in [0.5, 1.0, 1.5]:
                for mh in [100, 200]:
                    add('VP_OB', vps=vps, ovlp=1, ez=ez, stop_pct=sp,
                        mh=mh, require_ob=True)

    # Family 3: VP + FVG
    for vps in [[3], [6], [3, 6], [6, 12]]:
        for ez in [0.15, 0.25]:
            for sp in [0.5, 1.0, 1.5]:
                for mh in [100, 200]:
                    add('VP_FVG', vps=vps, ovlp=1, ez=ez, stop_pct=sp,
                        mh=mh, require_fvg=True)

    # Family 4: VP + Fibonacci
    for vps in [[3], [6], [3, 6]]:
        for fib in [0.382, 0.5, 0.618]:
            for ez in [0.20, 0.30]:
                for sp in [0.5, 1.0, 1.5]:
                    for mh in [100, 200]:
                        add('VP_Fib', vps=vps, ovlp=1, ez=ez, stop_pct=sp,
                            mh=mh, fib_level=fib)

    # Family 5: VP + Historical Level
    for vps in [[3], [6], [3, 6], [6, 12]]:
        for ez in [0.15, 0.25, 0.35]:
            for sp in [0.5, 1.0, 1.5]:
                for mh in [100, 200]:
                    add('VP_Hist', vps=vps, ovlp=1, ez=ez, stop_pct=sp,
                        mh=mh, require_hist=True)

    # Family 6: VP Node Retrace
    for vm in [3, 6, 9, 12]:
        for ret in [0.2, 0.3, 0.4]:
            for sp in [0.5, 1.0, 1.5]:
                for mh in [100, 200]:
                    add('VP_NodeRet', vps=[vm], ovlp=1, ez=ret,
                        stop_pct=sp, mh=mh, node_retrace=True)

    # Family 7: Multi-Confluence (2+ filters required)
    for vps in [[3, 6], [6, 12], [3, 6, 9, 12]]:
        ov = min(2, len(vps))
        for ez in [0.20, 0.30]:
            for sp in [0.5, 1.0]:
                for mh in [100, 200]:
                    add('Multi', vps=vps, ovlp=ov, ez=ez, stop_pct=sp,
                        mh=mh, require_fvg=True, require_ob=True)
                    add('Multi', vps=vps, ovlp=ov, ez=ez, stop_pct=sp,
                        mh=mh, require_fvg=True, require_hist=True)
                    add('Multi', vps=vps, ovlp=ov, ez=ez, stop_pct=sp,
                        mh=mh, require_ob=True, require_hist=True)
                    add('Multi', vps=vps, ovlp=ov, ez=ez, stop_pct=sp,
                        mh=mh, require_fvg=True, fib_level=0.618)

    return strats


# ═══════════════════════════════════════════════════════════════════
# TEST ONE STRATEGY ON ONE STOCK
# ═══════════════════════════════════════════════════════════════════

def test_strategy(sd, p):
    n = sd['n']
    trades = []
    max_lb = max(VP_LOOKBACKS.get(m, 450) for m in p['vps'])
    start = max(max_lb + 50, 250)
    busy_until = 0

    for bar in range(start, n - 1):
        if bar <= busy_until:
            continue
        price = sd['c'][bar]
        rsi_v = sd['rsi'][bar]
        atr_v = sd['atr'][bar]
        vol_v = sd['v'][bar]
        avgv = sd['avg_vol'][bar]

        if np.isnan(rsi_v) or np.isnan(atr_v) or atr_v <= 0:
            continue
        # Green candle
        if p['green'] and sd['c'][bar] <= sd['o'][bar]:
            continue
        # RSI filter (oversold-to-neutral zone for buys)
        if rsi_v > 55:
            continue
        # Volume at least average
        if not np.isnan(avgv) and avgv > 0 and vol_v < avgv * 0.8:
            continue

        entry = price

        if p['node_retrace']:
            found, node = check_node_retrace(
                sd['vp'], bar, sd['c'], price, p['vps'][0], p['ez'])
            if not found:
                continue
            stop = node['low'] - atr_v * p['stop_pct']
            if stop >= entry:
                continue
            poc = node['mid']
            vah = node['high']
            risk = entry - stop
            if risk <= 0 or (poc - entry) / risk < 1.0:
                continue
            targets = [poc, vah]
            portions = [0.5, 0.5]
        else:
            found, avg_val, avg_poc, avg_vah = check_vp_entry(
                sd['vp'], bar, price, p['vps'], p['ovlp'], p['ez'])
            if not found:
                continue

            # Confluence filters
            if p['require_ob'] and not check_ob(sd['obs'], bar, price):
                continue
            if p['require_fvg'] and not check_fvg(sd['fvgs'], bar, price):
                continue
            if p['fib_level'] and not check_fib(
                    sd['sh'], sd['sl'], bar, price, p['fib_level']):
                continue
            if p['require_hist'] and not check_hist(sd['hist'], bar, price):
                continue

            stop = avg_val - atr_v * p['stop_pct']
            if stop >= entry:
                continue
            risk = entry - stop
            reward = avg_poc - entry
            if reward <= 0 or reward / risk < 1.0:
                continue

            if p['partial']:
                t3 = avg_vah + (avg_vah - avg_val) * 0.15
                targets = [avg_poc, avg_vah, t3]
                portions = [0.34, 0.33, 0.33]
            else:
                targets = [avg_poc]
                portions = [1.0]

        result = sim_trade(entry, stop, targets, portions,
                           sd['c'], sd['h'], sd['lo'], bar, p['mh'])
        if result:
            trades.append(result)
            busy_until = bar + result['bars']

    return trades


# ═══════════════════════════════════════════════════════════════════
# DATABASE
# ═══════════════════════════════════════════════════════════════════

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS strategies (
        id INTEGER PRIMARY KEY, family TEXT, params TEXT,
        total_trades INT, win_rate REAL, profit_factor REAL,
        avg_pnl REAL, total_return REAL, max_drawdown REAL,
        avg_bars REAL, target_exits INT, stop_exits INT, expiry_exits INT,
        best REAL, worst REAL, win_streak INT, loss_streak INT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS trades (
        strategy_id INT, pnl REAL, reason TEXT, bars INT, win INT)""")
    conn.commit()
    return conn


def save(conn, strat, trades):
    if not trades:
        return
    wins = [t for t in trades if t['win']]
    losses = [t for t in trades if not t['win']]
    nt = len(trades)
    wr = len(wins) / nt * 100
    pnls = [t['pnl'] for t in trades]
    gp = sum(t['pnl'] for t in wins) if wins else 0
    gl = abs(sum(t['pnl'] for t in losses)) if losses else 0.001
    pf = gp / gl if gl > 0 else 0

    eq = 100000
    peak = eq
    mdd = 0
    for t in trades:
        eq *= (1 + t['pnl'] / 100 * 0.02)
        if eq > peak: peak = eq
        dd = (peak - eq) / peak * 100
        if dd > mdd: mdd = dd
    ret = (eq - 100000) / 1000

    mws = mls = cw = cl = 0
    for t in trades:
        if t['win']:
            cw += 1; cl = 0
        else:
            cl += 1; cw = 0
        mws = max(mws, cw)
        mls = max(mls, cl)

    te = sum(1 for t in trades if t['reason'] == 'target')
    se = sum(1 for t in trades if t['reason'] == 'stop')
    ee = sum(1 for t in trades if t['reason'] == 'expiry')

    conn.execute("INSERT INTO strategies VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 (strat['id'], strat['family'], json.dumps(strat),
                  nt, round(wr, 2), round(pf, 3), round(np.mean(pnls), 4),
                  round(ret, 2), round(mdd, 2),
                  round(np.mean([t['bars'] for t in trades]), 1),
                  te, se, ee, round(max(pnls), 2), round(min(pnls), 2),
                  mws, mls))
    for t in trades:
        conn.execute("INSERT INTO trades VALUES (?,?,?,?,?)",
                     (strat['id'], t['pnl'], t['reason'], t['bars'], int(t['win'])))


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def run():
    t0 = time.time()
    print("=" * 70)
    print("  INTRADAY STRATEGY LAB")
    print("  Volume Profile + AMT + OB + FVG + Fib + Historical Levels")
    print("  1-Hour Candles | S&P 500 Stocks")
    print("=" * 70)

    # 1. Stocks
    print("\n  Fetching S&P 500...")
    syms = fetch_sp500()
    print(f"  {len(syms)} symbols")

    # 2. Download
    dfs = download_hourly(syms, NUM_STOCKS)

    # 3. Precompute
    print(f"\n  Precomputing indicators for {len(dfs)} stocks...")
    pre = {}
    for i, (sym, df) in enumerate(dfs.items()):
        try:
            pre[sym] = precompute(df)
            if (i + 1) % 20 == 0:
                print(f"    {i + 1}/{len(dfs)} done...")
        except Exception as e:
            print(f"    {sym} error: {e}")
    print(f"    {len(pre)} stocks ready")

    # 4. Strategies
    strats = gen_strategies()
    print(f"\n  Testing {len(strats)} strategy variants across {len(pre)} stocks...")

    # 5. Test
    conn = init_db()
    conn.execute("DELETE FROM strategies")
    conn.execute("DELETE FROM trades")
    conn.commit()

    saved = 0
    total_t = 0
    for i, s in enumerate(strats):
        all_trades = []
        for sym, sd in pre.items():
            all_trades.extend(test_strategy(sd, s))
        total_t += len(all_trades)
        if len(all_trades) >= 5:
            save(conn, s, all_trades)
            saved += 1
        if (i + 1) % 100 == 0:
            conn.commit()
            elapsed = time.time() - t0
            print(f"    {i + 1}/{len(strats)} tested | "
                  f"{saved} viable | {total_t:,} trades | "
                  f"{elapsed:.0f}s elapsed")

    conn.commit()

    # 6. Results
    print(f"\n{'=' * 70}")
    print(f"  LAB COMPLETE  ({time.time() - t0:.0f}s)")
    print(f"{'=' * 70}")
    print(f"  Strategies tested:  {len(strats)}")
    print(f"  Viable (5+ trades): {saved}")
    print(f"  Total trades:       {total_t:,}")

    print(f"\n{'=' * 70}")
    print(f"  TOP 25 BY PROFIT FACTOR (min 10 trades)")
    print(f"{'=' * 70}")
    rows = conn.execute("""
        SELECT family, params, total_trades, win_rate, profit_factor,
               avg_pnl, total_return, max_drawdown,
               target_exits, stop_exits, expiry_exits,
               best, worst, win_streak, loss_streak
        FROM strategies WHERE total_trades >= 10 AND profit_factor > 1.0
        ORDER BY profit_factor DESC LIMIT 25
    """).fetchall()

    for rank, row in enumerate(rows, 1):
        fam, pj, nt, wr, pf, ap, ret, dd, te, se, ee, bst, wst, mws, mls = row
        p = json.loads(pj)
        vps = "/".join(str(m) for m in p['vps'])
        filt = []
        if p.get('require_ob'): filt.append('OB')
        if p.get('require_fvg'): filt.append('FVG')
        if p.get('fib_level'): filt.append(f"Fib{p['fib_level']}")
        if p.get('require_hist'): filt.append('Hist')
        fs = "+".join(filt) if filt else "—"
        print(f"\n  #{rank}  {fam} | VP:{vps}m | Zone:{p['ez']} | "
              f"Stop:{p['stop_pct']}% | Partial:{p['partial']} | +{fs}")
        print(f"       Trades:{nt}  WR:{wr:.1f}%  PF:{pf:.2f}  "
              f"AvgPnL:{ap:+.2f}%  Ret:{ret:+.1f}%  DD:{dd:.1f}%  "
              f"T/S/E:{te}/{se}/{ee}  Best:{bst:+.1f}% Worst:{wst:+.1f}%")

    # Best per family
    print(f"\n{'=' * 70}")
    print(f"  BEST PER FAMILY")
    print(f"{'=' * 70}")
    fams = conn.execute(
        "SELECT DISTINCT family FROM strategies WHERE total_trades >= 10"
    ).fetchall()
    for (fam,) in fams:
        row = conn.execute("""
            SELECT params, total_trades, win_rate, profit_factor,
                   avg_pnl, total_return, max_drawdown
            FROM strategies WHERE family=? AND total_trades>=10 AND profit_factor>0
            ORDER BY profit_factor DESC LIMIT 1
        """, (fam,)).fetchone()
        if row:
            pj, nt, wr, pf, ap, ret, dd = row
            p = json.loads(pj)
            vps = "/".join(str(m) for m in p['vps'])
            print(f"\n  {fam}")
            print(f"    VP:{vps}m  Zone:{p['ez']}  Stop:{p['stop_pct']}%  "
                  f"Hold:{p['mh']}bars  Partial:{p['partial']}")
            print(f"    Trades:{nt}  WR:{wr:.1f}%  PF:{pf:.2f}  "
                  f"Ret:{ret:+.1f}%  DD:{dd:.1f}%")

    conn.close()
    print(f"\n  Results saved to {DB_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    run()
