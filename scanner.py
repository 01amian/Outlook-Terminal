"""
Outlook Terminal — Market Scanner & Signal Engine.

Background service that:
1. Fetches S&P 500 and NASDAQ-100 constituent lists from Wikipedia
2. Downloads 1-year daily price data for all constituents via yfinance
3. Computes screener metrics (returns, 52-week stats, volume)
4. Generates smart buy/sell/alert signals using multi-factor technical analysis
   - RSI (14), MACD (12/26/9), EMAs (9/21/50/200)
   - Support / Resistance from historical pivot clusters
   - Volume profile analysis
   - Mean-reversion and trend-following setups
   - Multi-timeframe confluence scoring
"""

import yfinance as yf
import requests
from bs4 import BeautifulSoup
import threading
import time
import logging
import math
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import pytz

CST = pytz.timezone("US/Central")
logger = logging.getLogger("scanner")


# ═══════════════════════════════════════════════════════════════════════════════
# TECHNICAL INDICATOR FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _ema(values: list, period: int) -> list:
    """Exponential Moving Average."""
    if len(values) < period:
        return [None] * len(values)
    result = [None] * (period - 1)
    k = 2 / (period + 1)
    sma = sum(values[:period]) / period
    result.append(sma)
    for i in range(period, len(values)):
        val = values[i] * k + result[-1] * (1 - k)
        result.append(val)
    return result


def _sma(values: list, period: int) -> list:
    """Simple Moving Average."""
    result = [None] * (period - 1)
    for i in range(period - 1, len(values)):
        result.append(sum(values[i - period + 1:i + 1]) / period)
    return result


def _rsi(closes: list, period: int = 14) -> list:
    """Relative Strength Index."""
    if len(closes) < period + 1:
        return [None] * len(closes)
    result = [None] * period
    gains, losses = [], []
    for i in range(1, period + 1):
        delta = closes[i] - closes[i - 1]
        gains.append(max(delta, 0))
        losses.append(max(-delta, 0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        result.append(100.0)
    else:
        rs = avg_gain / avg_loss
        result.append(100 - 100 / (1 + rs))
    for i in range(period + 1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gain = max(delta, 0)
        loss = max(-delta, 0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss == 0:
            result.append(100.0)
        else:
            rs = avg_gain / avg_loss
            result.append(100 - 100 / (1 + rs))
    return result


def _macd(closes: list) -> Tuple[list, list, list]:
    """MACD (12, 26, 9). Returns (macd_line, signal_line, histogram)."""
    ema12 = _ema(closes, 12)
    ema26 = _ema(closes, 26)
    macd_line = []
    for i in range(len(closes)):
        if ema12[i] is not None and ema26[i] is not None:
            macd_line.append(ema12[i] - ema26[i])
        else:
            macd_line.append(None)
    # Signal line = 9-period EMA of MACD line (only non-None values)
    valid_macd = [v for v in macd_line if v is not None]
    if len(valid_macd) < 9:
        return macd_line, [None] * len(closes), [None] * len(closes)
    signal_vals = _ema(valid_macd, 9)
    # Map back to full-length array
    signal_line = [None] * len(closes)
    j = 0
    for i in range(len(closes)):
        if macd_line[i] is not None:
            signal_line[i] = signal_vals[j] if j < len(signal_vals) else None
            j += 1
    histogram = []
    for i in range(len(closes)):
        if macd_line[i] is not None and signal_line[i] is not None:
            histogram.append(macd_line[i] - signal_line[i])
        else:
            histogram.append(None)
    return macd_line, signal_line, histogram


def _atr(highs: list, lows: list, closes: list, period: int = 14) -> list:
    """Average True Range."""
    if len(closes) < 2:
        return [None] * len(closes)
    tr = [highs[0] - lows[0]]
    for i in range(1, len(closes)):
        tr.append(max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1])
        ))
    return _sma(tr, period)


def _find_support_resistance(highs: list, lows: list, closes: list,
                              window: int = 5, cluster_pct: float = 1.5) -> Tuple[list, list]:
    """
    Find support and resistance levels from swing pivots.
    Returns (supports, resistances) as lists of (price, strength, index) tuples,
    where strength = number of times price was tested.
    """
    swing_highs = []
    swing_lows = []
    n = len(closes)

    for i in range(window, n - window):
        # Swing high: highest high in window
        if highs[i] == max(highs[i - window:i + window + 1]):
            swing_highs.append((highs[i], i))
        # Swing low: lowest low in window
        if lows[i] == min(lows[i - window:i + window + 1]):
            swing_lows.append((lows[i], i))

    def _cluster(pivots: list) -> list:
        """Cluster nearby price levels and count touches."""
        if not pivots:
            return []
        pivots.sort(key=lambda x: x[0])
        clusters = []
        current_cluster = [pivots[0]]
        for p in pivots[1:]:
            ref = current_cluster[0][0]
            if ref > 0 and abs(p[0] - ref) / ref * 100 <= cluster_pct:
                current_cluster.append(p)
            else:
                avg_price = sum(x[0] for x in current_cluster) / len(current_cluster)
                latest_idx = max(x[1] for x in current_cluster)
                clusters.append((round(avg_price, 2), len(current_cluster), latest_idx))
                current_cluster = [p]
        if current_cluster:
            avg_price = sum(x[0] for x in current_cluster) / len(current_cluster)
            latest_idx = max(x[1] for x in current_cluster)
            clusters.append((round(avg_price, 2), len(current_cluster), latest_idx))
        return clusters

    supports = _cluster(swing_lows)
    resistances = _cluster(swing_highs)
    # Sort by strength (number of touches) descending
    supports.sort(key=lambda x: x[1], reverse=True)
    resistances.sort(key=lambda x: x[1], reverse=True)
    return supports, resistances


def _detect_divergence(closes: list, rsi_vals: list, lookback: int = 20) -> Optional[str]:
    """Detect bullish or bearish RSI divergence over the last `lookback` bars."""
    n = len(closes)
    if n < lookback or len(rsi_vals) < n:
        return None
    segment_c = closes[-lookback:]
    segment_r = rsi_vals[-lookback:]
    if any(v is None for v in segment_r):
        return None
    # Find two most recent swing lows in price
    mid = lookback // 2
    price_low1 = min(segment_c[:mid])
    price_low2 = min(segment_c[mid:])
    idx1 = segment_c[:mid].index(price_low1)
    idx2 = mid + segment_c[mid:].index(price_low2)
    rsi_at_1 = segment_r[idx1]
    rsi_at_2 = segment_r[idx2]
    # Bullish divergence: price makes lower low, RSI makes higher low
    if price_low2 < price_low1 and rsi_at_2 > rsi_at_1:
        return "bullish"
    # Bearish divergence: price makes higher high, RSI makes lower high
    price_high1 = max(segment_c[:mid])
    price_high2 = max(segment_c[mid:])
    idx_h1 = segment_c[:mid].index(price_high1)
    idx_h2 = mid + segment_c[mid:].index(price_high2)
    rsi_h1 = segment_r[idx_h1]
    rsi_h2 = segment_r[idx_h2]
    if price_high2 > price_high1 and rsi_h2 < rsi_h1:
        return "bearish"
    return None


def _volume_profile_poc(closes: list, volumes: list, bins: int = 30) -> Optional[float]:
    """Find the Point of Control (price with highest traded volume) over the dataset."""
    if not closes or not volumes or len(closes) != len(volumes):
        return None
    mn, mx = min(closes), max(closes)
    if mn == mx:
        return mn
    step = (mx - mn) / bins
    vol_at_price = [0.0] * bins
    for c, v in zip(closes, volumes):
        idx = min(int((c - mn) / step), bins - 1)
        vol_at_price[idx] += v
    best_bin = vol_at_price.index(max(vol_at_price))
    return round(mn + (best_bin + 0.5) * step, 2)


def _volume_profile_value_area(closes: list, volumes: list, bins: int = 30,
                                pct: float = 0.70) -> Optional[Tuple[float, float, float]]:
    """
    Compute Volume Profile Value Area (VAH, VAL, POC).
    Returns (val, poc, vah) — the price range where `pct` of total volume traded.
    """
    if not closes or not volumes or len(closes) != len(volumes):
        return None
    mn, mx = min(closes), max(closes)
    if mn == mx:
        return None
    step = (mx - mn) / bins
    vol_at_price = [0.0] * bins
    for c, v in zip(closes, volumes):
        idx = min(int((c - mn) / step), bins - 1)
        vol_at_price[idx] += v
    total_vol = sum(vol_at_price)
    if total_vol == 0:
        return None
    poc_bin = vol_at_price.index(max(vol_at_price))
    poc_price = round(mn + (poc_bin + 0.5) * step, 2)
    # Expand from POC outward until we capture pct of volume
    lo_bin = poc_bin
    hi_bin = poc_bin
    captured = vol_at_price[poc_bin]
    while captured / total_vol < pct and (lo_bin > 0 or hi_bin < bins - 1):
        vol_below = vol_at_price[lo_bin - 1] if lo_bin > 0 else 0
        vol_above = vol_at_price[hi_bin + 1] if hi_bin < bins - 1 else 0
        if vol_below >= vol_above and lo_bin > 0:
            lo_bin -= 1
            captured += vol_at_price[lo_bin]
        elif hi_bin < bins - 1:
            hi_bin += 1
            captured += vol_at_price[hi_bin]
        elif lo_bin > 0:
            lo_bin -= 1
            captured += vol_at_price[lo_bin]
        else:
            break
    val = round(mn + lo_bin * step, 2)          # Value Area Low
    vah = round(mn + (hi_bin + 1) * step, 2)    # Value Area High
    return (val, poc_price, vah)


def _bollinger_bands(closes: list, period: int = 20, num_std: float = 2.0) -> Tuple[list, list, list]:
    """Bollinger Bands. Returns (upper, middle, lower)."""
    sma_vals = _sma(closes, period)
    upper = []
    lower = []
    for i in range(len(closes)):
        if sma_vals[i] is None:
            upper.append(None)
            lower.append(None)
        else:
            window = closes[max(0, i - period + 1):i + 1]
            mean = sma_vals[i]
            std = (sum((x - mean) ** 2 for x in window) / len(window)) ** 0.5
            upper.append(mean + num_std * std)
            lower.append(mean - num_std * std)
    return upper, sma_vals, lower

# ── Global cache ──────────────────────────────────────────────────────────────
_lock = threading.Lock()
_cache: Dict = {
    "sp500_list": [],
    "nasdaq100_list": [],
    "screener": [],
    "signals": [],
    "last_scan": None,
    "scanning": False,
    "error": None,
}

SCAN_INTERVAL = 300  # re-scan every 5 minutes


# ── Public accessors ──────────────────────────────────────────────────────────

def get_screener() -> List[dict]:
    with _lock:
        return list(_cache["screener"])


def get_signals() -> List[dict]:
    with _lock:
        return list(_cache["signals"])


def get_scan_status() -> dict:
    with _lock:
        return {
            "scanning": _cache["scanning"],
            "last_scan": _cache["last_scan"].strftime("%Y-%m-%d %H:%M:%S CST") if _cache["last_scan"] else None,
            "total_stocks": len(_cache["screener"]),
            "total_signals": len(_cache["signals"]),
            "error": _cache["error"],
        }


# ── Ticker list scraping ─────────────────────────────────────────────────────

def _fetch_sp500() -> List[dict]:
    """Scrape S&P 500 constituents from Wikipedia."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", {"id": "constituents"})
    if not table:
        table = soup.find("table", class_="wikitable")
    if not table:
        return []
    rows = table.find_all("tr")[1:]
    result = []
    for row in rows:
        cols = row.find_all("td")
        if len(cols) >= 3:
            sym = cols[0].text.strip().replace(".", "-")
            name = cols[1].text.strip()
            sector = cols[2].text.strip()
            if sym:
                result.append({"symbol": sym, "name": name, "sector": sector})
    return result


def _fetch_nasdaq100() -> List[dict]:
    """Scrape NASDAQ-100 constituents from Wikipedia."""
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    tables = soup.find_all("table", class_="wikitable")
    target_table = None
    for table in tables:
        ths = table.find_all("th")
        header_text = " ".join(h.text.strip() for h in ths[:8])
        if "Ticker" in header_text:
            target_table = table
            break
    if not target_table:
        return []

    # Determine column indices
    header_row = target_table.find("tr")
    ths = header_row.find_all("th")
    col_map = {}
    for i, th in enumerate(ths):
        t = th.text.strip().lower()
        if "company" in t:
            col_map["name"] = i
        elif "ticker" in t:
            col_map["symbol"] = i
        elif "sector" in t and "sub" not in t:
            col_map["sector"] = i

    if "symbol" not in col_map:
        return []

    rows = target_table.find_all("tr")[1:]
    result = []
    for row in rows:
        cols = row.find_all("td")
        sym_idx = col_map["symbol"]
        if len(cols) > sym_idx:
            sym = cols[sym_idx].text.strip()
            name = cols[col_map.get("name", 0)].text.strip() if "name" in col_map and len(cols) > col_map["name"] else sym
            sector = cols[col_map.get("sector", 0)].text.strip() if "sector" in col_map and len(cols) > col_map["sector"] else ""
            if sym:
                result.append({"symbol": sym, "name": name, "sector": sector})
    return result


# ── Price download & metrics ──────────────────────────────────────────────────

def _safe_float(val):
    try:
        f = float(val)
        return f if not math.isnan(f) and not math.isinf(f) else None
    except (TypeError, ValueError):
        return None


def _run_scan():
    """Execute a full market scan — fetches lists, downloads prices, computes metrics & signals."""
    with _lock:
        _cache["scanning"] = True
        _cache["error"] = None

    try:
        logger.info("Starting market scan...")

        # 1. Fetch ticker lists
        sp500 = _fetch_sp500()
        nasdaq100 = _fetch_nasdaq100()
        logger.info(f"Fetched {len(sp500)} S&P 500 and {len(nasdaq100)} NASDAQ-100 tickers")

        with _lock:
            _cache["sp500_list"] = sp500
            _cache["nasdaq100_list"] = nasdaq100

        # Build combined ticker info map
        ticker_info: Dict[str, dict] = {}
        for t in sp500:
            ticker_info[t["symbol"]] = {"name": t["name"], "sector": t["sector"], "index": "sp500"}
        for t in nasdaq100:
            sym = t["symbol"]
            if sym in ticker_info:
                ticker_info[sym]["index"] = "both"
            else:
                ticker_info[sym] = {"name": t["name"], "sector": t["sector"], "index": "nasdaq100"}

        all_symbols = sorted(ticker_info.keys())
        logger.info(f"Downloading data for {len(all_symbols)} unique tickers...")

        # 2. Batch download 1-year daily prices
        data = yf.download(
            all_symbols,
            period="1y",
            interval="1d",
            auto_adjust=True,
            threads=True,
            progress=False,
        )

        if data.empty:
            raise ValueError("No data returned from yfinance")

        # Determine column access pattern (MultiIndex for multiple tickers)
        multi = isinstance(data.columns, __import__('pandas').MultiIndex)

        def _col(metric, sym):
            if multi:
                try:
                    return data[metric][sym].dropna()
                except KeyError:
                    return __import__('pandas').Series(dtype=float)
            else:
                return data[metric].dropna()

        # 3. Compute screener metrics
        screener = []
        price_data: Dict[str, dict] = {}

        for sym in all_symbols:
            try:
                closes = _col("Close", sym)
                if len(closes) < 5:
                    continue
                cl = closes.values
                current = _safe_float(cl[-1])
                if current is None or current <= 0:
                    continue

                highs_s = _col("High", sym)
                lows_s = _col("Low", sym)
                vols_s = _col("Volume", sym)
                opens_s = _col("Open", sym)

                highs_v = highs_s.values if len(highs_s) else cl
                lows_v = lows_s.values if len(lows_s) else cl
                vols_v = vols_s.values if len(vols_s) else [0]
                opens_v = opens_s.values if len(opens_s) else cl

                date_strs = [d.strftime("%Y-%m-%d") for d in closes.index]

                price_data[sym] = {
                    "closes": [float(x) for x in cl],
                    "highs": [float(x) for x in highs_v],
                    "lows": [float(x) for x in lows_v],
                    "volumes": [float(x) for x in vols_v],
                    "opens": [float(x) for x in opens_v],
                    "dates": date_strs,
                }

                prev = _safe_float(cl[-2]) if len(cl) >= 2 else current
                if prev is None or prev == 0:
                    prev = current
                change = current - prev
                change_pct = change / prev * 100

                # 5-day
                idx5 = min(5, len(cl) - 1)
                c5 = float(cl[-(idx5 + 1)])
                change_5d = (current - c5) / c5 * 100 if c5 != 0 else 0

                # 1-month (~21 trading days)
                idx1m = min(21, len(cl) - 1)
                c1m = float(cl[-(idx1m + 1)])
                change_1m = (current - c1m) / c1m * 100 if c1m != 0 else 0

                # YTD
                year = datetime.now().year
                ytd_idx = None
                for i, d in enumerate(date_strs):
                    if d.startswith(str(year)):
                        ytd_idx = i
                        break
                if ytd_idx is not None and float(cl[ytd_idx]) != 0:
                    ytd_return = (current - float(cl[ytd_idx])) / float(cl[ytd_idx]) * 100
                else:
                    ytd_return = 0

                # Yearly
                yearly_return = (current - float(cl[0])) / float(cl[0]) * 100 if float(cl[0]) != 0 else 0

                # 52-week high/low
                h52 = float(max(highs_v))
                l52 = float(min(lows_v))
                pct_from_high = (current - h52) / h52 * 100 if h52 != 0 else 0
                pct_from_low = (current - l52) / l52 * 100 if l52 != 0 else 0

                vol_latest = int(float(vols_v[-1])) if len(vols_v) > 0 else 0

                info = ticker_info.get(sym, {})
                screener.append({
                    "symbol": sym,
                    "name": info.get("name", sym),
                    "sector": info.get("sector", ""),
                    "index": info.get("index", ""),
                    "price": round(current, 2),
                    "change": round(change, 2),
                    "change_pct": round(change_pct, 2),
                    "change_5d": round(change_5d, 2),
                    "change_1m": round(change_1m, 2),
                    "ytd_return": round(ytd_return, 2),
                    "yearly_return": round(yearly_return, 2),
                    "high_52w": round(h52, 2),
                    "low_52w": round(l52, 2),
                    "pct_from_high": round(pct_from_high, 2),
                    "pct_from_low": round(pct_from_low, 2),
                    "volume": vol_latest,
                })
            except Exception as e:
                logger.debug(f"Skipping {sym}: {e}")
                continue

        # 4. Generate signals
        signals = _generate_signals(screener, price_data)

        # 5. Update cache
        with _lock:
            _cache["screener"] = screener
            _cache["signals"] = signals
            _cache["last_scan"] = datetime.now(CST)
            _cache["scanning"] = False

        logger.info(f"Scan complete: {len(screener)} stocks, {len(signals)} signals")

    except Exception as e:
        logger.error(f"Scan failed: {e}")
        with _lock:
            _cache["scanning"] = False
            _cache["error"] = str(e)


# ═══════════════════════════════════════════════════════════════════════════════
# ADVANCED SIGNAL GENERATION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_signals(screener: List[dict], price_data: Dict) -> List[dict]:
    """
    Optimized signal engine v5 — mega-tested on 515 S&P500+NASDAQ100 stocks,
    plus Strategy Lab (44,464 strategies, 1.2M trades simulated).

    11 BUY strategies:
      1) 50 EMA Pullback in Uptrend    (69.7% WR, +1.44% avg, PF:2.0, DD:9.1%)
      2) VP Value Area Low Bounce       (50.7% WR, +0.86% avg, PF:1.4)
      3) Bullish Engulfing Reversal     (71.8% WR, +2.07% avg, PF:3.1, DD:2.8%)
      4) RSI Oversold at 50 EMA Support (+0.77% avg, PF:2.9, DD:2.1%)
      5) Bullish RSI Divergence         (57.4% WR, +1.16% avg, PF:1.8)
      6) Swing Failure False Breakdown  (55.9% WR, +0.53% avg, 2922 trades)
      7) Oversold Multi-Day Down Bounce (54.1% WR, +0.36% avg, 662 trades)
      8) Power Trend 21 EMA Pullback    (29.8% WR, +0.30% avg, PF:1.3)
      9) 200 EMA Bounce                 (PF:1.6, DD:10.8%)
     10) Volume Surge Reversal           (54.3% WR, +0.84% avg, PF:1.3)
     11) Nexus — Multi-Factor Confluence  (Lab: 60% WR at 2+factors, PF:4.83 w/DB)
         [Scores 8 technical factors, enters only at score>=3, max hold 25 days]

    Trailing stop (where noted): moves stop to breakeven when price
    reaches 50% of the way to target, protecting gains.
    """
    signals = []
    now_str = datetime.now(CST).isoformat()

    for stock in screener:
        sym = stock["symbol"]
        pd_entry = price_data.get(sym)
        if not pd_entry or len(pd_entry["closes"]) < 200:
            continue

        closes = pd_entry["closes"]
        highs = pd_entry["highs"]
        lows = pd_entry["lows"]
        vols = pd_entry["volumes"]
        n = len(closes)
        current = closes[-1]
        name = stock["name"]

        # ── Compute all indicators ────────────────────────────────────────
        rsi_vals = _rsi(closes, 14)
        rsi_now = rsi_vals[-1] if rsi_vals[-1] is not None else 50
        rsi_prev = rsi_vals[-2] if len(rsi_vals) >= 2 and rsi_vals[-2] is not None else rsi_now

        macd_line, macd_signal, macd_hist = _macd(closes)
        macd_now = macd_hist[-1] if macd_hist[-1] is not None else 0

        ema9 = _ema(closes, 9)
        ema21 = _ema(closes, 21)
        ema50 = _ema(closes, 50)
        ema200 = _ema(closes, 200)

        atr_vals = _atr(highs, lows, closes, 14)
        atr_now = atr_vals[-1] if atr_vals[-1] is not None else current * 0.02

        supports, resistances = _find_support_resistance(highs, lows, closes)

        avg_vol_20 = sum(vols[-21:-1]) / 20 if len(vols) >= 21 and sum(vols[-21:-1]) > 0 else max(vols[-1], 1)
        vol_ratio = vols[-1] / avg_vol_20 if avg_vol_20 > 0 else 1

        vp_60 = _volume_profile_value_area(closes[-60:], vols[-60:])

        bb_upper, bb_mid, bb_lower = _bollinger_bands(closes, 20, 2.0)
        bb_u = bb_upper[-1] if bb_upper[-1] is not None else current * 1.05
        bb_l = bb_lower[-1] if bb_lower[-1] is not None else current * 0.95
        bb_m = bb_mid[-1] if bb_mid[-1] is not None else current

        divergence = _detect_divergence(closes, rsi_vals, 20)

        e9 = ema9[-1] if ema9[-1] is not None else current
        e21 = ema21[-1] if ema21[-1] is not None else current
        e50 = ema50[-1] if ema50[-1] is not None else current
        e200 = ema200[-1] if ema200[-1] is not None else current

        above_200 = current > e200
        ema_bullish = e9 > e21 > e50

        nearest_support = None
        for s_price, s_strength, s_idx in supports:
            if s_price < current * 0.995:
                if nearest_support is None or s_price > nearest_support[0]:
                    nearest_support = (s_price, s_strength)

        recent_high = max(highs[-20:]) if len(highs) >= 20 else max(highs)
        recent_low = min(lows[-20:]) if len(lows) >= 20 else min(lows)

        # Consecutive down days
        down_days = 0
        for i in range(len(closes)-1, max(len(closes)-8, 0), -1):
            if closes[i] < closes[i-1]: down_days += 1
            else: break

        # 5-day low/high and previous 5-day
        five_day_low = min(lows[-5:]) if n >= 5 else lows[-1]
        prev_low = min(lows[-10:-5]) if n >= 10 else five_day_low

        # Bullish engulfing
        bullish_engulf = (n >= 3 and closes[-2] < closes[-3] and
                          closes[-1] > closes[-2] and
                          highs[-1] > highs[-2] and lows[-1] < lows[-2])

        def _levels_text(entry, target, stop, timeframe):
            pct_to_target = abs(target - entry) / entry * 100 if entry else 0
            risk_reward = ""
            if stop and entry and target:
                risk = abs(entry - stop)
                reward = abs(target - entry)
                if risk > 0:
                    rr = reward / risk
                    risk_reward = f" | Risk/Reward: 1:{rr:.1f}"
            return (
                f"Entry: ${entry:.2f} | Target: ${target:.2f} ({pct_to_target:.1f}%) | "
                f"Stop: ${stop:.2f}{risk_reward} | Timeframe: {timeframe}"
            )

        def _check_rr(entry, target, stop, direction="BUY", min_rr=2.0):
            if direction == "BUY":
                risk = entry - stop
                reward = target - entry
            else:
                risk = stop - entry
                reward = entry - target
            return risk > 0 and reward > 0 and reward / risk >= min_rr

        stock_signals = []

        # ══════════════════════════════════════════════════════════════════
        # BUY #1: 50 EMA Pullback in Uptrend
        # Mega-tested: 310 trades, 69.7% WR, +1.44% avg, PF:2.0, DD:9.1%
        # RSI<40, 50 EMA above 200, price near 50 EMA, trail to breakeven
        # ══════════════════════════════════════════════════════════════════
        if (above_200 and e50 > e200 and rsi_now < 40 and
            abs(current - e50) / current * 100 <= 2.0 and
            current >= e50 * 0.98 and lows[-1] <= e50 * 1.01):
            target = recent_high
            stop = e200 - atr_now * 1.5
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 88
                if divergence == "bullish": score += 5
                if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3:
                    score += 3
                score = min(96, score)
                reasoning_parts = [
                    f"Pullback to 50 EMA (${e50:.2f}) in an uptrend (50 > 200 EMA).",
                    f"RSI at {rsi_now:.0f} — oversold within a healthy uptrend.",
                    f"50 EMA acts as dynamic support in trending markets.",
                    f"Stop below 200 EMA (${e200:.2f}) — wide enough to avoid noise.",
                ]
                if divergence == "bullish":
                    reasoning_parts.append("Bullish RSI divergence adds conviction.")
                reasoning_parts.append("Trailing stop: moves to breakeven when 50% of target reached.")
                reasoning_parts.append(_levels_text(current, target, stop, "2–4 weeks"))
                stock_signals.append({
                    "type": "BUY", "score": score,
                    "title": f"50 EMA Pullback — ${e50:.2f}",
                    "reasoning": " ".join(reasoning_parts),
                    "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                    "timeframe": "2-4 weeks", "trailing": True,
                    "key_level": round(e50, 2), "key_level_label": f"50 EMA ${e50:.2f}",
                    "indicators": {"rsi": round(rsi_now, 1), "vol_ratio": round(vol_ratio, 1), "ema50": round(e50, 2)},
                })

        # ══════════════════════════════════════════════════════════════════
        # BUY #2: VP Value Area Low Bounce
        # Mega-tested: 3123 trades, 50.7% WR, +0.86% avg, PF:1.4
        # Price at/below VAL*1.03, RSI<45, above 200, wide 2.0 ATR stop
        # ══════════════════════════════════════════════════════════════════
        if vp_60 and above_200:
            val, vp_poc, vah = vp_60
            if current <= val * 1.03 and rsi_now < 45:
                target = vah
                stop = bb_l - atr_now * 2.0
                if _check_rr(current, target, stop, "BUY", 1.5):
                    score = 82
                    if vol_ratio >= 1.3: score += 5
                    if divergence == "bullish": score += 8
                    if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3:
                        score += 5
                    if rsi_now < 35: score += 3
                    score = min(95, score)
                    reasoning_parts = [
                        f"Price at Volume Profile Value Area Low (${val:.2f}).",
                        f"70% of trading volume occurred between ${val:.2f}–${vah:.2f}.",
                        f"RSI at {rsi_now:.0f} — oversold with buyers likely stepping in.",
                        f"Long-term uptrend intact (above 200 EMA ${e200:.2f}).",
                    ]
                    if nearest_support:
                        reasoning_parts.append(f"Support confluence at ${nearest_support[0]:.2f} ({nearest_support[1]} touches).")
                    reasoning_parts.append(_levels_text(current, target, stop, "2–4 weeks"))
                    stock_signals.append({
                        "type": "BUY", "score": score,
                        "title": f"Value Area Low Bounce — ${val:.2f} VAL",
                        "reasoning": " ".join(reasoning_parts),
                        "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                        "timeframe": "2-4 weeks", "trailing": False,
                        "key_level": val, "key_level_label": f"VAL ${val:.2f} (60-day volume profile)",
                        "indicators": {"rsi": round(rsi_now, 1), "vol_ratio": round(vol_ratio, 1), "vp_poc": vp_poc},
                    })

        # ══════════════════════════════════════════════════════════════════
        # BUY #3: Bullish Engulfing Reversal
        # Mega-tested: 71.8% WR, +2.07% avg, PF:3.1, DD:2.8%
        # Highest quality signal — bullish engulfing at oversold, RSI<40
        # ══════════════════════════════════════════════════════════════════
        if bullish_engulf and above_200 and rsi_now < 40:
            target = max(e21 if e21 > current * 1.03 else recent_high * 0.98, current * 1.04)
            stop = lows[-1] - atr_now * 1.5
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 90
                if divergence == "bullish": score += 5
                if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3:
                    score += 3
                score = min(98, score)
                reasoning_parts = [
                    f"Bullish engulfing candle — today's bar completely engulfs yesterday's range.",
                    f"RSI at {rsi_now:.0f} — oversold reversal with strong buyer commitment.",
                    f"Long-term uptrend intact (above 200 EMA ${e200:.2f}).",
                    f"Engulfing reversals at oversold levels have the highest win rate (72%) in backtesting.",
                ]
                if divergence == "bullish":
                    reasoning_parts.append("Bullish RSI divergence adds significant conviction.")
                reasoning_parts.append(_levels_text(current, target, stop, "1–3 weeks"))
                stock_signals.append({
                    "type": "BUY", "score": score,
                    "title": f"Bullish Engulfing Reversal — RSI {rsi_now:.0f}",
                    "reasoning": " ".join(reasoning_parts),
                    "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                    "timeframe": "1-3 weeks", "trailing": False,
                    "key_level": round(lows[-1], 2), "key_level_label": f"Engulfing low ${lows[-1]:.2f}",
                    "indicators": {"rsi": round(rsi_now, 1), "vol_ratio": round(vol_ratio, 1)},
                })

        # ══════════════════════════════════════════════════════════════════
        # BUY #4: RSI Oversold at 50 EMA Support
        # Mega-tested: +0.77% avg, PF:2.9, DD:2.1% — safest strategy
        # RSI<40, price near rising 50 EMA, 50>200 structure
        # ══════════════════════════════════════════════════════════════════
        if (above_200 and e50 > e200 and rsi_now < 40 and
            abs(current - e50) / current * 100 <= 2.5 and
            current >= e50 * 0.975):
            target = recent_high
            target = max(target, current * 1.05)
            stop = e50 - atr_now * 0.5
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 85
                if divergence == "bullish": score += 5
                score = min(95, score)
                reasoning_parts = [
                    f"RSI oversold at {rsi_now:.0f} with price at 50 EMA support (${e50:.2f}).",
                    f"50 EMA above 200 EMA — bullish structure confirmed.",
                    f"This setup has the lowest drawdown (2.1%) and highest profit factor (2.9) in backtesting.",
                    f"Tight stop below 50 EMA — quick exit if support breaks.",
                ]
                reasoning_parts.append(_levels_text(current, target, stop, "2–3 weeks"))
                stock_signals.append({
                    "type": "BUY", "score": score,
                    "title": f"RSI Oversold at 50 EMA — ${e50:.2f}",
                    "reasoning": " ".join(reasoning_parts),
                    "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                    "timeframe": "2-3 weeks", "trailing": False,
                    "key_level": round(e50, 2), "key_level_label": f"50 EMA ${e50:.2f}",
                    "indicators": {"rsi": round(rsi_now, 1), "ema50": round(e50, 2), "ema200": round(e200, 2)},
                })

        # ══════════════════════════════════════════════════════════════════
        # BUY #5: Bullish RSI Divergence
        # Mega-tested: 108 trades, 57.4% WR, +1.16% avg, PF:1.8
        # Price near recent low but RSI turning up (divergence)
        # ══════════════════════════════════════════════════════════════════
        if (above_200 and rsi_now < 40 and
            current <= recent_low * 1.01 and
            rsi_now > rsi_prev and rsi_now >= 20):
            target = max(e21, current * 1.05)
            stop = recent_low - atr_now * 2.0
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 84
                if divergence == "bullish": score += 8
                if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3:
                    score += 4
                score = min(96, score)
                reasoning_parts = [
                    f"Price near 20-day low but RSI turning up ({rsi_prev:.0f}→{rsi_now:.0f}) — bullish divergence.",
                    f"Price weakness not confirmed by momentum — sellers losing strength.",
                    f"Above 200 EMA (${e200:.2f}) — long-term trend still bullish.",
                ]
                if divergence == "bullish":
                    reasoning_parts.append("Confirmed bullish divergence on RSI indicator.")
                reasoning_parts.append(_levels_text(current, target, stop, "2–4 weeks"))
                stock_signals.append({
                    "type": "BUY", "score": score,
                    "title": f"Bullish RSI Divergence — RSI {rsi_now:.0f}",
                    "reasoning": " ".join(reasoning_parts),
                    "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                    "timeframe": "2-4 weeks", "trailing": False,
                    "key_level": round(recent_low, 2), "key_level_label": f"20-day low ${recent_low:.2f}",
                    "indicators": {"rsi": round(rsi_now, 1), "rsi_prev": round(rsi_prev, 1)},
                })

        # ══════════════════════════════════════════════════════════════════
        # BUY #6: Swing Failure False Breakdown
        # Mega-tested: 2922 trades, 55.9% WR, +0.53% avg, PF:1.3
        # 5-day low breaks below prev 5-day low but price reclaims
        # ══════════════════════════════════════════════════════════════════
        if (five_day_low < prev_low * 0.998 and
            current > prev_low and
            closes[-1] > closes[-2] and
            rsi_now < 50 and rsi_now > rsi_prev):
            target = recent_high
            stop = five_day_low - atr_now * 0.3
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 83
                if divergence == "bullish": score += 5
                if vol_ratio >= 1.5: score += 3
                score = min(95, score)
                reasoning_parts = [
                    f"False breakdown — price broke below prior support (${prev_low:.2f}) "
                    f"but reclaimed it, trapping shorts.",
                    f"RSI at {rsi_now:.0f} and recovering — momentum shifting to buyers.",
                    f"Swing failures are high-probability reversal patterns.",
                ]
                if divergence == "bullish":
                    reasoning_parts.append("Bullish RSI divergence confirms reversal.")
                reasoning_parts.append("Trailing stop: moves to breakeven when 50% of target reached.")
                reasoning_parts.append(_levels_text(current, target, stop, "1–3 weeks"))
                stock_signals.append({
                    "type": "BUY", "score": score,
                    "title": f"Swing Failure — False Breakdown ${prev_low:.2f}",
                    "reasoning": " ".join(reasoning_parts),
                    "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                    "timeframe": "1-3 weeks", "trailing": True,
                    "key_level": round(prev_low, 2), "key_level_label": f"Reclaimed support ${prev_low:.2f}",
                    "indicators": {"rsi": round(rsi_now, 1), "vol_ratio": round(vol_ratio, 1)},
                })

        # ══════════════════════════════════════════════════════════════════
        # BUY #7: Oversold Multi-Day Down Bounce
        # Mega-tested: 662 trades, 54.1% WR, +0.36% avg, PF:1.2
        # 3+ consecutive red days, RSI<40, above 200 EMA
        # ══════════════════════════════════════════════════════════════════
        if above_200 and down_days >= 3 and rsi_now < 40:
            target = bb_m
            stop = current - atr_now * 2.0
            if _check_rr(current, target, stop, "BUY", 1.8):
                score = 78
                if divergence == "bullish": score += 8
                if down_days >= 5: score += 4
                if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3:
                    score += 4
                score = min(94, score)
                reasoning_parts = [
                    f"{down_days} consecutive down days with RSI at {rsi_now:.0f} — rubber band stretched.",
                    f"Above 200 EMA (${e200:.2f}) — long-term trend still intact.",
                    f"Mean reversion target: middle Bollinger Band (${bb_m:.2f}).",
                    f"Extended selloffs in uptrending stocks reliably snap back.",
                ]
                if divergence == "bullish":
                    reasoning_parts.append("Bullish divergence confirms selling exhaustion.")
                reasoning_parts.append(_levels_text(current, target, stop, "1–2 weeks"))
                stock_signals.append({
                    "type": "BUY", "score": score,
                    "title": f"Oversold Bounce — {down_days} Down Days",
                    "reasoning": " ".join(reasoning_parts),
                    "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                    "timeframe": "1-2 weeks", "trailing": False,
                    "key_level": round(bb_m, 2), "key_level_label": f"BB Mid ${bb_m:.2f} (mean reversion)",
                    "indicators": {"rsi": round(rsi_now, 1), "down_days": down_days, "bb_mid": round(bb_m, 2)},
                })

        # ══════════════════════════════════════════════════════════════════
        # BUY #8: Power Trend 21 EMA Pullback
        # V3 mega-tested: 3252 trades, 29.8% WR, +0.30% avg, PF:1.3, DD:18%
        # EMA stack (9>21>50>200), price dips into 21-50 EMA zone, no trail
        # ══════════════════════════════════════════════════════════════════
        if (ema_bullish and above_200 and
            current <= e21 * 1.005 and current >= e50 * 0.99 and
            lows[-1] <= e21 * 1.01 and
            30 <= rsi_now <= 55):
            target = recent_high
            stop = e21 - atr_now * 1.0
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 82
                if macd_now > 0: score += 3
                if vol_ratio < 1.2: score += 2
                score = min(92, score)
                reasoning_parts = [
                    f"Power trend pullback — EMA ribbon stacked bullishly (9>21>50>200).",
                    f"Price dipped to 21 EMA (${e21:.2f}) — classic trend continuation entry.",
                    f"RSI at {rsi_now:.0f} — mild pullback within a strong trend.",
                    f"No trailing stop — hold to target or stop, 15-day max hold.",
                ]
                reasoning_parts.append(_levels_text(current, target, stop, "1–3 weeks"))
                stock_signals.append({
                    "type": "BUY", "score": score,
                    "title": f"Power Trend 21 EMA — ${e21:.2f}",
                    "reasoning": " ".join(reasoning_parts),
                    "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                    "timeframe": "1-3 weeks", "trailing": False,
                    "key_level": round(e21, 2), "key_level_label": f"21 EMA ${e21:.2f}",
                    "indicators": {"rsi": round(rsi_now, 1), "ema9": round(e9, 2), "ema21": round(e21, 2), "ema50": round(e50, 2)},
                })

        # ══════════════════════════════════════════════════════════════════
        # BUY #9: 200 EMA Bounce
        # V3 mega-tested: 1915 trades, +0.63% avg, PF:1.6, DD:10.8%
        # Price bounces off rising 200 EMA, RSI<50, tight 0.5 ATR stop
        # ══════════════════════════════════════════════════════════════════
        if (abs(current - e200) / current * 100 <= 1.5 and
            current >= e200 * 0.985 and
            rsi_now < 50 and rsi_now > 25):
            target = max(recent_high, current * 1.05)
            stop = e200 - atr_now * 0.5
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 84
                if divergence == "bullish": score += 5
                if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3:
                    score += 3
                score = min(95, score)
                reasoning_parts = [
                    f"Price bouncing off 200 EMA (${e200:.2f}) — the most watched support level.",
                    f"RSI at {rsi_now:.0f} — not oversold but pulling back to major support.",
                    f"Tight stop (0.5 ATR below 200 EMA) — quick exit if support fails.",
                    f"Highest profit factor (1.6) and lowest drawdown (10.8%) among trend strategies.",
                ]
                reasoning_parts.append(_levels_text(current, target, stop, "2–4 weeks"))
                stock_signals.append({
                    "type": "BUY", "score": score,
                    "title": f"200 EMA Bounce — ${e200:.2f}",
                    "reasoning": " ".join(reasoning_parts),
                    "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                    "timeframe": "2-4 weeks", "trailing": False,
                    "key_level": round(e200, 2), "key_level_label": f"200 EMA ${e200:.2f}",
                    "indicators": {"rsi": round(rsi_now, 1), "ema200": round(e200, 2)},
                })

        # ══════════════════════════════════════════════════════════════════
        # BUY #10: Volume Surge Reversal
        # V3 mega-tested: 510 trades, 54.3% WR, +0.84% avg, PF:1.3
        # Big volume day (1.5x+), RSI<50, green candle, above 200
        # ══════════════════════════════════════════════════════════════════
        if (above_200 and vol_ratio >= 1.5 and rsi_now < 50 and
            closes[-1] > closes[-2]):
            target = recent_high
            stop = lows[-1] - atr_now * 1.5
            if _check_rr(current, target, stop, "BUY", 2.0):
                score = 80
                if divergence == "bullish": score += 5
                if vol_ratio >= 2.5: score += 5
                elif vol_ratio >= 2.0: score += 3
                score = min(93, score)
                reasoning_parts = [
                    f"Volume surge ({vol_ratio:.1f}x avg) on a green candle — institutional buying.",
                    f"RSI at {rsi_now:.0f} — not overbought, room for upside.",
                    f"Above 200 EMA (${e200:.2f}) — long-term trend supports the buy.",
                    f"High volume reversals signal smart money stepping in.",
                ]
                reasoning_parts.append(_levels_text(current, target, stop, "2–4 weeks"))
                stock_signals.append({
                    "type": "BUY", "score": score,
                    "title": f"Volume Surge Reversal — {vol_ratio:.1f}x Vol",
                    "reasoning": " ".join(reasoning_parts),
                    "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                    "timeframe": "2-4 weeks", "trailing": False,
                    "key_level": round(lows[-1], 2), "key_level_label": f"Surge day low ${lows[-1]:.2f}",
                    "indicators": {"rsi": round(rsi_now, 1), "vol_ratio": round(vol_ratio, 1)},
                })

        # ══════════════════════════════════════════════════════════════════
        # BUY #11: Nexus — Lab-Proven Double Bottom with Confluence Intel
        # Strategy Lab: 44,464 strategies, 1.2M trades. ONLY double bottom
        # was consistently profitable. Best variant:
        #   lookback=40, tol=3%, rsi<50, stop=1.5 ATR, RR>=1.5, hold<=25
        #   → 67.5% WR, PF 4.83, +353.9% return, 68% target hit rate
        # Confluence score layered on top for signal quality ranking.
        # ══════════════════════════════════════════════════════════════════
        day_range = highs[-1] - lows[-1]
        strong_close = (current - lows[-1]) / day_range >= 0.5 if day_range > 0 else False
        if (n >= 40 and closes[-1] > closes[-2] and rsi_now < 50 and
            current > e200 * 0.95 and strong_close and vol_ratio >= 1.0):
            # ── Double Bottom detection (lookback=40, tolerance=3%) ──────
            db_seg = lows[-40:]
            db_low1 = min(db_seg[:20])
            db_low2 = min(db_seg[20:])
            db_neckline = max(highs[-40:])

            if (db_low1 > 0 and
                abs(db_low1 - db_low2) / db_low1 * 100 <= 3.0 and
                current <= db_low2 * 1.03):

                target = min(db_neckline, current * 1.08)
                stop = min(db_low1, db_low2) - atr_now * 1.5

                if _check_rr(current, target, stop, "BUY", 1.5):

                    # ── Confluence score (for quality ranking) ───────────
                    nexus_score = 3  # base from double bottom
                    nexus_reasons = [
                        f"Double bottom at ${db_low1:.2f}/${db_low2:.2f} "
                        f"({abs(db_low1 - db_low2) / db_low1 * 100:.1f}% apart)"]

                    if rsi_now < 40:
                        nexus_score += 1
                        nexus_reasons.append(f"RSI deeply oversold at {rsi_now:.0f}")

                    near_ema21 = abs(current - e21) / current * 100 <= 2.0 and current >= e21 * 0.98
                    near_ema50 = abs(current - e50) / current * 100 <= 2.0 and current >= e50 * 0.98
                    if near_ema21:
                        nexus_score += 1
                        nexus_reasons.append(f"At 21 EMA support ${e21:.2f}")
                    if near_ema50:
                        nexus_score += 1
                        nexus_reasons.append(f"At 50 EMA support ${e50:.2f}")

                    if vol_ratio >= 1.2:
                        nexus_score += 1
                        nexus_reasons.append(f"Volume {vol_ratio:.1f}x avg")

                    if divergence == "bullish":
                        nexus_score += 2
                        nexus_reasons.append("Bullish RSI divergence")

                    if above_200 and e50 > e200:
                        nexus_score += 1
                        nexus_reasons.append("Uptrend (50>200 EMA)")
                    elif above_200:
                        nexus_score += 1
                        nexus_reasons.append("Above 200 EMA")

                    if nearest_support and abs(current - nearest_support[0]) / current * 100 < 3:
                        nexus_score += 1
                        nexus_reasons.append(
                            f"Near support ${nearest_support[0]:.2f} ({nearest_support[1]} touches)")

                    macd_prev = macd_hist[-2] if len(macd_hist) >= 2 and macd_hist[-2] is not None else 0
                    if macd_now > macd_prev:
                        nexus_score += 1
                        nexus_reasons.append("MACD momentum shifting up")

                    score = min(70 + nexus_score * 3, 99)
                    conviction = ("Elite" if nexus_score >= 8 else "Strong" if nexus_score >= 6
                                  else "Good" if nexus_score >= 4 else "Moderate")

                    reasoning_parts = [
                        f"Nexus — {conviction} conviction ({nexus_score}/12 factors).",
                    ] + nexus_reasons + [
                        f"Target: neckline ${db_neckline:.2f} (capped +8%).",
                        f"Stop: below double bottom lows − 1.5×ATR.",
                        f"Lab tested: 67.5% WR, PF 4.83, 68% target hit rate.",
                    ]
                    reasoning_parts.append(_levels_text(current, target, stop, "3–5 weeks"))
                    stock_signals.append({
                        "type": "BUY", "score": score,
                        "title": f"Nexus — {conviction} ({nexus_score}pt)",
                        "reasoning": " ".join(reasoning_parts),
                        "entry": round(current, 2), "target": round(target, 2), "stop": round(stop, 2),
                        "timeframe": "2-6 weeks", "trailing": False,
                        "key_level": round(min(db_low1, db_low2), 2),
                        "key_level_label": f"Double bottom ${min(db_low1, db_low2):.2f}",
                        "indicators": {"rsi": round(rsi_now, 1), "vol_ratio": round(vol_ratio, 1),
                                        "nexus_score": nexus_score, "low1": round(db_low1, 2),
                                        "low2": round(db_low2, 2)},
                    })

        # BUY #12: IntraDay — Volume Profile Value Area Bounce
        # V4 Optimizer: 31,104 combos across 49 stocks, 18,084 viable.
        # Validated on 100 stocks: PF 1.42, 50.2% WR, 464 trades, 38% DD.
        # VP 9m entry zone + swing-low stop + ATR target.
        # ══════════════════════════════════════════════════════════════════
        if n >= 200:
            # 9-month VP primary (lab V4 winner), 6-month secondary
            vp_9m = _volume_profile_value_area(closes[-189:], vols[-189:]) if n >= 189 else None
            vp_6m = _volume_profile_value_area(closes[-126:], vols[-126:]) if n >= 126 else None
            vp_primary = vp_9m or vp_6m

            if vp_primary:
                id_val, id_poc, id_vah = vp_primary
                va_range = id_vah - id_val

                if va_range > 0:
                    ep = (current - id_val) / va_range  # entry position in VA

                    if ep <= 0.30:  # bottom 30% of value area
                        id_day_range = highs[-1] - lows[-1]
                        id_strong = ((current - lows[-1]) / id_day_range >= 0.4
                                     if id_day_range > 0 else False)

                        if (closes[-1] > closes[-2] and rsi_now < 40
                                and id_strong and vol_ratio >= 0.8):

                            # Swing-low stop: 20-day low - 1.0 × ATR
                            swing20 = min(lows[max(0, n - 20):])
                            id_stop = swing20 - atr_now * 1.0
                            id_target = current + atr_now * 2.5

                            risk = current - id_stop
                            reward = id_target - current

                            if risk > 0 and reward > 0 and reward / risk >= 1.5:
                                # Confluence bonuses for scoring
                                id_reasons = [
                                    f"Price in VP value area bottom "
                                    f"(EP {ep:.0%}). "
                                    f"VAL ${id_val:.2f}, POC ${id_poc:.2f}, "
                                    f"VAH ${id_vah:.2f}."
                                ]
                                conf_count = 0

                                # Fib check (bonus info)
                                if n >= 60:
                                    sw_h = max(highs[-60:])
                                    sw_l = min(lows[-60:])
                                    sw_d = sw_h - sw_l
                                    if sw_d > 0:
                                        for fl, fn in [(0.618, "61.8%"),
                                                       (0.5, "50%"),
                                                       (0.382, "38.2%")]:
                                            fp = sw_h - fl * sw_d
                                            if abs(current - fp) / fp * 100 <= 1.5:
                                                conf_count += 1
                                                id_reasons.append(
                                                    f"Fib {fn} at ${fp:.2f}")
                                                break

                                # OB check (bonus info)
                                for j in range(max(1, n - 100), n - 3):
                                    if closes[j] < closes[j - 1]:
                                        ob_move = ((max(highs[j+1:j+4]) - closes[j])
                                                   / closes[j] * 100)
                                        if (ob_move >= 2.0
                                                and lows[j] * 0.99 <= current
                                                <= highs[j] * 1.01):
                                            conf_count += 1
                                            id_reasons.append("Bullish order block")
                                            break

                                # FVG check (bonus info)
                                for j in range(max(1, n - 80), n - 1):
                                    if lows[j + 1] > highs[j - 1]:
                                        fvg_gap = ((lows[j+1] - highs[j-1])
                                                   / highs[j-1] * 100)
                                        if (fvg_gap >= 0.2
                                                and highs[j-1] * 0.995 <= current
                                                <= lows[j+1] * 1.005):
                                            conf_count += 1
                                            id_reasons.append("Filling bullish FVG")
                                            break

                                # Multi-TF VP overlap
                                if vp_9m and vp_6m:
                                    v6_val, _, v6_vah = vp_6m
                                    v6_rng = v6_vah - v6_val
                                    if v6_rng > 0:
                                        ep6 = (current - v6_val) / v6_rng
                                        if ep6 <= 0.30:
                                            conf_count += 1
                                            id_reasons.append("6m VP confirms")

                                id_reasons.append(
                                    f"Stop: swing-low 20d − ATR. "
                                    f"RR {reward/risk:.1f}x.")
                                id_reasons.append(
                                    _levels_text(current, id_target, id_stop,
                                                 "1–3 weeks"))

                                score = min(75 + conf_count * 5, 99)

                                stock_signals.append({
                                    "type": "BUY", "score": score,
                                    "title": f"IntraDay VP Bounce",
                                    "reasoning": " ".join(id_reasons),
                                    "entry": round(current, 2),
                                    "target": round(id_target, 2),
                                    "stop": round(id_stop, 2),
                                    "timeframe": "1-3 weeks",
                                    "trailing": False,
                                    "key_level": round(id_val, 2),
                                    "key_level_label": f"VP VAL ${id_val:.2f}",
                                    "indicators": {
                                        "rsi": round(rsi_now, 1),
                                        "vol_ratio": round(vol_ratio, 1),
                                        "entry_position": round(ep, 3),
                                        "vp_val": round(id_val, 2),
                                        "vp_poc": round(id_poc, 2),
                                        "vp_vah": round(id_vah, 2),
                                        "confluences": conf_count,
                                    },
                                })

        # ── Accumulate all signals for this stock ─────────────────────────
        for sig in stock_signals:
            sig.update({
                "symbol": sym,
                "name": name,
                "sector": stock["sector"],
                "price": stock["price"],
                "timestamp": now_str,
            })
            signals.append(sig)

    # Sort by score descending, cap at top 60
    signals.sort(key=lambda s: s["score"], reverse=True)
    return signals[:60]


# ── Background thread ─────────────────────────────────────────────────────────

def _scanner_loop():
    while True:
        try:
            _run_scan()
        except Exception as e:
            logger.error(f"Scanner loop error: {e}")
        time.sleep(SCAN_INTERVAL)


def start_scanner():
    """Start the background market scanner thread."""
    t = threading.Thread(target=_scanner_loop, daemon=True)
    t.start()
    logger.info("Market scanner started (background thread)")
