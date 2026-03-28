"""
Outlook Terminal — Bloomberg-style financial terminal.
Data providers: Yahoo Finance, Google News RSS, SEC RSS.
"""

import time
import yfinance as yf
import feedparser
import requests
import pytz
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote_plus, parse_qs, urlparse
from typing import List, Dict, Optional

from timeframes import CANDLE_TIMEFRAMES, DEFAULT_TIMEFRAME, TIMEFRAME_LABELS

# Central Standard Time
CST = pytz.timezone("US/Central")


# ── Data fetching helpers ────────────────────────────────────────────────────

def fetch_ticker_data(symbol: str) -> dict:
    """Fetch price, YTD %, company info, key stats from Yahoo Finance."""
    tk = yf.Ticker(symbol)
    info = tk.info or {}
    hist = tk.history(period="ytd")

    current_price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    currency = info.get("currency", "USD")

    # YTD calculation
    ytd_pct = None
    if not hist.empty and current_price:
        ytd_start = hist["Close"].iloc[0]
        ytd_pct = ((current_price - ytd_start) / ytd_start) * 100

    # 52-week range
    fifty_two_low = info.get("fiftyTwoWeekLow")
    fifty_two_high = info.get("fiftyTwoWeekHigh")

    # Day range
    day_low = info.get("dayLow") or info.get("regularMarketDayLow")
    day_high = info.get("dayHigh") or info.get("regularMarketDayHigh")

    return {
        "symbol": symbol.upper(),
        "name": info.get("longName") or info.get("shortName", symbol.upper()),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "exchange": info.get("exchange", "N/A"),
        "currency": currency,
        "current_price": current_price,
        "previous_close": info.get("previousClose"),
        "open": info.get("open") or info.get("regularMarketOpen"),
        "day_low": day_low,
        "day_high": day_high,
        "fifty_two_low": fifty_two_low,
        "fifty_two_high": fifty_two_high,
        "volume": info.get("volume") or info.get("regularMarketVolume"),
        "avg_volume": info.get("averageVolume"),
        "market_cap": info.get("marketCap"),
        "pe_ratio": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "eps": info.get("trailingEps"),
        "dividend_yield": info.get("dividendYield"),
        "beta": info.get("beta"),
        "ytd_pct": ytd_pct,
        "fifty_day_avg": info.get("fiftyDayAverage"),
        "two_hundred_day_avg": info.get("twoHundredDayAverage"),
        "description": info.get("longBusinessSummary", ""),
        "website": info.get("website", ""),
        "employees": info.get("fullTimeEmployees"),
        "target_mean": info.get("targetMeanPrice"),
        "target_high": info.get("targetHighPrice"),
        "target_low": info.get("targetLowPrice"),
        "recommendation": info.get("recommendationKey", "").upper(),
        "revenue": info.get("totalRevenue"),
        "gross_profit": info.get("grossProfits"),
        "ebitda": info.get("ebitda"),
        "profit_margin": info.get("profitMargins"),
        "debt_to_equity": info.get("debtToEquity"),
        "return_on_equity": info.get("returnOnEquity"),
        "free_cash_flow": info.get("freeCashflow"),
    }


# Re-export for backward compat (terminal.py / chart.py may use TIMEFRAMES)
TIMEFRAMES = CANDLE_TIMEFRAMES


def _fetch_raw_history(symbol: str, timeframe: str):
    """Fetch raw yfinance history DataFrame for a timeframe config."""
    cfg = CANDLE_TIMEFRAMES.get(timeframe)
    if cfg is None:
        cfg = CANDLE_TIMEFRAMES.get(DEFAULT_TIMEFRAME)

    interval = cfg["interval"]
    days = cfg["days"]

    # yfinance needs a period string or start/end dates.
    # NOTE: yfinance end date is exclusive — pass tomorrow so today is included.
    # For intraday 1m data, max is 30 days; for other intraday, 730.
    end = datetime.now() + timedelta(days=1)   # +1: include today's partial bar
    start = end - timedelta(days=days + 1)

    tk = yf.Ticker(symbol)
    hist = tk.history(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                      interval=interval)
    if hist.empty:
        return hist

    # Resample to 4-hour bars if requested
    if cfg.get("resample"):
        rule = cfg["resample"]
        hist = hist.resample(rule).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()

    return hist


def fetch_ohlc(symbol: str, timeframe: str = None) -> List[dict]:
    """Fetch OHLC candle data for a given timeframe."""
    if timeframe is None:
        timeframe = DEFAULT_TIMEFRAME
    cfg = CANDLE_TIMEFRAMES.get(timeframe, CANDLE_TIMEFRAMES[DEFAULT_TIMEFRAME])
    hist = _fetch_raw_history(symbol, timeframe)
    if hist.empty:
        return []
    candles = []
    for idx, row in hist.iterrows():
        ts = idx.tz_convert(CST) if idx.tzinfo else idx
        if cfg.get("time_visible"):
            label = ts.strftime("%b %d %H:%M")
        else:
            label = ts.strftime("%b %d")
        candles.append({
            "date": label,
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "volume": int(row["Volume"]),
        })
    return candles


def fetch_ohlc_json(symbol: str, timeframe: str = None) -> List[dict]:
    """Fetch OHLC data with Unix timestamps shifted to CST for the web chart.

    TradingView Lightweight Charts renders timestamps as UTC. To display
    Central Time on the axis we shift each timestamp by the CST/CDT offset
    so that the UTC interpretation yields the correct CST wall-clock time.
    """
    if timeframe is None:
        timeframe = DEFAULT_TIMEFRAME
    hist = _fetch_raw_history(symbol, timeframe)
    if hist.empty:
        return []
    candles = []
    for idx, row in hist.iterrows():
        # Shift timestamp so chart (which renders UTC) shows CST
        if idx.tzinfo:
            cst_dt = idx.tz_convert(CST)
            offset_sec = int(cst_dt.utcoffset().total_seconds())
        else:
            offset_sec = -21600  # fallback: CST = UTC-6
        fake_time = int(idx.timestamp()) + offset_sec
        candles.append({
            "time": fake_time,
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
        })
    return candles


# Max number of extra days to fetch per scroll-back request, per interval type
_LOOKBACK_LIMITS = {
    "1m": 25,    # yfinance max ~30 days total for 1m
    "2m": 60,
    "5m": 60,
    "15m": 60,
    "30m": 120,
    "1h": 365,
    "1d": 3650,
    "1wk": 7300,
    "1mo": 7300,
}


def fetch_ohlc_json_range(symbol: str, timeframe: str, end_ts: int, num_extra_days: int = 90) -> List[dict]:
    """Fetch older OHLC candles ending before *end_ts* (Unix timestamp, CST-shifted).

    Returns candles with CST-shifted timestamps, identical format to
    fetch_ohlc_json, but for the date range **before** the caller's
    earliest loaded candle.
    """
    cfg = CANDLE_TIMEFRAMES.get(timeframe)
    if cfg is None:
        cfg = CANDLE_TIMEFRAMES.get(DEFAULT_TIMEFRAME)

    interval = cfg["interval"]
    max_days = _LOOKBACK_LIMITS.get(interval, 365)
    extra = min(num_extra_days, max_days)

    # Reverse the CST shift that was applied when the frontend timestamp was created
    # to recover the true UTC timestamp.
    sample_dt = datetime.utcfromtimestamp(end_ts)
    cst_now = datetime.now(CST)
    offset_sec = int(cst_now.utcoffset().total_seconds())
    real_utc = end_ts - offset_sec  # undo the offset we added
    end_dt = datetime.utcfromtimestamp(real_utc)
    start_dt = end_dt - timedelta(days=extra)

    tk = yf.Ticker(symbol)
    hist = tk.history(start=start_dt.strftime("%Y-%m-%d"),
                      end=end_dt.strftime("%Y-%m-%d"),
                      interval=interval)
    if hist.empty:
        return []

    if cfg.get("resample"):
        rule = cfg["resample"]
        hist = hist.resample(rule).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()

    candles = []
    for idx, row in hist.iterrows():
        if idx.tzinfo:
            cst_dt = idx.tz_convert(CST)
            off = int(cst_dt.utcoffset().total_seconds())
        else:
            off = -21600
        fake_time = int(idx.timestamp()) + off
        candles.append({
            "time": fake_time,
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
        })
    return candles


def fetch_live_price(symbol: str) -> dict:
    """Ultra-fast live price using yfinance fast_info (works for stocks & crypto like BTC-USD)."""
    tk = yf.Ticker(symbol)
    price = prev = day_high = day_low = volume = None

    # Try fast_info first (yfinance >= 0.2) — much faster than full .info
    try:
        fi = tk.fast_info
        price    = fi.last_price
        prev     = fi.previous_close
        day_high = fi.day_high
        day_low  = fi.day_low
        volume   = fi.last_volume
    except Exception:
        pass

    # Fallback: fetch last 2 daily bars
    if price is None:
        try:
            hist = tk.history(period="2d", interval="1d")
            if not hist.empty:
                price    = float(hist["Close"].iloc[-1])
                day_high = float(hist["High"].iloc[-1])
                day_low  = float(hist["Low"].iloc[-1])
                volume   = int(hist["Volume"].iloc[-1])
                if len(hist) >= 2:
                    prev = float(hist["Close"].iloc[-2])
        except Exception:
            pass

    change     = (price - prev)         if (price is not None and prev is not None) else None
    change_pct = (change / prev * 100)  if (change is not None and prev and prev != 0) else None
    return {
        "symbol":     symbol.upper(),
        "price":      round(price,      6) if price      is not None else None,
        "change":     round(change,     6) if change     is not None else None,
        "change_pct": round(change_pct, 2) if change_pct is not None else None,
        "day_high":   round(day_high,   6) if day_high   is not None else None,
        "day_low":    round(day_low,    6) if day_low    is not None else None,
        "volume":     int(volume)          if volume     is not None else None,
        "timestamp":  int(time.time()),
    }


def fetch_latest_bar(symbol: str, timeframe: str = None) -> Optional[dict]:
    """Fetch the most recent candle bar for live chart updates (stocks & crypto)."""
    if timeframe is None:
        timeframe = DEFAULT_TIMEFRAME
    cfg = CANDLE_TIMEFRAMES.get(timeframe, CANDLE_TIMEFRAMES[DEFAULT_TIMEFRAME])
    interval = cfg["interval"]
    # Use period-based fetch — more reliable than date range for current partial bars.
    # yfinance's end-date is exclusive, so date ranges often miss the current bar.
    period_map = {
        "1m":  "1d",
        "5m":  "2d",
        "15m": "5d",
        "30m": "5d",
        "1h":  "5d",
        "60m": "5d",
        "1d":  "5d",
        "1wk": "1mo",
        "1mo": "3mo",
    }
    tk = yf.Ticker(symbol)
    hist = tk.history(period=period_map.get(interval, "5d"), interval=interval)
    if hist.empty:
        return None

    if cfg.get("resample"):
        hist = hist.resample(cfg["resample"]).agg({
            "Open": "first", "High": "max",
            "Low":  "min",  "Close": "last", "Volume": "sum",
        }).dropna()
        if hist.empty:
            return None

    idx = hist.index[-1]
    row = hist.iloc[-1]
    offset_sec = int(idx.tz_convert(CST).utcoffset().total_seconds()) if idx.tzinfo else -21600
    fake_time  = int(idx.timestamp()) + offset_sec
    return {
        "time":   fake_time,
        "open":   round(float(row["Open"]),  6),
        "high":   round(float(row["High"]),  6),
        "low":    round(float(row["Low"]),   6),
        "close":  round(float(row["Close"]), 6),
        "volume": int(row["Volume"]),
    }


def fetch_bing_news(query: str, count: int = 15) -> List[dict]:
    """Fetch news from Bing News RSS. Provides real URLs and description snippets."""
    url = f"https://www.bing.com/news/search?q={quote_plus(query)}&format=rss"
    feed = feedparser.parse(url)
    articles = []
    for entry in feed.entries[:count]:
        published = ""
        published_sort = ""
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            utc_dt = datetime(*entry.published_parsed[:6], tzinfo=pytz.utc)
            cst_dt = utc_dt.astimezone(CST)
            published = cst_dt.strftime("%b %d, %H:%M CST")
            published_sort = cst_dt.isoformat()

        # Extract real URL from Bing redirect
        raw_link = entry.get("link", "")
        parsed = urlparse(raw_link)
        qs = parse_qs(parsed.query)
        real_url = qs.get("url", [raw_link])[0]

        # Use RSS description as summary (first sentence)
        desc = entry.get("summary", "")
        if desc:
            desc = BeautifulSoup(desc, "html.parser").get_text(strip=True)
            # Take just the first sentence
            for end_char in [".", "!", "?"]:
                idx = desc.find(end_char)
                if idx > 20:
                    desc = desc[: idx + 1]
                    break
            else:
                if len(desc) > 160:
                    desc = desc[:157] + "..."

        articles.append({
            "title": entry.get("title", ""),
            "link": real_url,
            "published": published,
            "published_sort": published_sort,
            "summary": desc,
        })
    return articles


def fetch_yahoo_news(symbol: str, count: int = 10) -> List[dict]:
    """Fetch news directly from yfinance."""
    tk = yf.Ticker(symbol)
    articles = []
    try:
        news = tk.news or []
    except Exception:
        news = []
    for item in news[:count]:
        published = ""
        published_sort = ""
        pub_ts = item.get("providerPublishTime")
        if pub_ts:
            utc_dt = datetime.fromtimestamp(pub_ts, tz=pytz.utc)
            cst_dt = utc_dt.astimezone(CST)
            published = cst_dt.strftime("%b %d, %H:%M CST")
            published_sort = cst_dt.isoformat()
        articles.append({
            "title": item.get("title", ""),
            "link": item.get("link", ""),
            "published": published,
            "published_sort": published_sort,
            "summary": "",
        })
    return articles


def _scrape_summary(url: str, timeout: int = 5) -> str:
    """Fetch the article page and extract the first meaningful sentence as a summary."""
    if not url:
        return ""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
        resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        container = soup.find("article") or soup.find("main") or soup.find("body")
        if not container:
            return ""

        paragraphs = container.find_all("p")
        for p in paragraphs:
            text = p.get_text(strip=True)
            if len(text) < 40:
                continue
            for end_char in [".", "!", "?"]:
                idx = text.find(end_char)
                if idx > 30:
                    return text[: idx + 1]
            if len(text) > 150:
                return text[:147] + "..."
            return text
    except Exception:
        pass
    return ""


def fetch_all_news(symbol: str, company_name: str) -> List[dict]:
    """Aggregate news from multiple sources, deduplicate by title."""
    all_news = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(fetch_bing_news, f"{symbol} stock", 15): "bing_ticker",
            executor.submit(fetch_bing_news, f"{company_name} stock market", 12): "bing_name",
            executor.submit(fetch_bing_news, f"{symbol} news", 10): "bing_news",
            executor.submit(fetch_yahoo_news, symbol, 10): "yahoo",
        }
        for future in as_completed(futures):
            try:
                all_news.extend(future.result())
            except Exception:
                pass

    # Deduplicate by title similarity
    seen_titles = set()
    unique = []
    for article in all_news:
        key = article["title"].lower().strip()[:80]
        if key not in seen_titles:
            seen_titles.add(key)
            unique.append(article)

    # Sort by date descending (most recent first) using ISO timestamp
    unique.sort(key=lambda x: x.get("published_sort", ""), reverse=True)

    # Limit and fill missing summaries by scraping articles in parallel
    unique = unique[:30]
    articles_needing_summary = [
        (i, a["link"]) for i, a in enumerate(unique)
        if not a.get("summary") and a.get("link")
    ]
    if articles_needing_summary:
        with ThreadPoolExecutor(max_workers=8) as executor:
            future_to_idx = {
                executor.submit(_scrape_summary, link): idx
                for idx, link in articles_needing_summary
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    unique[idx]["summary"] = future.result()
                except Exception:
                    unique[idx]["summary"] = ""

    return unique


def format_large_number(n) -> str:
    """Format large numbers: 1.2T, 350.5B, 12.3M, etc."""
    if n is None:
        return "N/A"
    abs_n = abs(n)
    sign = "-" if n < 0 else ""
    if abs_n >= 1_000_000_000_000:
        return f"{sign}{abs_n / 1_000_000_000_000:.2f}T"
    if abs_n >= 1_000_000_000:
        return f"{sign}{abs_n / 1_000_000_000:.2f}B"
    if abs_n >= 1_000_000:
        return f"{sign}{abs_n / 1_000_000:.2f}M"
    if abs_n >= 1_000:
        return f"{sign}{abs_n / 1_000:.1f}K"
    return f"{sign}{abs_n:,.2f}"


def format_pct(val) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%" if abs(val) < 10 else f"{val:.2f}%"
