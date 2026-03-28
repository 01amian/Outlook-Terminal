"""
Outlook Terminal — Candle Timeframe Configuration.

Edit this file to change timeframe labels, candle intervals, and how much
history is shown by default for each timeframe.

Each entry in CANDLE_TIMEFRAMES maps a display label to:
    interval  – yfinance candle interval (e.g. "1m", "5m", "1h", "1d")
    period    – yfinance history period   (e.g. "4h" is not a valid yf period,
                so we use 'days' instead; see below)
    days      – how many calendar days of history to fetch by default.
                For intraday intervals yfinance limits to the last 60 days
                of 1m data and 730 days for other intraday intervals.
    time_visible – whether the time-of-day axis labels are shown on the chart.

Feel free to add, remove, or reorder entries. The first key becomes the
frontend default if no explicit default is set.
"""

from typing import Dict

# ── Candle Timeframe Map ─────────────────────────────────────────────────────
# label -> { interval, days, time_visible }
#
# "interval" must be a valid yfinance interval string:
#   1m, 2m, 5m, 15m, 30m, 60m/1h, 90m, 1d, 5d, 1wk, 1mo, 3mo
#
# "days" controls how many calendar days of candle history to fetch.
#   - For 1m data, yfinance only keeps the last 30 calendar days.
#   - For 2m–90m data, yfinance keeps the last 730 calendar days.
#   - For 1d and above, there is no practical limit.
#
# "time_visible" shows HH:MM on the chart time axis (useful for intraday).

CANDLE_TIMEFRAMES: Dict[str, dict] = {
    "1m": {
        "interval": "1m",
        "days": 5,           # fetch 5 days to ensure we capture last trading day
        "time_visible": True,
    },
    "5m": {
        "interval": "5m",
        "days": 3,           # ~3 trading days of 5-min candles
        "time_visible": True,
    },
    "15m": {
        "interval": "15m",
        "days": 7,           # ~1 week of 15-min candles
        "time_visible": True,
    },
    "1H": {
        "interval": "1h",
        "days": 30,          # ~1 month of hourly candles
        "time_visible": True,
    },
    "4H": {
        "interval": "1h",    # yfinance has no native 4h; we fetch 1h and resample
        "days": 90,          # ~3 months of 4-hour candles
        "time_visible": True,
        "resample": "4h",    # signals that data.py should resample to 4-hour bars
    },
    "1D": {
        "interval": "1d",
        "days": 365,         # ~1 year of daily candles
        "time_visible": False,
    },
    "1W": {
        "interval": "1wk",
        "days": 1825,        # ~5 years of weekly candles
        "time_visible": False,
    },
    "1Mo": {
        "interval": "1mo",
        "days": 3650,        # ~10 years of monthly candles
        "time_visible": False,
    },
}

# The default timeframe label shown when a ticker is first loaded.
DEFAULT_TIMEFRAME = "1D"

# Ordered list of labels for the UI buttons (matches dict key order).
TIMEFRAME_LABELS = list(CANDLE_TIMEFRAMES.keys())
