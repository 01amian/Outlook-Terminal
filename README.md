# Outlook Terminal

A Bloomberg-style financial terminal and web dashboard for real-time stock analysis, signal scanning, and backtesting.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

Outlook Terminal is a full-featured financial analysis platform with two interfaces:

- **Web Dashboard** — A single-page Bloomberg-style app (Flask + TradingView Lightweight Charts) with live prices, interactive charts, news aggregation, screener, trading signals, and backtesting.
- **CLI Terminal** — A Textual-based TUI that renders ASCII candlestick charts and real-time data in the terminal.

### Key Capabilities

| Feature | Description |
|---------|-------------|
| **Live Quotes** | Real-time price, YTD%, 52-week range, PE, dividend yield, sector info |
| **Interactive Charts** | OHLC candles via TradingView — 8 timeframes (1m to 1Mo), infinite scroll-back |
| **Signal Scanner** | Background scanner (S&P 500 + NASDAQ) running 12 proven strategies every 5 min |
| **News Aggregation** | Multi-source news (Bing RSS, Yahoo Finance) with AI summaries |
| **Backtesting Engine** | Historical trade simulation with trailing stops, equity curves, and detailed metrics |
| **Screener** | ~500 stocks with live metrics and filterable signals |

---

## Architecture

```
┌───────────────────────────────────────┐
│         Flask Web App (app.py)        │
│        Port 5006 — Web Dashboard      │
├───────────────────────────────────────┤
│      Textual CLI (terminal.py)        │
│        ASCII Terminal Interface        │
└──────────────┬────────────────────────┘
               │  REST API Layer
               ▼
    ┌──────────────────────┐
    │   Scanner (scanner.py)│ ← 12 strategy engines, 5-min loop
    │   Backtest (backtest.py)│ ← Historical simulation
    │   Data (data.py)      │ ← yfinance, news RSS, scraping
    │   Timeframes (timeframes.py)│
    └──────────────────────┘
               │
               ▼
       External APIs: Yahoo Finance, Bing News RSS
```

---

## Project Structure

```
├── app.py                 # Flask web server — all API routes
├── data.py                # Data fetching (quotes, OHLC, news)
├── scanner.py             # Background signal scanner (12 strategies)
├── backtest.py            # Backtesting engine with trailing stops
├── chart.py               # ASCII candlestick chart widget (Textual)
├── terminal.py            # Bloomberg-style CLI terminal (Textual TUI)
├── timeframes.py          # Timeframe configuration (1m → 1Mo)
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html         # Single-page web dashboard (Bloomberg UI)
├── static/                # Reserved for static assets
└── research/              # Strategy R&D, optimization, and results
    ├── labs/              # Strategy experimentation notebooks
    │   ├── strategy_lab.py
    │   ├── intraday_lab.py
    │   └── intraday_lab_p2.py
    ├── optimization/      # Parameter tuning & large-scale testing
    │   ├── general/       # Daily timeframe optimization (mega tests)
    │   ├── intraday/      # Intraday (1H) optimization suites
    │   └── nexus/         # Multi-factor "Nexus" confluence strategy
    ├── scripts/           # Analysis utilities & helpers
    └── results/           # Backtest output logs & performance summaries
```

---

## Trading Strategies

The scanner implements 12 backtested signal strategies:

| # | Strategy | Win Rate | Profit Factor |
|---|----------|----------|---------------|
| 1 | 50 EMA Pullback in Uptrend | 69.7% | 2.0 |
| 2 | VP Value Area Low Bounce | 50.7% | 1.4 |
| 3 | Bullish Engulfing Reversal | 71.8% | 3.1 |
| 4 | RSI Oversold at 50 EMA Support | — | 2.9 |
| 5 | Bullish RSI Divergence | 57.4% | 1.8 |
| 6 | Swing Failure False Breakdown | 55.9% | — |
| 7 | Oversold Multi-Day Down Bounce | 54.1% | — |
| 8 | Power Trend 21 EMA Pullback | 29.8% | 1.3 |
| 9 | 200 EMA Bounce | — | 1.6 |
| 10 | Volume Surge Reversal | 54.3% | 1.3 |
| 11 | Nexus (Multi-Factor Confluence) | 60.0% | 4.83 |
| 12 | IntraDay VP Bounce | 50.2% | 1.42 |

Strategies use EMA/SMA, RSI (14), MACD (12/26/9), ATR (14), Bollinger Bands, Volume Profile (VAH/VAL/POC), and support/resistance clustering.

---

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/outlook-terminal.git
cd outlook-terminal

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Running the Web Dashboard

```bash
python app.py
```

The app launches on **http://localhost:5006** and opens your browser automatically.

### Running the CLI Terminal

```bash
python terminal.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/quote/<symbol>` | Full stock quote with financials |
| GET | `/api/chart/<symbol>?tf=1D` | OHLC candle data for charting |
| GET | `/api/chart/<symbol>/more?tf=1D&before=<ts>` | Load older candles (infinite scroll) |
| GET | `/api/live_price/<symbol>` | Real-time price snapshot |
| GET | `/api/screener` | All scanned stocks with metrics |
| GET | `/api/signals` | Active buy/sell/alert signals |
| GET | `/api/news/<symbol>` | Aggregated news with AI summaries |
| POST | `/api/backtest/run` | Start a backtest |
| GET | `/api/backtest/status` | Backtest progress (0–100%) |
| GET | `/api/backtest/results` | Completed backtest results |
| POST | `/api/backtest/stop` | Cancel running backtest |

---

## Tech Stack

- **Backend**: Python, Flask
- **Frontend**: Vanilla JS, TradingView Lightweight Charts
- **CLI**: Textual (TUI framework), Rich
- **Data**: yfinance, feedparser, BeautifulSoup
- **Analysis**: NumPy/Pandas (via yfinance), custom indicators

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
