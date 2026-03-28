"""
Outlook Terminal — Bloomberg-style financial terminal application.
Run:  python terminal.py
"""

from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical, ScrollableContainer
from textual.widgets import (
    Header, Footer, Static, Input, DataTable, LoadingIndicator, Label, RichLog
)
from textual.binding import Binding
from textual.css.query import NoMatches
from textual import work
from rich.text import Text
from rich.panel import Panel
from rich.table import Table
from rich.console import Group
from rich import box
from datetime import datetime

from typing import List

from data import (
    fetch_ticker_data,
    fetch_all_news,
    fetch_ohlc,
    TIMEFRAMES,
    format_large_number,
    format_pct,
)
from chart import CandleChart


# ── CSS Theme (Bloomberg-inspired) ──────────────────────────────────────────

BLOOMBERG_CSS = """
Screen {
    background: #0a0e14;
}

#header-bar {
    dock: top;
    height: 3;
    background: #ff6600;
    color: #000000;
    text-align: center;
    text-style: bold;
    padding: 1 2;
}

#ticker-input-container {
    dock: top;
    height: 3;
    background: #121820;
    padding: 0 1;
    layout: horizontal;
}

#ticker-label {
    width: 12;
    color: #ff6600;
    text-style: bold;
    padding: 1 0;
}

#ticker-input {
    width: 1fr;
    background: #1a2230;
    color: #00ff88;
    border: tall #ff6600;
}

#ticker-input:focus {
    border: tall #ff9900;
}

#main-content {
    layout: horizontal;
    height: 1fr;
}

#left-panel {
    width: 50%;
    height: 100%;
    border-right: solid #1e2a38;
}

#right-panel {
    width: 50%;
    height: 100%;
}

#price-banner {
    height: auto;
    max-height: 7;
    background: #0d1117;
    border-bottom: solid #1e2a38;
    padding: 1 2;
}

#chart-panel {
    height: 22;
    background: #0a0e14;
    border-bottom: solid #1e2a38;
    padding: 0 0;
}

#chart-panel:focus-within {
    border: tall #ff6600;
}

#stats-panel {
    height: 1fr;
    background: #0a0e14;
    padding: 1 2;
    overflow-y: auto;
}

#news-header {
    height: 3;
    background: #0d1117;
    border-bottom: solid #1e2a38;
    padding: 1 2;
    color: #ff6600;
    text-style: bold;
}

#news-feed {
    height: 1fr;
    background: #0a0e14;
    padding: 1 2;
    overflow-y: auto;
}

#company-desc {
    height: auto;
    max-height: 8;
    background: #0d1117;
    border-top: solid #1e2a38;
    padding: 1 2;
    color: #8899aa;
}

#status-bar {
    dock: bottom;
    height: 1;
    background: #ff6600;
    color: #000000;
    text-style: bold;
    padding: 0 2;
}

#loading-container {
    align: center middle;
    height: 1fr;
    width: 1fr;
}

#welcome-screen {
    align: center middle;
    height: 1fr;
    width: 1fr;
}

#welcome-text {
    text-align: center;
    color: #ff6600;
    text-style: bold;
    padding: 2 4;
}

.hidden {
    display: none;
}

.stat-label {
    color: #667788;
}

.stat-value {
    color: #e0e0e0;
    text-style: bold;
}

.positive {
    color: #00ff88;
}

.negative {
    color: #ff4444;
}

.news-item {
    margin-bottom: 1;
}

.news-time {
    color: #ff6600;
}

.news-source {
    color: #667788;
}

.news-title {
    color: #ccddee;
}
"""


# ── Application ─────────────────────────────────────────────────────────────

class OutlookTerminal(App):
    """Bloomberg-style financial terminal."""

    CSS = BLOOMBERG_CSS

    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", show=True),
        Binding("ctrl+l", "focus_ticker", "Search Ticker", show=True),
        Binding("ctrl+r", "refresh", "Refresh", show=True),
        Binding("escape", "focus_ticker", "Back to Search", show=False),
    ]

    TITLE = "OUTLOOK TERMINAL"

    def __init__(self):
        super().__init__()
        self.current_symbol = None
        self.current_data = None
        self.current_candles = {}  # timeframe -> candles cache

    def compose(self) -> ComposeResult:
        yield Static(
            " ██████  ██    ██ ████████ ██       ██████   ██████  ██   ██\n"
            "██    ██ ██    ██    ██    ██      ██    ██ ██    ██ ██  ██\n"
            "██    ██ ██    ██    ██    ██      ██    ██ ██    ██ █████\n"
            "██    ██ ██    ██    ██    ██      ██    ██ ██    ██ ██  ██\n"
            " ██████   ██████     ██    ███████  ██████   ██████  ██   ██  TERMINAL",
            id="header-bar",
        )
        with Horizontal(id="ticker-input-container"):
            yield Label("TICKER ▸ ", id="ticker-label")
            yield Input(
                placeholder="Enter ticker symbol (e.g. AAPL, MSFT, TSLA) and press Enter",
                id="ticker-input",
            )
        with Container(id="main-content"):
            # Welcome screen
            with Container(id="welcome-screen"):
                yield Static(
                    "\n\n"
                    "    ╔══════════════════════════════════════════════════════╗\n"
                    "    ║                                                      ║\n"
                    "    ║          OUTLOOK FINANCIAL TERMINAL v1.0             ║\n"
                    "    ║                                                      ║\n"
                    "    ║    Enter a ticker symbol above to begin              ║\n"
                    "    ║                                                      ║\n"
                    "    ║    Data: Yahoo Finance | Google News                 ║\n"
                    "    ║                                                      ║\n"
                    "    ║    Shortcuts:                                        ║\n"
                    "    ║      Ctrl+L  ─  Focus search bar                    ║\n"
                    "    ║      Ctrl+R  ─  Refresh current ticker              ║\n"
                    "    ║      Ctrl+Q  ─  Quit terminal                       ║\n"
                    "    ║                                                      ║\n"
                    "    ╚══════════════════════════════════════════════════════╝\n",
                    id="welcome-text",
                )
            # Loading screen
            with Container(id="loading-container", classes="hidden"):
                yield LoadingIndicator()
                yield Static("FETCHING MARKET DATA...", id="loading-text")
            # Data panels
            with Horizontal(id="data-panels", classes="hidden"):
                with Vertical(id="left-panel"):
                    yield Static("", id="price-banner")
                    yield CandleChart(id="chart-panel")
                    yield ScrollableContainer(
                        Static("", id="stats-content"),
                        id="stats-panel",
                    )
                with Vertical(id="right-panel"):
                    yield Static("NEWS FEED", id="news-header")
                    yield ScrollableContainer(
                        Static("", id="news-content"),
                        id="news-feed",
                    )
                    yield Static("", id="company-desc")
        yield Static("OUTLOOK TERMINAL | Ready | Ctrl+L: Search | Ctrl+R: Refresh | Ctrl+Q: Quit", id="status-bar")

    def on_mount(self) -> None:
        self.query_one("#ticker-input", Input).focus()

    def action_focus_ticker(self) -> None:
        inp = self.query_one("#ticker-input", Input)
        inp.value = ""
        inp.focus()

    def action_refresh(self) -> None:
        if self.current_symbol:
            self.load_ticker(self.current_symbol)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        symbol = event.value.strip().upper()
        if symbol:
            self.load_ticker(symbol)

    @work(exclusive=True, thread=True)
    def load_ticker(self, symbol: str) -> None:
        """Load ticker data in a background thread."""
        self.current_symbol = symbol

        # Show loading
        self.call_from_thread(self._show_loading, symbol)

        try:
            # Fetch data
            data = fetch_ticker_data(symbol)
            self.current_data = data

            company_name = data.get("name", symbol)
            news = fetch_all_news(symbol, company_name)

            # Fetch chart data for default timeframe
            candles = fetch_ohlc(symbol, "3M")
            self.current_candles = {"3M": candles}

            # Update UI
            self.call_from_thread(self._update_display, data, news, candles)
        except Exception as e:
            self.call_from_thread(self._show_error, symbol, str(e))

    def _show_loading(self, symbol: str) -> None:
        self.query_one("#welcome-screen").add_class("hidden")
        self.query_one("#data-panels").add_class("hidden")
        self.query_one("#loading-container").remove_class("hidden")
        self.query_one("#status-bar", Static).update(
            f"OUTLOOK TERMINAL | Loading {symbol}..."
        )

    def _show_error(self, symbol: str, error: str) -> None:
        self.query_one("#loading-container").add_class("hidden")
        self.query_one("#welcome-screen").remove_class("hidden")
        self.query_one("#welcome-text", Static).update(
            f"\n\n    ERROR: Could not load data for '{symbol}'\n"
            f"    {error}\n\n"
            f"    Please check the ticker symbol and try again.\n"
        )
        self.query_one("#status-bar", Static).update(
            f"OUTLOOK TERMINAL | Error loading {symbol} | Ctrl+L: Search"
        )

    def _update_display(self, data: dict, news: List[dict], candles: List[dict] = None) -> None:
        """Update all panels with fetched data."""
        self.query_one("#loading-container").add_class("hidden")
        self.query_one("#welcome-screen").add_class("hidden")
        self.query_one("#data-panels").remove_class("hidden")

        self._update_price_banner(data)
        if candles is not None:
            chart = self.query_one("#chart-panel", CandleChart)
            chart.set_candles(candles, chart.timeframe if candles != self.current_candles.get("3M") else "3M")
        self._update_stats(data)
        self._update_news(news)
        self._update_description(data)

        now = datetime.now().strftime("%H:%M:%S")
        self.query_one("#status-bar", Static).update(
            f"OUTLOOK TERMINAL | {data['symbol']} | Last updated: {now} | Ctrl+L: Search | Ctrl+R: Refresh | Ctrl+Q: Quit"
        )

    def _update_price_banner(self, data: dict) -> None:
        price = data.get("current_price")
        prev = data.get("previous_close")
        ytd = data.get("ytd_pct")

        # Day change
        day_change = None
        day_change_pct = None
        if price and prev:
            day_change = price - prev
            day_change_pct = (day_change / prev) * 100

        # Build the banner
        lines = []

        # Line 1: Symbol and name
        symbol_line = Text()
        symbol_line.append(f"  {data['symbol']}", style="bold #ff6600")
        symbol_line.append(f"  {data.get('name', '')}", style="#8899aa")
        symbol_line.append(f"  ({data.get('exchange', '')})", style="#556677")
        lines.append(symbol_line)

        # Line 2: Price and changes
        price_line = Text()
        price_str = f"{price:,.2f}" if price else "N/A"
        price_line.append(f"  {data.get('currency', 'USD')} {price_str}", style="bold white")

        if day_change is not None:
            color = "#00ff88" if day_change >= 0 else "#ff4444"
            arrow = "▲" if day_change >= 0 else "▼"
            sign = "+" if day_change >= 0 else ""
            price_line.append(f"  {arrow} {sign}{day_change:,.2f} ({sign}{day_change_pct:.2f}%) TODAY", style=f"bold {color}")

        if ytd is not None:
            ytd_color = "#00ff88" if ytd >= 0 else "#ff4444"
            ytd_sign = "+" if ytd >= 0 else ""
            price_line.append(f"  │  {ytd_sign}{ytd:.2f}% YTD", style=f"bold {ytd_color}")

        lines.append(price_line)

        # Line 3: Day range and volume
        range_line = Text()
        day_low = data.get("day_low")
        day_high = data.get("day_high")
        vol = data.get("volume")
        if day_low and day_high:
            range_line.append(f"  Day: {day_low:,.2f} - {day_high:,.2f}", style="#667788")
        if vol:
            range_line.append(f"  │  Vol: {format_large_number(vol)}", style="#667788")
        avg_vol = data.get("avg_volume")
        if avg_vol:
            range_line.append(f"  │  Avg Vol: {format_large_number(avg_vol)}", style="#556677")
        lines.append(range_line)

        combined = Text("\n").join(lines)
        self.query_one("#price-banner", Static).update(combined)

    def _update_stats(self, data: dict) -> None:
        """Build the key statistics panel."""
        sections = []

        # ── Market Data ──
        market_table = Table(
            box=box.SIMPLE_HEAVY, show_header=True, header_style="bold #ff6600",
            border_style="#1e2a38", expand=True, padding=(0, 1),
        )
        market_table.add_column("MARKET DATA", style="#667788", ratio=1)
        market_table.add_column("", style="bold white", ratio=1, justify="right")

        market_rows = [
            ("Previous Close", f"{data['previous_close']:,.2f}" if data.get("previous_close") else "N/A"),
            ("Open", f"{data['open']:,.2f}" if data.get("open") else "N/A"),
            ("Day Range", f"{data['day_low']:,.2f} - {data['day_high']:,.2f}" if data.get("day_low") and data.get("day_high") else "N/A"),
            ("52-Week Range", f"{data['fifty_two_low']:,.2f} - {data['fifty_two_high']:,.2f}" if data.get("fifty_two_low") and data.get("fifty_two_high") else "N/A"),
            ("50-Day Avg", f"{data['fifty_day_avg']:,.2f}" if data.get("fifty_day_avg") else "N/A"),
            ("200-Day Avg", f"{data['two_hundred_day_avg']:,.2f}" if data.get("two_hundred_day_avg") else "N/A"),
            ("Beta", f"{data['beta']:.2f}" if data.get("beta") else "N/A"),
        ]
        for label, val in market_rows:
            market_table.add_row(label, val)
        sections.append(market_table)

        # ── Valuation ──
        val_table = Table(
            box=box.SIMPLE_HEAVY, show_header=True, header_style="bold #ff6600",
            border_style="#1e2a38", expand=True, padding=(0, 1),
        )
        val_table.add_column("VALUATION", style="#667788", ratio=1)
        val_table.add_column("", style="bold white", ratio=1, justify="right")

        val_rows = [
            ("Market Cap", format_large_number(data.get("market_cap"))),
            ("P/E (TTM)", f"{data['pe_ratio']:.2f}" if data.get("pe_ratio") else "N/A"),
            ("Forward P/E", f"{data['forward_pe']:.2f}" if data.get("forward_pe") else "N/A"),
            ("EPS (TTM)", f"{data['eps']:.2f}" if data.get("eps") else "N/A"),
            ("Dividend Yield", format_pct(data.get("dividend_yield"))),
        ]
        for label, val in val_rows:
            val_table.add_row(label, val)
        sections.append(val_table)

        # ── Financials ──
        fin_table = Table(
            box=box.SIMPLE_HEAVY, show_header=True, header_style="bold #ff6600",
            border_style="#1e2a38", expand=True, padding=(0, 1),
        )
        fin_table.add_column("FINANCIALS", style="#667788", ratio=1)
        fin_table.add_column("", style="bold white", ratio=1, justify="right")

        fin_rows = [
            ("Revenue", format_large_number(data.get("revenue"))),
            ("Gross Profit", format_large_number(data.get("gross_profit"))),
            ("EBITDA", format_large_number(data.get("ebitda"))),
            ("Profit Margin", format_pct(data.get("profit_margin"))),
            ("Free Cash Flow", format_large_number(data.get("free_cash_flow"))),
            ("Debt/Equity", f"{data['debt_to_equity']:.1f}" if data.get("debt_to_equity") else "N/A"),
            ("ROE", format_pct(data.get("return_on_equity"))),
        ]
        for label, val in fin_rows:
            fin_table.add_row(label, val)
        sections.append(fin_table)

        # ── Analyst ──
        if data.get("recommendation") or data.get("target_mean"):
            analyst_table = Table(
                box=box.SIMPLE_HEAVY, show_header=True, header_style="bold #ff6600",
                border_style="#1e2a38", expand=True, padding=(0, 1),
            )
            analyst_table.add_column("ANALYST CONSENSUS", style="#667788", ratio=1)
            analyst_table.add_column("", style="bold white", ratio=1, justify="right")

            rec = data.get("recommendation", "N/A")
            rec_color = "#00ff88" if rec in ("BUY", "STRONG_BUY") else "#ff4444" if rec in ("SELL", "STRONG_SELL") else "#ffaa00"

            analyst_rows = [
                ("Recommendation", rec),
                ("Target (Mean)", f"{data['target_mean']:,.2f}" if data.get("target_mean") else "N/A"),
                ("Target (High)", f"{data['target_high']:,.2f}" if data.get("target_high") else "N/A"),
                ("Target (Low)", f"{data['target_low']:,.2f}" if data.get("target_low") else "N/A"),
            ]
            for label, val in analyst_rows:
                analyst_table.add_row(label, val)
            sections.append(analyst_table)

        # ── Company Info ──
        info_table = Table(
            box=box.SIMPLE_HEAVY, show_header=True, header_style="bold #ff6600",
            border_style="#1e2a38", expand=True, padding=(0, 1),
        )
        info_table.add_column("COMPANY INFO", style="#667788", ratio=1)
        info_table.add_column("", style="bold white", ratio=1, justify="right")

        info_rows = [
            ("Sector", data.get("sector", "N/A")),
            ("Industry", data.get("industry", "N/A")),
            ("Employees", f"{data['employees']:,}" if data.get("employees") else "N/A"),
            ("Website", data.get("website", "N/A")),
        ]
        for label, val in info_rows:
            info_table.add_row(label, val)
        sections.append(info_table)

        group = Group(*sections)
        self.query_one("#stats-content", Static).update(group)

    def _update_news(self, news: List[dict]) -> None:
        """Update the news feed panel."""
        if not news:
            self.query_one("#news-content", Static).update(
                Text("  No news articles found.", style="#667788")
            )
            return

        lines = []
        for i, article in enumerate(news[:30]):
            item = Text()
            # Date
            if article.get("published"):
                item.append(f"  {article['published']}  ", style="bold #ff6600")
            else:
                item.append("  ──:──  ", style="#556677")

            # Clickable title (hyperlinked to article URL)
            link = article.get("link", "")
            title = article.get("title", "Untitled")
            if link:
                item.append(title, style=f"underline bold #ccddee link {link}")
            else:
                item.append(title, style="bold #ccddee")

            # 1-sentence summary
            summary = article.get("summary", "")
            if summary:
                item.append(f"\n    {summary}", style="#8899aa italic")

            if i < len(news) - 1:
                item.append("\n  ───────────────────────────────────────────────────")

            lines.append(item)

        combined = Text("\n").join(lines)
        self.query_one("#news-content", Static).update(combined)

    def _update_description(self, data: dict) -> None:
        desc = data.get("description", "")
        if desc:
            # Truncate to ~300 chars for the bottom bar
            if len(desc) > 400:
                desc = desc[:397] + "..."
            text = Text()
            text.append("  ABOUT: ", style="bold #ff6600")
            text.append(desc, style="#8899aa")
            self.query_one("#company-desc", Static).update(text)
        else:
            self.query_one("#company-desc", Static).update("")

    def on_candle_chart_timeframe_changed(self, event: CandleChart.TimeframeChanged) -> None:
        """Handle timeframe change from chart widget."""
        if not self.current_symbol:
            return
        tf = event.timeframe
        # Use cache if available
        if tf in self.current_candles:
            chart = self.query_one("#chart-panel", CandleChart)
            chart.set_candles(self.current_candles[tf], tf)
        else:
            self._load_timeframe(tf)

    @work(exclusive=False, thread=True)
    def _load_timeframe(self, tf: str) -> None:
        """Fetch candles for a new timeframe in background."""
        self.call_from_thread(
            self.query_one("#status-bar", Static).update,
            f"OUTLOOK TERMINAL | Loading {self.current_symbol} {tf} chart..."
        )
        try:
            candles = fetch_ohlc(self.current_symbol, tf)
            self.current_candles[tf] = candles
            def _apply():
                chart = self.query_one("#chart-panel", CandleChart)
                chart.set_candles(candles, tf)
                now = datetime.now().strftime("%H:%M:%S")
                self.query_one("#status-bar", Static).update(
                    f"OUTLOOK TERMINAL | {self.current_symbol} | {tf} | Last updated: {now} | Ctrl+L: Search | Ctrl+R: Refresh | Ctrl+Q: Quit"
                )
            self.call_from_thread(_apply)
        except Exception:
            pass


def main():
    app = OutlookTerminal()
    app.run()


if __name__ == "__main__":
    main()
