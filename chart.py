"""
ASCII candlestick chart widget for Textual.
Renders OHLC candles in the terminal with a movable cursor.
"""

from textual.widget import Widget
from textual.reactive import reactive
from textual.message import Message
from textual.events import Key
from rich.text import Text
from typing import List


class CandleChart(Widget):
    """Renders an ASCII candlestick chart with a cursor."""

    can_focus = True

    cursor_idx = reactive(0, layout=False)
    timeframe = reactive("3M", layout=False)

    TIMEFRAMES = ["1D", "5D", "1M", "3M", "6M", "1Y", "5Y"]

    class TimeframeChanged(Message):
        def __init__(self, timeframe: str) -> None:
            super().__init__()
            self.timeframe = timeframe

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.candles = []  # list of {date, open, high, low, close, volume}

    def set_candles(self, candles: List[dict], timeframe: str = "3M") -> None:
        self.candles = candles
        self.timeframe = timeframe
        if candles:
            self.cursor_idx = len(candles) - 1
        self.refresh()

    def on_key(self, event: Key) -> None:
        if not self.candles:
            return
        if event.key == "left":
            self.cursor_idx = max(0, self.cursor_idx - 1)
            self.refresh()
            event.stop()
        elif event.key == "right":
            self.cursor_idx = min(len(self.candles) - 1, self.cursor_idx + 1)
            self.refresh()
            event.stop()
        elif event.key == "tab":
            # Cycle timeframe forward
            idx = self.TIMEFRAMES.index(self.timeframe) if self.timeframe in self.TIMEFRAMES else 0
            new_tf = self.TIMEFRAMES[(idx + 1) % len(self.TIMEFRAMES)]
            self.post_message(self.TimeframeChanged(new_tf))
            event.stop()
        elif event.key == "shift+tab":
            idx = self.TIMEFRAMES.index(self.timeframe) if self.timeframe in self.TIMEFRAMES else 0
            new_tf = self.TIMEFRAMES[(idx - 1) % len(self.TIMEFRAMES)]
            self.post_message(self.TimeframeChanged(new_tf))
            event.stop()
        # Number keys 1-7 for quick timeframe
        elif event.key in ("1", "2", "3", "4", "5", "6", "7"):
            tf_idx = int(event.key) - 1
            if tf_idx < len(self.TIMEFRAMES):
                self.post_message(self.TimeframeChanged(self.TIMEFRAMES[tf_idx]))
                event.stop()

    def render(self) -> Text:
        w = self.size.width
        h = self.size.height

        if not self.candles or h < 5 or w < 20:
            t = Text()
            t.append("  No chart data. Click here and use Tab to change timeframe.", style="#667788")
            return t

        # Reserve lines: 1 for OHLC cursor info, 1 for timeframe bar, 1 for date labels
        chart_h = max(h - 4, 3)

        # How many candles we can fit (2 chars per candle: body + space)
        price_axis_w = 10
        chart_w = max(w - price_axis_w - 2, 10)
        max_candles = chart_w // 2

        # Slice candles to fit
        candles = self.candles
        if len(candles) > max_candles:
            # Keep cursor visible
            start = max(0, self.cursor_idx - max_candles + 5)
            start = min(start, len(candles) - max_candles)
            start = max(0, start)
            visible = candles[start:start + max_candles]
            cursor_in_view = self.cursor_idx - start
        else:
            visible = candles
            cursor_in_view = self.cursor_idx
            start = 0

        cursor_in_view = max(0, min(cursor_in_view, len(visible) - 1))

        # Price range
        all_highs = [c["high"] for c in visible]
        all_lows = [c["low"] for c in visible]
        price_max = max(all_highs)
        price_min = min(all_lows)
        price_range = price_max - price_min
        if price_range == 0:
            price_range = 1

        def price_to_row(price):
            # Row 0 = top (highest price), chart_h-1 = bottom (lowest)
            return int((price_max - price) / price_range * (chart_h - 1))

        # Build grid: each cell is (char, style)
        grid = [[(" ", "#1a2230")] * len(visible) for _ in range(chart_h)]

        for ci, candle in enumerate(visible):
            o, h_p, l_p, c = candle["open"], candle["high"], candle["low"], candle["close"]
            is_green = c >= o
            color = "#00ff88" if is_green else "#ff4444"

            wick_top = price_to_row(h_p)
            wick_bot = price_to_row(l_p)
            body_top = price_to_row(max(o, c))
            body_bot = price_to_row(min(o, c))

            # Draw wick
            for r in range(wick_top, wick_bot + 1):
                if 0 <= r < chart_h:
                    grid[r][ci] = ("│", color)

            # Draw body
            if body_top == body_bot:
                # Doji
                if 0 <= body_top < chart_h:
                    grid[body_top][ci] = ("─", color)
            else:
                for r in range(body_top, body_bot + 1):
                    if 0 <= r < chart_h:
                        grid[r][ci] = ("█", color)

        # Build output
        output = Text()

        # Line 1: OHLC cursor info
        if 0 <= cursor_in_view < len(visible):
            cc = visible[cursor_in_view]
            chg = cc["close"] - cc["open"]
            chg_pct = (chg / cc["open"] * 100) if cc["open"] else 0
            chg_color = "#00ff88" if chg >= 0 else "#ff4444"
            output.append(f"  {cc['date']}  ", style="bold #ff6600")
            output.append(f"O:", style="#667788")
            output.append(f"{cc['open']:,.2f}", style="bold white")
            output.append(f"  H:", style="#667788")
            output.append(f"{cc['high']:,.2f}", style="bold white")
            output.append(f"  L:", style="#667788")
            output.append(f"{cc['low']:,.2f}", style="bold white")
            output.append(f"  C:", style="#667788")
            output.append(f"{cc['close']:,.2f}", style="bold white")
            output.append(f"  {chg:+,.2f} ({chg_pct:+.2f}%)", style=f"bold {chg_color}")
            output.append(f"  Vol:{cc['volume']:,}", style="#556677")
        output.append("\n")

        # Line 2: Timeframe selector
        output.append("  ")
        for tf in self.TIMEFRAMES:
            if tf == self.timeframe:
                output.append(f" {tf} ", style="bold #000000 on #ff6600")
            else:
                output.append(f" {tf} ", style="#667788")
            output.append(" ")
        output.append("  ◀ ▶ arrows  │  Tab/1-7 timeframe", style="#444455")
        output.append("\n")

        # Chart rows
        for r in range(chart_h):
            # Price label on the left
            price_at_row = price_max - (r / max(chart_h - 1, 1)) * price_range
            output.append(f" {price_at_row:>8,.2f} ", style="#556677")

            for ci in range(len(visible)):
                char, color = grid[r][ci]
                if ci == cursor_in_view:
                    # Highlight cursor column
                    output.append(char, style=f"{color} on #1e2a38")
                    output.append("│" if r < chart_h else " ", style="#ff6600")
                else:
                    output.append(char, style=color)
                    output.append(" ", style="")

            output.append("\n")

        # Date axis
        output.append(" " * (price_axis_w + 1))
        date_interval = max(1, len(visible) // 6)
        for ci in range(len(visible)):
            if ci % date_interval == 0 and ci < len(visible):
                label = visible[ci]["date"][:6]
                output.append(label, style="#556677")
                # Skip chars we used for the label
                ci_skip = len(label) // 2
            else:
                output.append("  ")

        return output
