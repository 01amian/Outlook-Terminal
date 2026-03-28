"""
MEGA Strategy Optimizer V3 — Expanded strategy universe.
Adds Power Trend variants, 200EMA bounce, golden cross pullback,
EMA ribbon, double bottom, and more parameter sweeps.
Reuses mega_test_v2 infra (precompute, simulate, analyze).
"""
import sys, os, math, logging, time, json
logging.basicConfig(level=logging.WARNING)
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/ahmedmian/Desktop/outlookStocks")
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from mega_test_v2 import (
    load_sp500_nasdaq, download_data, precompute_stock, get_bar,
    simulate_trade, run_test, analyze, pfmt, sig, WARMUP,
    # Existing strategies
    S_rsi_bb, S_rsi_support, S_vp_val, S_power_trend, S_50ema_pullback,
    S_macd_cross, S_200ema_bounce, S_bb_squeeze, S_resistance_break,
    S_swing_failure, S_engulfing, S_3down_bounce, S_rsi_divergence,
    S_roc_momentum, S_gap_down_rev, S_golden_cross_pullback,
)


# ══════════════════════════════════════════
# NEW STRATEGY VARIANTS
# ══════════════════════════════════════════

def S_power_trend_v2(b, p):
    """Power Trend V2: Wider RSI, pullback to 21 EMA with EMA stack, tighter stops."""
    if not (b["ema_bull"] and b["above_200"]): return None
    if b["rsi"] > p.get("rsi_hi", 55): return None
    if b["rsi"] < p.get("rsi_lo", 30): return None
    # Close must be between 21 and 50 EMA (pulled back)
    if b["cur"] > b["e21"] * 1.005: return None
    if b["cur"] < b["e50"] * 0.99: return None
    # Low must have touched 21 EMA zone
    if b["lo_i"] > b["e21"] * 1.01: return None
    tgt = b["recent_hi"]
    stop = b["e21"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "Power Trend V2 (21EMA tight)", p["hold"], p["trail"])


def S_power_trend_50(b, p):
    """Power Trend on 50 EMA: Deeper pullback in strong uptrend."""
    if not b["above_200"]: return None
    if b["e50"] <= b["e200"]: return None
    if b["e9"] <= b["e50"]: return None  # 9 must still be above 50
    if b["rsi"] > p.get("rsi", 50): return None
    if abs(b["cur"] - b["e50"]) / b["cur"] * 100 > 1.5: return None
    if b["cur"] < b["e50"] * 0.985: return None
    if b["lo_i"] > b["e50"] * 1.005: return None  # must touch 50 EMA
    tgt = b["recent_hi"]
    stop = b["e50"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "Power Trend 50 EMA Pullback", p["hold"], p["trail"])


def S_power_trend_9(b, p):
    """Power Trend on 9 EMA: Shallow dip in very strong trend."""
    if not (b["ema_bull"] and b["above_200"]): return None
    if b["rsi"] < 45 or b["rsi"] > 65: return None
    if abs(b["cur"] - b["e9"]) / b["cur"] * 100 > 0.8: return None
    if b["lo_i"] > b["e9"] * 1.003: return None
    if b["body_today"] <= 0: return None  # must be green candle
    tgt = b["recent_hi"] * 1.01
    stop = b["e21"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "Power Trend 9 EMA Pullback", p["hold"], p["trail"])


def S_ema_ribbon_bounce(b, p):
    """EMA ribbon: All EMAs stacked, price dips into the ribbon (between 9 and 21)."""
    if not (b["ema_bull"] and b["above_200"]): return None
    if not (b["e9"] < b["cur"] * 1.015): return None  # close near ribbon
    if b["cur"] > b["e9"]: return None  # must be AT or BELOW 9 EMA
    if b["cur"] < b["e21"] * 0.99: return None  # not below 21
    if b["rsi"] > p.get("rsi", 55): return None
    if b["rsi"] < 30: return None
    tgt = b["recent_hi"]
    stop = b["e21"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "EMA Ribbon Bounce", p["hold"], p["trail"])


def S_double_bottom(b, p):
    """Double bottom: Price near recent low but RSI is higher (divergence-like)."""
    if not b["above_200"]: return None
    if b["rsi"] > p.get("rsi", 40): return None
    # Price within 1% of 20-bar low
    if b["cur"] > b["recent_lo"] * 1.01: return None
    # RSI must be rising (crude double bottom indicator)
    if b["rsi"] <= b["rsi_prev"]: return None
    # Today must be green
    if b["body_today"] <= 0: return None
    tgt = max(b["bbm"], b["cur"] * 1.05)
    stop = b["recent_lo"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "Double Bottom Bounce", p["hold"], p["trail"])


def S_volume_surge_pullback(b, p):
    """Big volume day pullback: After a high-volume day, buy the next dip."""
    if not b["above_200"]: return None
    if b["vol_ratio"] < p.get("vol_min", 2.0): return None
    if b["rsi"] > p.get("rsi", 50): return None
    if b["body_today"] <= 0: return None  # green candle on volume
    tgt = b["recent_hi"]
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "Volume Surge Reversal", p["hold"], p["trail"])


def S_inside_day_breakout(b, p):
    """Inside day breakout: Today's range inside yesterday's, then break up."""
    if not b["above_200"]: return None
    if not (b["hi_i"] < b.get("prev_hi", float("inf")) and b["lo_i"] > b.get("prev_lo", 0)):
        # approximate: today's 5d high < prev 5d high and today's 5d low > prev 5d low
        return None
    if b["body_today"] <= 0: return None
    if b["rsi"] > 60 or b["rsi"] < 35: return None
    tgt = b["recent_hi"]
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "Inside Day Breakout", p["hold"], p["trail"])


def S_oversold_at_support(b, p):
    """RSI oversold at Bollinger Band low AND near 200 EMA (double support)."""
    if b["rsi"] > p.get("rsi", 35): return None
    if b["cur"] > b["bbl"] * 1.01: return None
    if abs(b["cur"] - b["e200"]) / b["cur"] * 100 > 3: return None
    tgt = b["bbm"]
    tgt = max(tgt, b["cur"] * 1.04)
    stop = min(b["bbl"], b["e200"]) - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "Oversold at Double Support", p["hold"], p["trail"])


def S_hammer_reversal(b, p):
    """Hammer-like candle: Small body at top, long lower wick, oversold."""
    if not b["above_200"]: return None
    if b["rsi"] > p.get("rsi", 40): return None
    # Hammer: close > open, lower wick > 2x body
    body = abs(b["cur"] - b["open_i"]) if b["cur"] > b["open_i"] else 0
    if body <= 0: return None
    lower_wick = min(b["cur"], b["open_i"]) - b["lo_i"]
    if lower_wick < body * 2: return None
    upper_wick = b["hi_i"] - max(b["cur"], b["open_i"])
    if upper_wick > body * 0.5: return None  # small upper wick
    tgt = max(b["bbm"], b["cur"] * 1.04)
    stop = b["lo_i"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "Hammer Reversal", p["hold"], p["trail"])


def S_50_200_squeeze(b, p):
    """50/200 EMA converging + oversold = mean reversion trade."""
    if not b["above_200"]: return None
    spread = abs(b["e50"] - b["e200"]) / b["e200"] * 100
    if spread > 3: return None  # EMAs must be close together
    if b["rsi"] > p.get("rsi", 40): return None
    if b["cur"] < b["e200"] * 0.98: return None
    tgt = max(b["recent_hi"], b["cur"] * 1.06)
    stop = b["e200"] - b["atr"] * p["stop"]
    return sig("BUY", b["cur"], tgt, stop,
               "50/200 EMA Squeeze", p["hold"], p["trail"])


# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.time()

    symbols = load_sp500_nasdaq()
    print(f"Found {len(symbols)} symbols", flush=True)
    stock_data = download_data(symbols, years=2)

    print("Pre-computing indicators...", flush=True)
    pc_start = time.time()
    precomputed = []
    for sym, sd in stock_data.items():
        pc = precompute_stock(sym, sd)
        if pc is not None:
            precomputed.append(pc)
    print(f"Pre-computed {len(precomputed)} stocks in {time.time()-pc_start:.1f}s", flush=True)

    results = []
    strat_count = 0

    def test(strat_fn, params, label):
        global strat_count
        strat_count += 1
        trades = run_test(precomputed, strat_fn, params)
        r = analyze(trades, label)
        if r["trades"] >= 15:
            results.append(r)
            print(pfmt(r), flush=True)
        return r

    # ═══════════════════════════════════════════════════════
    # POWER TREND — MASSIVE SWEEP (user's request)
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*130}\nPOWER TREND STRATEGIES — FULL SWEEP\n{'='*130}", flush=True)

    # B1: Original Power Trend 21 EMA — wide sweep
    print("\n--- B1: Power Trend 21 EMA (original) ---", flush=True)
    for rsi_lo, rsi_hi in [(30, 50), (30, 55), (35, 55), (35, 60), (40, 55), (40, 60), (40, 65), (45, 60), (45, 65)]:
        for stop in [0.2, 0.3, 0.5, 0.7, 1.0, 1.5]:
            for trail in [True, False]:
                for hold in [5, 10, 15, 20, 25]:
                    for ema_pct in [1.0, 1.5, 2.0]:
                        test(S_power_trend,
                             {"rsi_lo": rsi_lo, "rsi_hi": rsi_hi, "stop": stop,
                              "trail": trail, "hold": hold, "ema_pct": ema_pct},
                             f"B1 PwrTrend21  RSI:{rsi_lo}-{rsi_hi} S:{stop} T:{trail} H:{hold} E:{ema_pct}")

    # Power Trend V2: 21 EMA with tighter logic
    print("\n--- Power Trend V2 (tight 21EMA) ---", flush=True)
    for rsi_lo, rsi_hi in [(30, 50), (30, 55), (35, 55), (35, 60), (40, 55), (40, 60)]:
        for stop in [0.2, 0.3, 0.5, 0.7, 1.0]:
            for trail in [True, False]:
                for hold in [5, 10, 15, 20]:
                    test(S_power_trend_v2,
                         {"rsi_lo": rsi_lo, "rsi_hi": rsi_hi, "stop": stop,
                          "trail": trail, "hold": hold},
                         f"PwrTrV2  RSI:{rsi_lo}-{rsi_hi} S:{stop} T:{trail} H:{hold}")

    # Power Trend 50 EMA pullback
    print("\n--- Power Trend 50 EMA ---", flush=True)
    for rsi in [35, 40, 45, 50]:
        for stop in [0.3, 0.5, 0.7, 1.0, 1.5]:
            for trail in [True, False]:
                for hold in [10, 15, 20, 25]:
                    test(S_power_trend_50,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"PwrTr50  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    # Power Trend 9 EMA (shallow)
    print("\n--- Power Trend 9 EMA (shallow) ---", flush=True)
    for stop in [0.2, 0.3, 0.5, 0.7]:
        for trail in [True, False]:
            for hold in [5, 7, 10, 15]:
                test(S_power_trend_9,
                     {"stop": stop, "trail": trail, "hold": hold},
                     f"PwrTr9  S:{stop} T:{trail} H:{hold}")

    # ═══════════════════════════════════════════════════════
    # EXISTING 7 STRATEGIES — EXPANDED SWEEPS
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*130}\n50 EMA PULLBACK — EXPANDED\n{'='*130}", flush=True)
    for rsi in [30, 35, 40, 45, 50]:
        for stop in [0.3, 0.5, 1.0, 1.5, 2.0, 2.5]:
            for trail in [True, False]:
                for hold in [10, 15, 20, 25, 30]:
                    test(S_50ema_pullback,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"50EMA PB  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nVP VALUE AREA LOW — EXPANDED\n{'='*130}", flush=True)
    for rsi in [35, 40, 45, 50, 55]:
        for stop in [0.5, 1.0, 1.5, 2.0, 2.5]:
            for trail in [True, False]:
                for val in [1.01, 1.02, 1.03, 1.04]:
                    for hold in [10, 15, 20, 25]:
                        test(S_vp_val,
                             {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold, "val_mult": val},
                             f"VP-VAL  RSI<{rsi} S:{stop} T:{trail} V:{val} H:{hold}")

    print(f"\n{'='*130}\nBULLISH ENGULFING — EXPANDED\n{'='*130}", flush=True)
    for rsi in [30, 35, 40, 45, 50]:
        for stop in [0.3, 0.5, 1.0, 1.5, 2.0]:
            for trail in [True, False]:
                for hold in [7, 10, 15, 20]:
                    test(S_engulfing,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"Engulf  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nRSI AT 50 EMA SUPPORT — EXPANDED\n{'='*130}", flush=True)
    for rsi in [30, 35, 40, 45]:
        for stop in [0.3, 0.5, 0.7, 1.0, 1.5]:
            for trail in [True, False]:
                for hold in [10, 15, 20]:
                    test(S_rsi_support,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"RSI@50EMA  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nRSI DIVERGENCE — EXPANDED\n{'='*130}", flush=True)
    for rsi in [30, 35, 40, 45]:
        for stop in [0.5, 1.0, 1.5, 2.0, 2.5]:
            for trail in [True, False]:
                for hold in [10, 15, 20, 25]:
                    test(S_rsi_divergence,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"RSI Div  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nSWING FAILURE — EXPANDED\n{'='*130}", flush=True)
    for stop in [0.2, 0.3, 0.5, 0.7, 1.0]:
        for trail in [True, False]:
            for hold in [7, 10, 15, 20]:
                for req200 in [True, False]:
                    test(S_swing_failure,
                         {"stop": stop, "trail": trail, "req_200": req200, "hold": hold},
                         f"SwingFail  S:{stop} T:{trail} 200:{req200} H:{hold}")

    print(f"\n{'='*130}\nOVERSOLD MULTI-DAY DOWN — EXPANDED\n{'='*130}", flush=True)
    for rsi in [30, 35, 40, 45]:
        for down in [2, 3, 4, 5]:
            for stop in [0.5, 1.0, 1.5, 2.0, 2.5]:
                for trail in [True, False]:
                    for hold in [5, 7, 10, 15, 20]:
                        test(S_3down_bounce,
                             {"rsi": rsi, "min_down": down, "stop": stop, "trail": trail, "hold": hold},
                             f"{down}Down  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    # ═══════════════════════════════════════════════════════
    # NEW CONCEPTS
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*130}\nNEW: EMA RIBBON BOUNCE\n{'='*130}", flush=True)
    for rsi in [45, 50, 55]:
        for stop in [0.3, 0.5, 0.7, 1.0]:
            for trail in [True, False]:
                for hold in [7, 10, 15, 20]:
                    test(S_ema_ribbon_bounce,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"EMARibbon  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nNEW: DOUBLE BOTTOM BOUNCE\n{'='*130}", flush=True)
    for rsi in [35, 40, 45]:
        for stop in [0.5, 1.0, 1.5, 2.0]:
            for trail in [True, False]:
                for hold in [10, 15, 20]:
                    test(S_double_bottom,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"DoubleBot  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nNEW: VOLUME SURGE REVERSAL\n{'='*130}", flush=True)
    for vol in [1.5, 2.0, 2.5, 3.0]:
        for rsi in [40, 45, 50]:
            for stop in [0.5, 1.0, 1.5]:
                for trail in [True, False]:
                    for hold in [10, 15, 20]:
                        test(S_volume_surge_pullback,
                             {"vol_min": vol, "rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                             f"VolSurge  V>{vol} RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nNEW: HAMMER REVERSAL\n{'='*130}", flush=True)
    for rsi in [30, 35, 40, 45]:
        for stop in [0.3, 0.5, 1.0, 1.5]:
            for trail in [True, False]:
                for hold in [7, 10, 15]:
                    test(S_hammer_reversal,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"Hammer  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nNEW: 200 EMA BOUNCE — EXPANDED\n{'='*130}", flush=True)
    for rsi in [30, 35, 40, 45, 50]:
        for stop in [0.3, 0.5, 1.0, 1.5, 2.0]:
            for trail in [True, False]:
                for hold in [10, 15, 20, 25]:
                    test(S_200ema_bounce,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"200EMA  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nNEW: GOLDEN CROSS PULLBACK — EXPANDED\n{'='*130}", flush=True)
    for rsi in [35, 40, 45, 50]:
        for stop in [0.3, 0.5, 1.0, 1.5]:
            for trail in [True, False]:
                for hold in [10, 15, 20, 25]:
                    test(S_golden_cross_pullback,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"GoldenX  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nNEW: 50/200 EMA SQUEEZE\n{'='*130}", flush=True)
    for rsi in [35, 40, 45]:
        for stop in [0.5, 1.0, 1.5]:
            for trail in [True, False]:
                for hold in [15, 20, 25]:
                    test(S_50_200_squeeze,
                         {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"50/200Sqz  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    print(f"\n{'='*130}\nNEW: INSIDE DAY BREAKOUT\n{'='*130}", flush=True)
    for stop in [0.3, 0.5, 0.7, 1.0]:
        for trail in [True, False]:
            for hold in [5, 10, 15]:
                test(S_inside_day_breakout,
                     {"stop": stop, "trail": trail, "hold": hold},
                     f"InsideDay  S:{stop} T:{trail} H:{hold}")

    # ═══════════════════════════════════════════════════════
    # RE-RUN MEAN REVERSION EXPANDED
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*130}\nRSI BB MEAN REVERSION — EXPANDED\n{'='*130}", flush=True)
    for rsi in [25, 30, 35, 40]:
        for stop in [0.5, 1.0, 1.5, 2.0, 2.5]:
            for trail in [True, False]:
                for hold in [5, 7, 10, 15, 20]:
                    test(S_rsi_bb, {"rsi": rsi, "stop": stop, "trail": trail, "hold": hold},
                         f"RSI-BB  RSI<{rsi} S:{stop} T:{trail} H:{hold}")

    # ═══════════════════════════════════════════════════════
    # FINAL RANKINGS
    # ═══════════════════════════════════════════════════════
    min_trades = 30
    print(f"\n\n{'#'*130}")
    print(f"{'#'*130}")
    print(f"FINAL RANKINGS")
    print(f"{'#'*130}")
    print(f"{'#'*130}")

    print(f"\n{'='*130}")
    print(f"TOP 40 BY TOTAL P&L (min {min_trades} trades)")
    print(f"{'='*130}", flush=True)
    ranked = sorted([r for r in results if r["trades"] >= min_trades],
                    key=lambda x: x["total_pnl"], reverse=True)
    for i, r in enumerate(ranked[:40]):
        print(f"#{i+1:>3}" + pfmt(r), flush=True)

    print(f"\n{'='*130}")
    print(f"TOP 30 BY WIN RATE (min {min_trades} trades)")
    print(f"{'='*130}", flush=True)
    ranked_wr = sorted([r for r in results if r["trades"] >= min_trades],
                       key=lambda x: x["wr"], reverse=True)
    for i, r in enumerate(ranked_wr[:30]):
        print(f"#{i+1:>3}" + pfmt(r), flush=True)

    print(f"\n{'='*130}")
    print(f"TOP 30 BY AVG P&L PER TRADE (min {min_trades} trades)")
    print(f"{'='*130}", flush=True)
    ranked_avg = sorted([r for r in results if r["trades"] >= min_trades],
                        key=lambda x: x["avg_pnl"], reverse=True)
    for i, r in enumerate(ranked_avg[:30]):
        print(f"#{i+1:>3}" + pfmt(r), flush=True)

    print(f"\n{'='*130}")
    print(f"TOP 30 BY PROFIT FACTOR (min {min_trades} trades)")
    print(f"{'='*130}", flush=True)
    ranked_pf = sorted([r for r in results if r["trades"] >= min_trades],
                       key=lambda x: x["pf"], reverse=True)
    for i, r in enumerate(ranked_pf[:30]):
        print(f"#{i+1:>3}" + pfmt(r), flush=True)

    print(f"\n{'='*130}")
    print(f"BEST RISK-ADJUSTED (min {min_trades} trades, positive P&L, lowest DD)")
    print(f"{'='*130}", flush=True)
    ranked_dd = sorted([r for r in results if r["trades"] >= min_trades and r["total_pnl"] > 0],
                       key=lambda x: x["dd"])
    for i, r in enumerate(ranked_dd[:30]):
        print(f"#{i+1:>3}" + pfmt(r), flush=True)

    # POWER TREND specific rankings
    print(f"\n{'='*130}")
    print(f"POWER TREND FAMILY — ALL PROFITABLE VARIANTS (min {min_trades} trades)")
    print(f"{'='*130}", flush=True)
    pt_results = sorted([r for r in results if r["trades"] >= min_trades and r["total_pnl"] > 0
                         and ("PwrTr" in r["label"] or "Power" in r["label"].lower())],
                        key=lambda x: x["total_pnl"], reverse=True)
    for i, r in enumerate(pt_results[:30]):
        print(f"#{i+1:>3}" + pfmt(r), flush=True)
    if not pt_results:
        print("  No profitable Power Trend variants found with 30+ trades.", flush=True)

    # Best per strategy family
    print(f"\n{'='*130}")
    print(f"BEST VARIANT PER STRATEGY FAMILY (min {min_trades} trades, by total P&L)")
    print(f"{'='*130}", flush=True)
    families = {}
    for r in results:
        if r["trades"] < min_trades: continue
        # Extract family from label prefix
        lbl = r["label"]
        fam = lbl.split("  ")[0].strip() if "  " in lbl else lbl.split(" ")[0]
        if fam not in families or r["total_pnl"] > families[fam]["total_pnl"]:
            families[fam] = r
    for fam in sorted(families, key=lambda f: families[f]["total_pnl"], reverse=True):
        r = families[fam]
        print(f"  {fam:<22}" + pfmt(r), flush=True)

    elapsed = time.time() - t0
    print(f"\nTotal combos tested: {strat_count}", flush=True)
    print(f"Combos with >= 15 trades: {len(results)}", flush=True)
    print(f"Time: {elapsed/60:.1f} minutes", flush=True)
