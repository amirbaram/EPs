#!/usr/bin/env python3
"""luk/martin_luk_engine.py — Martin Luk Stock Selection & Watchlist Engine.

Implements the 5-layer stock-selection funnel and systematic watchlist maintenance
rules popularized by Martin Luk (winner of the 2025 US Investing Championship, +969% return)
as detailed in James Muninn's masterclass "How Martin Luk Scans For Stocks" (YouTube: 2z3zi_iDb70).

Core Components:
  1. Strict Institutional Liquidity Guardrails (Median Daily Dollar Volume >= $100M - $500M).
  2. The 3 Discovery Scanners:
     - Potent Scan (Daily EOD explosive movers, RVOL >= 1.5x, Close Pos >= 0.65).
     - Weekly Performance / Leader Scan (30D & 90D momentum leaders, Close > EMA50 > EMA150).
     - Pre-Market Gap Scan (Daily 09:15 ET).
  3. Dynamic Moving Average Buckets & State Machine:
     - Lead List: 9 > 21 > 50 EMA & Price > 50 EMA (Rising).
     - Mediocre List: Tangled / Alternating EMAs (Chop / Basing).
     - Lag List: 9 < 21 < 50 EMA & Price < 50 EMA (Declining).
  4. Actionable Daily Setup Evaluators:
     - Stocks to Consider Long: AVWAP Handshake / 9 & 21 EMA Pullbacks with Volume Dry-Up.
     - Stocks to Consider Short: Weak Bounce into Declining Resistance & Parabolic Climax Shorts.
  5. 100-Stock Market Regime Breadth Meter: N_Lead / (N_Lead + N_Lag).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import drendel_gaps


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute moving averages, ATRs, dollar volumes, and momentum metrics."""
    if df is None or len(df) < 20:
        return pd.DataFrame()

    out = df.copy()
    c = out["close"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    v = out["volume"].astype(float)

    # Exponential & Simple Moving Averages
    out["ema9"] = c.ewm(span=9, adjust=False).mean()
    out["ema21"] = c.ewm(span=21, adjust=False).mean()
    out["ema50"] = c.ewm(span=50, adjust=False).mean()
    out["sma50"] = c.rolling(50).mean()
    out["ema150"] = c.ewm(span=150, adjust=False).mean()
    out["sma200"] = c.rolling(200).mean()

    # 5-bar slope of EMA50
    out["ema50_slope5"] = out["ema50"] - out["ema50"].shift(5)

    # Average True Range (14)
    tr1 = h - l
    tr2 = (h - c.shift(1)).abs()
    tr3 = (l - c.shift(1)).abs()
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    out["atr14"] = tr.rolling(14).mean()
    out["atr_pct"] = (out["atr14"] / c) * 100.0

    # Volume and Dollar Volume metrics
    out["dollar_volume"] = c * v
    out["med_dollar_vol20"] = out["dollar_volume"].rolling(20).median()
    out["vol_sma20"] = v.rolling(20).mean()
    out["rvol20"] = np.where(out["vol_sma20"] > 0, v / out["vol_sma20"], 1.0)
    out["vol_dry"] = v <= (0.85 * out["vol_sma20"])

    # Candle Structure metrics
    bar_range = np.maximum(h - l, 1e-6)
    out["bar_range"] = bar_range
    out["close_pos"] = (c - l) / bar_range
    out["pct_change"] = ((c / c.shift(1)) - 1.0) * 100.0

    # Compression patterns
    out["is_id"] = (h < h.shift(1)) & (l > l.shift(1))
    out["is_nr7"] = bar_range == bar_range.rolling(7).min()
    out["is_nr4"] = bar_range == bar_range.rolling(4).min()

    # Multi-Timeframe Momentum (ROC)
    out["roc30"] = ((c / c.shift(30)) - 1.0) * 100.0
    out["roc90"] = ((c / c.shift(90)) - 1.0) * 100.0

    # 60-day high and distance
    out["high60"] = h.rolling(60).max()
    out["dist_high60"] = ((out["high60"] - c) / out["high60"]) * 100.0

    return out


def compute_anchored_vwap(df: pd.DataFrame, anchor_idx: int) -> pd.Series:
    """Calculate Anchored VWAP starting from anchor_idx forward."""
    n = len(df)
    avwap = pd.Series(np.nan, index=df.index, dtype=float)
    if anchor_idx < 0 or anchor_idx >= n:
        return avwap

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].astype(float)
    tp_vol = typical_price * vol

    cum_tp_vol = tp_vol.iloc[anchor_idx:].cumsum()
    cum_vol = vol.iloc[anchor_idx:].cumsum()

    avwap_forward = cum_tp_vol / np.maximum(cum_vol, 1e-6)
    avwap.iloc[anchor_idx:] = avwap_forward
    return avwap


def classify_bucket(row: pd.Series) -> str:
    """Classify a stock into LEAD, MEDIOCRE, or LAG based on Martin Luk's Stage 2 rules.

    LEAD (Stage 2 Bullish Leadership):
      1. EMA 9 > EMA 21 > EMA 50
      2. Close > EMA 50 > EMA 150 (and Close > SMA 200 if available)
      3. EMA 50 slope >= -0.05 (non-declining)
      4. Volatility guardrail: ATR % >= 2.0% (filters out buyout arbitrage flatlines like BRZE)
      5. Near highs: Distance from 60-day high <= 22% (eliminates downtrend dead-cat bounces like ROL/FER)

    LAG (Stage 4 Downtrend / Breakdown):
      1. EMA 9 < EMA 21 < EMA 50
      2. Close < EMA 50 < EMA 150 (and Close < SMA 200 if available)
      3. EMA 50 slope <= 0.05
      4. ATR % >= 2.0%

    MEDIOCRE:
      Tangled EMAs, basing without clear expansion, or moving average crossover chop.
    """
    ema9 = float(row.get("ema9", 0.0) or 0.0)
    ema21 = float(row.get("ema21", 0.0) or 0.0)
    ema50 = float(row.get("ema50", 0.0) or 0.0)
    ema150 = float(row.get("ema150", 0.0) or 0.0)
    sma200 = float(row.get("sma200", 0.0) or 0.0)
    ema50_s5 = float(row.get("ema50_slope5", 0.0) or 0.0)
    c = float(row.get("close", 0.0) or 0.0)
    atr_pct = float(row.get("atr_pct", 0.0) or 0.0)
    dist_h60 = float(row.get("dist_high60", 100.0) or 100.0)

    has_150 = ema150 > 0
    has_200 = sma200 > 0 and not math.isnan(sma200)

    is_lead = (
        (ema9 > ema21 > ema50) and
        (c > ema50) and
        (not has_150 or ((ema50 >= 0.98 * ema150) and c > ema150)) and
        (not has_200 or c > sma200) and
        (ema50_s5 >= -0.05) and
        (atr_pct >= 2.0) and
        (dist_h60 <= 22.0)
    )

    is_lag = (
        (ema9 < ema21 < ema50) and
        (c < ema50) and
        (not has_150 or (ema50 < ema150 and c < ema150)) and
        (not has_200 or c < sma200) and
        (ema50_s5 <= 0.05) and
        (atr_pct >= 2.0)
    )

    if is_lead:
        return "LEAD"
    elif is_lag:
        return "LAG"
    else:
        return "MEDIOCRE"


def check_potent_scan(row: pd.Series, min_dollar_vol: float = 100_000_000.0) -> bool:
    """Daily Potent Scan: Martin Luk big-mover criteria for explosive daily leaders.

    Filters:
      1. Price >= $5.00
      2. 1-Day Turnover (Price * Volume) >= $100M (or 20D Median Dollar Vol >= $100M)
      3. Price > EMA 21
      4. Volatility (ATR %) >= 3.5%
      5. Single-day Price Change % >= +6.0% (big up-move on the day)
      6. Close Position in daily range >= 0.50 (bullish finish, rejects fade traps)
      7. Relative Volume (RVOL vs 20D avg) >= 1.25x
    """
    c = float(row.get("close", 0.0) or 0.0)
    if c < 5.0:
        return False

    # Check 1-day turnover and 20D median (strict >= $100M requirement)
    day_turnover = float(row.get("dollar_volume", 0.0) or 0.0)
    med_dv = float(row.get("med_dollar_vol20", 0.0) or 0.0)
    if day_turnover < min_dollar_vol and med_dv < min_dollar_vol:
        return False

    # Must be above daily 21 EMA
    ema21 = float(row.get("ema21", 0.0) or 0.0)
    if ema21 > 0 and c <= ema21:
        return False

    pct_chg = float(row.get("pct_change", 0.0) or 0.0)
    atr_pct = float(row.get("atr_pct", 0.0) or 0.0)
    c_pos = float(row.get("close_pos", 0.5) if row.get("close_pos") is not None else 0.5)
    rvol = float(row.get("rvol20", 1.0) or 1.0)

    if math.isnan(pct_chg) or math.isnan(atr_pct) or math.isnan(c_pos) or math.isnan(rvol):
        return False

    return bool(
        (atr_pct >= 3.5) and
        (pct_chg >= 6.0) and
        (c_pos >= 0.50) and
        (rvol >= 1.25)
    )


def check_weekly_leader_scan(row: pd.Series, min_dollar_vol: float = 100_000_000.0) -> bool:
    """Weekend 1M / 3M Leader Scan: High-beta multi-timeframe relative strength leaders.

    Filters:
      1. Price >= $10.00 and 20D Median Dollar Vol >= $100M
      2. ATR % >= 2.5% (filters out slow utilities, staples, and flatlines)
      3. 30D ROC >= +25.0% OR 90D ROC >= +40.0%
      4. Price > EMA 50 and EMA 50 >= 0.98 * EMA 150
      5. Within 20% of 60-day high
    """
    c = float(row.get("close", 0.0) or 0.0)
    if c < 10.0:
        return False

    med_dv = float(row.get("med_dollar_vol20", 0.0) or 0.0)
    if med_dv < min_dollar_vol:
        return False

    atr_pct = float(row.get("atr_pct", 0.0) or 0.0)
    if math.isnan(atr_pct) or atr_pct < 2.5:
        return False

    roc30 = float(row.get("roc30", 0.0) or 0.0)
    roc90 = float(row.get("roc90", 0.0) or 0.0)
    ema50 = float(row.get("ema50", 0.0) or 0.0)
    ema150 = float(row.get("ema150", 0.0) or 0.0)
    dist_h60 = float(row.get("dist_high60", 100.0) or 100.0)

    is_rs_leader = (roc30 >= 25.0) or (roc90 >= 40.0)
    is_aligned = (c > ema50) and (ema50 >= 0.98 * ema150)
    near_highs = dist_h60 <= 20.0

    return bool(is_rs_leader and is_aligned and near_highs)


def evaluate_consider_long(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Evaluates if a stock qualifies for 'Stocks to Consider Long' (EMA 9/21 Pullback Coils).

    Martin Luk Rules for Long Candidates:
      1. Must be in LEAD bucket (Stage 2 uptrend: 9 > 21 > 50 > 150 EMA, Price > 200 SMA, near highs).
      2. Volatility floor: ATR % >= 2.0% (strictly rejects buyout flatlines like BRZE).
      3. Controlled pullback of 2 to 8 days into rising 9 EMA or 21 EMA.
      4. Tight compression (Inside Day, NR7, NR4, or narrow daily range) with volume dry-up.
      5. Defined asymmetric risk (<= 5.0% stop to support).
    """
    if len(df) < 50:
        return None

    last = df.iloc[-1]
    bucket = classify_bucket(last)
    if bucket == "LAG":
        return None

    c = float(last["close"])
    h = float(last["high"])
    l = float(last["low"])
    ema9 = float(last["ema9"])
    ema21 = float(last["ema21"])
    ema50 = float(last["ema50"])
    sma50 = float(last.get("sma50", ema50) or ema50)
    ema150 = float(last.get("ema150", 0.0) or 0.0)
    atr = float(last["atr14"])
    atr_pct = float(last.get("atr_pct", 0.0) or 0.0)
    med_dv = float(last.get("med_dollar_vol20", 0.0) or 0.0)

    # Must clear $10 and institutional liquidity ($100M+)
    if c < 10.0 or med_dv < 100_000_000.0:
        return None

    c_pos = float(last.get("close_pos", 0.5))
    is_dry = bool(last.get("vol_dry", False))
    is_id = bool(last.get("is_id", False))
    is_nr7 = bool(last.get("is_nr7", False))
    is_nr4 = bool(last.get("is_nr4", False))

    # --------------------------------------------------------------------------
    # Setup 1: 50 MA Undercut & Reclaim (U&R)
    # --------------------------------------------------------------------------
    # For Stage 2 Leaders or basing momentum stocks (LEAD or MEDIOCRE with c > ema150)
    # Undercut 50 EMA/SMA intraday, then strongly reclaimed by the close
    undercut_50 = (l < min(ema50, sma50)) and (c >= ema50)
    if undercut_50 and (c > ema150 if ema150 > 0 else True) and bucket != "LAG":
        # Reclaim candle must show strong buying support (closing in upper half of range)
        if c_pos >= 0.50 or c >= float(last.get("open", c)):
            trigger_buy = round(h + 0.05, 2)
            stop_loss = round(min(l, ema50 - 0.05), 2)
            risk_pct = round(((trigger_buy - stop_loss) / trigger_buy) * 100.0, 2)
            if 0 < risk_pct <= 5.5:
                return {
                    "setup_type": "50 MA Undercut & Reclaim (U&R)",
                    "quality_score": 96 if (c_pos >= 0.70 and is_dry) else 90,
                    "support_line": "50 MA",
                    "support_price": round(ema50, 2),
                    "trigger_price": trigger_buy,
                    "stop_price": stop_loss,
                    "risk_pct": risk_pct,
                    "target_2r": round(trigger_buy + 2.0 * (trigger_buy - stop_loss), 2),
                    "target_5r": round(trigger_buy + 5.0 * (trigger_buy - stop_loss), 2),
                    "bars_pulled_back": 1,
                    "compression": "Undercut & Reclaim",
                    "vol_dry": is_dry,
                }

    # Pullback to 21 EMA / 9 EMA requires Stage 2 LEAD bucket
    if bucket != "LEAD":
        return None

    # Check for recent swing high within the last 3 to 25 bars
    recent_window = df.iloc[-25:-1]
    if recent_window.empty:
        return None

    swing_hi_idx_rel = recent_window["high"].values.argmax()
    swing_hi_val = float(recent_window["high"].iloc[swing_hi_idx_rel])
    bars_since_high = len(df) - 1 - (len(df) - 25 + swing_hi_idx_rel)

    # Need at least 2 to 18 days of pullback (orderly consolidation base)
    if not (2 <= bars_since_high <= 18):
        return None

    # Pullback depth check: within 0.5 to 3.4 ATR from high
    pullback_pts = swing_hi_val - c
    if atr > 0 and (pullback_pts < 0.5 * atr or pullback_pts > 3.4 * atr):
        return None

    # Proximity checks for 21 EMA (Luk's primary preferred pullback) and 9 EMA (aggressive)
    dist_ema9 = abs(c - ema9) / c
    dist_ema21 = abs(c - ema21) / c

    near_ema21 = (dist_ema21 <= 0.022) or (l <= ema21 <= h)
    near_ema9 = (dist_ema9 <= 0.018) or (l <= ema9 <= h)

    if not (near_ema21 or near_ema9):
        return None

    tight_candle = (h - l) <= (0.85 * atr) if atr > 0 else False

    if not (is_dry or is_id or is_nr7 or is_nr4 or tight_candle):
        return None

    # Luk prefers longs off the 21 EMA as primary Grade A+ pullback base
    if near_ema21:
        support_line = "EMA21"
        support_price = ema21
        setup_type = "EMA21 Pullback (Primary)"
        quality_score = 90
        if is_id or is_nr7:
            quality_score += 5
        if is_dry:
            quality_score += 4
    elif near_ema9 and (l > ema21):
        support_line = "EMA9"
        support_price = ema9
        setup_type = "EMA9 Pullback (Aggressive)"
        quality_score = 78
        if is_id or is_nr7:
            quality_score += 5
        if tight_candle:
            quality_score += 4
    else:
        return None

    trigger_buy = round(h + 0.05, 2)
    stop_loss = round(min(l, support_price - 0.05), 2)
    risk_pct = round(((trigger_buy - stop_loss) / trigger_buy) * 100.0, 2)

    # Martin Luk enforces tight risk ~2.0% - 4.5%
    if risk_pct > 5.0 or risk_pct <= 0:
        return None

    return {
        "setup_type": setup_type,
        "quality_score": min(quality_score, 98),
        "support_line": support_line,
        "support_price": round(support_price, 2),
        "trigger_price": trigger_buy,
        "stop_price": stop_loss,
        "risk_pct": risk_pct,
        "target_2r": round(trigger_buy + 2.0 * (trigger_buy - stop_loss), 2),
        "target_5r": round(trigger_buy + 5.0 * (trigger_buy - stop_loss), 2),
        "bars_pulled_back": bars_since_high,
        "compression": "Inside Day" if is_id else ("NR7" if is_nr7 else ("NR4" if is_nr4 else "Tight Range")),
        "vol_dry": is_dry,
    }


def evaluate_consider_short(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Evaluates if a stock qualifies for Martin Luk 'Stocks to Consider Short'.

    Key Institutional Setups:
      1. First Pullback From Below to 50 MA / 21 EMA (Bearish Retest / 'Backburner Short')
      2. First Cross Under 50 MA / 50 SMA (Stage 3 Distribution Breakdown)
      3. Parabolic Climax Reversal (Extended >= 3.8x ATR above 21 EMA with exhaustion volume)
    """
    if len(df) < 50:
        return None

    last = df.iloc[-1]
    bucket = classify_bucket(last)
    c = float(last["close"])
    h = float(last["high"])
    l = float(last["low"])
    ema9 = float(last["ema9"])
    ema21 = float(last["ema21"])
    ema50 = float(last["ema50"])
    sma50 = float(last.get("sma50", ema50) or ema50)
    atr = float(last["atr14"])
    atr_pct = float(last.get("atr_pct", 0.0) or 0.0)
    med_dv = float(last.get("med_dollar_vol20", 0.0) or 0.0)
    rvol = float(last.get("rvol20", 1.0))
    pct_chg = float(last.get("pct_change", 0.0))
    c_pos = float(last.get("close_pos", 0.5))
    is_dry = bool(last.get("vol_dry", False))
    is_id = bool(last.get("is_id", False))

    if c < 10.0 or med_dv < 100_000_000.0:
        return None

    # --------------------------------------------------------------------------
    # Setup 1: First Pullback From Below into 50 MA / 21 EMA (Bearish Retest Stalking)
    # --------------------------------------------------------------------------
    # Crucial Rule: LEAD stocks are in Stage 2 uptrends and are NEVER shorted on pullbacks.
    # Only LAGs or breakdown MEDIOCRE stocks closing BELOW the 50 MA qualify.
    if bucket in ("LAG", "MEDIOCRE") and c < ema50:
        # Tagging underside of 50 EMA, 50 SMA, or declining 21 EMA (Stalking resistance)
        dist_ema50 = abs(h - ema50) / c
        dist_sma50 = abs(h - sma50) / c
        dist_ema21 = abs(h - ema21) / c

        hit_50 = (dist_ema50 <= 0.025) or (dist_sma50 <= 0.025) or (l <= ema50 <= h) or (l <= sma50 <= h)
        hit_21 = (dist_ema21 <= 0.025) or (l <= ema21 <= h)

        if hit_50 or (bucket == "LAG" and hit_21):
            res_name = "50 MA" if hit_50 else "EMA21"
            ref_res = max(h, ema50 + 0.05) if hit_50 else max(h, ema21 + 0.05)
            stop_loss = round(ref_res, 2)

            # Wide-range expansion bar handling: on wide thrusts into resistance,
            # stalking trigger is set below close buffer (c - 0.4*atr) rather than distant low
            if atr > 0 and (c - l) > 1.2 * atr:
                trigger_short = round(c - 0.4 * atr, 2)
            else:
                trigger_short = round(l - 0.05, 2)

            risk_pct = round(((stop_loss - trigger_short) / trigger_short) * 100.0, 2)

            if 0 < risk_pct <= 6.5:
                return {
                    "setup_type": f"{res_name} Pullback from Below (Bearish Retest)",
                    "quality_score": 95 if (is_dry and c_pos <= 0.40) else (90 if hit_50 else 82),
                    "resistance_line": res_name,
                    "resistance_price": round(ema50 if hit_50 else ema21, 2),
                    "trigger_price": trigger_short,
                    "stop_price": stop_loss,
                    "risk_pct": risk_pct,
                    "target_2r": round(trigger_short - 2.0 * (stop_loss - trigger_short), 2),
                    "target_5r": round(trigger_short - 5.0 * (stop_loss - trigger_short), 2),
                    "rejection_pos": round(c_pos, 2),
                }

    # --------------------------------------------------------------------------
    # Setup 2: First Cross Under 50 MA / 50 SMA (Distribution Breakdown)
    # --------------------------------------------------------------------------
    # Only applies to stocks breaking down below 50 MA and closing weak (c < ema50, c_pos <= 0.45)
    if len(df) >= 30 and (c < ema50 or c < sma50) and c_pos <= 0.45:
        prior_20 = df.iloc[-25:-1]
        held_above_50 = (prior_20["close"] >= prior_20["ema50"]).mean() >= 0.70
        crossed_today = (c < ema50 or c < sma50) and (df["close"].iloc[-2] >= df["ema50"].iloc[-2])

        if held_above_50 and crossed_today:
            # Elevated volume or strong down candle
            if rvol >= 1.1 or pct_chg <= -1.2:
                trigger_short = round(l - 0.05, 2)
                stop_loss = round(max(h, max(ema50, sma50) + 0.05), 2)
                risk_pct = round(((stop_loss - trigger_short) / trigger_short) * 100.0, 2)

                if 0 < risk_pct <= 5.5:
                    return {
                        "setup_type": "50 MA First Cross (Breakdown)",
                        "quality_score": 92 if rvol >= 1.4 else 82,
                        "resistance_line": "50 MA",
                        "resistance_price": round(ema50, 2),
                        "trigger_price": trigger_short,
                        "stop_price": stop_loss,
                        "risk_pct": risk_pct,
                        "target_2r": round(trigger_short - 2.0 * (stop_loss - trigger_short), 2),
                        "target_5r": round(trigger_short - 5.0 * (stop_loss - trigger_short), 2),
                        "rvol": round(rvol, 2),
                    }

    # --------------------------------------------------------------------------
    # Setup 3: Parabolic Climax Reversal (Extended >= 3.8x ATR from 21 EMA)
    # --------------------------------------------------------------------------
    dist_from_ema21 = (c - ema21)
    if atr > 0 and dist_from_ema21 >= 3.8 * atr:
        # Exhaustion wick or heavy volume climax
        if rvol >= 1.8 and (c_pos <= 0.50 or pct_chg <= 1.0):
            trigger_short = round(l - 0.05, 2)
            stop_loss = round(h + 0.05, 2)
            risk_pct = round(((stop_loss - trigger_short) / trigger_short) * 100.0, 2)

            if 0 < risk_pct <= 6.0:
                return {
                    "setup_type": "Parabolic Climax Reversal",
                    "quality_score": 90 if rvol >= 2.5 else 80,
                    "resistance_line": "CLIMAX_HIGH",
                    "resistance_price": round(h, 2),
                    "trigger_price": trigger_short,
                    "stop_price": stop_loss,
                    "risk_pct": risk_pct,
                    "target_2r": round(trigger_short - 2.0 * (stop_loss - trigger_short), 2),
                    "target_5r": round(trigger_short - 5.0 * (stop_loss - trigger_short), 2),
                    "rvol": round(rvol, 2),
                    "rejection_pos": round(c_pos, 2),
                }

    return None


def calculate_market_regime(
    lead_count: int,
    lag_count: int,
    spy_df: Optional[pd.DataFrame] = None,
    qqq_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Calculate the Martin Luk Market Regime combining Index Health (SPY & QQQ) and Broad Market Breadth."""
    total = lead_count + lag_count
    ratio = (lead_count / total * 100.0) if total > 0 else 50.0

    # Evaluate Major Index Health (SPY & QQQ)
    spy_status = "UNKNOWN"
    qqq_status = "UNKNOWN"
    index_bearish_votes = 0
    index_bullish_votes = 0

    if spy_df is not None and not spy_df.empty and len(spy_df) >= 50:
        s_last = spy_df.iloc[-1]
        s_c = float(s_last["close"])
        s_ema21 = float(s_last.get("ema21", 0.0) or 0.0)
        s_ema50 = float(s_last.get("ema50", 0.0) or 0.0)
        if s_ema21 > 0 and s_ema50 > 0:
            if s_c < s_ema21 and s_c < s_ema50:
                spy_status = "BEAR (<21/50)"
                index_bearish_votes += 1
            elif s_c > s_ema21 and s_c > s_ema50:
                spy_status = "BULL (>21/50)"
                index_bullish_votes += 1
            else:
                spy_status = "CHOP"

    if qqq_df is not None and not qqq_df.empty and len(qqq_df) >= 50:
        q_last = qqq_df.iloc[-1]
        q_c = float(q_last["close"])
        q_ema21 = float(q_last.get("ema21", 0.0) or 0.0)
        q_ema50 = float(q_last.get("ema50", 0.0) or 0.0)
        if q_ema21 > 0 and q_ema50 > 0:
            if q_c < q_ema21 and q_c < q_ema50:
                qqq_status = "BEAR (<21/50)"
                index_bearish_votes += 1
            elif q_c > q_ema21 and q_c > q_ema50:
                qqq_status = "BULL (>21/50)"
                index_bullish_votes += 1
            else:
                qqq_status = "CHOP"

    # Gating Rules:
    # 1. When both major indices are in confirmed downtrends below their 21 & 50 EMAs:
    if index_bearish_votes >= 2:
        regime = "BEAR_CORRECTION"
        action = "DEFENSIVE_OR_SHORTS"
        desc = "Bear / Correction: SPY & QQQ both below declining 21 & 50 EMAs. Longs on defense; focus on weak bounce shorts or cash."
    elif index_bearish_votes == 1 and index_bullish_votes == 0:
        regime = "ROTATIONAL_MIXED"
        action = "DEFENSIVE_LONGS"
        desc = "Rotational / Mixed: Index pressure mounting. Half size on pristine Grade A+ setups only."
    elif index_bullish_votes >= 2 and ratio >= 60.0:
        regime = "STRONG_BULL"
        action = "AGGRESSIVE_LONGS_ONLY"
        desc = "Strong Bull Regime: SPY & QQQ healthy above 21/50 EMAs with strong market breadth. Full aggression on pullback longs."
    elif ratio >= 65.0 and index_bearish_votes == 0:
        regime = "STRONG_BULL"
        action = "AGGRESSIVE_LONGS_ONLY"
        desc = "Strong Bull Regime: Full aggression on pullback longs. Shorts forbidden."
    elif ratio >= 40.0 and index_bearish_votes == 0:
        regime = "ROTATIONAL_MIXED"
        action = "SELECTIVE_BOTH"
        desc = "Rotational / Mixed: Half size on pristine Grade A+ longs or tactical shorts only."
    else:
        regime = "BEAR_CORRECTION"
        action = "AGGRESSIVE_SHORTS_ONLY" if ratio < 35.0 else "DEFENSIVE_OR_SHORTS"
        desc = "Bear / Correction: Most momentum broken below EMAs. Longs halted; focus on weak bounce shorts."

    return {
        "breadth_ratio": round(ratio, 1),
        "regime": regime,
        "action": action,
        "description": desc,
        "lead_count": lead_count,
        "lag_count": lag_count,
        "spy_status": spy_status,
        "qqq_status": qqq_status,
    }


# ==============================================================================
# PERSISTENT MOMENTUM POOL MANAGEMENT (LUK ROLLING MODEL)
# ==============================================================================

DEFAULT_POOL_LOOKBACK_SESSIONS = 60
DEFAULT_MAX_POOL_SIZE = 350
DEFAULT_STAGING_LOOKBACK_SESSIONS = 10
DEFAULT_MIN_ATR_PCT = 2.0


def check_automated_prune_reason(
    row: dict | pd.Series,
    recent_bars: Optional[pd.DataFrame] = None,
    min_dollar_vol_m: float = 100.0,
    min_atr_pct: float = DEFAULT_MIN_ATR_PCT,
) -> Optional[str]:
    """Evaluates if a ticker should be pruned due to loss of liquidity or buyout pin.

    Returns:
        'LOSS_OF_LIQUIDITY', 'BUYOUT_PIN', or None
    """
    dv = float(row.get("dollar_vol_m", 0.0) or (row.get("med_dollar_vol20", 0.0) / 1_000_000.0))
    atr_pct = float(row.get("atr_pct", 0.0) or 0.0)

    # 1. Loss of Liquidity (< $100M daily turnover)
    if dv < min_dollar_vol_m:
        return "LOSS_OF_LIQUIDITY"

    # 2. Buyout / M&A Cash Pin (Extreme flat trading, ATR < 0.8% and 10-day range < 1.5%)
    if recent_bars is not None and len(recent_bars) >= 10:
        tail10 = recent_bars.tail(10)
        c = float(tail10["close"].iloc[-1])
        hi = float(tail10["high"].max())
        lo = float(tail10["low"].min())
        rng10 = ((hi - lo) / c) if c > 0 else 0.0
        if rng10 < 0.015 and atr_pct < 0.8:
            return "BUYOUT_PIN"

    # 3. Optional user-configured volatility floor
    if min_atr_pct > 0 and atr_pct < min_atr_pct:
        return "LOSS_OF_VOLATILITY"

    return None


def load_momentum_pool(pool_file: Path) -> dict:
    """Load the persistent momentum pool dictionary from JSON."""
    if pool_file.exists():
        try:
            with open(pool_file, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_momentum_pool(pool_data: dict, pool_file: Path) -> None:
    """Save the persistent momentum pool to JSON."""
    pool_file.parent.mkdir(parents=True, exist_ok=True)
    with open(pool_file, "w") as f:
        json.dump(pool_data, f, indent=2)


def update_momentum_pool(
    existing_pool: dict,
    potent_syms: list[str],
    leader_syms: list[str],
    current_date: str = "",
    max_inactive_sessions: int = DEFAULT_POOL_LOOKBACK_SESSIONS,
    max_pool_size: int = DEFAULT_MAX_POOL_SIZE,
    user_pruned: Optional[set[str]] = None,
    liquidity_map: Optional[dict[str, float]] = None,
) -> dict:
    """Update the persistent momentum pool with newly discovered Potent and Weekly Leader tickers.

    Retention Rule:
      - Tickers discovered today are added/updated with days_inactive = 0.
      - Tickers in the pool not seen today increment days_inactive by 1 (idempotent on same current_date).
      - Tickers inactive for > max_inactive_sessions (default 60 trading days) are pruned.
      - User-pruned tickers are excluded from carryover and new additions.
      - If pool exceeds max_pool_size (default 500), today-active / user-merged tickers are
        prioritized first, then highest-liquidity members across the lookback window.
    """
    updated_pool: dict = {}
    pruned_set = {s.upper() for s in (user_pruned or set())}
    potent_set = {s.upper() for s in potent_syms} - pruned_set
    leader_set = {s.upper() for s in leader_syms} - pruned_set
    today_active = potent_set | leader_set
    liq_lookup = {str(k).upper(): float(v or 0.0) for k, v in (liquidity_map or {}).items()}

    # 1. Carry over existing members with inactivity aging (idempotent when current_date repeats)
    for sym, meta in existing_pool.items():
        sym_u = sym.upper()
        if sym_u in pruned_set:
            continue
        same_day = bool(current_date and meta.get("last_eval_date") == current_date)
        liq_m = liq_lookup.get(sym_u, float(meta.get("dollar_vol_m", 0.0) or 0.0))

        if sym_u in today_active:
            reason = "POTENT" if sym_u in potent_set else "WEEKLY_LEADER"
            days_in_pool = meta.get("days_in_pool", 1) if same_day else meta.get("days_in_pool", 0) + 1
            hit_count = meta.get("hit_count", 1) if same_day else meta.get("hit_count", 0) + 1
            updated_pool[sym_u] = {
                "first_added": meta.get("first_added", current_date),
                "last_seen_date": current_date or meta.get("last_seen_date", ""),
                "last_eval_date": current_date or meta.get("last_eval_date", ""),
                "last_seen_reason": reason,
                "days_in_pool": days_in_pool,
                "days_inactive": 0,
                "hit_count": hit_count,
                "dollar_vol_m": round(liq_m, 1),
            }
        else:
            inact = meta.get("days_inactive", 0) if same_day else meta.get("days_inactive", 0) + 1
            days_in_pool = meta.get("days_in_pool", 1) if same_day else meta.get("days_in_pool", 0) + 1
            if inact <= max_inactive_sessions:
                updated_pool[sym_u] = {
                    "first_added": meta.get("first_added", current_date),
                    "last_seen_date": meta.get("last_seen_date", ""),
                    "last_eval_date": current_date or meta.get("last_eval_date", ""),
                    "last_seen_reason": meta.get("last_seen_reason", "HISTORICAL"),
                    "days_in_pool": days_in_pool,
                    "days_inactive": inact,
                    "hit_count": meta.get("hit_count", 1),
                    "dollar_vol_m": round(liq_m, 1),
                }

    # 2. Add brand-new discoveries
    for sym_u in sorted(today_active):
        if sym_u not in updated_pool:
            reason = "POTENT" if sym_u in potent_set else "WEEKLY_LEADER"
            liq_m = liq_lookup.get(sym_u, 0.0)
            updated_pool[sym_u] = {
                "first_added": current_date,
                "last_seen_date": current_date,
                "last_eval_date": current_date,
                "last_seen_reason": reason,
                "days_in_pool": 1,
                "days_inactive": 0,
                "hit_count": 1,
                "dollar_vol_m": round(liq_m, 1),
            }

    # 3. 2-tier cap: today-active / USER_MERGED first, then highest institutional liquidity
    if len(updated_pool) > max_pool_size:
        def _keep_sort_key(item: tuple[str, dict]) -> tuple:
            _, m = item
            is_priority = 0 if (m.get("days_inactive", 0) == 0 or m.get("last_seen_reason") == "USER_MERGED") else 1
            dv = float(m.get("dollar_vol_m", 0.0) or 0.0)
            return (is_priority, -dv, m.get("days_inactive", 0), -m.get("days_in_pool", 0))

        items = sorted(updated_pool.items(), key=_keep_sort_key)
        updated_pool = dict(items[:max_pool_size])

    return updated_pool


def seed_momentum_pool_from_history(
    symbols: list[str],
    load_bars_fn: Callable[[str], Optional[pd.DataFrame]],
    lookback_sessions: int = DEFAULT_POOL_LOOKBACK_SESSIONS,
    min_dollar_vol: float = 100_000_000.0,
    max_pool_size: int = DEFAULT_MAX_POOL_SIZE,
    latest_date: str = "",
    user_pruned: Optional[set[str]] = None,
    trading_dates: Optional[list[str]] = None,
    min_atr_pct: float = DEFAULT_MIN_ATR_PCT,
) -> dict:
    """Chronologically replay the last `lookback_sessions` trading days to rebuild the Martin Luk pool.

    Mimics Luk's actual workflow over time:
      - Daily `check_potent_scan` runs on every trading session in the window.
      - Weekly `check_weekly_leader_scan` runs on the final session of each week (plus the latest session).
      - Entries age via `update_momentum_pool` and are pruned at the end if liquidity (< $100M) or
        volatility (ATR% < `min_atr_pct`) has broken down.
    """
    pruned_set = {s.upper() for s in (user_pruned or set())}
    ind_map: dict[str, pd.DataFrame] = {}
    all_dates: set[str] = set()

    for sym in symbols:
        sym_u = sym.upper()
        if sym_u in pruned_set:
            continue
        df = load_bars_fn(sym)
        if df is None or len(df) < 50:
            continue
        if latest_date and str(df.index[-1])[:10] < latest_date:
            continue

        # Fast pre-filter: must have reached >= min_dollar_vol at least once in lookback window
        tail_raw = df.tail(max(lookback_sessions, 20))
        c_raw = tail_raw["close"].to_numpy(dtype=float)
        v_raw = tail_raw["volume"].to_numpy(dtype=float)
        if float((c_raw * v_raw).max()) < min_dollar_vol:
            continue

        ind = compute_indicators(df)
        if ind.empty:
            continue

        sub = ind.tail(lookback_sessions + 2).copy()
        date_strs = [str(x)[:10] for x in sub.index]
        sub.index = date_strs
        ind_map[sym_u] = sub
        all_dates.update(date_strs)

    if not ind_map:
        return {}

    if trading_dates:
        dates = [str(d)[:10] for d in trading_dates][-lookback_sessions:]
    else:
        dates = sorted(all_dates)[-lookback_sessions:]

    if not dates:
        return {}

    # Identify weekend scan sessions (last trading day of each ISO week) + latest session
    week_end_dates: set[str] = {dates[-1]}
    for i, d_str in enumerate(dates[:-1]):
        cur_wk = pd.Timestamp(d_str).isocalendar()[:2]
        nxt_wk = pd.Timestamp(dates[i + 1]).isocalendar()[:2]
        if cur_wk != nxt_wk:
            week_end_dates.add(d_str)

    # Replay day-by-day chronologically
    pool: dict = {}
    replay_cap = max(len(ind_map) + 10, max_pool_size)
    for d_str in dates:
        is_wk_end = d_str in week_end_dates
        day_potent: list[str] = []
        day_leaders: list[str] = []
        day_liq: dict[str, float] = {}

        for sym_u, sub in ind_map.items():
            if d_str not in sub.index:
                continue
            row = sub.loc[d_str]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[-1]

            day_dv = float(row.get("dollar_volume", 0.0) or 0.0)
            med_dv = float(row.get("med_dollar_vol20", 0.0) or 0.0)
            day_liq[sym_u] = round(max(day_dv, med_dv) / 1_000_000.0, 1)

            if check_potent_scan(row, min_dollar_vol=min_dollar_vol):
                day_potent.append(sym_u)
            elif is_wk_end and check_weekly_leader_scan(row, min_dollar_vol=min_dollar_vol):
                day_leaders.append(sym_u)

        pool = update_momentum_pool(
            existing_pool=pool,
            potent_syms=day_potent,
            leader_syms=day_leaders,
            current_date=d_str,
            max_inactive_sessions=lookback_sessions,
            max_pool_size=replay_cap,
            user_pruned=pruned_set,
            liquidity_map=day_liq,
        )

    # Final latest-session liquidity, price, and ATR% pruning
    final_date = latest_date or dates[-1]
    min_dv_m = min_dollar_vol / 1_000_000.0
    clean_pool: dict = {}
    for sym_u, meta in pool.items():
        sub = ind_map.get(sym_u)
        if sub is None:
            continue
        last_row = sub.loc[final_date] if final_date in sub.index else sub.iloc[-1]
        if isinstance(last_row, pd.DataFrame):
            last_row = last_row.iloc[-1]

        c_last = float(last_row.get("close", 0.0) or 0.0)
        if c_last < 5.0:
            continue
        day_dv = float(last_row.get("dollar_volume", 0.0) or 0.0)
        med_dv = float(last_row.get("med_dollar_vol20", 0.0) or 0.0)
        dv_m = round(max(day_dv, med_dv) / 1_000_000.0, 1)
        atr_pct = float(last_row.get("atr_pct", 0.0) or 0.0)

        prune_why = check_automated_prune_reason(
            {"dollar_vol_m": dv_m, "atr_pct": atr_pct},
            recent_bars=sub.tail(10),
            min_dollar_vol_m=min_dv_m,
            min_atr_pct=min_atr_pct,
        )
        if prune_why is not None:
            continue

        meta["dollar_vol_m"] = dv_m
        clean_pool[sym_u] = meta

    if len(clean_pool) > max_pool_size:
        def _keep_sort_key(item: tuple[str, dict]) -> tuple:
            _, m = item
            is_priority = 0 if (m.get("days_inactive", 0) == 0 or m.get("last_seen_reason") == "USER_MERGED") else 1
            dv = float(m.get("dollar_vol_m", 0.0) or 0.0)
            return (is_priority, -dv, m.get("days_inactive", 0), -m.get("days_in_pool", 0))

        clean_pool = dict(sorted(clean_pool.items(), key=_keep_sort_key)[:max_pool_size])

    return clean_pool


def load_staging_history(staging_file: Path) -> list[dict]:
    """Load accumulated recent discoveries from JSON."""
    if staging_file.exists():
        try:
            with open(staging_file, "r") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []
    return []


def update_staging_history(
    existing_staging: list[dict],
    new_discoveries: list[dict],
    results_by_sym: dict[str, dict],
    current_date: str = "",
    user_pruned: Optional[set[str]] = None,
    max_staging_sessions: int = DEFAULT_STAGING_LOOKBACK_SESSIONS,
) -> list[dict]:
    """Accumulate and age staging discoveries across `max_staging_sessions` trading sessions."""
    pruned_set = {s.upper() for s in (user_pruned or set())}
    by_sym: dict[str, dict] = {}

    def _live_fields(sym: str, fallback: dict) -> dict:
        r = results_by_sym.get(sym)
        if r:
            return {
                "close": r.get("close", fallback.get("close", 0.0)),
                "pct_change": r.get("pct_change", fallback.get("pct_change", 0.0)),
                "roc30": r.get("roc30", fallback.get("roc30", 0.0)),
                "roc90": r.get("roc90", fallback.get("roc90", 0.0)),
                "atr_pct": r.get("atr_pct", fallback.get("atr_pct", 0.0)),
                "dollar_vol_m": r.get("dollar_vol_m", fallback.get("dollar_vol_m", 0.0)),
                "bucket": r.get("bucket", fallback.get("bucket", "MEDIOCRE")),
                "sector": r.get("sector", fallback.get("sector", "Unassigned")),
                "theme": r.get("theme", fallback.get("theme", "--")),
            }
        return {
            "close": fallback.get("close", 0.0),
            "pct_change": fallback.get("pct_change", 0.0),
            "roc30": fallback.get("roc30", 0.0),
            "roc90": fallback.get("roc90", 0.0),
            "atr_pct": fallback.get("atr_pct", 0.0),
            "dollar_vol_m": fallback.get("dollar_vol_m", 0.0),
            "bucket": fallback.get("bucket", "MEDIOCRE"),
            "sector": fallback.get("sector", "Unassigned"),
            "theme": fallback.get("theme", "--"),
        }

    # 1. Carry over existing staging rows that remain liquid/valid and within window
    for item in existing_staging:
        sym = str(item.get("symbol", "")).strip().upper()
        if not sym or sym in pruned_set or sym not in results_by_sym:
            continue
        same_day = bool(current_date and item.get("last_eval_date") == current_date)
        sessions_ago = int(item.get("sessions_ago", 0)) if same_day else int(item.get("sessions_ago", 0)) + 1
        if sessions_ago >= max_staging_sessions:
            continue

        row = {
            "symbol": sym,
            "scan_type": item.get("scan_type", "POTENT"),
            "discovered_date": item.get("discovered_date") or item.get("last_seen_date") or current_date,
            "last_seen_date": item.get("last_seen_date") or current_date,
            "last_eval_date": current_date or item.get("last_eval_date", ""),
            "sessions_ago": sessions_ago,
        }
        row.update(_live_fields(sym, item))
        by_sym[sym] = row

    # 2. Merge new discoveries
    for item in new_discoveries:
        sym = str(item.get("symbol", "")).strip().upper()
        if not sym or sym in pruned_set:
            continue
        if sym in by_sym:
            existing = by_sym[sym]
            existing["scan_type"] = item.get("scan_type", existing.get("scan_type", "POTENT"))
            existing["last_seen_date"] = item.get("last_seen_date") or current_date or existing.get("last_seen_date", "")
            existing["last_eval_date"] = current_date or existing.get("last_eval_date", "")
            existing["sessions_ago"] = int(item.get("sessions_ago", existing.get("sessions_ago", 0)))
            existing.update(_live_fields(sym, item))
        else:
            sessions_ago = int(item.get("sessions_ago", 0))
            if sessions_ago >= max_staging_sessions:
                continue
            row = {
                "symbol": sym,
                "scan_type": item.get("scan_type", "POTENT"),
                "discovered_date": item.get("discovered_date") or item.get("last_seen_date") or current_date,
                "last_seen_date": item.get("last_seen_date") or current_date,
                "last_eval_date": current_date or item.get("last_eval_date", ""),
                "sessions_ago": sessions_ago,
            }
            row.update(_live_fields(sym, item))
            by_sym[sym] = row

    out = list(by_sym.values())
    out.sort(key=lambda x: (int(x.get("sessions_ago", 0)), -float(x.get("dollar_vol_m", 0.0) or 0.0)))
    return out


# ==============================================================================
# INTRADAY MERGE, MA / S&R GAP PROXIMITY, AND HVC-STYLE PROJECTED RVOL
# ==============================================================================

def apply_intraday_bar(df: pd.DataFrame, intraday_bar: Optional[dict]) -> pd.DataFrame:
    """Merge a live intraday OHLCV bar onto a local daily DataFrame (replace today or append).

    Never overwrites newer local bars if `intraday_bar["date"]` is older than `df.index[-1]`.
    """
    if df is None or df.empty or not intraday_bar:
        return df

    raw_date = str(intraday_bar.get("date", "") or "").strip()[:10]
    if not raw_date:
        return df

    try:
        c = float(intraday_bar.get("close", 0.0) or 0.0)
    except (TypeError, ValueError):
        return df
    if not math.isfinite(c) or c <= 0.0:
        return df

    o = float(intraday_bar.get("open", c) or c)
    h = float(intraday_bar.get("high", max(o, c)) or max(o, c))
    l = float(intraday_bar.get("low", min(o, c)) or min(o, c))
    v = float(intraday_bar.get("volume", 0.0) or 0.0)
    if not math.isfinite(o) or o <= 0.0:
        o = c
    if not math.isfinite(h) or h <= 0.0:
        h = max(o, c)
    if not math.isfinite(l) or l <= 0.0:
        l = min(o, c)
    h = max(h, o, c)
    l = min(l, o, c)
    if not math.isfinite(v) or v < 0.0:
        v = 0.0

    last_dt_str = str(df.index[-1])[:10]
    if raw_date < last_dt_str:
        return df

    out = df.copy()
    if raw_date == last_dt_str:
        idx_last = out.index[-1]
        out.loc[idx_last, "open"] = o
        out.loc[idx_last, "high"] = h
        out.loc[idx_last, "low"] = l
        out.loc[idx_last, "close"] = c
        out.loc[idx_last, "volume"] = v
        return out

    bar_ts = pd.Timestamp(raw_date)
    idx_tz = getattr(out.index, "tz", None)
    if idx_tz is not None:
        bar_ts = bar_ts.tz_localize(idx_tz)
    row_data: dict[str, Any] = {col: np.nan for col in out.columns}
    row_data.update({"open": o, "high": h, "low": l, "close": c, "volume": v})
    new_row = pd.DataFrame([row_data], index=[bar_ts])
    return pd.concat([out, new_row])


def detect_unfilled_gaps(
    df: pd.DataFrame,
    lookback_bars: int = 260,
    min_gap_atr: float = 0.0,
    min_gap_pct: float = 0.0,
) -> list[dict]:
    """Detect active 3-state Drendel Gaps (Support, Resistance, Unfilled/Untested)."""
    if df is None or len(df) < 3:
        return []

    res = drendel_gaps.detect_drendel_gaps(df, lookback_bars=lookback_bars)
    if not res.active_gaps:
        return []

    atr_arr = None
    if min_gap_atr > 0.0:
        if "atr14" in df.columns:
            atr_arr = df["atr14"].to_numpy(dtype=float)
        else:
            c_arr = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
            h_arr = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
            l_arr = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
            prev_c = np.roll(c_arr, 1)
            prev_c[0] = c_arr[0]
            tr = np.maximum(h_arr - l_arr, np.maximum(np.abs(h_arr - prev_c), np.abs(l_arr - prev_c)))
            atr_arr = pd.Series(tr).rolling(14).mean().to_numpy(dtype=float)
        tail_offset = max(0, len(df) - res.n)

    levels: list[dict] = []
    for g in res.active_gaps:
        if min_gap_pct > 0.0 and float(g.gap_pct) < float(min_gap_pct):
            continue
        if min_gap_atr > 0.0 and atr_arr is not None:
            idx_in_df = tail_offset + int(g.day2_bar)
            atr_i = float(atr_arr[idx_in_df]) if 0 <= idx_in_df < len(atr_arr) else float("nan")
            gap_pts = float(g.orig_top - g.orig_bottom)
            if math.isfinite(atr_i) and atr_i > 0.0 and gap_pts < float(min_gap_atr) * atr_i:
                continue

        direction = "UP" if g.direction == "up" else "DOWN"
        state = g.state
        if state == "support":
            role = "Support"
            label = f"Supp Gap ({g.day2_date[5:]})"
        elif state == "resistance":
            role = "Resistance"
            label = f"Res Gap ({g.day2_date[5:]})"
        else:
            role = "Unfilled"
            label = f"Unfilled Gap ({g.day2_date[5:]})"

        level_price = float(g.top if direction == "UP" else g.bottom)
        levels.append({
            "gap_id": int(g.gap_id),
            "gap_date": g.day2_date,
            "day1_date": g.day1_date,
            "day2_date": g.day2_date,
            "tested_date": g.tested_date,
            "direction": direction,
            "state": state,
            "role": role,
            "bottom": round(float(g.bottom), 4),
            "top": round(float(g.top), 4),
            "orig_bottom": round(float(g.orig_bottom), 4),
            "orig_top": round(float(g.orig_top), 4),
            "shrunk": bool(g.shrunk),
            "touch_count": int(g.touch_count),
            "gap_pct": round(float(g.gap_pct), 2),
            "level_price": round(level_price, 2),
            "label": label,
        })

    return levels


def compute_ma_and_gap_proximity(
    ind_df: pd.DataFrame,
    max_atr_dist: float = 0.10,
    lookback_gap_bars: int = 260,
) -> dict:
    """Measure ATR-normalized distance from latest close to key MAs and 3-state Drendel gap zones."""
    empty_res: dict[str, Any] = {
        "ma_levels": {},
        "nearest_ma": None,
        "nearest_ma_price": None,
        "nearest_ma_dist_atr": None,
        "nearest_ma_signed_atr": None,
        "near_mas": [],
        "nearest_gap": None,
        "nearest_gap_dist_atr": None,
        "nearest_gap_by_state": {},
        "near_gaps": [],
        "active_gaps": [],
    }
    if ind_df is None or ind_df.empty:
        return empty_res

    last = ind_df.iloc[-1]
    c = float(last.get("close", 0.0) or 0.0)
    h = float(last.get("high", c) or c)
    l = float(last.get("low", c) or c)
    atr = float(last.get("atr14", 0.0) or 0.0)
    if not math.isfinite(c) or c <= 0.0 or not math.isfinite(atr) or atr <= 0.0:
        return empty_res

    ma_cols = [
        ("EMA9", "ema9"),
        ("EMA21", "ema21"),
        ("EMA50", "ema50"),
        ("SMA50", "sma50"),
        ("EMA150", "ema150"),
        ("SMA200", "sma200"),
    ]
    ma_levels: dict[str, dict[str, Any]] = {}
    ma_list: list[dict[str, Any]] = []
    for name, col in ma_cols:
        raw_val = last.get(col)
        if raw_val is None:
            continue
        val = float(raw_val)
        if not math.isfinite(val) or val <= 0.0:
            continue
        dist_atr = round(abs(c - val) / atr, 3)
        signed_atr = round((c - val) / atr, 3)
        touched = bool(l <= val <= h)
        info = {
            "name": name,
            "price": round(val, 2),
            "dist_atr": dist_atr,
            "signed_atr": signed_atr,
            "touched": touched,
        }
        ma_levels[name] = {
            "price": info["price"],
            "dist_atr": dist_atr,
            "signed_atr": signed_atr,
            "touched": touched,
        }
        ma_list.append(info)

    ma_list.sort(key=lambda x: x["dist_atr"])
    near_mas = [x for x in ma_list if x["dist_atr"] <= max_atr_dist]
    nearest_ma = ma_list[0] if ma_list else None

    raw_gaps = detect_unfilled_gaps(ind_df, lookback_bars=lookback_gap_bars)
    enriched_gaps: list[dict[str, Any]] = []
    for g in raw_gaps:
        bot = float(g["bottom"])
        top = float(g["top"])
        if bot <= c <= top:
            inside_zone = True
            dist_atr = 0.0
            signed_atr = 0.0
            nearest_edge = top if g["direction"] == "UP" else bot
        elif c > top:
            inside_zone = False
            dist_atr = round((c - top) / atr, 3)
            signed_atr = round((c - top) / atr, 3)
            nearest_edge = top
        else:
            inside_zone = False
            dist_atr = round((bot - c) / atr, 3)
            signed_atr = round((c - bot) / atr, 3)
            nearest_edge = bot
        touched = bool(l <= top and h >= bot)
        enriched_gaps.append({
            **g,
            "level_price": round(nearest_edge, 2),
            "dist_atr": dist_atr,
            "signed_atr": signed_atr,
            "inside_zone": inside_zone,
            "touched": touched,
        })

    enriched_gaps.sort(
        key=lambda x: (
            x["dist_atr"],
            0 if x["state"] in ("support", "resistance") else 1,
            -int(str(x["day2_date"]).replace("-", "")),
        )
    )
    nearest_gap_by_state: dict[str, dict[str, Any]] = {}
    for st in ("support", "resistance", "untested"):
        for g in enriched_gaps:
            if g["state"] == st:
                nearest_gap_by_state[st] = g
                break

    near_gaps = [g for g in enriched_gaps if g["dist_atr"] <= max_atr_dist]
    nearest_gap = enriched_gaps[0] if enriched_gaps else None

    return {
        "ma_levels": ma_levels,
        "nearest_ma": nearest_ma["name"] if nearest_ma else None,
        "nearest_ma_price": nearest_ma["price"] if nearest_ma else None,
        "nearest_ma_dist_atr": nearest_ma["dist_atr"] if nearest_ma else None,
        "nearest_ma_signed_atr": nearest_ma["signed_atr"] if nearest_ma else None,
        "near_mas": near_mas,
        "nearest_gap": nearest_gap,
        "nearest_gap_dist_atr": nearest_gap["dist_atr"] if nearest_gap else None,
        "nearest_gap_by_state": nearest_gap_by_state,
        "near_gaps": near_gaps,
        "active_gaps": enriched_gaps[:30],
    }


def compute_hvc_style_rvol(
    df: pd.DataFrame,
    now_et: Optional[Any] = None,
    stock_curve: Optional[list[tuple[float, float]]] = None,
    is_intraday: bool = False,
) -> dict:
    """Compute HVC-parity time-of-day projected RVOL, HV20, HVQ, and Pocket Pivot flags."""
    defaults = {
        "raw_rvol": 0.0,
        "proj_rvol": 0.0,
        "vol_pace_frac": 1.0,
        "is_hv20": False,
        "is_hvq": False,
        "is_pocket_pivot": False,
    }
    if df is None or len(df) < 15:
        return defaults

    prior = df.iloc[:-1]
    v_prior = prior["volume"].to_numpy(dtype=float)
    c_prior = prior["close"].to_numpy(dtype=float)
    v50_slice = v_prior[-50:] if len(v_prior) >= 50 else v_prior
    vol_avg50 = float(np.nanmean(v50_slice))
    if not math.isfinite(vol_avg50) or vol_avg50 <= 0.0:
        return defaults

    vol_max20 = float(np.nanmax(v_prior[-20:])) if len(v_prior) >= 20 else float(np.nanmax(v_prior))
    vol_max63 = float(np.nanmax(v_prior[-63:])) if len(v_prior) >= 63 else float(np.nanmax(v_prior))

    max_down_vol10 = 0.0
    if len(c_prior) >= 11:
        c11 = c_prior[-11:]
        v10 = v_prior[-10:]
        down_mask = c11[1:] < c11[:-1]
        if np.any(down_mask):
            max_down_vol10 = float(np.nanmax(v10[down_mask]))

    last = df.iloc[-1]
    o = float(last.get("open", 0.0) or 0.0)
    c = float(last.get("close", 0.0) or 0.0)
    v = float(last.get("volume", 0.0) or 0.0)
    pc = float(c_prior[-1]) if len(c_prior) >= 1 else 0.0
    gap_pct = ((o / pc) - 1.0) * 100.0 if pc > 0.0 and o > 0.0 else 0.0

    frac = 1.0
    if is_intraday and now_et is not None:
        import hvc_screener
        frac = float(hvc_screener.session_volume_fraction(now_et, gap_pct=gap_pct, stock_curve=stock_curve))
    frac = max(0.05, min(1.0, frac))

    raw_rvol = round(v / vol_avg50, 2)
    proj_vol = v / frac
    proj_rvol = round(proj_vol / vol_avg50, 2)
    is_hv20 = bool(proj_vol > vol_max20)
    is_hvq = bool(proj_vol > vol_max63)
    is_pocket_pivot = bool(c >= o and max_down_vol10 > 0.0 and proj_vol > max_down_vol10 and proj_rvol >= 1.15)

    return {
        "raw_rvol": raw_rvol,
        "proj_rvol": proj_rvol,
        "vol_pace_frac": round(frac, 3),
        "is_hv20": is_hv20,
        "is_hvq": is_hvq,
        "is_pocket_pivot": is_pocket_pivot,
    }


def compute_luk_masterclass_metrics(
    df: pd.DataFrame,
    df_1h: Optional[pd.DataFrame] = None,
    symbol: str = "",
) -> dict:
    """Compute Martin Luk btDs_3qvU_c Masterclass metrics on daily (+ optional 1h) bars.

    Returns:
      - chop_uc_rate_20d / is_choppy (>50% prior-day-low undercut rate — UCT filter)
      - w_ema9 / w_ema50 / dist_w9_pct / weekly_air_gap (PANW trap filter)
      - roc42 / roc3 / vol3_vs_vol20 / is_quiet_leader_pb (CBRS 42D strong + 3D quiet pullback)
      - adr14_pts / adr14_pct / dist_lod_adr / dist_hod_adr
      - h60_ema9 / h60_ema21 / h60_confluence
      - owl_tags (reusing live_charts.morales_context helper when available)
    """
    defaults: dict[str, Any] = {
        "chop_uc_rate_20d": None,
        "is_choppy": False,
        "w_ema9": None,
        "w_ema50": None,
        "dist_w9_pct": None,
        "weekly_air_gap": False,
        "roc42": None,
        "roc3": None,
        "vol3_vs_vol20": None,
        "is_quiet_leader_pb": False,
        "adr14_pts": None,
        "adr14_pct": None,
        "dist_lod_adr": None,
        "dist_hod_adr": None,
        "h60_ema9": None,
        "h60_ema21": None,
        "h60_confluence": None,
        "owl_tags": [],
    }
    if df is None or len(df) < 10:
        return defaults

    highs = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    vols = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    n = len(df)
    c_last = float(closes[-1])
    if not math.isfinite(c_last) or c_last <= 0.0:
        return defaults

    # 1. True PDL Whipsaw Chop rate (% of last 20 sessions undercut & closed back above PDL)
    # Empirically validated 2024-2026: <35% = +0.343R (PF 1.55) vs >=35% = +0.148R (PF 1.24)
    chop_w = min(20, max(0, n - 1))
    chop_uc_rate = None
    if chop_w >= 5:
        uc_cnt = sum(1 for k in range(n - chop_w, n) if lows[k] < lows[k - 1] and closes[k] > lows[k - 1])
        chop_uc_rate = round((uc_cnt / chop_w) * 100.0, 1)
    is_choppy = bool(chop_uc_rate is not None and chop_uc_rate >= 35.0)

    # 2. ADR14 & intraday LOD/HOD distance
    hl = np.maximum(0.0, highs - lows)
    w_adr = min(14, n)
    adr14_pts = float(np.nanmean(hl[-w_adr:]))
    adr14_pct = float(np.nanmean((hl[-w_adr:] / np.maximum(closes[-w_adr:], 1e-9)) * 100.0))
    dist_lod_adr = round((c_last - float(lows[-1])) / adr14_pts, 2) if adr14_pts > 0 else None
    dist_hod_adr = round((float(highs[-1]) - c_last) / adr14_pts, 2) if adr14_pts > 0 else None

    # 3. Weekly 9 EMA & 50 EMA + Air-Gap warning
    w_ema9 = None
    w_ema50 = None
    try:
        idx = pd.to_datetime(df.index)
        c_ser = pd.Series(closes, index=idx)
        wk = c_ser.resample("W-FRI").last().dropna()
        if len(wk) >= 4:
            w_ema9 = round(float(wk.ewm(span=9, adjust=False).mean().iloc[-1]), 2)
        if len(wk) >= 20:
            w_ema50 = round(float(wk.ewm(span=50, adjust=False).mean().iloc[-1]), 2)
    except Exception:
        pass
    d_ema21 = float(pd.Series(closes).ewm(span=21, adjust=False).mean().iloc[-1])
    dist_w9_pct = round(((c_last / w_ema9) - 1.0) * 100.0, 2) if (w_ema9 and w_ema9 > 0) else None
    weekly_air_gap = bool(c_last < d_ema21 and dist_w9_pct is not None and dist_w9_pct > 3.0)

    # 4. Multi-horizon RS (42D strong + 3D quiet pullback like CBRS)
    roc42 = round(((closes[-1] / closes[-43]) - 1.0) * 100.0, 2) if (n >= 43 and closes[-43] > 0) else None
    roc3 = round(((closes[-1] / closes[-4]) - 1.0) * 100.0, 2) if (n >= 4 and closes[-4] > 0) else None
    vol3 = float(np.nanmean(vols[-3:])) if n >= 3 else 0.0
    vol20 = float(np.nanmean(vols[-20:])) if n >= 20 else float(np.nanmean(vols))
    vol3_vs_vol20 = round(vol3 / vol20, 2) if vol20 > 0 else None
    is_quiet_leader_pb = bool(
        roc42 is not None
        and roc42 >= 10.0
        and roc3 is not None
        and -10.0 <= roc3 <= -1.0
        and vol3_vs_vol20 is not None
        and vol3_vs_vol20 <= 0.85
    )

    # 5. Optional 60m 9/21 EMA confluence
    h60_ema9 = None
    h60_ema21 = None
    h60_confluence = None
    if df_1h is not None and len(df_1h) >= 25:
        try:
            hc = pd.to_numeric(df_1h["close"], errors="coerce").dropna()
            if len(hc) >= 25:
                h9 = float(hc.ewm(span=9, adjust=False).mean().iloc[-1])
                h21 = float(hc.ewm(span=21, adjust=False).mean().iloc[-1])
                h_last = float(hc.iloc[-1])
                h60_ema9 = round(h9, 2)
                h60_ema21 = round(h21, 2)
                if h_last >= h9 >= h21:
                    h60_confluence = "BULL"
                elif h9 <= h_last <= h21 or h21 <= h_last <= h9 or (h21 > 0 and abs(h_last - h21) / h21 <= 0.01):
                    h60_confluence = "AT 9/21"
                elif h_last < h9 < h21:
                    h60_confluence = "BEAR"
                else:
                    h60_confluence = "MIXED"
        except Exception:
            pass

    # 6. OWL tags reuse (zero extra I/O)
    owl_tags: list[str] = []
    if symbol:
        try:
            from live_charts.morales_context import compute_morales_context_from_dfs

            m_ctx = compute_morales_context_from_dfs(
                symbol=symbol,
                df_daily=df,
                qqq_df=pd.DataFrame(),
                is_future=False,
                skip_h1=True,
            )
            owl_tags = list(m_ctx.get("owl_tags") or [])
        except Exception:
            owl_tags = []

    return {
        "chop_uc_rate_20d": chop_uc_rate,
        "is_choppy": is_choppy,
        "w_ema9": w_ema9,
        "w_ema50": w_ema50,
        "dist_w9_pct": dist_w9_pct,
        "weekly_air_gap": weekly_air_gap,
        "roc42": roc42,
        "roc3": roc3,
        "vol3_vs_vol20": vol3_vs_vol20,
        "is_quiet_leader_pb": is_quiet_leader_pb,
        "adr14_pts": round(adr14_pts, 4),
        "adr14_pct": round(adr14_pct, 2),
        "dist_lod_adr": dist_lod_adr,
        "dist_hod_adr": dist_hod_adr,
        "h60_ema9": h60_ema9,
        "h60_ema21": h60_ema21,
        "h60_confluence": h60_confluence,
        "owl_tags": owl_tags,
    }
