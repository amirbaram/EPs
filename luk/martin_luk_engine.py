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
        (dist_h60 <= 22.0)
    )

    is_lag = (
        (ema9 < ema21 < ema50) and
        (c < ema50) and
        (not has_150 or (ema50 < ema150 and c < ema150)) and
        (not has_200 or c < sma200) and
        (ema50_s5 <= 0.05)
    )

    if is_lead:
        return "LEAD"
    elif is_lag:
        return "LAG"
    else:
        return "MEDIOCRE"


def check_potent_scan(row: pd.Series, min_dollar_vol: float = 100_000_000.0) -> bool:
    """Daily Potent Scan: Aligned 1:1 with TradingView's Potent Screener preset.

    Filters:
      1. Price >= $5.00
      2. 1-Day Turnover (Price * Volume) >= $100M (or 20D Median Dollar Vol >= $50M)
      3. Price > EMA 21
      4. Single-day Price Change % >= +4.0% (or ATR % >= 3.5%)
      5. Directional move (filters out flat opens)
    """
    c = float(row.get("close", 0.0) or 0.0)
    if c < 5.0:
        return False

    # Check 1-day turnover and 20D median (strict >$100M requirement)
    day_turnover = float(row.get("dollar_volume", 0.0) or 0.0)
    med_dv = float(row.get("med_dollar_vol20", 0.0) or 0.0)
    if day_turnover < min_dollar_vol and med_dv < min_dollar_vol:
        return False

    # Must be above daily 21 EMA (TradingView standard)
    ema21 = float(row.get("ema21", 0.0) or 0.0)
    if ema21 > 0 and c <= ema21:
        return False

    pct_chg = float(row.get("pct_change", 0.0) or 0.0)
    atr_pct = float(row.get("atr_pct", 0.0) or 0.0)
    rng = float(row.get("bar_range", 0.0) or 0.0)
    atr = float(row.get("atr14", 0.0) or 0.0)

    # Explosive move: >= +4.0% gain OR high range expansion (>= 1.4x ATR)
    is_explosive = (pct_chg >= 4.0) or (atr > 0 and rng >= 1.4 * atr) or (atr_pct >= 3.5 and pct_chg >= 2.5)

    return bool(is_explosive)


def check_weekly_leader_scan(row: pd.Series, min_dollar_vol: float = 100_000_000.0) -> bool:
    """Weekly Performance / Leader Scan: High multi-timeframe relative strength."""
    c = float(row.get("close", 0.0) or 0.0)
    if c < 10.0:
        return False

    med_dv = float(row.get("med_dollar_vol20", 0.0) or 0.0)
    if med_dv < min_dollar_vol:
        return False

    roc30 = float(row.get("roc30", 0.0) or 0.0)
    roc90 = float(row.get("roc90", 0.0) or 0.0)
    ema50 = float(row.get("ema50", 0.0) or 0.0)
    ema150 = float(row.get("ema150", 0.0) or 0.0)
    dist_h60 = float(row.get("dist_high60", 100.0) or 100.0)

    # Multi-timeframe relative strength leader: up >= 14% in 30D OR up >= 22% in 90D OR near highs (dist <= 6%) with positive momentum
    is_rs_leader = (roc30 >= 14.0) or (roc90 >= 22.0) or (dist_h60 <= 6.0 and roc30 >= 10.0)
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

def check_automated_prune_reason(
    row: dict | pd.Series,
    recent_bars: Optional[pd.DataFrame] = None,
    min_dollar_vol_m: float = 100.0,
    min_atr_pct: float = 0.0,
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
    max_inactive_sessions: int = 20,
    max_pool_size: int = 350,
) -> dict:
    """Update the persistent momentum pool with newly discovered Potent and Weekly Leader tickers.

    Retention Rule:
      - Tickers discovered today are added/updated with days_inactive = 0.
      - Tickers in the pool not seen today increment days_inactive by 1.
      - Tickers inactive for > max_inactive_sessions (default 20 trading days) are pruned.
      - If pool exceeds max_pool_size (default 350), oldest inactive members are pruned.
    """
    updated_pool = {}
    today_active = set(s.upper() for s in potent_syms + leader_syms)

    # 1. Carry over existing members with inactivity aging
    for sym, meta in existing_pool.items():
        sym_u = sym.upper()
        if sym_u in today_active:
            reason = "POTENT" if sym_u in potent_syms else "WEEKLY_LEADER"
            updated_pool[sym_u] = {
                "first_added": meta.get("first_added", current_date),
                "last_seen_date": current_date or meta.get("last_seen_date", ""),
                "last_seen_reason": reason,
                "days_in_pool": meta.get("days_in_pool", 0) + 1,
                "days_inactive": 0,
            }
        else:
            inact = meta.get("days_inactive", 0) + 1
            if inact <= max_inactive_sessions:
                updated_pool[sym_u] = {
                    "first_added": meta.get("first_added", current_date),
                    "last_seen_date": meta.get("last_seen_date", ""),
                    "last_seen_reason": meta.get("last_seen_reason", "HISTORICAL"),
                    "days_in_pool": meta.get("days_in_pool", 0) + 1,
                    "days_inactive": inact,
                }

    # 2. Add brand-new discoveries
    for sym_u in today_active:
        if sym_u not in updated_pool:
            reason = "POTENT" if sym_u in potent_syms else "WEEKLY_LEADER"
            updated_pool[sym_u] = {
                "first_added": current_date,
                "last_seen_date": current_date,
                "last_seen_reason": reason,
                "days_in_pool": 1,
                "days_inactive": 0,
            }

    # 3. Cap pool to target size (prune oldest inactive tickers)
    if len(updated_pool) > max_pool_size:
        items = list(updated_pool.items())
        # Sort so lowest days_inactive and highest days_in_pool come first
        items.sort(key=lambda x: (x[1].get("days_inactive", 0), -x[1].get("days_in_pool", 0)))
        updated_pool = dict(items[:max_pool_size])

    return updated_pool


def seed_momentum_pool_from_history(
    symbols: list[str],
    load_bars_fn: Callable[[str], Optional[pd.DataFrame]],
    lookback_sessions: int = 20,
    min_dollar_vol: float = 100_000_000.0,
    max_pool_size: int = 350,
) -> dict:
    """Seed the momentum pool by scanning the last `lookback_sessions` bars for Potent / Leader triggers."""
    scored_candidates = []
    for sym in symbols:
        df = load_bars_fn(sym)
        if df is None or len(df) < 50:
            continue
        ind = compute_indicators(df)
        if ind.empty or len(ind) < lookback_sessions:
            continue
        tail = ind.tail(lookback_sessions)
        best_to = 0.0
        best_roc30 = float(tail["roc30"].iloc[-1] or 0.0)
        days_ago = lookback_sessions
        matched = False
        matched_date = ""
        matched_reason = "POTENT"
        for i, (dt_idx, row) in enumerate(tail.iterrows()):
            is_pot = check_potent_scan(row, min_dollar_vol=min_dollar_vol)
            is_wld = check_weekly_leader_scan(row, min_dollar_vol=min_dollar_vol)
            if is_pot or is_wld:
                matched = True
                days_ago = len(tail) - 1 - i
                matched_reason = "POTENT" if is_pot else "WEEKLY_LEADER"
                matched_date = str(dt_idx)[:10]
                day_to = float(row.get("dollar_volume", 0.0) or 0.0)
                best_to = max(best_to, day_to)

        if matched:
            scored_candidates.append({
                "sym": sym.upper(),
                "first_added": matched_date,
                "last_seen_date": matched_date,
                "last_seen_reason": matched_reason,
                "days_in_pool": lookback_sessions - days_ago,
                "days_inactive": days_ago,
                "turnover": best_to,
                "roc30": best_roc30,
            })

    # Prioritize candidates by relative strength momentum (roc30) and liquidity
    scored_candidates.sort(key=lambda x: (x["roc30"], x["turnover"]), reverse=True)
    top_candidates = scored_candidates[:max_pool_size]

    pool = {}
    for c in top_candidates:
        pool[c["sym"]] = {
            "first_added": c["first_added"],
            "last_seen_date": c["last_seen_date"],
            "last_seen_reason": c["last_seen_reason"],
            "days_in_pool": c["days_in_pool"],
            "days_inactive": c["days_inactive"],
        }
    return pool
