"""LBR & Brian Shannon Quantitative Screening & Playbook Engine (v8.2 / Screener v7.2).

100% bit-exact replica of:
- `LBR Next-Day Predictor v8.2` (`lbr/lbr8.2.txt`)
- `LBR Native Pine Screener v7.2` (`lbr/lbrScreener.txt`)

Supports Daily (`1D`), 4-Hour (`240m`), 1-Hour (`60m`), 30-Minute (`30m`), 15-Minute (`15m`),
and 5-Minute (`5m`) bars across stocks, ETFs, and futures in the local datastore as well as
TradingView CSV / Pine Log verification exports.
"""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

_NY_TZ = ZoneInfo("America/New_York")

# Canonical Playbook Metadata derived from LBR & Shannon Reference Manual & v8.2 Pine Script
PLAYBOOK_META: Dict[int, Dict[str, Any]] = {
    9: {
        "name": "18-Bar Climax Rev (Long)",
        "short_name": "18B Climax Rev+",
        "direction": "LONG",
        "edge": "18+ bar < 5-SMA run just crossed > 5-SMA; trade 2-day reversal in cross direction.",
        "window": "Next 1-2 Bars / Open Reclaim > VWAP",
        "playbook_num": "Playbook 4 (18B Override)",
    },
    -9: {
        "name": "18-Bar Climax Rev (Short)",
        "short_name": "18B Climax Rev-",
        "direction": "SHORT",
        "edge": "18+ bar > 5-SMA run just crossed < 5-SMA; trade 2-day reversal downward.",
        "window": "Next 1-2 Bars / AM Reject < VWAP",
        "playbook_num": "Playbook 4 (18B Override)",
    },
    8: {
        "name": "3/10 Buy Divergence (-> 20-EMA)",
        "short_name": "3/10 Buy Div",
        "direction": "LONG",
        "edge": "92%-100% touch 5-SMA within 3 bars; 55%-71% reach 20-EMA magnet within 5 bars.",
        "window": "Buy > High or Green Reclaim > VWAP",
        "playbook_num": "Playbook 9",
    },
    -8: {
        "name": "3/10 Sell Divergence (-> 20-EMA)",
        "short_name": "3/10 Sell Div",
        "direction": "SHORT",
        "edge": "2-peak 3/10 divergence > 20-EMA; mean-reversion swing down to 5-SMA / 20-EMA.",
        "window": "Short < Low or Red Close < VWAP",
        "playbook_num": "Playbook 9",
    },
    7: {
        "name": "Purple Impulse Bar (Long)",
        "short_name": "Purple Impulse+",
        "direction": "LONG",
        "edge": "KC Upper Breakout + New 20-bar 3/10 Osc High; predicts continuation after 3-bar flag.",
        "window": "Price = Time: Wait for 3-bar flag > VWAP",
        "playbook_num": "Playbook 8 (Impulse)",
    },
    -7: {
        "name": "Purple Impulse Bar (Short)",
        "short_name": "Purple Impulse-",
        "direction": "SHORT",
        "edge": "KC Lower Breakdown + New 20-bar 3/10 Osc Low; continuation push after 3-bar flag.",
        "window": "Price = Time: Wait for 3-bar flag < VWAP",
        "playbook_num": "Playbook 8 (Impulse)",
    },
    6: {
        "name": "3BT Spring Trap (Long)",
        "short_name": "3BT Spring Trap",
        "direction": "LONG",
        "edge": "65%-80.4% next-bar follow-through when failed 3BT breakdown closes > 3BT high.",
        "window": "Next 1-3 Bars / Pullback Hold > VWAP",
        "playbook_num": "Playbook 5",
    },
    -6: {
        "name": "3BT Upthrust Trap (Short)",
        "short_name": "3BT Upthrust",
        "direction": "SHORT",
        "edge": "Failed 3BT upside breakout trapping longs -> fast breakdown follow-through.",
        "window": "Next 1-3 Bars / Pop Reject < VWAP",
        "playbook_num": "Playbook 5",
    },
    5: {
        "name": "Dual 5-SMA Cross + Taylor/Coil (Long)",
        "short_name": "5-SMA + Taylor+",
        "direction": "LONG",
        "edge": "First close < 5-SMA (7-17d run) combined with Taylor 2-ROC or Coiled Range.",
        "window": "Morning VWAP Reclaim / Break > High",
        "playbook_num": "Playbook 4 + 1/2",
    },
    -5: {
        "name": "Dual 5-SMA Cross + Taylor/Coil (Short)",
        "short_name": "5-SMA + Taylor-",
        "direction": "SHORT",
        "edge": "First close > 5-SMA (7-17d bear run) + Taylor Bounce / Coil; high-odds rollover.",
        "window": "AM Reject < VWAP / Break < Low",
        "playbook_num": "Playbook 4 + 7",
    },
    4: {
        "name": "5-SMA First Cross Buy",
        "short_name": "5-SMA Cross+",
        "direction": "LONG",
        "edge": "62.1%-68.6% reclaim back > 5-SMA within 3 bars after 7-17 bar run.",
        "window": "AM VWAP Reclaim / 1-3 Bar Swing",
        "playbook_num": "Playbook 4",
    },
    -4: {
        "name": "5-SMA First Cross Short",
        "short_name": "5-SMA Cross-",
        "direction": "SHORT",
        "edge": "Snap-back below 5-SMA after 7-17 bar bear run bounce.",
        "window": "AM Reject < VWAP / Short < Low",
        "playbook_num": "Playbook 4",
    },
    -10: {
        "name": "Z-Day Climax Consolidation Scalp",
        "short_name": "Z-Day WRB",
        "direction": "NEUTRAL / SCALP",
        "edge": "86.8%-92.6% next-bar range contraction; 85.7%-100% AM Low-flush reclaim scalp.",
        "window": "Do Not Chase BO; Scalp Flush & Reclaim to POC",
        "playbook_num": "Playbook 6",
    },
    3: {
        "name": "Stage 2 Coiled Breakout (Long)",
        "short_name": "Coiled BO+",
        "direction": "LONG",
        "edge": "67%-83.5% range expansion (NR7/ID/NR4/3BT); 88%-92% reach 3-bar high on Top 25% close.",
        "window": "Option A: Held > YL VWAP Reclaim | Option B: > High",
        "playbook_num": "Playbook 1",
    },
    -3: {
        "name": "Stage 4 Coiled Breakdown (Short)",
        "short_name": "Coiled BO-",
        "direction": "SHORT",
        "edge": "Tight unstretched coil in primary downtrend; high-odds trend breakdown.",
        "window": "Short < Low or AM Reject < VWAP (Held < YH)",
        "playbook_num": "Playbook 7",
    },
    2: {
        "name": "Pullback Buy (Taylor / Pinball / Hook)",
        "short_name": "Pullback Buy",
        "direction": "LONG",
        "edge": "57%-67.2% 3D win rate on Taylor 2-day pullback / Pinball RSI<30 >20EMA.",
        "window": "9:30-11:30 AM ET Shakeout -> VWAP Reclaim",
        "playbook_num": "Playbook 2",
    },
    -2: {
        "name": "Bounce Short (Taylor Sell / Pinball >70)",
        "short_name": "Bounce Short",
        "direction": "SHORT",
        "edge": "68% morning pop fades on Taylor Sell; 83%-91% AM VWAP Reject win rate.",
        "window": "Morning Fades Only (<12:00 PM ET)",
        "playbook_num": "Playbook 7",
    },
    1: {
        "name": "Momentum Follow / Day-7 Run (Long)",
        "short_name": "Mom Follow+",
        "direction": "LONG",
        "edge": "78%-85% odds price pushes > High tomorrow; scale out existing longs into push.",
        "window": "Scale Out Into Push / Ride 5-SMA (Day-7)",
        "playbook_num": "Momentum / Ext Run",
    },
    -1: {
        "name": "Bear Flush / Day-7 Run (Short)",
        "short_name": "Bear Flush-",
        "direction": "SHORT",
        "edge": "71%-85% odds of morning flush < Low followed by 54%-60% PM snapback; cover into flush.",
        "window": "Cover Partial Into AM Flush < Low",
        "playbook_num": "Playbook 7 (Flush)",
    },
    0: {
        "name": "Sidelines / Wait / Exhausted",
        "short_name": "Wait / Cash",
        "direction": "NONE",
        "edge": "Rotational chop or Hard Exhaustion Gatekeeper active (run>=7 / >2.5 ATR / TP>=55).",
        "window": "Stay in Cash or Stalk Intraday Support",
        "playbook_num": "Gatekeeper",
    },
}


# ============================================================================
# 1. BIT-EXACT TRADINGVIEW PINE SCRIPT v5 MATH REPLICAS
# ============================================================================
def tv_rma(series: pd.Series, length: int) -> pd.Series:
    """Bit-exact replica of Pine Script ta.rma (Wilder's Smoothing): SMA seed, alpha = 1/length."""
    s_arr = series.to_numpy(dtype=float)
    n_len = len(s_arr)
    res = np.full(n_len, np.nan)
    valid_idx = np.where(~np.isnan(s_arr))[0]
    if len(valid_idx) < length:
        return pd.Series(res, index=series.index)
    first_end = int(valid_idx[length - 1])
    res[first_end] = float(np.mean(s_arr[valid_idx[:length]]))
    alpha = 1.0 / length
    one_m = 1.0 - alpha
    prev = res[first_end]
    for i in range(first_end + 1, n_len):
        v = s_arr[i]
        if not np.isnan(v):
            prev = alpha * v + one_m * prev
        res[i] = prev
    return pd.Series(res, index=series.index)


def tv_ema(series: pd.Series, length: int) -> pd.Series:
    """Bit-exact replica of Pine Script ta.ema: SMA seed, alpha = 2/(length+1)."""
    s_arr = series.to_numpy(dtype=float)
    n_len = len(s_arr)
    res = np.full(n_len, np.nan)
    valid_idx = np.where(~np.isnan(s_arr))[0]
    if len(valid_idx) < length:
        return pd.Series(res, index=series.index)
    first_end = int(valid_idx[length - 1])
    res[first_end] = float(np.mean(s_arr[valid_idx[:length]]))
    alpha = 2.0 / (length + 1.0)
    one_m = 1.0 - alpha
    prev = res[first_end]
    for i in range(first_end + 1, n_len):
        v = s_arr[i]
        if not np.isnan(v):
            prev = alpha * v + one_m * prev
        res[i] = prev
    return pd.Series(res, index=series.index)


def tv_atr(df: pd.DataFrame, length: int) -> pd.Series:
    """Bit-exact replica of Pine Script ta.atr(length)."""
    prev_c = df["close"].shift(1)
    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum((df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()),
    )
    if len(tr) > 0:
        tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr if length == 1 else tv_rma(tr, length)


def tv_rsi(series: pd.Series, length: int) -> pd.Series:
    """Bit-exact replica of Pine Script ta.rsi(series, length)."""
    up = np.maximum(series - series.shift(1), 0.0)
    dn = np.maximum(series.shift(1) - series, 0.0)
    ma_up = tv_rma(up, length)
    ma_dn = tv_rma(dn, length)
    rs = ma_up / ma_dn.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


# ============================================================================
# 1B. TIMESTAMP & DATAFRAME NORMALIZATION HELPERS
# ============================================================================
def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes DatetimeIndex / TradingView CSV columns into lowercase OHLCV + 'time' column."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
    out = df.copy()
    col_map: Dict[str, str] = {}
    for c in out.columns:
        cl = str(c).strip().lower()
        if cl in ("open", "high", "low", "close", "volume", "time") and c != cl and cl not in out.columns:
            col_map[c] = cl
    if col_map:
        out = out.rename(columns=col_map)

    if "time" not in out.columns:
        if "datetime" in out.columns:
            out["time"] = out["datetime"]
        elif "date" in out.columns:
            out["time"] = out["date"]
        elif isinstance(out.index, pd.DatetimeIndex):
            out["time"] = out.index
        else:
            out["time"] = out.index
    out = out.reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    if all(c in out.columns for c in ("open", "high", "low", "close")):
        out["high"] = np.maximum(out["high"], np.maximum(out["open"], out["close"]))
        out["low"] = np.minimum(out["low"], np.minimum(out["open"], out["close"]))
    if "volume" in out.columns:
        out["volume"] = pd.to_numeric(out["volume"], errors="coerce").astype(float)
    return out


def _extract_ny_timestamps(time_col: pd.Series) -> Tuple[pd.DatetimeIndex, bool]:
    """Converts 'time' column (Unix epoch seconds, ISO strings, or naive ET DatetimeIndex) into NY tz DatetimeIndex."""
    s = time_col
    is_numeric = pd.api.types.is_numeric_dtype(s)
    if is_numeric:
        dt_utc = pd.to_datetime(s.astype(float), unit="s", utc=True)
        return pd.DatetimeIndex(dt_utc).tz_convert(_NY_TZ), True

    parsed = pd.to_datetime(s, errors="coerce")
    idx = pd.DatetimeIndex(parsed)
    if idx.tz is None:
        # Local datastore frames store US/Eastern naive timestamps
        idx_ny = idx.tz_localize(_NY_TZ, nonexistent="shift_forward", ambiguous="NaT")
        if idx_ny.isna().any():
            idx_ny = pd.DatetimeIndex(pd.Series(idx_ny).ffill().bfill())
        return idx_ny, False
    return idx.tz_convert(_NY_TZ), True


def _infer_is_intraday(idx_ny: pd.DatetimeIndex) -> bool:
    """Infers whether bars are intraday (< 12h median spacing), independent of DatetimeIndex unit."""
    if len(idx_ny) < 2:
        return False
    diffs = np.diff(idx_ny.tz_localize(None).to_numpy(dtype="datetime64[s]")).astype(np.int64)
    pos_diffs = diffs[diffs > 0]
    if len(pos_diffs) == 0:
        return False
    med = float(np.median(pos_diffs))
    return med < 43200.0  # < 12 hours


def _infer_mintick(close_arr: np.ndarray, symbol: str = "") -> float:
    """Infers sensible price display tick spacing (e.g. 0.25 for NQ/ES, 0.1 for GC, 0.01 for stocks)."""
    su = symbol.upper()
    if su in ("NQ=F", "MNQ=F", "NQ", "MNQ", "NQ1!", "ES=F", "MES=F", "ES", "ES1!", "RTY=F", "RTY"):
        return 0.25 if "RTY" not in su else 0.10
    if su in ("GC=F", "MGC=F", "GC", "GC1!"):
        return 0.10
    if su in ("YM=F", "YM"):
        return 1.0
    valid = close_arr[~np.isnan(close_arr)]
    if len(valid) >= 10:
        # Check if quarter-point increments dominate
        frac = np.abs(valid * 4.0 - np.round(valid * 4.0))
        if np.all(frac[-min(50, len(frac)):] < 1e-6) and np.mean(valid[-min(50, len(valid)):]) > 1000:
            return 0.25
    return 0.01


def _fmt_price(val: float, mintick: float = 0.01) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "--"
    if mintick >= 1.0:
        rounded = round(val / mintick) * mintick
        return f"{rounded:,.0f}"
    if mintick >= 0.05:
        rounded = round(val / mintick) * mintick
        dec = 2 if abs(mintick - 0.25) < 1e-6 else 1
        return f"{rounded:.{dec}f}"
    return f"{val:.2f}"


# ============================================================================
# 2. LBR v8.2 & SCREENER v7.2 UNIFIED ENGINE
# ============================================================================
def run_lbr_engine(
    df: pd.DataFrame,
    wrb_mult: float = 1.35,
    vol_dry_mult: float = 0.85,
    max_atr_dma50: float = 2.5,
    strict_2day: bool = True,
    strict_trend: bool = False,
    daily_df: Optional[pd.DataFrame] = None,
    h4_df: Optional[pd.DataFrame] = None,
    vix_df: Optional[pd.DataFrame] = None,
    is_intraday: Optional[bool] = None,
    is_futures: bool = False,
    use_vol_filter: bool = True,
) -> pd.DataFrame:
    """
    Executes the LBR Next-Day Predictor v8.2 / Native Pine Screener v7.2 state machine.
    Expects DataFrame with OHLCV (and optional 'time' column or DatetimeIndex).
    When `daily_df` is provided for intraday frames, computes 100%-exact MTF conflict gating,
    RTH volume dry-up, Session VWAP, First-30m RVOL, Opening Type, and Prior Midpoint (POC).
    """
    out = _normalize_ohlcv_df(df)
    n = len(out)
    if n == 0:
        return out

    idx_ny, is_epoch_src = _extract_ny_timestamps(out["time"])
    if is_intraday is None:
        is_intraday = _infer_is_intraday(idx_ny)

    ny_mins = (idx_ny.hour * 60 + idx_ny.minute).to_numpy()
    is_sub_hourly = False
    if is_intraday and n >= 2:
        diffs_s = np.diff(idx_ny.tz_localize(None).to_numpy(dtype="datetime64[s]")).astype(np.int64)
        pos_s = diffs_s[diffs_s > 0]
        if len(pos_s) and float(np.median(pos_s)) <= 3600.0:
            is_sub_hourly = True

    if is_intraday and not is_futures:
        # Detect if instrument trades overnight outside RTH (futures)
        if np.any((ny_mins < (9 * 60 + 30)) | (ny_mins >= (16 * 60))):
            is_futures = True

    isRTH = (ny_mins >= (9 * 60 + 30)) & (ny_mins < (16 * 60)) if is_intraday else np.ones(n, dtype=bool)
    isFirst30mRTH = (ny_mins >= (9 * 60 + 30)) & (ny_mins < (10 * 60)) if is_intraday else np.zeros(n, dtype=bool)
    isMorningRTH = (ny_mins >= (9 * 60 + 30)) & (ny_mins <= (12 * 60)) if is_intraday else np.zeros(n, dtype=bool)
    is1PMInflect = (is_sub_hourly & (idx_ny.hour.to_numpy() == 13) & (idx_ny.minute.to_numpy() == 0))

    # Session trading day string
    if is_intraday:
        if is_futures:
            # CME futures trading session rolls at 18:00 ET
            trade_dates = (idx_ny + pd.Timedelta(hours=6)).strftime("%Y-%m-%d").to_numpy()
        else:
            trade_dates = idx_ny.strftime("%Y-%m-%d").to_numpy()
        bar_date_str = idx_ny.strftime("%m-%d %H:%M ET").to_numpy()
        iso_time_str = idx_ny.strftime("%Y-%m-%d %H:%M").to_numpy()
    else:
        if is_epoch_src:
            # Matches Pine: time_tradingday / (time + 25200000) in UTC
            dt_utc = pd.to_datetime(out["time"].astype(float) + 25200.0, unit="s", utc=True)
            trade_dates = dt_utc.dt.strftime("%Y-%m-%d").to_numpy()
        else:
            trade_dates = idx_ny.strftime("%Y-%m-%d").to_numpy()
        bar_date_str = trade_dates
        iso_time_str = trade_dates

    out["barRange"] = out["high"] - out["low"]
    out["barBody"] = (out["close"] - out["open"]).abs()
    out["validBar"] = (
        (out["barRange"] > 0)
        & (out["barRange"].shift(1) > 0)
        & (out["barRange"].shift(2) > 0)
    )
    out["closePos"] = np.where(out["validBar"], (out["close"] - out["low"]) / out["barRange"], 0.5)
    out["closePosPct"] = out["closePos"] * 100.0

    out["sma5"] = out["close"].rolling(5).mean()
    out["sma10"] = out["close"].rolling(10).mean()
    out["sma20"] = out["close"].rolling(20).mean()
    out["ema20"] = tv_ema(out["close"], 20)
    out["sma50"] = out["close"].rolling(50).mean()
    out["atr14"] = tv_atr(out, 14)

    out["dist50ATR"] = np.where(out["atr14"] > 0, ((out["close"] - out["sma50"]) / out["atr14"]).round(2), 0.0)
    overStretchedDn = out["dist50ATR"] < (-max_atr_dma50)
    overStretchedUp = out["dist50ATR"] > max_atr_dma50

    sma5Up = out["sma5"] > out["sma5"].shift(1)
    sma5Dn = out["sma5"] < out["sma5"].shift(1)
    ema20Up = out["ema20"] > out["ema20"].shift(1)
    ema20Dn = out["ema20"] < out["ema20"].shift(1)
    sma50Up = out["sma50"] > out["sma50"].shift(1)
    sma50Dn = out["sma50"] < out["sma50"].shift(1)

    out["oscFast"] = out["close"].rolling(3).mean() - out["close"].rolling(10).mean()
    out["oscSlow"] = out["oscFast"].rolling(16).mean()
    oscFastUp = out["oscFast"] > out["oscFast"].shift(1)
    oscFastDn = out["oscFast"] < out["oscFast"].shift(1)
    oscUp = out["oscSlow"] > out["oscSlow"].shift(1)
    oscDn = out["oscSlow"] < out["oscSlow"].shift(1)
    oscNewHigh20 = out["validBar"] & (out["oscFast"] == out["oscFast"].rolling(20).max())
    oscNewLow20 = out["validBar"] & (out["oscFast"] == out["oscFast"].rolling(20).min())

    stage2 = (out["close"] > out["sma20"]) & (out["sma10"] > out["sma20"]) & (out["sma20"] > out["sma50"]) & sma50Up
    stage4 = (out["close"] < out["sma20"]) & (out["sma10"] < out["sma20"]) & (out["sma20"] < out["sma50"]) & sma50Dn
    lbrBull = (out["close"] > out["ema20"]) & oscUp & ema20Up
    lbrBear = (out["close"] < out["ema20"]) & oscDn & ema20Dn

    rawBull = stage2 | ((out["close"] > out["sma50"]) & sma50Up & (out["sma20"] > out["sma50"])) | ((not strict_trend) & lbrBull)
    rawBear = stage4 | ((out["close"] < out["sma50"]) & sma50Dn & (out["sma20"] < out["sma50"])) | ((not strict_trend) & lbrBear)
    primaryBull = rawBull & (~stage4) & (~lbrBear)
    primaryBear = rawBear & (~stage2) & (~lbrBull)
    bullBias50 = primaryBull | ((~primaryBear) & (out["close"] >= out["ema20"]))
    out["stageCode"] = np.select([stage2, stage4, primaryBull, primaryBear], [2, -4, 1, -1], default=0)

    atr1 = tv_atr(out, 1)
    sumTR14 = atr1.rolling(14).sum()
    range14 = out["high"].rolling(14).max() - out["low"].rolling(14).min()
    chop14 = np.where(range14 > 0, 100.0 * np.log10(sumTR14 / range14) / np.log10(14.0), 50.0)
    out["tpMetric"] = np.round(100.0 - chop14, 1)
    isTPPoised = out["tpMetric"] < 45.0

    runAbv5 = np.zeros(n, dtype=int)
    runBlw5 = np.zeros(n, dtype=int)
    abv_arr = (out["close"] > out["sma5"]).to_numpy()
    blw_arr = (out["close"] < out["sma5"]).to_numpy()
    for i in range(n):
        prev_a = runAbv5[i - 1] if i > 0 else 0
        prev_b = runBlw5[i - 1] if i > 0 else 0
        runAbv5[i] = prev_a + 1 if abv_arr[i] else 0
        runBlw5[i] = prev_b + 1 if blw_arr[i] else 0
    out["runAbv5"] = runAbv5
    out["runBlw5"] = runBlw5

    # Volatility Contraction Patterns (3BT / Inside Day / NR7; standalone NR4 excluded from breakout trigger)
    prev2High = np.maximum(out["high"].shift(1), out["high"].shift(2))
    prev2Low = np.minimum(out["low"].shift(1), out["low"].shift(2))
    brokeLowAndBounced = (out["low"] < out["low"].shift(1)) & (out["close"] > out["open"]) & (out["closePos"] >= 0.55)
    brokeHighAndRejected = (out["high"] > out["high"].shift(1)) & (out["close"] < out["open"]) & (out["closePos"] <= 0.45)

    # Disqualify directional Marubozu expansion bars (a candle with >=65% body closing on its extreme and breaking prior range is already a breakout, NOT a coil)
    isMaruBreak = (out["barBody"] >= 0.65 * out["barRange"]) & (
        ((out["closePos"] <= 0.18) & (out["low"] < out["low"].shift(1)))
        | ((out["closePos"] >= 0.82) & (out["high"] > out["high"].shift(1)))
    )

    is3BT = out["validBar"] & (out["high"] < prev2High) & (out["low"] > prev2Low) & (~isMaruBreak)
    isID = out["validBar"] & (out["high"] < out["high"].shift(1)) & (out["low"] > out["low"].shift(1))
    isNR4 = out["validBar"] & (out["barRange"] == out["barRange"].rolling(4).min()) & (~(primaryBear & brokeLowAndBounced)) & (~(primaryBull & brokeHighAndRejected)) & (~isMaruBreak)
    isNR7 = out["validBar"] & (out["barRange"] == out["barRange"].rolling(7).min()) & (~(primaryBear & brokeLowAndBounced)) & (~(primaryBull & brokeHighAndRejected)) & (~isMaruBreak)
    isContract = is3BT | isID | isNR7
    contractScore = np.select([isNR7, isID, isNR4 & (is3BT | isID), is3BT], [4, 3, 2, 1], default=0)

    inBullExtRun = out["runAbv5"] >= 7
    inBearExtRun = out["runBlw5"] >= 7
    exhaustedBear = inBearExtRun | ((~isContract) & (overStretchedDn | (primaryBear & (out["tpMetric"] >= 55.0))))
    exhaustedBull = inBullExtRun | ((~isContract) & (overStretchedUp | (primaryBull & (out["tpMetric"] >= 55.0))))
    isStretched = exhaustedBear | exhaustedBull

    if "volume" in out.columns:
        volSMA20 = out["volume"].rolling(20).mean()
        hasVol = out["volume"].notna() & (out["volume"] > 0) & (volSMA20 > 0)
        out["volRatio"] = np.where(hasVol, out["volume"] / volSMA20, 1.0)
    else:
        hasVol = pd.Series(False, index=out.index)
        out["volRatio"] = 1.0
    volDryUp = use_vol_filter & hasVol & (out["volRatio"] <= vol_dry_mult) & (pd.Series(isRTH, index=out.index) if is_intraday else True)
    volSurge = use_vol_filter & hasVol & (out["volRatio"] >= 1.40)

    # 2-Trough / 2-Peak 3/10 Oscillator Divergence (requires intermediate reaction + >=4..16 bar separation + first hook only)
    low5 = out["low"].rolling(5).min()
    high5 = out["high"].rolling(5).max()
    low18 = out["low"].rolling(18).min()
    high18 = out["high"].rolling(18).max()
    oscMin18 = out["oscFast"].rolling(18).min()
    oscMax18 = out["oscFast"].rolling(18).max()

    bsOscMin = np.zeros(n, dtype=int)
    bsOscMax = np.zeros(n, dtype=int)
    had_reb = np.zeros(n, dtype=bool)
    had_pbk = np.zeros(n, dtype=bool)
    is_min_arr = (out["oscFast"] == oscMin18).to_numpy()
    is_max_arr = (out["oscFast"] == oscMax18).to_numpy()
    c_arr_div = out["close"].to_numpy()
    s5_arr_div = out["sma5"].to_numpy()
    of_arr_div = out["oscFast"].to_numpy()
    last_min, last_max = -999, -999
    reb, pbk = False, False
    for i in range(n):
        if is_min_arr[i]:
            last_min, reb = i, False
        elif i > 0 and (c_arr_div[i - 1] > s5_arr_div[i - 1] or (last_min >= 0 and of_arr_div[i - 1] > of_arr_div[last_min] * 0.45)):
            reb = True
        if is_max_arr[i]:
            last_max, pbk = i, False
        elif i > 0 and (c_arr_div[i - 1] < s5_arr_div[i - 1] or (last_max >= 0 and of_arr_div[i - 1] < of_arr_div[last_max] * 0.45)):
            pbk = True
        bsOscMin[i] = i - last_min if last_min >= 0 else 0
        bsOscMax[i] = i - last_max if last_max >= 0 else 0
        had_reb[i], had_pbk[i] = reb, pbk

    testLow18 = ((out["low"] == low5) | (out["low"].shift(1) == low5.shift(1))) & (np.minimum(out["low"], out["low"].shift(1)) <= (low18 + out["atr14"] * 0.25)) & (bsOscMin >= 4) & (bsOscMin <= 16) & had_reb
    testHigh18 = ((out["high"] == high5) | (out["high"].shift(1) == high5.shift(1))) & (np.maximum(out["high"], out["high"].shift(1)) >= (high18 - out["atr14"] * 0.25)) & (bsOscMax >= 4) & (bsOscMax <= 16) & had_pbk

    bullDiv310Zone = out["validBar"] & (out["close"] < out["ema20"]) & testLow18 & (oscMin18 < (-out["atr14"] * 0.30)) & (out["oscFast"] > (oscMin18 * 0.70)) & (out["oscFast"] < 0.0) & oscFastUp
    bearDiv310Zone = out["validBar"] & (out["close"] > out["ema20"]) & testHigh18 & (oscMax18 > (out["atr14"] * 0.30)) & (out["oscFast"] < (oscMax18 * 0.70)) & (out["oscFast"] > 0.0) & oscFastDn
    rawBullDiv310 = bullDiv310Zone & (out["close"] > out["open"]) & (out["closePos"] >= 0.50)
    rawBearDiv310 = bearDiv310Zone & (out["close"] < out["open"]) & (out["closePos"] <= 0.50)
    bullDiv310 = rawBullDiv310 & (~rawBullDiv310.shift(1, fill_value=False).astype(bool))
    bearDiv310 = rawBearDiv310 & (~rawBearDiv310.shift(1, fill_value=False).astype(bool))

    roc1 = out["close"] - out["close"].shift(1)
    out["pinballRSI"] = tv_rsi(roc1, 3)

    out["roc2"] = out["close"] - out["close"].shift(2)
    roc2Up = out["roc2"] > out["roc2"].shift(1)
    roc2Dn = out["roc2"] < out["roc2"].shift(1)
    roc2NewLow20 = out["validBar"] & (out["roc2"] == out["roc2"].rolling(20).min())
    roc2NewHigh20 = out["validBar"] & (out["roc2"] == out["roc2"].rolling(20).max())

    # barssince(roc2NewLow20) <= 3
    bsRoc2Low = np.full(n, 999, dtype=int)
    bsRoc2High = np.full(n, 999, dtype=int)
    r2l_arr, r2h_arr = roc2NewLow20.to_numpy(), roc2NewHigh20.to_numpy()
    last_r2l, last_r2h = -999, -999
    for i in range(n):
        if r2l_arr[i]:
            last_r2l = i
        if r2h_arr[i]:
            last_r2h = i
        bsRoc2Low[i] = i - last_r2l if last_r2l >= 0 else 999
        bsRoc2High[i] = i - last_r2h if last_r2h >= 0 else 999
    recentRoc2Low = bsRoc2Low <= 3
    recentRoc2High = bsRoc2High <= 3

    bullTrendOK = (stage2 | ((out["close"] > out["sma50"]) & sma50Up)) if strict_trend else (primaryBull | lbrBull)
    bearTrendOK = (stage4 | ((out["close"] < out["sma50"]) & sma50Dn)) if strict_trend else (primaryBear | lbrBear)

    # Per Linda's rule (Quiz Q8): suppress 2-ROC / Pinball signals on narrow contraction bars
    pinballBuy = out["validBar"] & (~isContract) & (out["pinballRSI"] < 30) & (out["close"] > out["ema20"]) & bullTrendOK & (~bearDiv310Zone) & (~exhaustedBull)
    pinballSell = out["validBar"] & (~isContract) & (out["pinballRSI"] > 70) & (out["close"] < out["ema20"]) & bearTrendOK & (~bullDiv310Zone) & (~exhaustedBear)

    # 5-SMA First Cross ONLY (Bar 1 after 7-17 bar run) & Day-7 Extended Run
    rAbv1 = out["runAbv5"].shift(1).fillna(0)
    rBlw1 = out["runBlw5"].shift(1).fillna(0)
    sma5CrossBuy = out["validBar"] & (rAbv1 >= 7) & (rAbv1 <= 17) & (out["close"] < out["sma5"])
    sma5CrossSell = out["validBar"] & (rBlw1 >= 7) & (rBlw1 <= 17) & (out["close"] > out["sma5"])
    sma5BuyActive = pd.Series(False, index=out.index, dtype=bool)
    sma5SellActive = pd.Series(False, index=out.index, dtype=bool)
    climax18Bull = out["validBar"] & (rBlw1 >= 18) & (out["close"] > out["sma5"])
    climax18Bear = out["validBar"] & (rAbv1 >= 18) & (out["close"] < out["sma5"])
    day7BullRun = out["validBar"] & (out["runAbv5"] == 7) & bullTrendOK & (~overStretchedUp)
    day7BearRun = out["validBar"] & (out["runBlw5"] == 7) & bearTrendOK & (~overStretchedDn)

    # WRB & Keltner Channels
    kcMid = out["ema20"]
    kcUpper = kcMid + 2.0 * out["atr14"]
    kcLower = kcMid - 2.0 * out["atr14"]
    pierceKCUp = out["validBar"] & (out["close"] > kcUpper) & (out["barRange"] > out["atr14"] * wrb_mult) & (out["closePos"] >= 0.75) & (out["barBody"] >= out["barRange"] * 0.55)
    pierceKCDn = out["validBar"] & (out["close"] < kcLower) & (out["barRange"] > out["atr14"] * wrb_mult) & (out["closePos"] <= 0.25) & (out["barBody"] >= out["barRange"] * 0.55)
    impulseBullKC = pierceKCUp & oscNewHigh20 & (~exhaustedBull)
    impulseBearKC = pierceKCDn & oscNewLow20 & (~exhaustedBear)
    climaxHigh = pierceKCUp & (~impulseBullKC)
    climaxLow = pierceKCDn & (~impulseBearKC)

    rawWRB = out["validBar"] & (out["barRange"] >= out["atr14"] * wrb_mult) & (out["barBody"] >= out["barRange"] * 0.55) & ((out["closePos"] >= 0.75) | (out["closePos"] <= 0.25))
    rawWRB1 = rawWRB.shift(1, fill_value=False).astype(bool)
    isWRB = rawWRB & (~rawWRB1) & (~isStretched) & (~isContract)

    is3BT1 = is3BT.shift(1, fill_value=False).astype(bool)
    is3BT2 = is3BT.shift(2, fill_value=False).astype(bool)
    trapBull3BT = out["validBar"] & is3BT2 & (~is3BT1) & (out["low"].shift(1) < prev2Low.shift(2)) & (out["close"] > out["high"].shift(2)) & (out["closePos"] >= 0.70) & (~isWRB) & (~overStretchedUp)
    trapBear3BT = out["validBar"] & is3BT2 & (~is3BT1) & (out["high"].shift(1) > prev2High.shift(2)) & (out["close"] < out["low"].shift(2)) & (out["closePos"] <= 0.30) & (~isWRB) & (~overStretchedDn)

    isContract1 = isContract.shift(1, fill_value=False).astype(bool)
    broke20High = out["validBar"] & (out["close"] > out["high"].shift(1).rolling(20).max()) & isContract1
    broke20Low = out["validBar"] & (out["close"] < out["low"].shift(1).rolling(20).min()) & isContract1
    inBullGrace3D = broke20High.rolling(4, min_periods=1).max().astype(bool)
    inBearGrace3D = broke20Low.rolling(4, min_periods=1).max().astype(bool)

    isHtoL = out["validBar"] & ((out["close"] < out["open"]) | ((out["close"] < out["close"].shift(1)) & (out["closePos"] < 0.45)))
    isLtoH = out["validBar"] & ((out["close"] > out["open"]) | ((out["close"] > out["close"].shift(1)) & (out["closePos"] > 0.55)))
    cDn, cUp = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    htol_arr, ltoh_arr = isHtoL.to_numpy(), isLtoH.to_numpy()
    for i in range(n):
        cDn[i] = (cDn[i - 1] if i > 0 else 0) + 1 if htol_arr[i] else 0
        cUp[i] = (cUp[i - 1] if i > 0 else 0) + 1 if ltoh_arr[i] else 0

    cDnCond = (cDn == 2) if strict_2day else ((cDn >= 2) & (cDn <= 3))
    cUpCond = (cUp == 2) if strict_2day else ((cUp >= 2) & (cUp <= 3))

    shannonBullGuard = ~((out["close"] < out["sma20"]) & ema20Dn & oscDn)
    shannonBearGuard = ~((cUp >= 3) & (out["close"] > out["ema20"]) & oscUp)

    taylorBuy = out["validBar"] & (~isContract) & bullTrendOK & cDnCond & (out["roc2"] < 0) & shannonBullGuard & (~exhaustedBull) & (~inBearGrace3D) & (~bearDiv310Zone)
    taylorSell = out["validBar"] & (~isContract) & bearTrendOK & cUpCond & (out["roc2"] > 0) & shannonBearGuard & (~exhaustedBear) & (~inBullGrace3D) & (~bullDiv310Zone)
    tb1 = taylorBuy.shift(1, fill_value=False).astype(bool)
    ts1 = taylorSell.shift(1, fill_value=False).astype(bool)
    taylorBuyRetry = out["validBar"] & (~isContract) & (~taylorBuy) & tb1 & (out["close"] < out["close"].shift(1)) & bullTrendOK & (~exhaustedBull) & (~bearDiv310Zone)
    taylorSellRetry = out["validBar"] & (~isContract) & (~taylorSell) & ts1 & (out["close"] > out["close"].shift(1)) & bearTrendOK & (~exhaustedBear) & (~bullDiv310Zone)

    bullDiv5 = out["validBar"] & (~isContract) & (out["low"] == low5) & (out["roc2"] > out["roc2"].rolling(5).min()) & roc2Up & (out["roc2"] < 0) & primaryBull & (~exhaustedBull)
    bearDiv5 = out["validBar"] & (~isContract) & (out["high"] == high5) & (out["roc2"] < out["roc2"].rolling(5).max()) & roc2Dn & (out["roc2"] > 0) & primaryBear & (~exhaustedBear)

    bullHook = out["validBar"] & (~isContract) & bullTrendOK & oscUp & sma5Up & (cDn >= 1) & (out["roc2"] < 0) & roc2Up & (~exhaustedBull) & (~bearDiv310Zone)
    bearHook = out["validBar"] & (~isContract) & bearTrendOK & oscDn & sma5Dn & (cUp >= 1) & (out["roc2"] > 0) & roc2Dn & (~exhaustedBear) & (~bullDiv310Zone)

    reclaimed_coil_bull = is3BT & isID & (out["runAbv5"] >= 2) & (out["oscFast"] > 0) & (out["closePos"] >= 0.65)
    coilBullDir = np.where(
        taylorBuy | bullDiv310Zone,
        True,
        np.where(
            taylorSell | bearDiv310Zone,
            False,
            primaryBull | ((~primaryBear) & ((out["close"] >= out["ema20"]) | ((out["runAbv5"] >= 2) & (out["oscFast"] > out["oscSlow"])))) | reclaimed_coil_bull,
        ),
    )
    coilOK = isContract & ((coilBullDir & (~exhaustedBull)) | ((~coilBullDir) & (~exhaustedBear)))

    pbID = np.select(
        [
            climax18Bull,
            climax18Bear,
            bullDiv310,
            bearDiv310,
            impulseBullKC,
            impulseBearKC,
            trapBull3BT,
            trapBear3BT,
            sma5CrossBuy & (taylorBuy | isContract),
            sma5CrossSell & (taylorSell | isContract),
            sma5CrossBuy,
            sma5CrossSell,
            isWRB,
            coilOK & coilBullDir,
            coilOK & (~coilBullDir),
            pinballBuy | taylorBuy | taylorBuyRetry | bullDiv5 | bullHook,
            pinballSell | taylorSell | taylorSellRetry | bearDiv5 | bearHook,
            day7BullRun | (roc2NewHigh20 & bullTrendOK & (~isContract) & (~exhaustedBull)),
            day7BearRun | (roc2NewLow20 & bearTrendOK & (~isContract) & (~exhaustedBear)),
        ],
        [9, -9, 8, -8, 7, -7, 6, -6, 5, -5, 4, -4, -10, 3, -3, 2, -2, 1, -1],
        default=0,
    )

    # Wave Leg Deceleration along 5-SMA
    w_high = np.zeros(n, dtype=float)
    w_low = np.zeros(n, dtype=float)
    c_bull_leg = np.zeros(n, dtype=float)
    p_bull_leg = np.zeros(n, dtype=float)
    c_bear_leg = np.zeros(n, dtype=float)
    p_bear_leg = np.zeros(n, dtype=float)
    c_arr = out["close"].to_numpy()
    h_arr = out["high"].to_numpy()
    l_arr = out["low"].to_numpy()
    s5_arr = out["sma5"].to_numpy()
    for i in range(n):
        if i == 0 or np.isnan(s5_arr[i]) or np.isnan(s5_arr[i - 1]):
            w_high[i] = h_arr[i]
            w_low[i] = l_arr[i]
            continue
        pbl = p_bull_leg[i - 1]
        pbr = p_bear_leg[i - 1]
        cbl = c_bull_leg[i - 1]
        cbr = c_bear_leg[i - 1]
        wh = w_high[i - 1]
        wl = w_low[i - 1]
        # crossover(close, sma5)
        if c_arr[i] > s5_arr[i] and c_arr[i - 1] <= s5_arr[i - 1]:
            pbl = cbl if cbl > 0 else pbl
            wl = min(l_arr[i], l_arr[i - 1])
            wh = h_arr[i]
        elif c_arr[i] > s5_arr[i]:
            wh = max(wh, h_arr[i])
            cbl = wh - wl

        # crossunder(close, sma5)
        if c_arr[i] < s5_arr[i] and c_arr[i - 1] >= s5_arr[i - 1]:
            pbr = cbr if cbr > 0 else pbr
            wh = max(h_arr[i], h_arr[i - 1])
            wl = l_arr[i]
        elif c_arr[i] < s5_arr[i]:
            wl = min(wl, l_arr[i])
            cbr = wh - wl

        w_high[i] = wh
        w_low[i] = wl
        c_bull_leg[i] = cbl
        p_bull_leg[i] = pbl
        c_bear_leg[i] = cbr
        p_bear_leg[i] = pbr

    bullLegDecel = (out["close"] > out["sma5"]) & (p_bull_leg > 0) & (c_bull_leg > 0) & (c_bull_leg < p_bull_leg * 0.85) & (out["high"] > out["high"].shift(1)) & oscFastDn
    bearLegDecel = (out["close"] < out["sma5"]) & (p_bear_leg > 0) & (c_bear_leg > 0) & (c_bear_leg < p_bear_leg * 0.85) & (out["low"] < out["low"].shift(1)) & oscFastUp
    lossOfMom = bullLegDecel | bearLegDecel

    # ------------------------------------------------------------------------
    # MTF (Daily + 4H + VIX) & INTRADAY VWAP / OPENING TYPE CONTEXT
    # ------------------------------------------------------------------------
    dPrevHigh = np.full(n, np.nan, dtype=float)
    dPrevLow = np.full(n, np.nan, dtype=float)
    dPrevMid = np.full(n, np.nan, dtype=float)
    dPrimaryBull = np.zeros(n, dtype=bool)
    dPrimaryBear = np.zeros(n, dtype=bool)
    dPrevWRB = np.zeros(n, dtype=bool)
    dStage2 = np.zeros(n, dtype=bool)
    dStage4 = np.zeros(n, dtype=bool)

    if daily_df is not None and len(daily_df) > 0:
        if "pbID" in daily_df.columns and "stageCode" in daily_df.columns and "iso_time" in daily_df.columns:
            res_d = daily_df
        else:
            res_d = run_lbr_engine(
                daily_df,
                wrb_mult=wrb_mult,
                vol_dry_mult=vol_dry_mult,
                max_atr_dma50=max_atr_dma50,
                strict_2day=strict_2day,
                strict_trend=strict_trend,
                is_intraday=False,
                is_futures=is_futures,
                use_vol_filter=use_vol_filter,
            )
        d_dates = res_d["iso_time"].astype(str).to_numpy()
        d_h1 = res_d["high"].shift(1).to_numpy()
        d_l1 = res_d["low"].shift(1).to_numpy()
        d_pb1 = res_d["primaryBull"].shift(1, fill_value=False).to_numpy(dtype=bool)
        d_pr1 = res_d["primaryBear"].shift(1, fill_value=False).to_numpy(dtype=bool)
        d_wrb1 = (res_d["pbID"] == -10).shift(1, fill_value=False).to_numpy(dtype=bool)
        d_s2_1 = (res_d["stageCode"] == 2).shift(1, fill_value=False).to_numpy(dtype=bool)
        d_s4_1 = (res_d["stageCode"] == -4).shift(1, fill_value=False).to_numpy(dtype=bool)

        # When both frames carry Unix epoch session timestamps, match directly by session start time
        use_epoch_match = (
            is_epoch_src
            and pd.api.types.is_numeric_dtype(res_d["time"])
            and len(res_d) > 0
        )
        if use_epoch_match:
            d_epochs = res_d["time"].astype(np.int64).to_numpy()
            b_epochs = out["time"].astype(np.int64).to_numpy()
            matched_di = np.searchsorted(d_epochs, b_epochs, side="right") - 1
            for i in range(n):
                di = int(matched_di[i])
                if 0 <= di < len(res_d):
                    dPrevHigh[i] = d_h1[di]
                    dPrevLow[i] = d_l1[di]
                    dPrevMid[i] = (d_h1[di] + d_l1[di]) / 2.0 if not (np.isnan(d_h1[di]) or np.isnan(d_l1[di])) else np.nan
                    dPrimaryBull[i] = bool(d_pb1[di])
                    dPrimaryBear[i] = bool(d_pr1[di])
                    dPrevWRB[i] = bool(d_wrb1[di])
                    dStage2[i] = bool(d_s2_1[di])
                    dStage4[i] = bool(d_s4_1[di])
        else:
            d_map: Dict[str, int] = {d_dates[k]: k for k in range(len(d_dates))}
            last_d_idx = len(res_d) - 1
            d_dates_sorted = d_dates
            for i in range(n):
                td = str(trade_dates[i])
                if td in d_map:
                    di = d_map[td]
                    dPrevHigh[i] = d_h1[di]
                    dPrevLow[i] = d_l1[di]
                    dPrevMid[i] = (d_h1[di] + d_l1[di]) / 2.0 if not (np.isnan(d_h1[di]) or np.isnan(d_l1[di])) else np.nan
                    dPrimaryBull[i] = bool(d_pb1[di])
                    dPrimaryBear[i] = bool(d_pr1[di])
                    dPrevWRB[i] = bool(d_wrb1[di])
                    dStage2[i] = bool(d_s2_1[di])
                    dStage4[i] = bool(d_s4_1[di])
                elif len(d_dates_sorted) > 0:
                    pos = int(np.searchsorted(d_dates_sorted, td, side="left")) - 1
                    if pos >= 0:
                        di = min(pos, last_d_idx)
                        dPrevHigh[i] = float(res_d["high"].iloc[di])
                        dPrevLow[i] = float(res_d["low"].iloc[di])
                        dPrevMid[i] = (dPrevHigh[i] + dPrevLow[i]) / 2.0
                        dPrimaryBull[i] = bool(res_d["primaryBull"].iloc[di])
                        dPrimaryBear[i] = bool(res_d["primaryBear"].iloc[di])
                        dPrevWRB[i] = bool(res_d["pbID"].iloc[di] == -10)
                        dStage2[i] = bool(res_d["stageCode"].iloc[di] == 2)
                        dStage4[i] = bool(res_d["stageCode"].iloc[di] == -4)
    elif not is_intraday:
        # On 1D itself, prior completed daily values are bar[1]
        dPrevHigh = out["high"].shift(1).to_numpy()
        dPrevLow = out["low"].shift(1).to_numpy()
        dPrevMid = (dPrevHigh + dPrevLow) / 2.0
        dPrimaryBull = primaryBull.shift(1, fill_value=False).to_numpy(dtype=bool)
        dPrimaryBear = primaryBear.shift(1, fill_value=False).to_numpy(dtype=bool)
        dPrevWRB = isWRB.shift(1, fill_value=False).to_numpy(dtype=bool)
        dStage2 = stage2.shift(1, fill_value=False).to_numpy(dtype=bool)
        dStage4 = stage4.shift(1, fill_value=False).to_numpy(dtype=bool)

    h4Bull = np.zeros(n, dtype=bool)
    h4Bear = np.zeros(n, dtype=bool)
    if h4_df is not None and len(h4_df) > 0:
        if "primaryBull" in h4_df.columns and "iso_time" in h4_df.columns:
            res_h4 = h4_df
        else:
            res_h4 = run_lbr_engine(
                h4_df,
                wrb_mult=wrb_mult,
                vol_dry_mult=vol_dry_mult,
                max_atr_dma50=max_atr_dma50,
                strict_2day=strict_2day,
                strict_trend=strict_trend,
                is_intraday=True,
                is_futures=is_futures,
                use_vol_filter=use_vol_filter,
            )
        h4_times = res_h4["iso_time"].astype(str).to_numpy()
        h4_pb = res_h4["primaryBull"].shift(1, fill_value=False).to_numpy(dtype=bool)
        h4_pr = res_h4["primaryBear"].shift(1, fill_value=False).to_numpy(dtype=bool)
        for i in range(n):
            pos = int(np.searchsorted(h4_times, str(iso_time_str[i]), side="right")) - 1
            if pos >= 0:
                h4Bull[i] = bool(h4_pb[pos])
                h4Bear[i] = bool(h4_pr[pos])

    # Session VWAP, First-30m RVOL, Opening Type & Intraday Reclaims
    sessVWAP = np.full(n, np.nan, dtype=float)
    rvol30m = out["volRatio"].to_numpy(dtype=float).copy()
    rthOpen = np.full(n, np.nan, dtype=float)
    ibHigh = np.full(n, np.nan, dtype=float)
    ibLow = np.full(n, np.nan, dtype=float)
    openCrossCount = np.zeros(n, dtype=int)
    vwapReclaimLong = np.zeros(n, dtype=bool)
    protectedInside = np.zeros(n, dtype=bool)
    vwapRejectShort = np.zeros(n, dtype=bool)
    protectedShortIn = np.zeros(n, dtype=bool)
    zDayReclaimLong = np.zeros(n, dtype=bool)
    openingType = np.full(n, "N/A", dtype=object)

    if is_intraday:
        hlc3 = ((out["high"] + out["low"] + out["close"]) / 3.0).to_numpy()
        vol_arr = out["volume"].fillna(0.0).to_numpy() if "volume" in out.columns else np.ones(n, dtype=float)
        o_arr = out["open"].to_numpy()
        bdz_arr = bullDiv310Zone.to_numpy(dtype=bool)

        cum_pv = 0.0
        cum_v = 0.0
        cur_30m_vol = 0.0
        prev_30m_vol = 0.0
        sess_low = np.nan
        sess_high = np.nan
        washed_below = False
        popped_above = False
        rec_long_fired = False
        rec_short_fired = False
        zday_rec_fired = False
        rth_o = np.nan
        ib_h = np.nan
        ib_l = np.nan
        cross_cnt = 0

        for i in range(n):
            new_sess = (i == 0) or (trade_dates[i] != trade_dates[i - 1])
            if new_sess:
                cum_pv = hlc3[i] * vol_arr[i]
                cum_v = vol_arr[i]
                prev_30m_vol = cur_30m_vol if cur_30m_vol > 0 else prev_30m_vol
                cur_30m_vol = vol_arr[i] if isFirst30mRTH[i] else 0.0
            else:
                cum_pv += hlc3[i] * vol_arr[i]
                cum_v += vol_arr[i]
                if isFirst30mRTH[i]:
                    cur_30m_vol += vol_arr[i]

            sv = cum_pv / cum_v if cum_v > 0 else hlc3[i]
            sessVWAP[i] = sv
            rvol30m[i] = (cur_30m_vol / prev_30m_vol) if (isRTH[i] and prev_30m_vol > 0 and cur_30m_vol > 0) else out["volRatio"].iloc[i]

            was_washed_prev = washed_below
            was_popped_prev = popped_above
            if new_sess or np.isnan(sess_low):
                sess_low = l_arr[i]
                sess_high = h_arr[i]
                washed_below = bool(l_arr[i] < sv)
                popped_above = bool(h_arr[i] > sv)
                rec_long_fired = False
                rec_short_fired = False
                zday_rec_fired = False
            else:
                sess_low = min(sess_low, l_arr[i])
                sess_high = max(sess_high, h_arr[i])
                if l_arr[i] < sv:
                    washed_below = True
                if h_arr[i] > sv:
                    popped_above = True

            rth_just_opened = bool(isRTH[i] and (i == 0 or not isRTH[i - 1]))
            if rth_just_opened or (new_sess and np.isnan(rth_o)):
                rth_o = o_arr[i]
                ib_h = h_arr[i]
                ib_l = l_arr[i]
                cross_cnt = 0
            elif isFirst30mRTH[i]:
                ib_h = max(ib_h if not np.isnan(ib_h) else h_arr[i], h_arr[i])
                ib_l = min(ib_l if not np.isnan(ib_l) else l_arr[i], l_arr[i])
                if i > 0 and not np.isnan(rth_o):
                    if (c_arr[i] > rth_o and c_arr[i - 1] < rth_o) or (c_arr[i] < rth_o and c_arr[i - 1] > rth_o):
                        cross_cnt += 1

            rthOpen[i] = rth_o
            ibHigh[i] = ib_h
            ibLow[i] = ib_l
            openCrossCount[i] = cross_cnt

            d_lo = dPrevLow[i]
            d_hi = dPrevHigh[i]
            prot_in = (sess_low >= d_lo) if not np.isnan(d_lo) else False
            prot_sh = (sess_high <= d_hi) if not np.isnan(d_hi) else False
            protectedInside[i] = prot_in
            protectedShortIn[i] = prot_sh

            if is_sub_hourly and not new_sess and not rec_long_fired and was_washed_prev and (c_arr[i] > sv) and (c_arr[i] > o_arr[i]) and (dPrimaryBull[i] or bdz_arr[i]):
                vwapReclaimLong[i] = True
                rec_long_fired = True

            if is_sub_hourly and isMorningRTH[i] and not new_sess and not rec_short_fired and was_popped_prev and (c_arr[i] < sv) and (c_arr[i] < o_arr[i]) and dPrimaryBear[i] and (not bdz_arr[i]):
                vwapRejectShort[i] = True
                rec_short_fired = True

            if is_sub_hourly and isMorningRTH[i] and not zday_rec_fired and dPrevWRB[i] and (not np.isnan(d_lo)) and (sess_low < d_lo) and (c_arr[i] > d_lo) and (c_arr[i] > o_arr[i]):
                zDayReclaimLong[i] = True
                zday_rec_fired = True

            # Classify First-30m Opening Type
            gap_out = (not np.isnan(d_hi) and not np.isnan(d_lo)) and (not np.isnan(rth_o)) and ((rth_o > d_hi) or (rth_o < d_lo))
            if cross_cnt == 0 and (rvol30m[i] >= 1.0 or gap_out):
                if gap_out and not np.isnan(rth_o):
                    if (rth_o > d_hi and c_arr[i] < d_hi) or (rth_o < d_lo and c_arr[i] > d_lo):
                        openingType[i] = "OPEN_TEST_REJECT"
                    else:
                        openingType[i] = "OPEN_DRIVE"
                else:
                    openingType[i] = "OPEN_DRIVE"
            elif gap_out and ((rth_o > d_hi and c_arr[i] < rth_o) or (rth_o < d_lo and c_arr[i] > rth_o)):
                openingType[i] = "OPEN_TEST_REJECT"
            else:
                openingType[i] = "OPEN_AUCTION" if rvol30m[i] < 0.85 else "ROTATION"

    # VIX status alignment (optional)
    vixStatus = np.full(n, "", dtype=object)
    if vix_df is not None and len(vix_df) > 0:
        vn = _normalize_ohlcv_df(vix_df)
        vix_idx, _ = _extract_ny_timestamps(vn["time"])
        vix_dates = vix_idx.strftime("%Y-%m-%d").to_numpy()
        vix_c = vn["close"].to_numpy(dtype=float)
        for i in range(n):
            td = str(trade_dates[i])
            pos = int(np.searchsorted(vix_dates, td, side="right")) - 1
            if pos >= 3 and i >= 3:
                vc = vix_c[pos]
                vc3 = vix_c[pos - 3]
                if not (np.isnan(vc) or np.isnan(vc3)):
                    v_drop = vc < vc3
                    v_rise = vc > vc3
                    if c_arr[i] > c_arr[i - 3] and v_rise:
                        vixStatus[i] = " | ⚠️ VIX Rising w/ Price"
                    elif c_arr[i] >= c_arr[i - 3] and v_drop:
                        vixStatus[i] = " | ✅ VIX Dropping"
                    elif v_rise:
                        vixStatus[i] = " | VIX Rising"
                    else:
                        vixStatus[i] = " | VIX Flat"

    # MTF Conflict & Conviction Tier (v8.2 exact rules)
    mtfConflictLong = is_intraday and ((pbID > 0) & (pbID != 8) & dStage4)
    mtfConflictShort = is_intraday and ((pbID < 0) & (pbID != -8) & (pbID != -10) & dStage2)
    hasMTFConflict = mtfConflictLong | mtfConflictShort if is_intraday else np.zeros(n, dtype=bool)

    absPB = np.abs(pbID)
    momExtremeAgainst = ((pbID == 2) & recentRoc2Low & (~bullDiv5.to_numpy(dtype=bool))) | ((pbID == -2) & recentRoc2High & (~bearDiv5.to_numpy(dtype=bool)))
    highConvCoil = (
        (isNR7 & (is3BT | isID) & (isTPPoised | volDryUp | stage2 | stage4))
        | (is3BT & isID & isTPPoised & (volDryUp | stage2 | stage4 | (out["tpMetric"] < 38.2)))
        | ((is3BT | isID | isNR7) & (out["tpMetric"] < 38.2) & (volDryUp | stage2 | stage4))
    )
    highConvPullback = (~momExtremeAgainst) & (
        pinballBuy
        | pinballSell
        | (taylorBuy & (bullHook | ((stage2 | lbrBull) & volDryUp)))
        | (taylorSell & (bearHook | ((stage4 | lbrBear) & volDryUp)))
        | (bullDiv5 & (stage2 | volDryUp))
        | (bearDiv5 & (stage4 | volDryUp))
    )
    isHighConv = np.select(
        [
            (absPB >= 4) & (pbID != -10),
            absPB == 3,
            absPB == 2,
            absPB == 1,
        ],
        [
            ~hasMTFConflict,
            (~hasMTFConflict) & highConvCoil,
            (~hasMTFConflict) & highConvPullback,
            (~hasMTFConflict) & (day7BullRun | day7BearRun) & (stage2 | stage4),
        ],
        default=False,
    )
    convTier = np.where(isHighConv, 3, np.where(pbID != 0, 2, 1))

    preCloseAction = np.select(
        [
            (convTier == 3) & np.isin(pbID, [-2, -4, -5]),
            (convTier == 3) & np.isin(pbID, [-3, -6, -7]) & (out["closePosPct"] <= 25.0),
            (convTier == 3) & np.isin(pbID, [2, 4, 5]),
            (convTier == 3) & np.isin(pbID, [3, 6, 7]) & (out["closePosPct"] >= 75.0),
        ],
        [-2, -1, 2, 1],
        default=0,
    )

    holdCode = np.where((~hasMTFConflict) & (~momExtremeAgainst) & (absPB >= 2) & (pbID != -10), 2, np.where(pbID != 0, 1, 0))
    nextRegimeCode = np.where(np.isin(absPB, [3, 5, 6, 7]), 1, np.where(pbID == -10, -1, 0))

    # Market Profile Value Area & Trend-Day Likelihood Score (0..100) from LBR Videos 1 & 2
    atr_safe = np.maximum(out["atr14"].to_numpy(dtype=float), 1e-9)
    bar_rng_arr = out["barRange"].to_numpy(dtype=float)
    barRangeATR = np.where(np.isnan(out["atr14"].to_numpy(dtype=float)), 1.0, bar_rng_arr / atr_safe)
    h3_roll = out["high"].rolling(3).max().to_numpy(dtype=float)
    l3_roll = out["low"].rolling(3).min().to_numpy(dtype=float)
    clump3ATR = np.where(np.isnan(h3_roll) | np.isnan(out["atr14"].to_numpy(dtype=float)), 2.5, (h3_roll - l3_roll) / atr_safe)
    swingHigh5 = out["high"].rolling(5).max().to_numpy(dtype=float)
    swingLow5 = out["low"].rolling(5).min().to_numpy(dtype=float)
    barPOC = (out["high"].to_numpy(dtype=float) + out["low"].to_numpy(dtype=float) + out["close"].to_numpy(dtype=float)) / 3.0
    barVAH = barPOC + 0.35 * bar_rng_arr
    barVAL = barPOC - 0.35 * bar_rng_arr

    nr7_a = isNR7.to_numpy(dtype=bool)
    id_a = isID.to_numpy(dtype=bool)
    b3_a = is3BT.to_numpy(dtype=bool)
    nr4_only = (isNR4 & (~isNR7)).to_numpy(dtype=bool)
    dbl_coil = (nr7_a & (id_a | b3_a)) | (id_a & b3_a)
    coil_pts = np.minimum(
        np.where(nr7_a, 28, 0)
        + np.where(id_a, 18, 0)
        + np.where(b3_a, 16, 0)
        + np.where(nr4_only, 14, 0)
        + np.where(dbl_coil, 10, 0)
        + np.where(barRangeATR <= 0.65, 8, np.where(barRangeATR <= 0.80, 4, 0)),
        45,
    )

    tp_a = out["tpMetric"].fillna(50.0).to_numpy(dtype=float)
    overlap_tp_pts = np.minimum(
        np.where(clump3ATR <= 1.65, 14, np.where(clump3ATR <= 2.10, 8, 0))
        + np.where(tp_a < 38.2, 11, np.where(tp_a < 45.0, 7, np.where(tp_a < 50.0, 3, 0))),
        25,
    )

    vol_r_a = out["volRatio"].fillna(1.0).to_numpy(dtype=float)
    h_arr_f = out["high"].to_numpy(dtype=float)
    l_arr_f = out["low"].to_numpy(dtype=float)
    near_sw5 = ((swingHigh5 - h_arr_f) <= 0.30 * atr_safe) | ((l_arr_f - swingLow5) <= 0.30 * atr_safe)
    struct_pts = np.minimum(
        np.where(volDryUp.to_numpy(dtype=bool), 7, np.where(vol_r_a <= 1.0, 4, 0))
        + np.where(np.isin(pbID, [2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8]), 8, 0)
        + np.where(near_sw5, 5, 0),
        20,
    )

    exh_any = (exhaustedBull | exhaustedBear).to_numpy(dtype=bool)
    is_c_a = isContract.to_numpy(dtype=bool)
    is_maru_a = isMaruBreak.to_numpy(dtype=bool)
    td_penalties = (
        np.where(pbID == -10, 55, 0)
        + np.where(np.isin(pbID, [7, -7]), 25, 0)
        + np.where(exh_any, 30, 0)
        + np.where((barRangeATR >= 1.25) & (~is_c_a), 15, 0)
        + np.where(is_maru_a, 50, 0)
    )
    trendDayScore = np.clip(10 + coil_pts + overlap_tp_pts + struct_pts - td_penalties, 5, 98)
    trendDayScore = np.where(pbID == -10, np.minimum(trendDayScore, 20), trendDayScore)
    trendDayScore = np.where(is_maru_a, np.minimum(trendDayScore, 25), trendDayScore)
    avg5RngPct = ((out["barRange"].rolling(5).mean() / np.maximum(out["close"], 1e-9)) * 100.0).fillna(2.0).to_numpy(dtype=float)
    isPinnedBuyout = (avg5RngPct < 0.65) if ((not is_futures) and (not is_intraday)) else np.zeros(n, dtype=bool)
    trendDayScore = np.where(isPinnedBuyout, np.minimum(trendDayScore, 15), trendDayScore).astype(int)

    # barsSinceSwing: bars since (holdCode == 2 and convTier == 3)
    bsSwing = np.zeros(n, dtype=int)
    last_sw = -999
    for i in range(n):
        if holdCode[i] == 2 and convTier[i] == 3:
            last_sw = i
        bsSwing[i] = i - last_sw if last_sw >= 0 else 0

    # Invariant 1: Strict Validated Target Geometry
    longT1Raw = np.where(out["sma5"] > out["high"] + out["atr14"] * 0.15, out["sma5"], np.maximum(prev2High, out["high"] + out["atr14"] * 0.75))
    longT1Val = np.maximum(longT1Raw, out["high"] + out["atr14"] * 0.50)
    longT2Raw = np.where(out["ema20"] > longT1Val + out["atr14"] * 0.25, out["ema20"], np.maximum(prev2High + out["atr14"] * 0.50, longT1Val + out["atr14"] * 0.75))
    longT2Val = np.maximum(longT2Raw, longT1Val + out["atr14"] * 0.50)

    shortT1Raw = np.where(out["sma5"] < out["low"] - out["atr14"] * 0.15, out["sma5"], np.minimum(prev2Low, out["low"] - out["atr14"] * 0.75))
    shortT1Val = np.minimum(shortT1Raw, out["low"] - out["atr14"] * 0.50)
    shortT2Raw = np.where(out["ema20"] < shortT1Val - out["atr14"] * 0.25, out["ema20"], np.minimum(prev2Low - out["atr14"] * 0.50, shortT1Val - out["atr14"] * 0.75))
    shortT2Val = np.minimum(shortT2Raw, shortT1Val - out["atr14"] * 0.50)

    entryPrice = np.where(pbID > 0, out["high"], np.where((pbID < 0) & (pbID != -10), out["low"], np.nan))
    stopPrice = np.where(pbID > 0, out["low"], np.where((pbID < 0) & (pbID != -10), out["high"], np.nan))
    target1 = np.where(pbID > 0, longT1Val, np.where((pbID < 0) & (pbID != -10), shortT1Val, np.nan))
    target2 = np.where(pbID > 0, longT2Val, np.where((pbID < 0) & (pbID != -10), shortT2Val, np.nan))

    # Build reasonTag vectorized strings
    reason_pairs = [
        (bullDiv310, "310_BUY_DIV"),
        (bearDiv310, "310_SELL_DIV"),
        (is3BT, "3BT"),
        (isID, "ID"),
        (isNR7, "NR7"),
        (isNR4 & (~isNR7), "NR4"),
        (isTPPoised & isContract, "TP<45"),
        (exhaustedBear, "EXHAUSTED_DN"),
        (exhaustedBull & (~exhaustedBear), "EXHAUSTED_UP"),
        (impulseBullKC | impulseBearKC, "IMPULSE_KC"),
        (trapBull3BT, "3BT_TRAP_BULL"),
        (trapBear3BT, "3BT_TRAP_BEAR"),
        (pinballBuy, "PINBALL_BUY"),
        (pinballSell, "PINBALL_SELL"),
        (sma5CrossBuy, "5SMA_BUY"),
        (sma5CrossSell, "5SMA_SELL"),
        (sma5BuyActive, "5SMA_LONG_ACT"),
        (sma5SellActive, "5SMA_SHORT_ACT"),
        (climax18Bull | climax18Bear, "CLIMAX18_REV"),
        (day7BullRun, "DAY7_BULL"),
        (day7BearRun, "DAY7_BEAR"),
        (pd.Series(pbID == -10, index=out.index), "Z_DAY_WRB"),
        (taylorBuy, "TAYLOR_BUY"),
        (taylorSell, "TAYLOR_SELL"),
        (taylorBuyRetry, "TAYLOR_RETRY_BUY"),
        (taylorSellRetry, "TAYLOR_RETRY_SELL"),
        (bullDiv5 & (~bullDiv310), "5FINGER_BULL"),
        (bearDiv5 & (~bearDiv310), "5FINGER_BEAR"),
        (lossOfMom, "LOSS_OF_MOM"),
        (volDryUp & (pd.Series(pbID != 0, index=out.index)), "VOL_DRYUP"),
        (volSurge & (pd.Series(pbID != 0, index=out.index)), "VOL_SURGE"),
    ]
    tags_arr: List[List[str]] = [[] for _ in range(n)]
    for cond_s, tag_lbl in reason_pairs:
        arr = cond_s.to_numpy(dtype=bool) if isinstance(cond_s, pd.Series) else np.asarray(cond_s, dtype=bool)
        for idx_t in np.where(arr)[0]:
            tags_arr[idx_t].append(tag_lbl)
    reason_tags = ["+".join(t) if t else "NONE" for t in tags_arr]

    # Batch attach derived columns cleanly via pd.concat (zero DataFrame fragmentation)
    extra = pd.DataFrame(
        {
            "iso_time": iso_time_str,
            "dateStr": bar_date_str,
            "tradeDate": trade_dates,
            "isIntraday": np.full(n, bool(is_intraday), dtype=bool),
            "isRTH": isRTH,
            "is1PMInflect": is1PMInflect,
            "primaryBull": primaryBull,
            "primaryBear": primaryBear,
            "lbrBull": lbrBull,
            "lbrBear": lbrBear,
            "stage2": stage2,
            "stage4": stage4,
            "sma50Up": sma50Up,
            "oscUp": oscUp,
            "oscDn": oscDn,
            "exhaustedBull": exhaustedBull,
            "exhaustedBear": exhaustedBear,
            "overStretchedUp": overStretchedUp,
            "overStretchedDn": overStretchedDn,
            "bsOscMin": bsOscMin,
            "bsOscMax": bsOscMax,
            "is3BT": is3BT,
            "isID": isID,
            "isNR4": isNR4,
            "isNR7": isNR7,
            "isContract": isContract,
            "contractScore": contractScore,
            "brokeLowAndBounced": brokeLowAndBounced,
            "brokeHighAndRejected": brokeHighAndRejected,
            "kcUpper": kcUpper,
            "kcLower": kcLower,
            "prev2High": prev2High,
            "prev2Low": prev2Low,
            "impulseBullKC": impulseBullKC,
            "impulseBearKC": impulseBearKC,
            "climaxHigh": climaxHigh,
            "climaxLow": climaxLow,
            "pinballBuy": pinballBuy,
            "pinballSell": pinballSell,
            "taylorBuy": taylorBuy,
            "taylorSell": taylorSell,
            "taylorBuyRetry": taylorBuyRetry,
            "taylorSellRetry": taylorSellRetry,
            "sma5CrossBuy": sma5CrossBuy,
            "sma5CrossSell": sma5CrossSell,
            "sma5BuyActive": sma5BuyActive,
            "sma5SellActive": sma5SellActive,
            "day7BullRun": day7BullRun,
            "day7BearRun": day7BearRun,
            "bullDiv310": bullDiv310,
            "bearDiv310": bearDiv310,
            "bullDiv5": bullDiv5,
            "bearDiv5": bearDiv5,
            "bullHook": bullHook,
            "bearHook": bearHook,
            "lossOfMom": lossOfMom,
            "volDryUp": volDryUp,
            "volSurge": volSurge,
            "dPrevHigh": dPrevHigh,
            "dPrevLow": dPrevLow,
            "dPrevMid": dPrevMid,
            "dPrimaryBull": dPrimaryBull,
            "dPrimaryBear": dPrimaryBear,
            "dStage2": dStage2,
            "dStage4": dStage4,
            "h4Bull": h4Bull,
            "h4Bear": h4Bear,
            "vixStatus": vixStatus,
            "sessVWAP": sessVWAP,
            "rvol30m": rvol30m,
            "rthOpen": rthOpen,
            "ibHigh": ibHigh,
            "ibLow": ibLow,
            "openCrossCount": openCrossCount,
            "openingType": openingType,
            "vwapReclaimLong": vwapReclaimLong,
            "protectedInside": protectedInside,
            "vwapRejectShort": vwapRejectShort,
            "protectedShortIn": protectedShortIn,
            "zDayReclaimLong": zDayReclaimLong,
            "hasMTFConflict": hasMTFConflict,
            "momExtremeAgainst": momExtremeAgainst,
            "holdCode": holdCode,
            "nextRegimeCode": nextRegimeCode,
            "barsSinceSwing": bsSwing,
            "pbID": pbID,
            "convTier": convTier,
            "preCloseAction": preCloseAction,
            "trendDayScore": trendDayScore,
            "isPinnedBuyout": isPinnedBuyout,
            "avg5RngPct": avg5RngPct,
            "clump3ATR": clump3ATR,
            "barRangeATR": barRangeATR,
            "barPOC": barPOC,
            "barVAH": barVAH,
            "barVAL": barVAL,
            "swingHigh5": swingHigh5,
            "swingLow5": swingLow5,
            "longT1Val": longT1Val,
            "longT2Val": longT2Val,
            "shortT1Val": shortT1Val,
            "shortT2Val": shortT2Val,
            "entryPrice": entryPrice,
            "stopPrice": stopPrice,
            "target1": target1,
            "target2": target2,
            "reasonTag": reason_tags,
        },
        index=out.index,
    )
    out = pd.concat([out, extra], axis=1)
    return out


def _extract_trade_dates_for_slicing(
    df: pd.DataFrame,
    is_intraday: Optional[bool] = None,
    is_futures: bool = False,
) -> np.ndarray:
    """Extracts NY session trade-date strings ('YYYY-MM-DD') aligned with run_lbr_engine()."""
    if df is None or len(df) == 0:
        return np.array([], dtype=object)
    if "time" in df.columns:
        time_s = df["time"]
    elif "datetime" in df.columns:
        time_s = df["datetime"]
    elif "date" in df.columns:
        time_s = df["date"]
    else:
        time_s = pd.Series(df.index)
    idx_ny, is_epoch_src = _extract_ny_timestamps(time_s)
    intra = _infer_is_intraday(idx_ny) if is_intraday is None else bool(is_intraday)
    if intra and is_futures:
        return (idx_ny + pd.Timedelta(hours=6)).strftime("%Y-%m-%d").to_numpy()
    if (not intra) and is_epoch_src:
        dt_utc = pd.to_datetime(pd.to_numeric(time_s, errors="coerce").astype(float) + 25200.0, unit="s", utc=True)
        return dt_utc.dt.strftime("%Y-%m-%d").to_numpy()
    return idx_ny.strftime("%Y-%m-%d").to_numpy()


def _slice_df_as_of_date(
    df: pd.DataFrame,
    as_of_date: Optional[str],
    is_intraday: Optional[bool] = None,
    is_futures: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Point-in-time slice up to `as_of_date` (`<= YYYY-MM-DD`), returning `(df_sliced, next_daily_bar)`."""
    if df is None or len(df) == 0 or not as_of_date:
        return df, None
    target = str(as_of_date).strip()[:10]
    if len(target) != 10:
        return df, None
    td_arr = _extract_trade_dates_for_slicing(df, is_intraday=is_intraday, is_futures=is_futures)
    mask = td_arr <= target
    if not np.any(mask):
        return df.iloc[0:0].copy(), None
    df_sliced = df.iloc[mask].copy()
    after_idx = np.where(td_arr > target)[0]
    next_bar = None
    if len(after_idx) > 0:
        norm_next = _normalize_ohlcv_df(df.iloc[[int(after_idx[0])]])
        if len(norm_next) > 0:
            s_row = norm_next.iloc[0].copy()
            s_row["tradeDate"] = str(td_arr[int(after_idx[0])])
            next_bar = s_row
    return df_sliced, next_bar


def _extract_first_30m_session_metrics(
    m30_df: Optional[pd.DataFrame],
    target_trade_date: str,
    prev_trade_date: Optional[str] = None,
) -> Optional[Dict[str, float]]:
    """Extracts the first RTH 30-minute bar (9:30-10:00 AM ET) on `target_trade_date` and 20-day trailing 30m RVOL."""
    if m30_df is None or len(m30_df) == 0 or not target_trade_date:
        return None
    norm = _normalize_ohlcv_df(m30_df)
    idx_ny, _ = _extract_ny_timestamps(norm["time"])
    ny_mins = (idx_ny.hour * 60 + idx_ny.minute).to_numpy()
    td_ny = idx_ny.strftime("%Y-%m-%d").to_numpy()

    # Strictly 9:30-09:59 AM ET opening 30m bar(s) so 10:00 AM bar is never mixed in
    first30_mask = (ny_mins >= (9 * 60 + 30)) & (ny_mins < (10 * 60))
    t_idx = np.where((td_ny == target_trade_date) & first30_mask)[0]
    if len(t_idx) == 0:
        return None

    sub = norm.iloc[t_idx]
    o30 = float(sub["open"].iloc[0])
    h30 = float(sub["high"].max())
    l30 = float(sub["low"].min())
    c30 = float(sub["close"].iloc[-1])
    v30 = float(sub["volume"].fillna(0.0).sum()) if "volume" in sub.columns else 0.0

    # Trailing 20-session mean 9:30-10:00 AM ET volume strictly prior to target_trade_date
    rvol_20d = np.nan
    rvol_prev1 = np.nan
    if v30 > 0 and "volume" in norm.columns:
        prior_mask = first30_mask & (td_ny < target_trade_date)
        p_idx_all = np.where(prior_mask)[0]
        if len(p_idx_all) > 0:
            p_sub = pd.DataFrame({
                "td": td_ny[p_idx_all],
                "vol": norm["volume"].iloc[p_idx_all].fillna(0.0).to_numpy(dtype=float),
            })
            vol_by_dt = p_sub.groupby("td", sort=True)["vol"].sum()
            vol_pos = vol_by_dt[vol_by_dt > 0]
            if len(vol_pos) > 0:
                avg20 = float(vol_pos.tail(20).mean())
                if avg20 > 0:
                    rvol_20d = v30 / avg20
                if prev_trade_date and prev_trade_date in vol_pos.index:
                    pv1 = float(vol_pos.loc[prev_trade_date])
                else:
                    pv1 = float(vol_pos.iloc[-1])
                if pv1 > 0:
                    rvol_prev1 = v30 / pv1

    return {
        "open": o30,
        "high": h30,
        "low": l30,
        "close": c30,
        "volume": v30,
        "rvol30m": float(rvol_20d) if not np.isnan(rvol_20d) else 1.0,
        "rvol30m_prev1": float(rvol_prev1) if not np.isnan(rvol_prev1) else 1.0,
    }


def _classify_actual_next_30m(
    next_day_30m_bars: Optional[pd.DataFrame],
    n_date: str,
    cur_td: str,
    h_val: float,
    l_val: float,
    vah_val: float,
    val_val: float,
    mt: float,
    sw5_hi: Optional[float] = None,
    sw5_lo: Optional[float] = None,
    next_daily_open: Optional[float] = None,
    is_futures: bool = False,
) -> Optional[Tuple[str, str]]:
    """Classifies actual 9:30-10:00 AM ET 30m bar on `n_date` into Drive / Test&Reject / OpenAuction."""
    if next_day_30m_bars is None or not n_date:
        return None
    m30_info = _extract_first_30m_session_metrics(next_day_30m_bars, n_date, prev_trade_date=cur_td)
    if m30_info is None:
        return None
    o30, h30, l30, c30, rv30 = (
        m30_info["open"],
        m30_info["high"],
        m30_info["low"],
        m30_info["close"],
        m30_info["rvol30m"],
    )
    if (not is_futures) and next_daily_open is not None and next_daily_open > 0 and o30 > 0:
        scale = next_daily_open / o30
        if 0.75 <= scale <= 1.25 and abs(o30 - next_daily_open) / next_daily_open > 0.004:
            o30, h30, l30, c30 = o30 * scale, h30 * scale, l30 * scale, c30 * scale

    r30 = max(h30 - l30, 1e-9)
    cp30 = (c30 - l30) / r30
    op30 = (o30 - l30) / r30
    body30 = abs(c30 - o30) / r30
    broke_5d_hi = (sw5_hi is not None) and (c30 > sw5_hi)
    broke_5d_lo = (sw5_lo is not None) and (c30 < sw5_lo)

    is_bull_drive = (c30 > o30) and (cp30 >= 0.72) and (c30 > h_val or o30 > vah_val) and (
        op30 <= 0.30 or body30 >= 0.55 or broke_5d_hi or c30 > h_val
    )
    is_bear_drive = (c30 < o30) and (cp30 <= 0.28) and (c30 < l_val or o30 < val_val) and (
        op30 >= 0.70 or body30 >= 0.55 or broke_5d_lo or c30 < l_val
    )
    if is_bull_drive and (rv30 >= 0.75 or body30 >= 0.65 or broke_5d_hi or c30 > h_val):
        status = "✅ 30m BULL DRIVE"
    elif is_bear_drive and (rv30 >= 0.75 or body30 >= 0.65 or broke_5d_lo or c30 < l_val):
        status = "✅ 30m BEAR DRIVE"
    elif (l30 < l_val and c30 > l_val and c30 > o30) or (h30 > h_val and c30 < h_val and c30 < o30):
        status = "🔄 30m TEST & REJECT"
    elif rv30 < 0.75 or ((l_val <= c30 <= vah_val) and body30 < 0.40):
        status = "❌ 30m OPEN AUCTION"
    else:
        status = "⚪ 30m ROTATION"
    box_note = " · 5D Box Break!" if (broke_5d_hi or broke_5d_lo) else ""
    details = (
        f"Actual 9:30–10:00 ET Bar: O={_fmt_price(o30, mt)} H={_fmt_price(h30, mt)} "
        f"L={_fmt_price(l30, mt)} C={_fmt_price(c30, mt)} "
        f"(Open {round(op30*100)}% -> Close {round(cp30*100)}%, Body {round(body30*100)}%, 20D 30m RVOL {rv30:.2f}x{box_note})"
    )
    return status, details


def _build_trend_day_and_30m_open_payload(
    row: pd.Series,
    mt: float,
    symbol: str,
    tf: str,
    next_daily_bar: Optional[pd.Series] = None,
    next_day_30m_bars: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Builds Trend-Day likelihood score/factors, First-30m Open Plan, and optional T+1 verification."""
    pb_id = int(row["pbID"])
    h_val = float(row["high"])
    l_val = float(row["low"])
    c_val = float(row["close"])
    rng_val = max(h_val - l_val, 1e-9)
    atr_val = float(row["atr14"]) if ("atr14" in row.index and not pd.isna(row["atr14"]) and float(row["atr14"]) > 0) else rng_val

    poc_val = float(row["barPOC"]) if ("barPOC" in row.index and not pd.isna(row["barPOC"])) else (h_val + l_val + c_val) / 3.0
    vah_val = float(row["barVAH"]) if ("barVAH" in row.index and not pd.isna(row["barVAH"])) else poc_val + 0.35 * rng_val
    val_val = float(row["barVAL"]) if ("barVAL" in row.index and not pd.isna(row["barVAL"])) else poc_val - 0.35 * rng_val
    sw5_hi = float(row["swingHigh5"]) if ("swingHigh5" in row.index and not pd.isna(row["swingHigh5"])) else h_val
    sw5_lo = float(row["swingLow5"]) if ("swingLow5" in row.index and not pd.isna(row["swingLow5"])) else l_val

    td_score = int(row["trendDayScore"]) if ("trendDayScore" in row.index and not pd.isna(row["trendDayScore"])) else 25
    clump3_atr = float(row["clump3ATR"]) if ("clump3ATR" in row.index and not pd.isna(row["clump3ATR"])) else 2.0
    tp_val = float(row["tpMetric"]) if ("tpMetric" in row.index and not pd.isna(row["tpMetric"])) else 50.0
    vol_r = float(row["volRatio"]) if ("volRatio" in row.index and not pd.isna(row["volRatio"])) else 1.0
    rng_atr = float(row["barRangeATR"]) if ("barRangeATR" in row.index and not pd.isna(row["barRangeATR"])) else (rng_val / max(atr_val, 1e-9))

    is_pinned = bool(row.get("isPinnedBuyout", False))
    if is_pinned:
        td_tier = "⛔ PINNED FLATLINE (Do Not Trade)"
    elif pb_id == -10:
        td_tier = "❄️ Z-DAY (Range Next)"
    elif td_score >= 75:
        td_tier = "🔥 A+ PRIME"
    elif td_score >= 60:
        td_tier = "⚡ HIGH"
    elif td_score >= 45:
        td_tier = "◐ MODERATE"
    else:
        td_tier = "❄️ LOW"

    sma50_val = float(row["sma50"]) if ("sma50" in row.index and not pd.isna(row["sma50"])) else c_val
    sma20_val = float(row["sma20"]) if ("sma20" in row.index and not pd.isna(row["sma20"])) else c_val
    ema20_val = float(row["ema20"]) if ("ema20" in row.index and not pd.isna(row["ema20"])) else c_val
    is_macro_bull = (c_val > sma50_val) and (sma20_val > sma50_val)
    is_macro_bear = (c_val < sma50_val) and (sma20_val < sma50_val)

    if is_macro_bull and c_val < ema20_val:
        td_bias = "BOTH"
    elif is_macro_bear and c_val > ema20_val:
        td_bias = "BOTH"
    elif pb_id > 0:
        td_bias = "BULL"
    elif pb_id < 0 and pb_id != -10:
        td_bias = "BEAR"
    elif bool(row.get("primaryBull", False)) and not bool(row.get("primaryBear", False)):
        td_bias = "BULL"
    elif bool(row.get("primaryBear", False)) and not bool(row.get("primaryBull", False)):
        td_bias = "BEAR"
    else:
        td_bias = "BOTH"

    factors: List[str] = []
    if bool(row.get("isMaruBreak", False)):
        factors.append("⛔ Marubozu Expansion (Spent Breakout)")
    if bool(row.get("isNR7", False)):
        factors.append("NR7")
    elif bool(row.get("isNR4", False)):
        factors.append("NR4")
    if bool(row.get("isID", False)):
        factors.append("Inside Day")
    if bool(row.get("is3BT", False)):
        factors.append("3-Bar Triangle")
    if clump3_atr <= 1.65:
        factors.append(f"3D Value Clump ({clump3_atr:.1f} ATR)")
    elif clump3_atr <= 2.10:
        factors.append(f"3D Overlap ({clump3_atr:.1f} ATR)")
    if tp_val < 38.2:
        factors.append(f"TP={tp_val:.0f} (<38.2 Poised)")
    elif tp_val < 45.0:
        factors.append(f"TP={tp_val:.0f} (<45 Poised)")
    if rng_atr <= 0.65:
        factors.append(f"Tight Bar ({rng_atr:.2f} ATR)")
    if bool(row.get("volDryUp", False)):
        factors.append(f"Vol Dry-Up ({vol_r:.2f}x)")
    if (sw5_hi - h_val) <= 0.30 * atr_val:
        factors.append("At 5D Swing High")
    if (l_val - sw5_lo) <= 0.30 * atr_val:
        factors.append("At 5D Swing Low")
    if pb_id == -10:
        factors.append("⛔ Z-Day Climax (89% Contraction Next)")
    elif pb_id in (7, -7):
        factors.append("⚠️ Purple Impulse (Needs 3-Bar Flag)")
    if bool(row.get("exhaustedBull", False)) or bool(row.get("exhaustedBear", False)):
        factors.append("⚠️ Stretched / Exhausted Run")
    if bool(row.get("isPinnedBuyout", False)):
        factors.append("⛔ Pinned / Arb Range (<0.65%)")
    if not factors:
        factors.append("Normal Rotational Range")

    h_str = _fmt_price(h_val, mt)
    l_str = _fmt_price(l_val, mt)
    poc_str = _fmt_price(poc_val, mt)
    vah_str = _fmt_price(vah_val, mt)
    val_str = _fmt_price(val_val, mt)
    sw5_hi_str = _fmt_price(sw5_hi, mt)
    sw5_lo_str = _fmt_price(sw5_lo, mt)
    e20_str = _fmt_price(float(row["ema20"]), mt) if ("ema20" in row.index and not pd.isna(row["ema20"])) else poc_str

    bull_checks = [
        f"Open-Drive Marubozu (9:30–10:00 ET): Open in Bottom 20% of 30m bar, Close in Top 20% (Body >= 65%), holding > Session VWAP with zero open crosses -> 80.8% odds 30m Low holds all day.",
        f"OR Vacuum / Test-Drive Breakout: Break > Prev High ({h_str}) & > 5-Day Coiled Box ({sw5_hi_str}) closing Top 28% (> VWAP) with 9:45–10:00 ET acceleration (valid even at 0.50x–0.85x RVOL after Vol Dry-Up!).",
        f"30m RVOL Sweet Spot: 1.0x–1.75x 20D avg gives peak post-10AM follow-through (54% win); avoid > 2.5x gap-climax spikes.",
    ]
    bear_checks = [
        f"Open-Drive Marubozu (9:30–10:00 ET): Open in Top 20% of 30m bar, Close in Bottom 20% (Body >= 65%), holding < Session VWAP with zero open crosses -> 80.8% odds 30m High holds all day.",
        f"OR Vacuum / Test-Drive Breakdown: Break < Prev Low ({l_str}) & < 5-Day Coiled Box ({sw5_lo_str}) closing Bottom 28% (< VWAP) with 9:45–10:00 ET acceleration (valid even at 0.50x–0.85x RVOL after Vol Dry-Up!).",
        f"30m RVOL Sweet Spot: 1.0x–1.75x 20D avg confirms institutional selling; stand aside if Test & Reject snaps back > POC ({poc_str}).",
    ]
    avoid_rule = (
        f"Stand down at 10:00 AM ET if price stays trapped inside [{l_str}–{h_str}] with a choppy 30m Body < 40% (12.9% Trend-Day odds) OR fails to reclaim/hold Session VWAP."
    )
    summary_short = f"Drive >{h_str} (5D {sw5_hi_str}) | Bear <{l_str} (5D {sw5_lo_str}) | 30m Body≥65% + RVOL 1.0–1.75x"
    if is_pinned:
        pinned_note = f"⛔ Stock is trading in a flat <0.65% range (5D avg {float(row.get('avg5RngPct', 0.0)):.2f}%, likely M&A buyout agreement) — do not trade."
        bull_checks = [pinned_note] + bull_checks
        bear_checks = [pinned_note] + bear_checks
        summary_short = f"⛔ Pinned Flatline (<0.65% 5D range — likely M&A buyout) — Excluded"

    open_30m_plan = {
        "prevHigh": round(h_val, 4 if mt < 0.05 else 2),
        "prevLow": round(l_val, 4 if mt < 0.05 else 2),
        "prevPOC": round(poc_val, 4 if mt < 0.05 else 2),
        "prevVAH": round(vah_val, 4 if mt < 0.05 else 2),
        "prevVAL": round(val_val, 4 if mt < 0.05 else 2),
        "swingHigh5": round(sw5_hi, 4 if mt < 0.05 else 2),
        "swingLow5": round(sw5_lo, 4 if mt < 0.05 else 2),
        "prevHighStr": h_str,
        "prevLowStr": l_str,
        "prevPOCStr": poc_str,
        "prevVAHStr": vah_str,
        "prevVALStr": val_str,
        "swingHigh5Str": sw5_hi_str,
        "swingLow5Str": sw5_lo_str,
        "ema20Str": e20_str,
        "bullTriggerPrice": round(h_val, 4 if mt < 0.05 else 2),
        "bearTriggerPrice": round(l_val, 4 if mt < 0.05 else 2),
        "bullChecklist": bull_checks,
        "bearChecklist": bear_checks,
        "avoidRule": avoid_rule,
        "summaryShort": summary_short,
    }

    next_outcome: Optional[Dict[str, Any]] = None
    next30m_status: Optional[str] = None
    next_day_type: Optional[str] = None
    next_ret_pct: Optional[float] = None
    next_exp_ratio: Optional[float] = None

    if next_daily_bar is not None and not pd.isna(next_daily_bar.get("close", np.nan)):
        no = float(next_daily_bar["open"])
        nh = float(next_daily_bar["high"])
        nl = float(next_daily_bar["low"])
        nc = float(next_daily_bar["close"])
        nh = max(nh, no, nc)
        nl = min(nl, no, nc)
        nrng = max(nh - nl, 1e-9)
        n_cpos = (nc - nl) / nrng
        n_opos = (no - nl) / nrng
        n_body = abs(nc - no) / nrng
        n_exp = nrng / rng_val
        n_atr_exp = nrng / max(atr_val, 1e-9)
        n_ret = ((nc - c_val) / max(c_val, 1e-9)) * 100.0
        n_date = str(next_daily_bar.get("tradeDate") or next_daily_bar.get("dateStr") or "")[:10]

        is_bull_td = (nc > no) and (n_cpos >= 0.70) and (n_body >= 0.50) and (nc > h_val or nc > vah_val) and (n_exp >= 1.15 or n_atr_exp >= 1.05)
        is_bear_td = (nc < no) and (n_cpos <= 0.30) and (n_body >= 0.50) and (nc < l_val or nc < val_val) and (n_exp >= 1.15 or n_atr_exp >= 1.05)

        if is_bull_td:
            next_day_type = "✅ BULL TREND DAY"
            nd_tone = "pos"
        elif is_bear_td:
            next_day_type = "✅ BEAR TREND DAY"
            nd_tone = "neg"
        elif nc > h_val and nc > no:
            next_day_type = "↗ BULL BREAKOUT"
            nd_tone = "info"
        elif nc < l_val and nc < no:
            next_day_type = "↘ BEAR BREAKDOWN"
            nd_tone = "warn"
        else:
            next_day_type = "⚪ RANGE / ROTATIONAL"
            nd_tone = "muted"

        has_actual_30m = False
        next30m_details = ""
        cur_td = str(row.get("tradeDate") or row.get("dateStr") or "")[:10]
        res_30m = _classify_actual_next_30m(
            next_day_30m_bars,
            n_date,
            cur_td,
            h_val,
            l_val,
            vah_val,
            val_val,
            mt,
            sw5_hi=sw5_hi,
            sw5_lo=sw5_lo,
            next_daily_open=no,
            is_futures=_is_futures_symbol(symbol) if symbol else False,
        )
        if res_30m is not None:
            has_actual_30m = True
            next30m_status, next30m_details = res_30m

        if not has_actual_30m:
            if no > vah_val and nc > no and n_cpos >= 0.70:
                next30m_status = "✅ Gap > VAH Bull Drive"
            elif no < val_val and nc < no and n_cpos <= 0.30:
                next30m_status = "✅ Gap < VAL Bear Drive"
            elif n_opos <= 0.30 and n_cpos >= 0.70 and nc > h_val:
                next30m_status = "✅ Open Low -> Trend Up"
            elif n_opos >= 0.70 and n_cpos <= 0.30 and nc < l_val:
                next30m_status = "✅ Open High -> Trend Dn"
            elif (nl < l_val and nc > h_val) or (nh > h_val and nc < l_val):
                next30m_status = "🔄 Test & Reversal"
            else:
                next30m_status = "⚪ Rotational Open"
            next30m_details = f"Inferred from {n_date} Open ({round(n_opos*100)}% of day rng) -> Close ({round(n_cpos*100)}%)"

        next_ret_pct = round(n_ret, 2)
        next_exp_ratio = round(n_exp, 2)
        next_outcome = {
            "nextDateStr": n_date,
            "nextOpen": round(no, 4 if mt < 0.05 else 2),
            "nextReturnPct": next_ret_pct,
            "nextRangeExpRatio": next_exp_ratio,
            "nextRangeATRRatio": round(n_atr_exp, 2),
            "nextOpenPosPct": round(n_opos * 100.0, 1),
            "nextClosePosPct": round(n_cpos * 100.0, 1),
            "nextDayType": next_day_type,
            "nextDayTone": nd_tone,
            "next30mStatus": next30m_status,
            "next30mDetails": next30m_details,
            "hasActual30mBar": has_actual_30m,
        }

    return {
        "trendDayScore": td_score,
        "trendDayTier": td_tier,
        "trendDayBias": td_bias,
        "trendDayFactors": factors,
        "isPinnedBuyout": is_pinned,
        "clump3ATR": round(clump3_atr, 2),
        "barRangeATR": round(rng_atr, 2),
        "open30mSummary": summary_short,
        "open30mPlan": open_30m_plan,
        "nextDayOutcome": next_outcome,
        "nextDay30mStatus": next30m_status,
        "nextDayType": next_day_type,
        "nextReturnPct": next_ret_pct,
        "nextRangeExpRatio": next_exp_ratio,
    }


# ============================================================================
# 3. 9-ROW LBR v8.2 PLAYBOOK DASHBOARD & ACTION PLAN GENERATOR
# ============================================================================
def build_playbook_dashboard(
    df_out: pd.DataFrame,
    idx: int = -1,
    symbol: str = "",
    tf: str = "1D",
    use_prior_bar: bool = False,
    mintick: Optional[float] = None,
    next_daily_bar: Optional[pd.Series] = None,
    next_day_30m_bars: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Builds the exact 9-Row LBR Predictor v8.2 Dashboard & Playbook Guidance payload."""
    if df_out is None or df_out.empty:
        return {}
    n = len(df_out)
    pos = n + idx if idx < 0 else idx
    if use_prior_bar and idx == -1 and n >= 2:
        pos = n - 2
    pos = max(0, min(n - 1, pos))
    row = df_out.iloc[pos]

    mt = mintick if mintick is not None else _infer_mintick(df_out["close"].to_numpy(), symbol=symbol)
    pb_id = int(row["pbID"])
    abs_pb = abs(pb_id)
    conv_tier = int(row["convTier"])
    stage_code = int(row["stageCode"])
    is_intra = bool(row.get("isIntraday", False))

    unit_sing = "Bar" if is_intra else "Day"
    unit_plur = "Bars" if is_intra else "Days"
    swing_lbl = "2-3 BAR SWING" if is_intra else "2-3D SWING"

    h_str = _fmt_price(float(row["high"]), mt)
    l_str = _fmt_price(float(row["low"]), mt)
    m_str = _fmt_price((float(row["high"]) + float(row["low"])) / 2.0, mt)
    s5_str = _fmt_price(float(row["sma5"]), mt) if not np.isnan(row["sma5"]) else "--"
    e20_str = _fmt_price(float(row["ema20"]), mt) if not np.isnan(row["ema20"]) else "--"
    lt1_str = _fmt_price(float(row["longT1Val"]), mt) if not np.isnan(row["longT1Val"]) else "--"
    lt2_str = _fmt_price(float(row["longT2Val"]), mt) if not np.isnan(row["longT2Val"]) else "--"
    st1_str = _fmt_price(float(row["shortT1Val"]), mt) if not np.isnan(row["shortT1Val"]) else "--"
    st2_str = _fmt_price(float(row["shortT2Val"]), mt) if not np.isnan(row["shortT2Val"]) else "--"

    has_mtf_conf = bool(row["hasMTFConflict"])
    mom_against = bool(row["momExtremeAgainst"])
    hold_code = int(row["holdCode"])
    d_stg2 = bool(row["dStage2"])
    d_stg4 = bool(row["dStage4"])
    d_pbull = bool(row["dPrimaryBull"])
    d_pbear = bool(row["dPrimaryBear"])
    h4_bull = bool(row["h4Bull"])
    h4_bear = bool(row["h4Bear"])
    prim_bull = bool(row["primaryBull"])
    prim_bear = bool(row["primaryBear"])
    stg2 = bool(row["stage2"])
    stg4 = bool(row["stage4"])
    lbr_bull = bool(row["lbrBull"])
    lbr_bear = bool(row["lbrBear"])
    sma50_dn = not bool(row["sma50Up"]) if not np.isnan(row["sma50"]) else False

    tp_metric = float(row["tpMetric"]) if not np.isnan(row["tpMetric"]) else 50.0
    dist50 = float(row["dist50ATR"]) if not np.isnan(row["dist50ATR"]) else 0.0
    close_pos = float(row["closePos"])
    is_tp_poised = tp_metric < 45.0
    exh_bull = bool(row["exhaustedBull"])
    exh_bear = bool(row["exhaustedBear"])
    is_stretched = exh_bull or exh_bear
    bs_swing = int(row["barsSinceSwing"])

    # Header & Conviction strings
    date_str = str(row["dateStr"])
    conv_str = (
        "⛔ PINNED / ACQUISITION FLATLINE"
        if bool(row.get("isPinnedBuyout", False))
        else "⚠️ Z-DAY (Scalp Only)"
        if pb_id == -10
        else "★★★ HIGH"
        if conv_tier == 3
        else ("★★☆ MED (Counter-1D!)" if has_mtf_conf else "★★☆ MED")
        if conv_tier == 2
        else (f"⛔ SKIP (Stretched {dist50:+.1f} ATR)" if is_stretched else "★☆☆ LOW (Wait)")
    )

    # Row 1: Hold & TimeStop
    if abs_pb == 8:
        hold_str = f"SWING TO 20-EMA ({e20_str} Magnet)"
    elif has_mtf_conf:
        hold_str = f"SCALP ONLY (Against 1D {'Stage 4 Bear!' if d_stg4 else 'Stage 2 Bull!'})"
    elif hold_code == 2:
        hold_str = f"{swing_lbl} (if Top/Bot 25% Close)"
    elif mom_against:
        hold_str = "SCALP ONLY (Recent 2-ROC Extreme!)"
    elif pb_id == -10:
        hold_str = "Z-BAR SCALP ONLY (Post-Climax)"
    elif abs_pb == 1:
        hold_str = "SCALE OUT PUSH / QUICK TRADE"
    else:
        hold_str = "NO ACTIVE TRADE (Wait / Cash)"

    if pb_id == 0:
        time_stop_str = "Status: Sidelines / Waiting for Next Setup"
    elif bs_swing == 0:
        time_stop_str = f"Fresh Setup (Max 7-{unit_sing} Time Stop)"
    else:
        time_stop_str = f"Bar {bs_swing} of 7 Since Last ★★★ Signal"

    # Row 2: Trend, TP & Vol
    trend_short = (
        "Stage 2 Bull (10>20>50)"
        if stg2
        else "Stage 4 Bear (10<20<50)"
        if stg4
        else "Stage 3/4 Bear (<20EMA & 3/10 Dn)"
        if lbr_bear
        else "Stage 1/2 Bull (>20EMA & 3/10 Up)"
        if lbr_bull
        else "Stage 1/3 (50-SMA Dn)"
        if sma50_dn
        else "Stage 1/3 (50-SMA Up)"
    )
    tp_state_str = (
        " (<45 Poised ✅)"
        if is_tp_poised
        else f" (Stretched {dist50:+.1f} ATR ⛔)"
        if is_stretched
        else f" ({dist50:+.1f} ATR ✅)"
    )
    roc2_str = _fmt_price(float(row["roc2"]), mt) if not np.isnan(row["roc2"]) else "0"
    osc_readout = f" | 2-ROC: {roc2_str} | 3/10 Slow: {'Up' if row['oscUp'] else 'Dn'}"
    mom_leg_str = (
        " | ⚪ Mom Decel"
        if row["lossOfMom"]
        else (" | 🟣 Mom Impulse" if (row["impulseBullKC"] or row["impulseBearKC"]) else "")
    )
    vol_lbl_name = "30m RVOL" if (is_intra and row["isRTH"]) else "20-Bar Vol"
    rvol_val = float(row["rvol30m"]) if not np.isnan(row["rvol30m"]) else 1.0
    vol_state = "SURGE" if row["volSurge"] else ("DRY" if row["volDryUp"] else "NORM")
    has_vol = "volume" in row.index and not np.isnan(row["volume"]) and float(row["volume"]) > 0
    vol_str = f"{rvol_val:.2f}x ({vol_state})" if has_vol else "N/A"

    # Row 3: MTF & VIX
    d1_stg_txt = (
        "1D: Stage 2 Bull"
        if d_stg2
        else "1D: Stage 4 Bear"
        if d_stg4
        else "1D: Bull (3/10 Up)"
        if d_pbull
        else "1D: Bear (3/10 Dn)"
        if d_pbear
        else "1D: Stage 1/3 Chop"
    )
    h4_stg_txt = "4H: Bull" if h4_bull else ("4H: Bear" if h4_bear else "4H: Chop")
    vix_status = str(row.get("vixStatus", "") or "")
    if pb_id == 8:
        mtf_align = f"🟢 LBR 3/10 BUY DIVERGENCE (-> Target 20-EMA {e20_str})"
    elif pb_id == -8:
        mtf_align = f"🔴 LBR 3/10 SELL DIVERGENCE (-> Target 20-EMA {e20_str})"
    elif d_pbull and h4_bull and prim_bull:
        mtf_align = "✅ FULL MTF BULL ALIGNMENT"
    elif d_pbear and h4_bear and prim_bear:
        mtf_align = "✅ FULL MTF BEAR ALIGNMENT"
    else:
        mtf_align = "⚠️ MTF PULLBACK / COUNTER-WAVE"

    # Row 4: Next Vol & Path
    next_reg_c = int(row["nextRegimeCode"])
    next_reg_str = "IMPULSE_CONT" if abs_pb == 7 else ("TREND_DAY" if next_reg_c == 1 else ("Z_DAY (RANGE)" if next_reg_c == -1 else "SWING_ROTATION"))
    vol_short_str = (
        "82% Exp (~1.5x)"
        if row["isNR7"]
        else "76% Exp (~1.4x)"
        if (row["isID"] or row["isNR4"])
        else "76% Trap Follow"
        if abs_pb == 6
        else "Purple KC+Osc Surge"
        if abs_pb == 7
        else "67% Exp (79% 1-Way)"
        if row["is3BT"]
        else "89% Contr (~0.6x)"
        if pb_id == -10
        else f"40% Exp (TP={tp_metric:.0f})"
    )

    # Next Dir, Timing Rule, Action Plan matching lbr8.2.txt lines 460-528
    next_dir_str = ""
    short_dir_lbl = ""
    timing_row = ""
    short_plan = ""

    if pb_id in (9, -9):
        is_b = pb_id == 9
        next_dir_str = "18-BAR CLIMAX REV (Long)" if is_b else "18-BAR CLIMAX REV (Short)"
        short_dir_lbl = "18-Bar Climax Rev"
        timing_row = f"Trigger Horizon: Next 1–2 {unit_plur}"
        short_plan = (
            f"1. Setup: 18+ bar extreme run just crossed 5-SMA ({s5_str}).\n"
            f"2. Entry: {'Buy > ' + h_str + ' (Stop < ' + l_str + ').' if is_b else 'Short < ' + l_str + ' (Stop > ' + h_str + ').'}\n"
            f"3. Targets: T1 = {lt1_str if is_b else st1_str} | T2 = {lt2_str if is_b else st2_str}."
        )
    elif pb_id in (8, -8):
        is_b = pb_id == 8
        next_dir_str = f"3/10 BUY DIV -> 20-EMA ({e20_str})" if is_b else f"3/10 SELL DIV -> 20-EMA ({e20_str})"
        short_dir_lbl = "3/10 Buy Div (->20EMA)" if is_b else "3/10 Sell Div (->20EMA)"
        timing_row = f"LBR 3/10 Divergence: 92% Hit 5-SMA ({s5_str}) | 58% Hit 20-EMA ({e20_str})"
        short_plan = (
            f"1. Setup: 2-Trough LBR 3/10 Oscillator {'Buy Divergence!' if is_b else 'Sell Divergence!'}\n"
            f"2. Entry: {'Buy break > ' + h_str + ' (or Green Reclaim > VWAP). Stop < ' + l_str + '.' if is_b else 'Short break < ' + l_str + ' (or Red Close < VWAP). Stop > ' + h_str + '.'}\n"
            f"3. Targets: T1 (Scale 50%) = {lt1_str if is_b else st1_str} | T2 (20-EMA Magnet) = {e20_str}."
        )
    elif pb_id in (7, -7):
        is_b = pb_id == 7
        next_dir_str = "🟣 PURPLE IMPULSE LONG" if is_b else "🟣 PURPLE IMPULSE SHORT"
        short_dir_lbl = "🟣 Purple Impulse"
        timing_row = "Price = Time Rule: Wait for 3-Bar Flag Overlap Before Adding!"
        short_plan = (
            f"1. Setup: Keltner Breakout + New 20-Bar 3/10 Oscillator Extreme!\n"
            f"2. Entry: Wait for 3 overlapping bars holding {'> VWAP, then buy > ' + h_str + '.' if is_b else '< VWAP, then short < ' + l_str + '.'}\n"
            f"3. Stop: {'< ' + m_str if is_b else '> ' + m_str} | Targets: T1 = {lt1_str if is_b else st1_str} | T2 = {lt2_str if is_b else st2_str}."
        )
    elif pb_id in (6, -6):
        is_b = pb_id == 6
        next_dir_str = "3BT SPRING TRAP (Long)" if is_b else "3BT UPTHRUST TRAP (Short)"
        short_dir_lbl = "3BT Spring Trap (Long)" if is_b else "3BT Upthrust (Short)"
        timing_row = f"Trigger Horizon: Next 1–3 {unit_plur} (76%-81% Follow-Through)"
        short_plan = (
            f"1. Setup: 2-bar failed 3BT breakout trapped {'shorts!' if is_b else 'longs!'}\n"
            f"2. Entry: {'Buy > ' + h_str + ' (Stop < ' + l_str + ').' if is_b else 'Short < ' + l_str + ' (Stop > ' + h_str + ').'}\n"
            f"3. Targets: T1 = {lt1_str if is_b else st1_str} | T2 = {lt2_str if is_b else st2_str}."
        )
    elif pb_id in (5, -5):
        is_b = pb_id == 5
        next_dir_str = "5-SMA BUY + 2-ROC/COIL LONG" if is_b else "5-SMA SHORT + 2-ROC/COIL SHORT"
        short_dir_lbl = "5-SMA + 2-ROC Buy" if is_b else "5-SMA + 2-ROC Short"
        cross_lbl = "Fresh" if (row["sma5CrossBuy"] or row["sma5CrossSell"]) else "Active"
        coil_lbl = "Coiled Bar!" if row["isContract"] else "Taylor 2-ROC!"
        timing_row = f"Dual LBR Signal: 5-SMA Cross ({cross_lbl}) + {coil_lbl}"
        short_plan = (
            f"1. Setup: Dual LBR 5-SMA Cross + {'Coiled Range' if row['isContract'] else 'Taylor 2-ROC'} ({'Bullish' if is_b else 'Bearish'})!\n"
            f"2. Entry: {'Buy break > ' + h_str + ' (or Green Reclaim > VWAP). Stop < ' + l_str + '.' if is_b else 'Short break < ' + l_str + ' (or Red Close < VWAP). Stop > ' + h_str + '.'}\n"
            f"3. Targets: T1 = {lt1_str if is_b else st1_str} | T2 = {lt2_str if is_b else st2_str}."
        )
    elif pb_id in (4, -4):
        is_b = pb_id == 4
        next_dir_str = f"5-SMA CROSS BUY (-> {lt1_str})" if is_b else f"5-SMA CROSS SHORT (-> {st1_str})"
        short_dir_lbl = "5-SMA Cross (Buy)" if is_b else "5-SMA Cross (Short)"
        timing_row = f"LBR 5-SMA Trade: 67%-80% Reclaim Across 5-SMA Within 3 {unit_plur}"
        fresh_txt = "1st Close Across 5-SMA Today" if (row["sma5CrossBuy"] or row["sma5CrossSell"]) else "Active from Prior Close"
        short_plan = (
            f"1. Setup: LBR 5-SMA Cross ({fresh_txt} after 7+ bar run).\n"
            f"2. Entry: {'Buy > ' + h_str + ' (Stop < ' + l_str + ').' if is_b else 'Short < ' + l_str + ' (Stop > ' + h_str + ').'}\n"
            f"3. Targets: T1 = {lt1_str if is_b else st1_str} | T2 = {lt2_str if is_b else st2_str}."
        )
    elif pb_id in (3, -3):
        is_b = pb_id == 3
        next_dir_str = f"LONG BO (> {h_str})" if is_b else f"SHORT BO (< {l_str})"
        short_dir_lbl = f"Long BO > {h_str}" if is_b else f"Short BO < {l_str}"
        if is_intra:
            timing_row = f"Trigger Horizon: Next 1–3 Bars ({tf} Breakout)"
        elif is_b:
            timing_row = f"Breakout Window: 9:45–11:30 AM ET | If Gaps >{h_str} & Drops <{h_str} = Fade to POC ({m_str})"
        else:
            timing_row = f"Breakdown Window: 9:45–11:30 AM ET | If Gaps <{l_str} & Reclaims >{l_str} = Bounce to POC ({m_str})"
        if is_b:
            short_plan = (
                f"1. Main Trigger: Buy Breakout > {h_str} (Initial Stop < {l_str}).\n"
                f"2. Early VWAP Option: If Low holds >= {l_str}, buy 50% on Green Reclaim > VWAP; add 50% > {h_str}.\n"
                f"3. Validated Targets (Strictly Above Entry): Target 1 = {lt1_str} | Target 2 = {lt2_str}."
            )
        else:
            short_plan = (
                f"1. Main Trigger: Short Breakdown < {l_str} (Initial Stop > {h_str}).\n"
                f"2. Early VWAP Option: If High holds <= {h_str}, short 50% on Red Close < VWAP; add 50% < {l_str}.\n"
                f"3. Validated Targets (Strictly Below Entry): Target 1 = {st1_str} | Target 2 = {st2_str}."
            )
    elif pb_id in (2, -2):
        is_b = pb_id == 2
        if row["pinballBuy"]:
            sub_name = "Pinball Buy (RSI<30 >20EMA)"
            short_dir_lbl = "Pinball Buy (>20EMA)"
        elif row["pinballSell"]:
            sub_name = "Pinball Sell (RSI>70 <20EMA)"
            short_dir_lbl = "Pinball Sell (<20EMA)"
        elif row["taylorBuyRetry"] or row["taylorSellRetry"]:
            sub_name = "Taylor Bar-2 Retry (59%W)"
            short_dir_lbl = "Taylor Retry (59%W)"
        elif row["bullDiv5"] or row["bearDiv5"]:
            sub_name = "5-Finger 2-ROC Divergence"
            short_dir_lbl = "Dn->Up (5-Finger)" if is_b else "Up->Dn (5-Finger)"
        elif row["bullHook"] or row["bearHook"]:
            sub_name = "3/10 Trend Hook"
            short_dir_lbl = "3/10 Bull Hook" if is_b else "3/10 Bear Hook"
        else:
            sub_name = "Taylor 2-ROC Buy Day" if is_b else "Taylor 2-ROC Sell Short Day"
            short_dir_lbl = "Dn->Up (2-ROC Buy)" if is_b else "Up->Dn (2-ROC Short)"
        next_dir_str = f"DOWN->UP ({sub_name})" if is_b else f"UP->DN ({sub_name})"
        timing_row = f"Trigger Horizon: Next 1–3 Bars ({tf})" if is_intra else ("Best Dip-Buy Window: 9:30–11:30 AM ET Shakeout" if is_b else "Best Short Window: 9:30–11:30 AM ET Bounce Stall (No PM Fades!)")
        short_plan = (
            f"1. Setup: {sub_name}.\n"
            f"2. Entry: {'Buy 1st Green Reclaim > VWAP on dip (or break > ' + h_str + '). Stop < ' + l_str + '.' if is_b else 'Short 1st Red Close < VWAP on pop (or break < ' + l_str + '). Stop > ' + h_str + '.'}\n"
            f"3. Validated Targets: Target 1 = {lt1_str if is_b else st1_str} | Target 2 = {lt2_str if is_b else st2_str}."
        )
    elif pb_id in (1, -1):
        is_b = pb_id == 1
        d7 = bool(row["day7BullRun"] or row["day7BearRun"])
        next_dir_str = f"BAR-7 EXT RUN ({'Bull' if is_b else 'Bear'})" if d7 else ("BULL FOLLOW (80% >H)" if is_b else "BEAR FLUSH (<L Next)")
        short_dir_lbl = "Bar-7 Ext Run" if d7 else ("Bull Follow (>H)" if is_b else "Bear Flush (<L)")
        timing_row = f"Trend Persistence: Ride 5-SMA ({s5_str}) | Do Not Fade!" if d7 else (f"Follow-Through Push > {h_str}" if is_b else f"Flush Window < {l_str} -> Cover Shorts!")
        if d7:
            short_plan = f"1. Setup: Bar 7 of Extended Run on 5-SMA ({s5_str}).\n2. Action: Ride trend; use 5-SMA as {'support on dips.' if is_b else 'resistance on pops.'}"
        elif is_b:
            short_plan = f"1. 78%-85% odds price pushes > {h_str} toward {lt1_str}.\n2. Action: Scale out existing longs into push > {h_str}; do not chase extended open."
        else:
            short_plan = f"1. 68%-84% odds price flushes < {l_str} toward {st1_str}.\n2. Action: Cover existing shorts into flush < {l_str} (do not initiate new shorts in the hole!)."
    elif pb_id == -10:
        next_dir_str = "Z-DAY CONSOLIDATION SCALP"
        short_dir_lbl = "Z-Bar Climax (Scalp)"
        timing_row = "Z-Bar Rule (89% Range Contraction Next): Scalp Prior H/L Reclaim Only!"
        short_plan = (
            f"1. Wide-Range Climax Bar Today -> 89% odds range contracts next bar!\n"
            f"2. Do NOT chase breakouts.\n"
            f"3. Z-Bar Long Scalp: If price flushes < {l_str} and reclaims > {l_str}, buy scalp to POC ({m_str}).\n"
            f"4. Z-Bar Short Scalp: If price pops > {h_str} and rejects < {h_str}, short scalp to POC ({m_str})."
        )
    else:
        next_dir_str = (
            "⛔ STRETCHED DOWN (Do Not Short!)"
            if exh_bear
            else "⛔ STRETCHED UP (Do Not Chase!)"
            if exh_bull
            else "NO HIGH-EDGE SETUP (Wait / Cash)"
        )
        short_dir_lbl = "Wait / Cash"
        timing_row = (
            f"Wait for Bounce & 1st Close > 5-SMA ({s5_str}) to Short (or 3/10 Buy Div)"
            if exh_bear
            else f"Wait for Pullback & 1st Close < 5-SMA ({s5_str}) to Buy"
            if exh_bull
            else "Wait for Next Unstretched Coiled Bar (NR7/ID/3BT), 5-SMA Cross, or 3/10 Divergence"
        )
        if exh_bear:
            short_plan = (
                f"1. ⛔ Market is Over-Extended Down ({dist50:.1f} ATR vs 50-SMA, TP={tp_metric:.0f}, {int(row['runBlw5'])} bars < 5-SMA).\n"
                f"2. LBR & Shannon Rule: DO NOT initiate new breakdown shorts in the hole!\n"
                f"3. Next Play: Wait for a bounce to close > 5-SMA ({s5_str}) to trigger a 5-SMA Short, or wait for a 3/10 Buy Divergence."
            )
        elif exh_bull:
            short_plan = (
                f"1. ⛔ Market is Over-Extended Up (+{dist50:.1f} ATR vs 50-SMA, TP={tp_metric:.0f}, {int(row['runAbv5'])} bars > 5-SMA).\n"
                f"2. LBR & Shannon Rule: DO NOT chase breakouts at an extended top!\n"
                f"3. Next Play: Trail stops on existing longs and wait for 1st close < 5-SMA ({s5_str}) to buy."
            )
        else:
            short_plan = f"1. Neutral / rotational bar (TP={tp_metric:.0f}, 50DMA={dist50:.1f} ATR).\n2. No high-probability setup on this bar; stay in cash."

    # Row 5: Entry, Stop & T1/T2
    if pb_id > 0:
        target_row_str = f"Long Entry > {h_str} | Stop < {l_str}\nTarget 1: {lt1_str} | Target 2: {lt2_str}"
    elif pb_id < 0 and pb_id != -10:
        target_row_str = f"Short Entry < {l_str} | Stop > {h_str}\nTarget 1: {st1_str} | Target 2: {st2_str}"
    else:
        target_row_str = f"Bar H/L: {h_str} / {l_str} | Mid: {m_str}\n5-SMA: {s5_str} | 20-EMA: {e20_str}"

    # Row 6: Bar Structure
    if row["impulseBullKC"] or row["impulseBearKC"]:
        pre_close_short = "🟣 PURPLE IMPULSE (Hold/Buy Flag)"
    elif pb_id == 0 and is_stretched:
        pre_close_short = "⛔ STRETCHED (Do Not Enter Breakout)"
    elif -5 <= pb_id < 0 and close_pos >= 0.50:
        pre_close_short = f"📌 Bounce Setup Bar ({round(close_pos * 100)}% of Range -> Armed for Short)"
    elif 0 < pb_id <= 5 and close_pos <= 0.50:
        pre_close_short = f"📌 Pullback Setup Bar ({round(close_pos * 100)}% of Range -> Armed for Long)"
    elif close_pos >= 0.75 and (prim_bull or row["bullDiv310"]) and not row["climaxHigh"]:
        pre_close_short = f"✅ Strong Bull Close (Top {round((1.0 - close_pos) * 100)}% of Bar)"
    elif close_pos <= 0.25 and (prim_bear or row["bearDiv310"]) and not row["climaxLow"]:
        pre_close_short = f"✅ Strong Bear Close (Bot {round(close_pos * 100)}% of Bar)"
    else:
        pre_close_short = f"⚪ Mid-Bar Close ({round(close_pos * 100)}% of Bar)"

    pb_meta = PLAYBOOK_META.get(pb_id, PLAYBOOK_META[0])
    eff_next_daily = (
        df_out.iloc[pos + 1]
        if (not is_intra and pos + 1 < n)
        else (next_daily_bar if (not is_intra and pos == n - 1) else None)
    )
    td_payload = _build_trend_day_and_30m_open_payload(
        row=row,
        mt=mt,
        symbol=symbol,
        tf=tf,
        next_daily_bar=eff_next_daily,
        next_day_30m_bars=next_day_30m_bars,
    )

    rows_9 = [
        {"key": f"LBR v8.2 ({symbol or 'SYMBOL'} {tf})", "val": f"{'🎯 PRIOR BAR' if use_prior_bar else '📊 BAR'}: {date_str} | {conv_str}", "tone": "pos" if conv_tier == 3 else ("warn" if conv_tier == 2 else "neg")},
        {"key": "Hold & TimeStop", "val": f"{hold_str}\n{time_stop_str}", "tone": "pos" if hold_code == 2 else "warn"},
        {"key": "Trend, TP & Vol", "val": f"{trend_short} | TP: {tp_metric:.0f}{tp_state_str}{osc_readout}{mom_leg_str}\n{vol_lbl_name}: {vol_str} | [{row['reasonTag']}]", "tone": "pos" if stg2 else ("neg" if stg4 else "warn")},
        {"key": "MTF & VIX", "val": f"{d1_stg_txt} | {h4_stg_txt}{vix_status}\n{mtf_align}", "tone": "pos" if ("✅" in mtf_align or "🟢" in mtf_align) else "warn"},
        {"key": "Next Vol & Path", "val": f"{next_reg_str} ({vol_short_str}) | Trend Day: {td_payload['trendDayScore']}/100 ({td_payload['trendDayTier']})\nPath: {next_dir_str}", "tone": "warn" if pb_id == 0 else ("pos" if next_reg_c == 1 else "info")},
        {"key": "Entry, Stop & T1/T2", "val": target_row_str, "tone": "neutral"},
        {"key": "Bar Structure", "val": f"{pre_close_short}\n5-SMA: {s5_str} | 20-EMA: {e20_str}", "tone": "pos" if ("✅" in pre_close_short or "🟣" in pre_close_short or "📌" in pre_close_short) else "muted"},
        {"key": "Execution Rule", "val": timing_row, "tone": "info"},
        {"key": "Action Plan", "val": short_plan, "tone": "neutral"},
    ]

    return {
        "symbol": symbol,
        "tf": tf,
        "bar_index": int(pos),
        "dateStr": date_str,
        "tradeDate": str(row.get("tradeDate", date_str))[:10],
        "iso_time": str(row["iso_time"]),
        "use_prior_bar": bool(use_prior_bar),
        "pbID": pb_id,
        "pbName": pb_meta["name"],
        "pbShort": short_dir_lbl,
        "pbDirection": pb_meta["direction"],
        "pbEdge": pb_meta["edge"],
        "pbNum": pb_meta["playbook_num"],
        "convTier": conv_tier,
        "convStr": conv_str,
        "stageCode": stage_code,
        "contractScore": int(row["contractScore"]),
        "dist50ATR": round(dist50, 2),
        "preCloseAction": int(row["preCloseAction"]),
        "tpMetric": round(tp_metric, 1),
        "pinballRSI": round(float(row["pinballRSI"]), 1) if not np.isnan(row["pinballRSI"]) else 50.0,
        "volRatio": round(float(row["volRatio"]), 2),
        "rvol30m": round(rvol_val, 2),
        "openingType": str(row["openingType"]),
        "close": round(float(row["close"]), 4 if mt < 0.05 else 2),
        "high": round(float(row["high"]), 4 if mt < 0.05 else 2),
        "low": round(float(row["low"]), 4 if mt < 0.05 else 2),
        "ema20": round(float(row["ema20"]), 4 if mt < 0.05 else 2) if not np.isnan(row["ema20"]) else None,
        "sma5": round(float(row["sma5"]), 4 if mt < 0.05 else 2) if not np.isnan(row["sma5"]) else None,
        "sma50": round(float(row["sma50"]), 4 if mt < 0.05 else 2) if not np.isnan(row["sma50"]) else None,
        "entryPrice": None if np.isnan(row["entryPrice"]) else round(float(row["entryPrice"]), 4 if mt < 0.05 else 2),
        "stopPrice": None if np.isnan(row["stopPrice"]) else round(float(row["stopPrice"]), 4 if mt < 0.05 else 2),
        "target1": None if np.isnan(row["target1"]) else round(float(row["target1"]), 4 if mt < 0.05 else 2),
        "target2": None if np.isnan(row["target2"]) else round(float(row["target2"]), 4 if mt < 0.05 else 2),
        "dPrevMid": None if np.isnan(row["dPrevMid"]) else round(float(row["dPrevMid"]), 2),
        "sessVWAP": None if np.isnan(row["sessVWAP"]) else round(float(row["sessVWAP"]), 2),
        "closePosPct": round(float(row["closePosPct"]), 1),
        "runAbv5": int(row["runAbv5"]),
        "runBlw5": int(row["runBlw5"]),
        "holdCode": hold_code,
        "nextRegimeStr": next_reg_str,
        "reasonTag": str(row["reasonTag"]),
        "hasMTFConflict": has_mtf_conf,
        "rows": rows_9,
        **td_payload,
    }


# ============================================================================
# 4. AUTOMATED 4-INVARIANT & TRADINGVIEW PARITY VERIFIER
# ============================================================================
def verify_invariants_and_parity(
    res: pd.DataFrame,
    pine_log_df: Optional[pd.DataFrame] = None,
    mintick: Optional[float] = None,
) -> Dict[str, Any]:
    """Runs all 4 Mandatory Mathematical Invariant checks and compares against TV CSV / Pine Logs."""
    valid = res.iloc[55:].copy() if len(res) > 55 else res.copy()
    valid = valid[valid["validBar"]]

    # Invariant 1: Strict Validated Target Geometry
    longs = valid[valid["pbID"] > 0]
    shorts = valid[(valid["pbID"] < 0) & (valid["pbID"] != -10)]
    bad_long_geom = int(((longs["stopPrice"] >= longs["entryPrice"]) | (longs["target1"] <= longs["entryPrice"]) | (longs["target2"] <= longs["target1"])).sum())
    bad_short_geom = int(((shorts["stopPrice"] <= shorts["entryPrice"]) | (shorts["target1"] >= shorts["entryPrice"]) | (shorts["target2"] >= shorts["target1"])).sum())

    # Invariant 2: Hard Exhaustion Gatekeeper
    # Note: day7BullRun / day7BearRun intentionally assign pbID=+1/-1 on exactly Bar 7 when not overStretched;
    # exhausted gate forbids pbID in [3,2]/[-10,-3,-2] completely, and forbids pbID=+1/-1 unless via Day-7 run.
    exh_bear = valid["exhaustedBear"].to_numpy(dtype=bool) if "exhaustedBear" in valid.columns else ((valid["runBlw5"] >= 7) | (valid["dist50ATR"] < -2.5) | ((valid["stageCode"] < 0) & (valid["tpMetric"] >= 55.0))).to_numpy(dtype=bool)
    exh_bull = valid["exhaustedBull"].to_numpy(dtype=bool) if "exhaustedBull" in valid.columns else ((valid["runAbv5"] >= 7) | (valid["dist50ATR"] > 2.5) | ((valid["stageCode"] > 0) & (valid["tpMetric"] >= 55.0))).to_numpy(dtype=bool)
    d7_bull = valid["day7BullRun"].to_numpy(dtype=bool) if "day7BullRun" in valid.columns else np.zeros(len(valid), dtype=bool)
    d7_bear = valid["day7BearRun"].to_numpy(dtype=bool) if "day7BearRun" in valid.columns else np.zeros(len(valid), dtype=bool)
    pb_arr = valid["pbID"].to_numpy(dtype=int)

    bad_exh_short = int((exh_bear & (np.isin(pb_arr, [-10, -3, -2]) | ((pb_arr == -1) & (~d7_bear)))).sum())
    bad_exh_long = int((exh_bull & (np.isin(pb_arr, [3, 2]) | ((pb_arr == 1) & (~d7_bull)))).sum())

    # Invariant 3: 2-Trough 3/10 Oscillator Divergence Separation (>= 3 bars since 18-bar osc extreme)
    bad_div_sep = 0
    if "bsOscMin" in valid.columns and "bsOscMax" in valid.columns:
        bad_div_sep = int((((pb_arr == 8) & (valid["bsOscMin"].to_numpy(dtype=int) < 3)) | ((pb_arr == -8) & (valid["bsOscMax"].to_numpy(dtype=int) < 3))).sum())

    # Invariant 4: False-Coil Filter (NR4/NR7 suppressed when primaryBear & brokeLowAndBounced or primaryBull & brokeHighAndRejected)
    bad_false_coil = 0
    if "isNR4" in valid.columns and "isNR7" in valid.columns and "brokeLowAndBounced" in valid.columns:
        nr_any = valid["isNR4"].to_numpy(dtype=bool) | valid["isNR7"].to_numpy(dtype=bool)
        bad_coil_bear = nr_any & valid["primaryBear"].to_numpy(dtype=bool) & valid["brokeLowAndBounced"].to_numpy(dtype=bool)
        bad_coil_bull = nr_any & valid["primaryBull"].to_numpy(dtype=bool) & valid["brokeHighAndRejected"].to_numpy(dtype=bool)
        bad_false_coil = int((bad_coil_bear | bad_coil_bull).sum())

    report: Dict[str, Any] = {
        "bars_tested": int(len(valid)),
        "bad_long_geometry": bad_long_geom,
        "bad_short_geometry": bad_short_geom,
        "bad_exhausted_shorts": bad_exh_short,
        "bad_exhausted_longs": bad_exh_long,
        "bad_div_separation": bad_div_sep,
        "bad_false_coil": bad_false_coil,
        "all_invariants_passed": (bad_long_geom + bad_short_geom + bad_exh_short + bad_exh_long + bad_div_sep + bad_false_coil) == 0,
    }

    # Optional Screener CSV column parity check
    tv_col_map = {
        "01. Conviction Tier (3=High, 2=Med, 1=Low)": "convTier",
        "02. Trend Stage (2=Stg2 Bull, -4=Stg4 Bear, 1/-1=LBR Bias)": "stageCode",
        "03. Playbook (8=310Div, 7=Purple, 6=Trap, 5=Dual5SMA, 4=5SMA, 3=Coil, 2=Taylor)": "pbID",
        "04. Coiling (4=NR7, 3=ID, 2=NR4, 1=3BT, 0=None)": "contractScore",
        "05. 50-SMA Distance in ATRs (Between -2.5 and +2.5 = Fresh)": "dist50ATR",
        "06. 3:45PM Pre-Close Action (-2=ShortBounce, -1=ShortBO, +2=BuyDip, +1=BuyBO)": "preCloseAction",
    }
    for tv_col, py_col in tv_col_map.items():
        if tv_col in valid.columns:
            diff = (valid[tv_col].round(2) != valid[py_col].round(2)).sum()
            report[f"parity_diff_{py_col}"] = int(diff)

    # Optional Pine Log JSON parity check
    if pine_log_df is not None and len(pine_log_df) > 0:
        n_cmp = min(len(res), len(pine_log_df))
        # Pine Log exports up to 10,000 most recent bars; align tail
        r_tail = res.iloc[-n_cmp:].reset_index(drop=True)
        l_tail = pine_log_df.iloc[-n_cmp:].reset_index(drop=True)
        # Skip first 55 warmup bars only when comparing full history from bar 0
        start_k = 55 if n_cmp == len(res) else 0
        r_cmp = r_tail.iloc[start_k:]
        l_cmp = l_tail.iloc[start_k:]
        mt = mintick if mintick is not None else _infer_mintick(r_cmp["close"].to_numpy())
        total_diffs = 0
        for py_col, log_col in [
            ("convTier", "conv"),
            ("stageCode", "stage"),
            ("pbID", "pbID"),
            ("contractScore", "coil"),
            ("dist50ATR", "dist50ATR"),
            ("preCloseAction", "preClose"),
            ("ema20", "ema20"),
            ("high", "high"),
            ("low", "low"),
        ]:
            if log_col not in l_cmp.columns:
                continue
            if py_col in ("ema20", "high", "low"):
                py_v = np.round(r_cmp[py_col].astype(float) / mt) * mt
                tv_v = l_cmp[log_col].astype(float)
                diff = int(((py_v - tv_v).abs() > (mt * 0.6)).sum())
            elif py_col == "dist50ATR":
                diff = int(((r_cmp[py_col].round(2) - l_cmp[log_col].astype(float).round(2)).abs() > 0.015).sum())
            else:
                diff = int((r_cmp[py_col].astype(int) != l_cmp[log_col].astype(int)).sum())
            report[f"pinelog_diff_{py_col}"] = diff
            total_diffs += diff
        report["pinelog_bars_compared"] = int(len(r_cmp))
        report["pinelog_total_diffs"] = int(total_diffs)

    return report


# ============================================================================
# 5. DATASTORE LOADER & MULTI-TIMEFRAME UNIVERSE SCANNER
# ============================================================================
def _normalize_tf_label(tf: str) -> str:
    t = str(tf or "1D").strip().lower()
    if t in ("d", "1d", "daily"):
        return "1D"
    if t in ("240", "240m", "4h"):
        return "240m"
    if t in ("60", "60m", "1h"):
        return "60m"
    if t in ("30", "30m"):
        return "30m"
    if t in ("15", "15m"):
        return "15m"
    if t in ("5", "5m"):
        return "5m"
    return "1D"


def _is_futures_symbol(symbol: str) -> bool:
    import universe as uni
    su = symbol.upper()
    return uni.is_future(su) or su.endswith("=F") or su in ("NQ", "MNQ", "ES", "MES", "GC", "MGC", "CL", "YM", "RTY", "SI", "HG", "NG")


def load_symbol_timeframe_bars(symbol: str, tf: str = "1D") -> Optional[pd.DataFrame]:
    """Loads OHLCV bars for any symbol (`NQ=F`, `SPY`, `NVDA`, etc.) on `1D`, `240m`, `60m`, `30m`, `15m`, or `5m`."""
    import datastore

    tf_norm = _normalize_tf_label(tf)
    is_fut = _is_futures_symbol(symbol)

    if tf_norm == "1D":
        df = datastore.load_bars(symbol)
        if df is None and symbol.upper() in ("MNQ=F", "NQ", "MNQ"):
            df = datastore.load_bars("NQ=F")
        elif df is None and symbol.upper() in ("MGC=F", "GC", "MGC"):
            df = datastore.load_bars("GC=F")
        return df

    # Intraday loading + resampling
    resamp_key = {"240m": "4h", "60m": "1h", "30m": "30m", "15m": "15m", "5m": "5m"}.get(tf_norm, "15m")
    if is_fut:
        base = datastore.load_bars_15m(symbol)  # actually 5m futures store!
        if base is None and symbol.upper() in ("MNQ=F", "NQ", "MNQ"):
            base = datastore.load_bars_15m("NQ=F")
        elif base is None and symbol.upper() in ("MGC=F", "GC", "MGC"):
            base = datastore.load_bars_15m("GC=F")
        if base is None or base.empty:
            return None
        return datastore.resample_intraday(base, resamp_key, futures=True)

    # Equity / ETF: prefer full 5m Tiingo base store (goes back to 2017), fall back to 15m cache
    base = datastore.load_bars_5m(symbol)
    if base is None or base.empty:
        base = datastore.load_bars_15m(symbol)
        if base is None or base.empty:
            return None
        return datastore.resample_intraday(base, resamp_key, futures=False)
    # Trim ultra-long 5m series to last ~25,000 bars (~320 sessions) before resampling for fast responsiveness
    if len(base) > 25000 and resamp_key in ("5m", "15m", "30m", "1h"):
        base = base.tail(25000)
    elif len(base) > 45000:
        base = base.tail(45000)
    return datastore.resample_intraday(base, resamp_key, futures=False)


def get_universe_symbols(universe_kind: str = "futures", custom_symbols: Optional[List[str]] = None) -> List[str]:
    """Returns clean symbol list for the requested screening universe."""
    import datastore
    import universe as uni

    uk = (universe_kind or "futures").strip().lower()
    if uk == "custom" and custom_symbols:
        return [s.strip().upper() for s in custom_symbols if s.strip()]

    if uk == "futures":
        futs = sorted([s for s in datastore.list_symbols() if uni.is_future(s)])
        return futs

    if uk == "etfs":
        core_etfs = [
            "SPY", "QQQ", "IWM", "DIA", "MDY",
            "SMH", "XLK", "XBI", "IGV", "XLE", "XLF", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
            "KRE", "XHB", "ITB", "XOP", "OIH", "XME", "GDX", "GDXJ", "SLV", "GLD", "USO", "UNG", "TLT", "HYG",
            "IBIT", "CIBR", "HACK", "BOTZ", "TAN", "ICLN", "XRT", "JETS", "KWEB", "FXI", "EEM",
        ]
        avail = set(datastore.list_symbols())
        return [s for s in core_etfs if s in avail]

    if uk == "watchlist":
        wl_syms = sorted(datastore.user_watchlist_symbols())
        return wl_syms or get_universe_symbols("etfs")

    if uk == "leaders":
        rs_path = Path("data/simulations/rs_universe_scores.parquet")
        if rs_path.exists():
            try:
                rs_df = pd.read_parquet(rs_path, columns=["symbol", "rs_score"])
                rs_df = rs_df.sort_values("rs_score", ascending=False)
                active_set = uni.active_symbols()
                syms = [str(s) for s in rs_df["symbol"].tolist() if (not active_set or str(s) in active_set) and not uni.is_future(str(s))]
                return syms[:150]
            except Exception:
                pass
        return sorted([s for s in uni.active_symbols() if not uni.is_future(s)])[:150]

    # active_stocks / all
    return sorted([s for s in uni.active_symbols() if not uni.is_future(s)])


def evaluate_symbol_lbr(
    symbol: str,
    tf: str = "1D",
    use_prior_bar: bool = False,
    idx: int = -1,
    strict_2day: bool = True,
    strict_trend: bool = False,
    vix_df: Optional[pd.DataFrame] = None,
    tail_bars_daily: Optional[int] = None,
    as_of_date: Optional[str] = None,
    include_next_day_30m: bool = False,
) -> Optional[Tuple[pd.DataFrame, Dict[str, Any]]]:
    """Runs complete LBR engine (with MTF 1D/4H/VIX context when applicable) and returns (df_out, dashboard_dict)."""
    import datastore

    tf_norm = _normalize_tf_label(tf)
    is_fut = _is_futures_symbol(symbol)
    is_intra = tf_norm != "1D"
    df = load_symbol_timeframe_bars(symbol, tf_norm)
    if df is None or len(df) < 60:
        return None

    next_daily_bar = None
    if as_of_date:
        df, next_raw = _slice_df_as_of_date(df, as_of_date, is_intraday=is_intra, is_futures=is_fut)
        if not is_intra:
            next_daily_bar = next_raw
        if df is None or len(df) < 60:
            return None

    if tf_norm == "1D" and tail_bars_daily is not None and len(df) > tail_bars_daily:
        df = df.tail(tail_bars_daily)

    daily_df = None
    h4_df = None
    if is_intra:
        d_raw = datastore.load_bars(symbol)
        if d_raw is not None and len(d_raw) >= 60:
            if as_of_date:
                d_raw, _ = _slice_df_as_of_date(d_raw, as_of_date, is_intraday=False, is_futures=is_fut)
            if d_raw is not None and len(d_raw) >= 60:
                daily_df = d_raw
        if tf_norm in ("30m", "15m", "5m"):
            h4_raw = load_symbol_timeframe_bars(symbol, "240m")
            if h4_raw is not None and len(h4_raw) >= 60:
                if as_of_date:
                    h4_raw, _ = _slice_df_as_of_date(h4_raw, as_of_date, is_intraday=True, is_futures=is_fut)
                if h4_raw is not None and len(h4_raw) >= 60:
                    h4_df = h4_raw

    vix_use = None
    if not is_fut:
        v_src = vix_df if vix_df is not None else datastore.load_bars("^VIX")
        if v_src is not None and len(v_src) > 0 and vix_df is None and as_of_date:
            v_src, _ = _slice_df_as_of_date(v_src, as_of_date, is_intraday=False, is_futures=False)
        if v_src is not None and len(v_src) > 700 and vix_df is None:
            v_src = v_src.tail(700)
        vix_use = v_src

    df_out = run_lbr_engine(
        df,
        strict_2day=strict_2day,
        strict_trend=strict_trend,
        daily_df=daily_df,
        h4_df=h4_df,
        vix_df=vix_use,
        is_intraday=is_intra,
        is_futures=is_fut,
    )

    next_30m_df = None
    if include_next_day_30m and (not is_intra) and (next_daily_bar is not None or use_prior_bar or idx != -1):
        try:
            next_30m_df = load_symbol_timeframe_bars(symbol, "30m")
        except Exception:
            next_30m_df = None

    dash = build_playbook_dashboard(
        df_out,
        idx=idx,
        symbol=symbol,
        tf=tf_norm,
        use_prior_bar=use_prior_bar,
        next_daily_bar=next_daily_bar,
        next_day_30m_bars=next_30m_df,
    )
    return df_out, dash


def scan_universe_lbr(
    symbols: List[str],
    tf: str = "1D",
    use_prior_bar: bool = False,
    preset: str = "all",
    strict_2day: bool = True,
    strict_trend: bool = False,
    as_of_date: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Screens symbols with all 10 TradingView Screener columns + Trend-Day Score + 30m Open Plan."""
    import datastore

    tf_norm = _normalize_tf_label(tf)
    rows: List[Dict[str, Any]] = []
    preset_l = (preset or "all").strip().lower()
    shared_vix = datastore.load_bars("^VIX")
    if shared_vix is not None and len(shared_vix) > 0:
        if as_of_date:
            shared_vix, _ = _slice_df_as_of_date(shared_vix, as_of_date, is_intraday=False, is_futures=False)
        if shared_vix is not None and len(shared_vix) > 700:
            shared_vix = shared_vix.tail(700)

    # Trailing 600 daily bars (~2.4 years ending at as_of_date) guarantees bit-exact EMA/RMA convergence at high speed
    tail_d = 600 if (tf_norm == "1D" and len(symbols) > 15) else None

    for sym in symbols:
        try:
            res_pair = evaluate_symbol_lbr(
                sym,
                tf=tf_norm,
                use_prior_bar=use_prior_bar,
                strict_2day=strict_2day,
                strict_trend=strict_trend,
                vix_df=shared_vix,
                tail_bars_daily=tail_d,
                as_of_date=as_of_date,
                include_next_day_30m=False,
            )
            if res_pair is None:
                continue
            df_out, dash = res_pair
            if not dash:
                continue
            if bool(dash.get("isPinnedBuyout", False)):
                continue

            pb = int(dash["pbID"])
            conv = int(dash["convTier"])
            stg = int(dash["stageCode"])
            coil = int(dash["contractScore"])
            pre_cl = int(dash["preCloseAction"])
            tp = float(dash["tpMetric"])
            td_score = int(dash.get("trendDayScore", 0))

            # Preset filter logic
            keep = True
            if preset_l == "trend_day_likely":
                keep = td_score >= 60 and pb != -10
            elif preset_l == "high_conv":
                keep = conv == 3 and pb != 0
            elif preset_l == "coiled_breakout":
                keep = pb in (3, -3) or (coil >= 1 and pb in (5, -5, 6, -6))
            elif preset_l == "pullback_buy":
                keep = pb in (2, 4, 5, 6) and conv >= 2
            elif preset_l == "div_310":
                keep = pb in (8, -8)
            elif preset_l == "sma5_cross":
                keep = pb in (4, -4, 5, -5)
            elif preset_l == "trap_impulse":
                keep = pb in (6, -6, 7, -7)
            elif preset_l == "z_day_climax":
                keep = pb in (-10, 9, -9)
            elif preset_l == "stage4_short":
                keep = stg <= -1 and pb in (-2, -3, -4, -5, -6, -7, -8, -9)
            elif preset_l == "pre_close_345":
                keep = pre_cl != 0 and conv == 3
            elif preset_l == "opening_vwap_10am":
                last_r = df_out.iloc[-1]
                keep = (
                    str(dash.get("openingType")) in ("OPEN_DRIVE", "OPEN_TEST_REJECT")
                    or bool(last_r.get("vwapReclaimLong", False))
                    or bool(last_r.get("vwapRejectShort", False))
                    or bool(last_r.get("zDayReclaimLong", False))
                    or (abs(pb) >= 2 and conv >= 2)
                )

            if not keep:
                continue

            # Attach compact sort rank key (High Conv + High abs(pbID) + High Coiling/TP readiness)
            dash["scanRank"] = (
                conv * 1000
                + (100 if pb != 0 else 0)
                + abs(pb) * 25
                + coil * 10
                + (15 if tp < 45.0 else 0)
            )
            rows.append(dash)
        except Exception:
            continue

    if preset_l == "trend_day_likely":
        rows.sort(key=lambda r: (r.get("trendDayScore", 0), r["scanRank"], -r["tpMetric"]), reverse=True)
    else:
        rows.sort(key=lambda r: (r["scanRank"], r.get("trendDayScore", 0), -r["tpMetric"]), reverse=True)

    # Enrich top Trend-Day candidates on past dates (or Bar[1] mode) with actual First-30m RTH confirmation
    if tf_norm == "1D" and (as_of_date or use_prior_bar):
        top_td = sorted(
            [r for r in rows if r.get("nextDayOutcome") is not None and int(r.get("trendDayScore", 0)) >= 60],
            key=lambda r: r.get("trendDayScore", 0),
            reverse=True,
        )[:12]
        for r in top_td:
            try:
                m30_df = load_symbol_timeframe_bars(str(r["symbol"]), "30m")
                nd_out = r["nextDayOutcome"]
                plan = r.get("open30mPlan") or {}
                mt_sym = _infer_mintick(np.array([float(r.get("close", 100.0))]), symbol=str(r["symbol"]))
                res_30m = _classify_actual_next_30m(
                    m30_df,
                    str(nd_out.get("nextDateStr", "")),
                    str(r.get("tradeDate", "")),
                    float(plan.get("prevHigh", r.get("high", 0.0))),
                    float(plan.get("prevLow", r.get("low", 0.0))),
                    float(plan.get("prevVAH", r.get("high", 0.0))),
                    float(plan.get("prevVAL", r.get("low", 0.0))),
                    mt_sym,
                    sw5_hi=float(plan.get("swingHigh5", plan.get("prevHigh", r.get("high", 0.0)))),
                    sw5_lo=float(plan.get("swingLow5", plan.get("prevLow", r.get("low", 0.0)))),
                    next_daily_open=nd_out.get("nextOpen"),
                    is_futures=_is_futures_symbol(str(r["symbol"])),
                )
                if res_30m is not None:
                    r["nextDay30mStatus"] = res_30m[0]
                    nd_out["next30mStatus"] = res_30m[0]
                    nd_out["next30mDetails"] = res_30m[1]
                    nd_out["hasActual30mBar"] = True
            except Exception:
                continue
    return rows


def build_shannon_mtf_guidance(tf_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluates Brian Shannon's 4-Scenario Multi-Timeframe Conflict Resolution Matrix across 1D/240m/30m/15m."""
    d1 = tf_map.get("1D") or {}
    h4 = tf_map.get("240m") or {}
    m30 = tf_map.get("30m") or {}
    m15 = tf_map.get("15m") or {}

    d_stg = int(d1.get("stageCode", 0) or 0)
    h4_stg = int(h4.get("stageCode", 0) or 0)
    m30_stg = int(m30.get("stageCode", 0) or 0)
    m15_stg = int(m15.get("stageCode", 0) or 0)

    d_coil = int(d1.get("contractScore", 0) or 0)
    m30_coil = int(m30.get("contractScore", 0) or 0)
    m15_coil = int(m15.get("contractScore", 0) or 0)

    intra_bull = (h4_stg > 0) or (m30_stg > 0) or (m15_stg > 0)
    intra_bear = (h4_stg < 0) or (m30_stg < 0) or (m15_stg < 0)

    if d_coil >= 1 and (m30_coil >= 1 or m15_coil >= 1):
        scenario = "Scenario 3: Fractal Coil Compression (1D Coil + Intraday 30m/15m Coil)"
        bias = "FRACTAL BREAKOUT"
        tone = "info"
        summary = "Coil-inside-a-coil near boundary. Anticipate 50% size on 15m/30m NR7/3BT break with tight stop; participate with remaining 50% as Daily High/Low breaks."
    elif d_stg > 0 and h4_stg > 0 and (m30_stg > 0 or m15_stg > 0):
        scenario = "Scenario 4: Full Multi-Timeframe Bull Alignment (1D + 240m + 30m/15m)"
        bias = "FULL BULL ALIGNMENT"
        tone = "pos"
        summary = "Maximum institutional consensus across all timeframes. Trade full size, scale out 1/3 on initial thrust, and carry core for a 2-3 Day Swing if 3:45 PM closes in Top 25%."
    elif d_stg < 0 and h4_stg < 0 and (m30_stg < 0 or m15_stg < 0):
        scenario = "Scenario 4: Full Multi-Timeframe Bear Alignment (1D + 240m + 30m/15m)"
        bias = "FULL BEAR ALIGNMENT"
        tone = "neg"
        summary = "All timeframes aligned downward. Avoid premature bottom-picking unless 1D shows a 2-Trough 3/10 Buy Divergence (pbID = +8); short weak morning bounces below VWAP."
    elif d_stg > 0 and intra_bear:
        scenario = "Scenario 1: Daily Bull Uptrend vs. Intraday Pullback (15m/30m/4H Bearish)"
        bias = "STALK RE-ALIGNMENT LONG"
        tone = "warn"
        summary = "Primary trend is Daily Bull, while intraday weakness is a morning shakeout / Taylor pullback. Do NOT short into Daily support; wait for 15m/30m green VWAP Reclaim (VWAP REC) or coil break."
    elif d_stg < 0 and intra_bull:
        scenario = "Scenario 2: Daily Stage 4 Bear vs. Intraday Counter-Bounce (15m/30m/4H Bullish)"
        bias = "COUNTER-BOUNCE -> STALK SHORT"
        tone = "warn"
        summary = "Short-term strength inside a primary Stage 4 decline. Any long is strictly a quick scalp to the Daily 5-SMA; wait for intraday strength to exhaust and snap < VWAP (AM VWAP REJ) for the A+ aligned short."
    else:
        scenario = "Neutral / Stage 1-3 Transitional Rotation Across Timeframes"
        bias = "CASH / SELECTIVE SCALP"
        tone = "muted"
        summary = "Higher timeframes are flat/conflicted. Wait for NR7/3BT coiling or a clean 3/10 Oscillator Divergence."

    return {
        "scenario": scenario,
        "bias": bias,
        "tone": tone,
        "summary": summary,
    }


def scan_symbol_multitimeframe(
    symbol: str,
    use_prior_bar: bool = False,
    as_of_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluates `1D`, `240m`, `30m`, and `15m` simultaneously for a symbol + Shannon MTF conflict matrix."""
    tf_map: Dict[str, Dict[str, Any]] = {}
    for tf in ("1D", "240m", "30m", "15m"):
        res_pair = evaluate_symbol_lbr(
            symbol,
            tf=tf,
            use_prior_bar=use_prior_bar,
            as_of_date=as_of_date,
            include_next_day_30m=(tf == "1D"),
        )
        if res_pair is not None:
            tf_map[tf] = res_pair[1]
    guidance = build_shannon_mtf_guidance(tf_map)
    return {
        "symbol": symbol,
        "timeframes": tf_map,
        "shannon_guidance": guidance,
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        df_in = pd.read_csv(csv_path)
        df_out = run_lbr_engine(df_in)
        print("Invariant & Parity Report:", verify_invariants_and_parity(df_out))
        cols = ["time", "close", "convTier", "stageCode", "pbID", "contractScore", "dist50ATR", "preCloseAction", "entryPrice", "stopPrice", "target1", "target2"]
        print(df_out[cols].tail(5).to_string())
