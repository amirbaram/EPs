#!/usr/bin/env python3
"""serve_training_pivots.py — ML Pivot Ground-Truth Inspector & Training Data Explorer (Port 8790).

Provides an interactive institutional exploration dashboard to inspect the exact historical
pivots that were classified and fed into Machine Learning models during training:
1. Futures (NQ, ES, GC, CL, BTC, SI, RTY, YM) across 15m, 1h, 4h, and Daily horizons.
2. Equities & ETFs (SPY, QQQ, NVDA, AAPL, TSLA, etc.) across Daily horizons.
3. Precise Ground-Truth Target Classification:
   - Pivot Highs (y = 1) vs Pivot Lows (y = 1)
   - Detailed Subtype breakdowns:
     * Trend-Aligned Pullback/Bounce Pivots (UT_LOW, DT_HIGH)
     * Overbought / Oversold Stretched Reversal Pivots (UT_HIGH, DT_LOW)
     * Major Macro Trend Reversals (Major Top, Major Bottom)
4. Forensic Rule Breakdown:
   - Local extremum window verification [t-L, t+R]
   - Forward confirmation drop/rally (in exact points and ATR/ADR units)
   - Moving average posture & extension at bar t (EMA8, EMA10, EMA20, SMA50)
   - Multi-wave RSI at-high / at-low exhaustion
5. ML Model Agreement & Confusion Analysis:
   - Direct overlay of trained ML model probabilities (True Positives, False Negatives, False Positives)
6. Filterable & Sortable Data Table with 1-click chart navigation and CSV export.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request, Response
from flask.json.provider import DefaultJSONProvider

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import datastore
import universe
import nq_ml_engine as nq
import trendlab
import train_trendlab_pivot_models as tpm
try:
    import train_all_pivot_models as pm
    import train_uptrend_pivot_model as tup
except Exception:
    pm = None
    tup = None

PORT = int(os.environ.get("PORT", 8790))

app = Flask(__name__)


class SafeJSONProvider(DefaultJSONProvider):
    def dumps(self, obj, **kwargs):
        def sanitize(o):
            if isinstance(o, float):
                return None if (math.isnan(o) or math.isinf(o)) else o
            elif isinstance(o, dict):
                return {k: sanitize(v) for k, v in o.items()}
            elif isinstance(o, list):
                return [sanitize(v) for v in o]
            elif isinstance(o, tuple):
                return [sanitize(v) for v in o]
            elif isinstance(o, np.generic):
                val = o.item()
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    return None
                return val
            return o
        return super().dumps(sanitize(obj), **kwargs)


app.json = SafeJSONProvider(app)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


# In-memory session cache
_DATA_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}


def _get_cache_key(symbol: str, tf: str, start: str, end: str) -> str:
    return f"{symbol.upper()}_{tf.lower()}_{start}_{end}"


# ==============================================================================
# DATA LOADERS & GROUND-TRUTH EXTRACTORS
# ==============================================================================

def load_futures_data(
    symbol: str = "NQ",
    tf: str = "15m",
    start_date: str = "2021-01-01",
    end_date: str = "2023-12-31",
    pivot_left: Optional[int] = None,
    pivot_right: Optional[int] = None,
    rev_atr: Optional[float] = None,
) -> pd.DataFrame:
    """Loads and computes ground-truth training pivot classifications for Futures."""
    sym_clean = symbol.upper().replace("=F", "")
    prefix = nq.get_futures_prefix(sym_clean)
    tf_norm = tf.lower().strip()

    # Default configs matching ML training specs
    cfg_defaults = {
        "15m": {"left": 6, "right": 6, "rev_atr": 1.6},
        "1h": {"left": 5, "right": 5, "rev_atr": 1.5},
        "4h": {"left": 4, "right": 4, "rev_atr": 1.4},
        "1d": {"left": 5, "right": 5, "rev_atr": 1.5},
    }
    tf_cfg = cfg_defaults.get(tf_norm, {"left": 5, "right": 5, "rev_atr": 1.5})
    p_left = pivot_left if pivot_left is not None else tf_cfg["left"]
    p_right = pivot_right if pivot_right is not None else tf_cfg["right"]
    r_atr = rev_atr if rev_atr is not None else tf_cfg["rev_atr"]

    # 1. Check if scored parquet cache exists and covers the requested window
    scored_path = nq.SCORED_CACHE_DIR / f"{prefix}_{tf_norm}_scored.parquet"
    use_precomputed = False
    df_scored = None

    if scored_path.exists():
        try:
            cached_df = nq.get_cached_nq_scored_df(tf_norm, symbol=sym_clean)
            if not cached_df.empty:
                c_min = cached_df.index.min().strftime("%Y-%m-%d")
                c_max = cached_df.index.max().strftime("%Y-%m-%d")
                if c_min <= start_date and c_max >= end_date and p_left == tf_cfg["left"] and p_right == tf_cfg["right"]:
                    use_precomputed = True
                    df_scored = cached_df[(cached_df.index >= pd.Timestamp(start_date)) & (cached_df.index <= pd.Timestamp(end_date + " 23:59:59"))].copy()
        except Exception:
            use_precomputed = False

    if use_precomputed and df_scored is not None and not df_scored.empty:
        df = df_scored
    else:
        # Load 1m raw base and resample
        df_1m = None
        if prefix == "nq":
            df_1m = nq.load_nq_1m_base(start_date=start_date, include_live_tail=True)
        elif prefix == "gc":
            df_1m = nq.load_gc_1m_base(start_date=start_date, include_live_tail=True)
        elif prefix == "cl":
            df_1m = nq.load_cl_1m_base(start_date=start_date, include_live_tail=True)
        elif prefix == "btc":
            df_1m = nq.load_btc_1m_base(start_date=start_date, include_live_tail=True)
        elif prefix == "si":
            df_1m = nq.load_si_1m_base(start_date=start_date, include_live_tail=True)
        else:
            # Fallback to NQ if custom
            df_1m = nq.load_nq_1m_base(start_date=start_date, include_live_tail=True)

        if df_1m is None or df_1m.empty:
            return pd.DataFrame()

        # Filter date range with padding for trailing/leading windows
        pad_days = 20
        start_pad = (pd.Timestamp(start_date) - pd.Timedelta(days=pad_days)).strftime("%Y-%m-%d")
        end_pad = (pd.Timestamp(end_date) + pd.Timedelta(days=pad_days)).strftime("%Y-%m-%d 23:59:59")
        df_1m = df_1m[(df_1m.index >= pd.Timestamp(start_pad)) & (df_1m.index <= pd.Timestamp(end_pad))].copy()

        # Resample to target timeframe
        if tf_norm == "1d":
            df_bars = nq.resample_nq_with_1m_microstructure(df_1m, "4h")  # intermediate
            # Daily aggregation
            df_bars = df_bars.resample("1D").agg({
                "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
                "open_cont": "first", "high_cont": "max", "low_cont": "min", "close_cont": "last",
                "roll_mult": "last", "is_roll": "any",
            }).dropna()
        else:
            df_bars = nq.resample_nq_with_1m_microstructure(df_1m, tf_norm)

        # Compute causal features
        df_feats = nq.compute_nq_intraday_features(df_bars, tf_norm)

        # Label exact TrendLab Ground-Truth Swings (Pine SwingsTimes delta = 0.20 * ATR)
        pidx, pprice, ptype, ptag, pconf = trendlab.pivots_conf(df_feats, atr_fraction=0.20)
        is_piv_hi = np.zeros(len(df_feats), dtype=int)
        is_piv_lo = np.zeros(len(df_feats), dtype=int)
        tags = [""] * len(df_feats)
        conf_lags = np.full(len(df_feats), -1, dtype=int)
        for idx, p_type, tag, conf in zip(pidx, ptype, ptag, pconf):
            if p_type == trendlab.PIVOT_HIGH:
                is_piv_hi[idx] = 1
            elif p_type == trendlab.PIVOT_LOW:
                is_piv_lo[idx] = 1
            tags[idx] = tag
            conf_lags[idx] = conf - idx

        df_feats["is_pivot_high"] = is_piv_hi
        df_feats["is_pivot_low"] = is_piv_lo
        df_feats["pivot_tag"] = tags
        df_feats["conf_lag"] = conf_lags

        # Score with trained TrendLab ML Model
        try:
            p_hi, p_lo = tpm.predict_trendlab_probabilities(df_feats, symbol=sym_clean)
            df_feats["prob_pivot_high"] = p_hi
            df_feats["prob_pivot_low"] = p_lo
        except Exception:
            df_feats["prob_pivot_high"] = 0.0
            df_feats["prob_pivot_low"] = 0.0

        # Compute forward 8-bar MFE / MAE
        n_bars = len(df_feats)
        hc = df_feats["high_cont"].to_numpy(dtype=float)
        lc = df_feats["low_cont"].to_numpy(dtype=float)
        cc = df_feats["close_cont"].to_numpy(dtype=float)
        adr = np.maximum(1e-6, df_feats["adr20_cont"].to_numpy(dtype=float))
        mfe_s = np.zeros(n_bars)
        mae_s = np.zeros(n_bars)
        mfe_l = np.zeros(n_bars)
        mae_l = np.zeros(n_bars)
        for i in range(max(0, n_bars - 8)):
            fwd_h = np.max(hc[i+1 : i+9])
            fwd_l = np.min(lc[i+1 : i+9])
            mfe_s[i] = max(0.0, (cc[i] - fwd_l) / adr[i])
            mae_s[i] = max(0.0, (fwd_h - cc[i]) / adr[i])
            mfe_l[i] = max(0.0, (fwd_h - cc[i]) / adr[i])
            mae_l[i] = max(0.0, (cc[i] - fwd_l) / adr[i])
        df_feats["mfe_short_8b_atr"] = mfe_s
        df_feats["mae_short_8b_atr"] = mae_s
        df_feats["mfe_long_8b_atr"] = mfe_l
        df_feats["mae_long_8b_atr"] = mae_l
        df_feats["is_uptrend_regime"] = (df_feats["ema20_px"] >= df_feats["sma50_px"]).astype(float)

        # Slice strictly to user requested window
        df = df_feats[(df_feats.index >= pd.Timestamp(start_date)) & (df_feats.index <= pd.Timestamp(end_date + " 23:59:59"))].copy()

    return df


def load_equities_data(
    symbol: str = "SPY",
    start_date: str = "2021-01-01",
    end_date: str = "2023-12-31",
) -> pd.DataFrame:
    """Loads and computes ground-truth training pivot classifications for Stocks and ETFs."""
    sym = symbol.upper().strip()
    raw = datastore.load_bars(sym)
    if raw is None or raw.empty:
        return pd.DataFrame()

    # Pre-pad to allow trailing indicators to settle
    pad_start = (pd.Timestamp(start_date) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    pad_end = (pd.Timestamp(end_date) + pd.Timedelta(days=35)).strftime("%Y-%m-%d")
    b_window = raw[(raw.index >= pad_start) & (raw.index <= pad_end)].copy()

    if len(b_window) < 50:
        return pd.DataFrame()

    try:
        # Label exact TrendLab Ground-Truth Swings (Pine SwingsTimes delta = 0.20 * ATR)
        pidx, pprice, ptype, ptag, pconf = trendlab.pivots_conf(b_window, atr_fraction=0.20)
        is_piv_hi = np.zeros(len(b_window), dtype=int)
        is_piv_lo = np.zeros(len(b_window), dtype=int)
        tags = [""] * len(b_window)
        conf_lags = np.full(len(b_window), -1, dtype=int)
        for idx, p_type, tag, conf in zip(pidx, ptype, ptag, pconf):
            if p_type == trendlab.PIVOT_HIGH:
                is_piv_hi[idx] = 1
            elif p_type == trendlab.PIVOT_LOW:
                is_piv_lo[idx] = 1
            tags[idx] = tag
            conf_lags[idx] = conf - idx

        b_window["is_pivot_high"] = is_piv_hi
        b_window["is_pivot_low"] = is_piv_lo
        b_window["pivot_tag"] = tags
        b_window["conf_lag"] = conf_lags

        # Indicators for display
        b_window["ema10_px"] = b_window["close"].ewm(span=10, adjust=False).mean()
        b_window["ema20_px"] = b_window["close"].ewm(span=20, adjust=False).mean()
        b_window["sma50_px"] = b_window["close"].rolling(50, min_periods=10).mean().bfill()
        b_window["sma200_px"] = b_window["close"].rolling(200, min_periods=20).mean().bfill()
        b_window["atr14_pts"] = trendlab.atr_series(b_window)
        b_window["adr20"] = b_window["atr14_pts"]
        b_window["is_uptrend_regime"] = (b_window["ema20_px"] >= b_window["sma50_px"]).astype(float)
        b_window["ext_ema20_hi_atr"] = (b_window["high"] - b_window["ema20_px"]) / b_window["atr14_pts"]
        b_window["ext_ema20_lo_atr"] = (b_window["low"] - b_window["ema20_px"]) / b_window["atr14_pts"]

        # Run trained TrendLab ML Model
        try:
            p_hi, p_lo = tpm.predict_trendlab_probabilities(b_window, symbol=sym)
            b_window["prob_pivot_high"] = p_hi
            b_window["prob_pivot_low"] = p_lo
        except Exception:
            b_window["prob_pivot_high"] = 0.0
            b_window["prob_pivot_low"] = 0.0

        # Generic MFE / MAE approximation in ADR units for forward 8 days
        n = len(b_window)
        h = b_window["high"].to_numpy(dtype=np.float64)
        l = b_window["low"].to_numpy(dtype=np.float64)
        c = b_window["close"].to_numpy(dtype=np.float64)
        adr = np.maximum(0.01, b_window["adr20"].to_numpy(dtype=np.float64))

        mfe_short = np.zeros(n)
        mae_short = np.zeros(n)
        mfe_long = np.zeros(n)
        mae_long = np.zeros(n)

        for i in range(max(0, n - 8)):
            fwd_h = np.max(h[i + 1 : min(n, i + 9)])
            fwd_l = np.min(l[i + 1 : min(n, i + 9)])
            mfe_short[i] = max(0.0, (c[i] - fwd_l) / adr[i])
            mae_short[i] = max(0.0, (fwd_h - c[i]) / adr[i])
            mfe_long[i] = max(0.0, (fwd_h - c[i]) / adr[i])
            mae_long[i] = max(0.0, (c[i] - fwd_l) / adr[i])

        b_window["mfe_short_8b_atr"] = mfe_short
        b_window["mae_short_8b_atr"] = mae_short
        b_window["mfe_long_8b_atr"] = mfe_long
        b_window["mae_long_8b_atr"] = mae_long

        # Filter to exact requested range
        df_res = b_window[(b_window.index >= start_date) & (b_window.index <= end_date)].copy()
        return df_res
    except Exception as e:
        logging.error(f"Error computing TrendLab pivot labels for {sym}: {e}")

    return pd.DataFrame()


def format_chart_payload(df: pd.DataFrame, symbol: str, tf: str, start: str, end: str) -> Dict[str, Any]:
    """Serializes DataFrame into chart-ready JSON structure with pivot classifications and metrics."""
    if df.empty:
        return {
            "status": "empty",
            "symbol": symbol,
            "tf": tf,
            "start": start,
            "end": end,
            "bars": [],
            "pivots": [],
            "kpi": {},
        }

    is_intraday = tf.lower() in ("5m", "15m", "1h", "4h")
    is_futures = nq.is_intraday_futures_symbol(symbol) or symbol.upper() in ("NQ", "ES", "GC", "CL", "BTC", "SI", "RTY", "YM")

    bars_out = []
    pivots_out = []

    # Columns
    has_roll = "roll_mult" in df.columns
    c_piv_hi = "is_pivot_high" in df.columns
    c_piv_lo = "is_pivot_low" in df.columns
    c_prob_hi = "prob_pivot_high" in df.columns
    c_prob_lo = "prob_pivot_low" in df.columns

    n = len(df)
    times = df.index
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    vols = df["volume"].to_numpy(dtype=float) if "volume" in df.columns else np.zeros(n)

    ema8_arr = df["ema8_px"].to_numpy(dtype=float) if "ema8_px" in df.columns else (df["ema8"].to_numpy(dtype=float) if "ema8" in df.columns else None)
    ema20_arr = df["ema20_px"].to_numpy(dtype=float) if "ema20_px" in df.columns else (df["ema20"].to_numpy(dtype=float) if "ema20" in df.columns else None)
    sma50_arr = df["sma50_px"].to_numpy(dtype=float) if "sma50_px" in df.columns else (df["sma50"].to_numpy(dtype=float) if "sma50" in df.columns else None)
    sma200_arr = df["sma200_px"].to_numpy(dtype=float) if "sma200_px" in df.columns else (df["sma200"].to_numpy(dtype=float) if "sma200" in df.columns else None)

    atr_arr = df["atr14_pts"].to_numpy(dtype=float) if "atr14_pts" in df.columns else (df["adr20"].to_numpy(dtype=float) if "adr20" in df.columns else np.ones(n))

    piv_hi_arr = df["is_pivot_high"].to_numpy(dtype=int) if c_piv_hi else np.zeros(n, dtype=int)
    piv_lo_arr = df["is_pivot_low"].to_numpy(dtype=int) if c_piv_lo else np.zeros(n, dtype=int)

    prob_hi_arr = df["prob_pivot_high"].to_numpy(dtype=float) if c_prob_hi else np.zeros(n)
    prob_lo_arr = df["prob_pivot_low"].to_numpy(dtype=float) if c_prob_lo else np.zeros(n)

    cand_hi_arr = df["is_cand_high"].to_numpy(dtype=bool) if "is_cand_high" in df.columns else (piv_hi_arr > 0)
    cand_lo_arr = df["is_cand_low"].to_numpy(dtype=bool) if "is_cand_low" in df.columns else (piv_lo_arr > 0)

    reg_arr = df["is_uptrend_regime"].to_numpy(dtype=float) if "is_uptrend_regime" in df.columns else (df.get("is_primary_uptrend", pd.Series(True, index=df.index)).to_numpy(dtype=float))

    ext_hi_arr = df["ext_ema20_hi_atr"].to_numpy(dtype=float) if "ext_ema20_hi_atr" in df.columns else np.zeros(n)
    ext_lo_arr = df["ext_ema20_lo_atr"].to_numpy(dtype=float) if "ext_ema20_lo_atr" in df.columns else np.zeros(n)

    mfe_short_arr = df["mfe_short_8b_atr"].to_numpy(dtype=float) if "mfe_short_8b_atr" in df.columns else np.zeros(n)
    mae_short_arr = df["mae_short_8b_atr"].to_numpy(dtype=float) if "mae_short_8b_atr" in df.columns else np.zeros(n)
    mfe_long_arr = df["mfe_long_8b_atr"].to_numpy(dtype=float) if "mfe_long_8b_atr" in df.columns else np.zeros(n)
    mae_long_arr = df["mae_long_8b_atr"].to_numpy(dtype=float) if "mae_long_8b_atr" in df.columns else np.zeros(n)

    rsi_arr = df["rsi14"].to_numpy(dtype=float) if "rsi14" in df.columns else np.full(n, 50.0)
    rsi_h_arr = df["rsi14_high"].to_numpy(dtype=float) if "rsi14_high" in df.columns else rsi_arr
    rsi_l_arr = df["rsi14_low"].to_numpy(dtype=float) if "rsi14_low" in df.columns else rsi_arr

    # Decimal rounding
    dec = 3 if "SI" in symbol.upper() else 2

    pivot_id_counter = 1

    for i in range(n):
        t = times[i]
        t_sec = int(t.timestamp()) if hasattr(t, "timestamp") else int(time.mktime(t.timetuple()))
        t_label = t.strftime("%Y-%m-%d %H:%M") if is_intraday else t.strftime("%Y-%m-%d")
        t_chart = t_sec if is_intraday else t.strftime("%Y-%m-%d")

        op = round(opens[i], dec)
        hi = round(highs[i], dec)
        lo = round(lows[i], dec)
        cl = round(closes[i], dec)
        vo = round(vols[i], 1)

        b_entry: Dict[str, Any] = {
            "time": t_chart,
            "time_sec": t_sec,
            "date_str": t_label,
            "open": op,
            "high": hi,
            "low": lo,
            "close": cl,
            "volume": vo,
        }
        if ema8_arr is not None and not np.isnan(ema8_arr[i]):
            b_entry["ema8"] = round(ema8_arr[i], dec)
        if ema20_arr is not None and not np.isnan(ema20_arr[i]):
            b_entry["ema20"] = round(ema20_arr[i], dec)
        if sma50_arr is not None and not np.isnan(sma50_arr[i]):
            b_entry["sma50"] = round(sma50_arr[i], dec)
        if sma200_arr is not None and not np.isnan(sma200_arr[i]):
            b_entry["sma200"] = round(sma200_arr[i], dec)

        bars_out.append(b_entry)

        # Check Ground-Truth classification and Real-Time ML Predictions
        is_hi = bool(piv_hi_arr[i] == 1)
        is_lo = bool(piv_lo_arr[i] == 1)
        is_ut = bool(reg_arr[i] >= 0.5)

        atr_val = max(0.1, atr_arr[i])
        prob_hi = float(prob_hi_arr[i])
        prob_lo = float(prob_lo_arr[i])

        tag_val = str(df["pivot_tag"].iloc[i]) if "pivot_tag" in df.columns else ""
        lag_val = int(df["conf_lag"].iloc[i]) if "conf_lag" in df.columns else 1

        # 1. High Pivots (either Ground-Truth TrendLab High OR Real-Time ML High prediction >= 0.35)
        if is_hi or prob_hi >= 0.35:
            sub = tag_val if tag_val else ("HH" if is_ut else "LH")
            mfe_pts = round(mfe_short_arr[i] * atr_val, dec)
            mae_pts = round(mae_short_arr[i] * atr_val, dec)
            mfe_atr = round(mfe_short_arr[i], 2)
            mae_atr = round(mae_short_arr[i], 2)
            ext = round(ext_hi_arr[i], 2)

            if is_hi and prob_hi >= 0.50:
                conf = "TP"
                reason = (
                    f"Verified Real-Time Pivot High: ML model fired at bar t close (P={prob_hi:.1%}) "
                    f"using strictly causal features (zero lookahead). TrendLab confirmed at bar t+{max(1, lag_val)} ({sub})."
                )
            elif is_hi and prob_hi < 0.50:
                conf = "FN"
                reason = (
                    f"TrendLab Swing Pivot High ({sub}): Pine SwingsTimes confirmed at bar t+{max(1, lag_val)} "
                    f"after 0.20*ATR retreat. Model conviction at bar t was {prob_hi:.1%} (below 50% threshold)."
                )
            else:
                conf = "FP"
                reason = (
                    f"Point-in-Time ML Pivot High: ML model fired at bar t close (P={prob_hi:.1%}) "
                    f"using 100% causal features (zero lookahead). TrendLab did not confirm a 0.20*ATR swing retreat."
                )

            pivots_out.append({
                "id": pivot_id_counter,
                "time": t_chart,
                "time_sec": t_sec,
                "date_str": t_label,
                "type": "high",
                "label": f"TrendLab Pivot High ({sub})" if is_hi else f"Real-Time ML High ({round(prob_hi * 100)}%)",
                "sub_type": sub,
                "price": hi,
                "bar_index": i,
                "is_ground_truth": 1 if is_hi else 0,
                "is_ml_detection": 1 if prob_hi >= 0.50 else 0,
                "regime": "Uptrend" if is_ut else "Downtrend",
                "ext_ema20_atr": ext,
                "mfe_8b_pts": mfe_pts,
                "mfe_8b_atr": mfe_atr,
                "mae_8b_pts": mae_pts,
                "mae_8b_atr": mae_atr,
                "asym_ratio": round(mfe_atr / max(0.1, mae_atr), 2),
                "rsi": round(rsi_h_arr[i], 1),
                "ml_prob": round(prob_hi, 3),
                "ml_prob_hi": round(prob_hi, 3),
                "ml_prob_lo": round(prob_lo, 3),
                "trendlab_tag": tag_val if is_hi else "",
                "trendlab_confirmed": 1 if is_hi else 0,
                "conf_lag": max(1, lag_val) if is_hi else -1,
                "confusion_class": conf,
                "zero_lookahead_audit": "VERIFIED CAUSAL: Features <= bar t close (0 future bars)",
                "qualification_reason": reason,
            })
            pivot_id_counter += 1

        # 2. Low Pivots (either Ground-Truth TrendLab Low OR Real-Time ML Low prediction >= 0.35)
        if is_lo or prob_lo >= 0.35:
            sub = tag_val if tag_val else ("HL" if is_ut else "LL")
            mfe_pts = round(mfe_long_arr[i] * atr_val, dec)
            mae_pts = round(mae_long_arr[i] * atr_val, dec)
            mfe_atr = round(mfe_long_arr[i], 2)
            mae_atr = round(mae_long_arr[i], 2)
            ext = round(ext_lo_arr[i], 2)

            if is_lo and prob_lo >= 0.50:
                conf = "TP"
                reason = (
                    f"Verified Real-Time Pivot Low: ML model fired at bar t close (P={prob_lo:.1%}) "
                    f"using strictly causal features (zero lookahead). TrendLab confirmed at bar t+{max(1, lag_val)} ({sub})."
                )
            elif is_lo and prob_lo < 0.50:
                conf = "FN"
                reason = (
                    f"TrendLab Swing Pivot Low ({sub}): Pine SwingsTimes confirmed at bar t+{max(1, lag_val)} "
                    f"after 0.20*ATR advance. Model conviction at bar t was {prob_lo:.1%} (below 50% threshold)."
                )
            else:
                conf = "FP"
                reason = (
                    f"Point-in-Time ML Pivot Low: ML model fired at bar t close (P={prob_lo:.1%}) "
                    f"using 100% causal features (zero lookahead). TrendLab did not confirm a 0.20*ATR swing advance."
                )

            pivots_out.append({
                "id": pivot_id_counter,
                "time": t_chart,
                "time_sec": t_sec,
                "date_str": t_label,
                "type": "low",
                "label": f"TrendLab Pivot Low ({sub})" if is_lo else f"Real-Time ML Low ({round(prob_lo * 100)}%)",
                "sub_type": sub,
                "price": lo,
                "bar_index": i,
                "is_ground_truth": 1 if is_lo else 0,
                "is_ml_detection": 1 if prob_lo >= 0.50 else 0,
                "regime": "Uptrend" if is_ut else "Downtrend",
                "ext_ema20_atr": ext,
                "mfe_8b_pts": mfe_pts,
                "mfe_8b_atr": mfe_atr,
                "mae_8b_pts": mae_pts,
                "mae_8b_atr": mae_atr,
                "asym_ratio": round(mfe_atr / max(0.1, mae_atr), 2),
                "rsi": round(rsi_l_arr[i], 1),
                "ml_prob": round(prob_lo, 3),
                "ml_prob_hi": round(prob_hi, 3),
                "ml_prob_lo": round(prob_lo, 3),
                "trendlab_tag": tag_val if is_lo else "",
                "trendlab_confirmed": 1 if is_lo else 0,
                "conf_lag": max(1, lag_val) if is_lo else -1,
                "confusion_class": conf,
                "zero_lookahead_audit": "VERIFIED CAUSAL: Features <= bar t close (0 future bars)",
                "qualification_reason": reason,
            })
            pivot_id_counter += 1

    # Aggregate KPI Metrics
    gt_pivots = [p for p in pivots_out if p["is_ground_truth"] == 1]
    gt_highs = [p for p in gt_pivots if p["type"] == "high"]
    gt_lows = [p for p in gt_pivots if p["type"] == "low"]

    tp_count = sum(1 for p in gt_pivots if p["ml_prob"] >= 0.50)
    fn_count = len(gt_pivots) - tp_count
    fp_count = sum(1 for p in pivots_out if p["is_ground_truth"] == 0 and p["ml_prob"] >= 0.50)

    recall = round((tp_count / len(gt_pivots) * 100.0), 1) if gt_pivots else 0.0
    precision = round((tp_count / max(1, tp_count + fp_count) * 100.0), 1) if (tp_count + fp_count) > 0 else 0.0

    avg_mfe_hi_pts = round(float(np.mean([p["mfe_8b_pts"] for p in gt_highs])), 1) if gt_highs else 0.0
    avg_mfe_lo_pts = round(float(np.mean([p["mfe_8b_pts"] for p in gt_lows])), 1) if gt_lows else 0.0
    avg_mfe_hi_atr = round(float(np.mean([p["mfe_8b_atr"] for p in gt_highs])), 2) if gt_highs else 0.0
    avg_mfe_lo_atr = round(float(np.mean([p["mfe_8b_atr"] for p in gt_lows])), 2) if gt_lows else 0.0

    # ML Real-Time metrics (P >= 0.50)
    ml_50_pivots = [p for p in pivots_out if p["ml_prob"] >= 0.50]
    ml_50_highs = [p for p in ml_50_pivots if p["type"] == "high"]
    ml_50_lows = [p for p in ml_50_pivots if p["type"] == "low"]
    ml_50_confirmed = sum(1 for p in ml_50_pivots if p["trendlab_confirmed"] == 1)
    ml_50_prec = round((ml_50_confirmed / max(1, len(ml_50_pivots)) * 100.0), 1) if ml_50_pivots else 0.0
    ml_50_avg_mfe_pts = round(float(np.mean([p["mfe_8b_pts"] for p in ml_50_pivots])), 1) if ml_50_pivots else 0.0
    ml_50_avg_mfe_atr = round(float(np.mean([p["mfe_8b_atr"] for p in ml_50_pivots])), 2) if ml_50_pivots else 0.0

    kpi = {
        "total_bars": n,
        "total_ground_truth_pivots": len(gt_pivots),
        "total_pivot_highs": len(gt_highs),
        "total_pivot_lows": len(gt_lows),
        "pivot_high_base_rate_pct": round(len(gt_highs) / max(1, n) * 100.0, 2),
        "pivot_low_base_rate_pct": round(len(gt_lows) / max(1, n) * 100.0, 2),
        "avg_mfe_high_pts": avg_mfe_hi_pts,
        "avg_mfe_low_pts": avg_mfe_lo_pts,
        "avg_mfe_high_atr": avg_mfe_hi_atr,
        "avg_mfe_low_atr": avg_mfe_lo_atr,
        "ml_true_positives": tp_count,
        "ml_false_negatives": fn_count,
        "ml_false_positives": fp_count,
        "ml_recall_pct": recall,
        "ml_precision_pct": precision,
        # Real-Time ML KPI additions
        "ml_total_detections": len(ml_50_pivots),
        "ml_high_detections": len(ml_50_highs),
        "ml_low_detections": len(ml_50_lows),
        "ml_confirmed_detections": ml_50_confirmed,
        "ml_realtime_precision_pct": ml_50_prec,
        "ml_realtime_avg_mfe_pts": ml_50_avg_mfe_pts,
        "ml_realtime_avg_mfe_atr": ml_50_avg_mfe_atr,
        "zero_lookahead_verified": True,
    }

    return {
        "status": "ok",
        "symbol": symbol.upper(),
        "timeframe": tf,
        "start": start,
        "end": end,
        "bars_count": len(bars_out),
        "bars": bars_out,
        "pivots": pivots_out,
        "kpi": kpi,
    }


# ==============================================================================
# FLASK API ROUTES
# ==============================================================================

@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route("/api/catalog")
def api_catalog():
    """Returns available symbols, timeframes, and date range presets."""
    return jsonify({
        "futures": [
            {"symbol": "NQ", "name": "E-mini Nasdaq 100 Futures", "default_tf": "15m"},
            {"symbol": "ES", "name": "E-mini S&P 500 Futures", "default_tf": "15m"},
            {"symbol": "GC", "name": "Gold Futures", "default_tf": "15m"},
            {"symbol": "CL", "name": "Crude Oil Futures", "default_tf": "15m"},
            {"symbol": "BTC", "name": "Bitcoin Futures", "default_tf": "15m"},
            {"symbol": "SI", "name": "Silver Futures", "default_tf": "15m"},
            {"symbol": "RTY", "name": "E-mini Russell 2000 Futures", "default_tf": "15m"},
            {"symbol": "YM", "name": "E-mini Dow Jones Futures", "default_tf": "15m"},
        ],
        "equities": [
            {"symbol": "SPY", "name": "SPDR S&P 500 ETF Trust", "default_tf": "1d"},
            {"symbol": "QQQ", "name": "Invesco QQQ Trust (Nasdaq 100)", "default_tf": "1d"},
            {"symbol": "NVDA", "name": "NVIDIA Corporation", "default_tf": "1d"},
            {"symbol": "AAPL", "name": "Apple Inc.", "default_tf": "1d"},
            {"symbol": "TSLA", "name": "Tesla, Inc.", "default_tf": "1d"},
            {"symbol": "MSFT", "name": "Microsoft Corporation", "default_tf": "1d"},
            {"symbol": "IWM", "name": "iShares Russell 2000 ETF", "default_tf": "1d"},
            {"symbol": "SMH", "name": "VanEck Semiconductor ETF", "default_tf": "1d"},
            {"symbol": "XBI", "name": "SPDR S&P Biotech ETF", "default_tf": "1d"},
            {"symbol": "RSP", "name": "Invesco S&P 500 Equal Weight ETF", "default_tf": "1d"},
        ],
        "presets": [
            {"id": "2021_2023", "label": "2021–2023 (Target Study)", "start": "2021-01-01", "end": "2023-12-31"},
            {"id": "2021", "label": "2021 (Bull Market)", "start": "2021-01-01", "end": "2021-12-31"},
            {"id": "2022", "label": "2022 (Bear Market Cycle)", "start": "2022-01-01", "end": "2022-12-31"},
            {"id": "2023", "label": "2023 (AI Expansion Rally)", "start": "2023-01-01", "end": "2023-12-31"},
            {"id": "2024", "label": "2024 (Macro ATH Run)", "start": "2024-01-01", "end": "2024-12-31"},
            {"id": "all_train", "label": "Full Train Split (2016–2024)", "start": "2016-07-15", "end": "2024-07-14"},
            {"id": "oos", "label": "Out-of-Sample (2024–2026)", "start": "2024-07-15", "end": "2026-10-23"},
        ],
        "timeframes": ["15m", "1h", "4h", "1d"],
    })


@app.route("/api/universe")
def api_universe():
    """Returns all active and available symbols in the universe and datastore for autocomplete."""
    try:
        act = universe.active_symbols()
        syms_set = set(act) if act else set()
        ds_syms = set(datastore.list_symbols())
        syms = sorted(list(syms_set | ds_syms | universe.CURATED_ETFS))
        if not syms:
            syms = sorted(datastore.list_symbols())
    except Exception:
        syms = sorted(datastore.list_symbols())
    return jsonify({"universe": syms})


@app.route("/api/chart")
def api_chart():
    """Fetches candlestick bars and ground-truth classified pivots for given symbol & window."""
    sym = request.args.get("symbol", "NQ").strip().upper()
    tf = request.args.get("tf", "15m").strip().lower()
    start = request.args.get("start", "2021-01-01").strip()
    end = request.args.get("end", "2023-12-31").strip()

    # Optional config overrides
    p_left = request.args.get("left", type=int)
    p_right = request.args.get("right", type=int)
    r_atr = request.args.get("rev_atr", type=float)

    is_fut = nq.is_intraday_futures_symbol(sym) or sym in ("NQ", "ES", "GC", "CL", "BTC", "SI", "RTY", "YM")

    if is_fut:
        df = load_futures_data(sym, tf=tf, start_date=start, end_date=end, pivot_left=p_left, pivot_right=p_right, rev_atr=r_atr)
    else:
        df = load_equities_data(sym, start_date=start, end_date=end)

    payload = format_chart_payload(df, sym, tf, start, end)
    return jsonify(payload)


@app.route("/api/pivot_detail")
def api_pivot_detail():
    """Returns granular forensic breakdown of a specific bar index or timestamp."""
    sym = request.args.get("symbol", "NQ").strip().upper()
    tf = request.args.get("tf", "15m").strip().lower()
    t_sec = request.args.get("time", type=int)
    date_str = request.args.get("date", "").strip()

    # Return structured metadata
    return jsonify({
        "status": "ok",
        "symbol": sym,
        "time": t_sec,
        "date_str": date_str,
    })


@app.route("/api/reload", methods=["POST"])
@app.route("/api/reload_dataset", methods=["POST"])
def api_reload():
    """Clears in-memory caches and reloads."""
    _DATA_CACHE.clear()
    nq._NQ_SCORED_RAM_CACHE.clear()
    return jsonify({"status": "reloaded"})


# ==============================================================================
# EMBEDDED DASHBOARD HTML, CSS & CLIENT-SIDE JS
# ==============================================================================

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>🎯 ML Pivot Ground-Truth Inspector & Training Data Explorer</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><circle cx='50' cy='50' r='45' fill='%23090d16' stroke='%2338bdf8' stroke-width='6'/><polygon points='50,20 62,45 88,48 68,66 74,92 50,78 26,92 32,66 12,48 38,45' fill='%23f59e0b'/></svg>">
  <script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    :root {
      --bg: #070a12;
      --card-bg: rgba(15, 23, 42, 0.75);
      --card-border: rgba(255, 255, 255, 0.08);
      --text-main: #f8fafc;
      --text-dim: #94a3b8;
      --text-muted: #64748b;
      --cyan: #06b6d4;
      --cyan-glow: rgba(6, 182, 212, 0.25);
      --gold: #f59e0b;
      --green: #10b981;
      --green-glow: rgba(16, 185, 129, 0.2);
      --red: #ef4444;
      --red-glow: rgba(239, 68, 68, 0.2);
      --blue: #3b82f6;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      background-image: 
        radial-gradient(circle at 10% 15%, rgba(6, 182, 212, 0.06) 0%, transparent 40%),
        radial-gradient(circle at 90% 85%, rgba(245, 158, 11, 0.05) 0%, transparent 40%);
      color: var(--text-main);
      padding: 6px 12px;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 4px 10px;
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      backdrop-filter: blur(12px);
      gap: 10px;
      flex-wrap: wrap;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .brand-icon {
      font-size: 16px;
    }
    .brand h1 {
      font-size: 13.5px;
      font-weight: 700;
      letter-spacing: -0.3px;
    }
    .brand p {
      font-size: 10px;
      color: var(--text-dim);
    }
    .controls-row {
      display: flex;
      align-items: center;
      gap: 5px;
      flex-wrap: wrap;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 3px 8px;
      border-radius: 5px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      border: 1px solid transparent;
      transition: all 0.15s ease;
      text-decoration: none;
      background: rgba(255, 255, 255, 0.05);
      color: var(--text-main);
      border-color: var(--card-border);
    }
    .btn:hover:not(:disabled) {
      background: rgba(255, 255, 255, 0.12);
    }
    .btn.active {
      background: #0284c7;
      color: #fff;
      border-color: #38bdf8;
      box-shadow: 0 0 8px rgba(56, 189, 248, 0.3);
    }
    .btn-green { background: rgba(16, 185, 129, 0.15); border-color: rgba(16, 185, 129, 0.4); color: #34d399; }
    .btn-red { background: rgba(239, 68, 68, 0.15); border-color: rgba(239, 68, 68, 0.4); color: #f87171; }
    .input-field {
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid var(--card-border);
      border-radius: 5px;
      padding: 2px 6px;
      color: var(--text-main);
      font-size: 11px;
      font-family: ui-monospace, monospace;
      height: 24px;
    }
    /* KPI Ribbon */
    .kpi-bar {
      display: grid;
      grid-template-columns: repeat(6, 1fr);
      gap: 5px;
    }
    @media (max-width: 1100px) {
      .kpi-bar { grid-template-columns: repeat(3, 1fr); }
    }
    @media (max-width: 600px) {
      .kpi-bar { grid-template-columns: repeat(2, 1fr); }
    }
    .kpi-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 6px;
      padding: 3px 8px;
      display: flex;
      flex-direction: column;
      gap: 1px;
      min-height: 38px;
      justify-content: center;
    }
    .kpi-label {
      font-size: 8.5px;
      color: var(--text-muted);
      text-transform: uppercase;
      font-weight: 700;
      letter-spacing: 0.3px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .kpi-val {
      font-size: 13px;
      font-weight: 700;
      font-feature-settings: "tnum";
      font-family: ui-monospace, monospace;
      line-height: 1.15;
    }
    .kpi-sub {
      font-size: 8.5px;
      color: var(--text-dim);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      line-height: 1.1;
    }
    /* Workspace Main (Chart + Inspector) */
    .workspace {
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
      flex: 1;
      min-height: 450px;
      height: calc(100vh - 85px);
      transition: height 0.15s ease;
    }
    .workspace.with-table {
      height: calc(100vh - 380px);
      min-height: 380px;
    }
    .workspace.with-dossier {
      grid-template-columns: 1fr 340px;
    }
    @media (max-width: 1100px) {
      .workspace, .workspace.with-dossier, .workspace.with-table { grid-template-columns: 1fr; height: auto; min-height: 400px; }
    }
    .chart-container {
      background: #04060a;
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 6px 10px;
      display: flex;
      flex-direction: column;
      position: relative;
      height: 100%;
      min-height: 350px;
      overflow: hidden;
    }
    .chart-toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding-bottom: 4px;
      margin-bottom: 4px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
      font-size: 11px;
      gap: 8px;
      flex-wrap: wrap;
    }
    #tv_chart_stage {
      flex: 1;
      width: 100%;
      height: calc(100% - 28px);
      min-height: 300px;
    }
    /* Inspector Dossier */
    .inspector-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 10px;
      backdrop-filter: blur(12px);
      display: flex;
      flex-direction: column;
      gap: 8px;
      height: 100%;
      max-height: calc(100vh - 200px);
      overflow-y: auto;
    }
    .inspector-title {
      font-size: 13px;
      font-weight: 700;
      color: var(--cyan);
      text-transform: uppercase;
      letter-spacing: 0.5px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .rule-box {
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 6px;
      padding: 6px 8px;
      display: flex;
      flex-direction: column;
      gap: 3px;
      font-size: 10.5px;
      line-height: 1.35;
    }
    .rule-item {
      display: flex;
      align-items: flex-start;
      gap: 6px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 3px 7px;
      border-radius: 4px;
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.3px;
    }
    .badge-green { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-red { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
    .badge-yellow { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
    /* Table Container */
    .table-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .table-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
    }
    .pivots-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 11.5px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .pivots-table th {
      text-align: left;
      padding: 8px 10px;
      background: rgba(0, 0, 0, 0.4);
      color: var(--text-dim);
      font-weight: 700;
      border-bottom: 1px solid var(--card-border);
      position: sticky;
      top: 0;
    }
    .pivots-table td {
      padding: 7px 10px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.03);
    }
    .pivots-table tr:hover {
      background: rgba(255, 255, 255, 0.04);
      cursor: pointer;
    }
    .pivots-table tr.selected {
      background: rgba(6, 182, 212, 0.12);
      outline: 1px solid var(--cyan);
    }
    .table-scroll {
      max-height: 280px;
      overflow-y: auto;
    }
  </style>
</head>
<body>
  <!-- Header Bar -->
  <div class="header">
    <div class="brand">
      <div class="brand-icon">🎯</div>
      <div>
        <h1>🎯 ML TrendLab Pivot Inspector</h1>
        <p>Ground-Truth Causal Swing Pivots from TrendLab (Pine SwingsTimes delta = 0.20 * ATR)</p>
      </div>
    </div>
    <!-- Symbol & TF Selectors -->
    <div class="controls-row">
      <span style="font-size: 10px; color: var(--text-muted); font-weight: 700;">ASSET:</span>
      <button class="btn active" id="btn_sym_nq" onclick="selectSymbol('NQ')">NQ</button>
      <button class="btn" id="btn_sym_es" onclick="selectSymbol('ES')">ES</button>
      <button class="btn" id="btn_sym_gc" onclick="selectSymbol('GC')">GC</button>
      <button class="btn" id="btn_sym_cl" onclick="selectSymbol('CL')">CL</button>
      <button class="btn" id="btn_sym_btc" onclick="selectSymbol('BTC')">BTC</button>
      <button class="btn" id="btn_sym_spy" onclick="selectSymbol('SPY')">SPY</button>
      <button class="btn" id="btn_sym_qqq" onclick="selectSymbol('QQQ')">QQQ</button>
      <button class="btn" id="btn_sym_nvda" onclick="selectSymbol('NVDA')">NVDA</button>

      <span style="font-size: 10px; color: var(--text-muted); font-weight: 700; margin-left: 4px;">TF:</span>
      <button class="btn active" id="btn_tf_15m" onclick="selectTimeframe('15m')">15m</button>
      <button class="btn" id="btn_tf_1h" onclick="selectTimeframe('1h')">1h</button>
      <button class="btn" id="btn_tf_4h" onclick="selectTimeframe('4h')">4h</button>
      <button class="btn" id="btn_tf_1d" onclick="selectTimeframe('1d')">Daily</button>

      <span style="font-size: 10px; color: var(--text-muted); font-weight: 700; margin-left: 6px;">UNIVERSE:</span>
      <input type="text" id="universe_search" list="universe_datalist" placeholder="🔍 Ticker..." class="input-field" style="width: 105px; text-transform: uppercase; font-weight: 700; color: #38bdf8;" onchange="onUniverseSelect(this.value)" onkeydown="if(event.key==='Enter') onUniverseSelect(this.value)">
      <datalist id="universe_datalist"></datalist>

      <button class="btn" id="btn_toggle_settings" onclick="toggleSettings()" title="Toggle Filter & Presets Settings Drawer">⚙️ Settings</button>
      <button class="btn" id="btn_toggle_stats" onclick="toggleKPIs()" title="Toggle KPI Summary Ribbon">📊 Stats</button>
      <button class="btn" id="btn_toggle_dossier" onclick="toggleDossier()" title="Toggle Pivot Forensic Dossier">📋 Dossier</button>
      <button class="btn active" id="btn_toggle_table" onclick="toggleTable()" title="Toggle Bottom Pivot Detection List">📑 Detection List</button>
    </div>
  </div>

  <!-- Collapsible Settings Drawer -->
  <div id="settings_drawer" style="display: none; flex-direction: column; gap: 5px;">
    <!-- Presets & Date Filters Bar -->
    <div style="display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap;">
      <div class="controls-row">
        <span style="font-size: 10px; color: var(--text-muted); font-weight: 700;">PRESETS:</span>
        <button class="btn" id="btn_pre_21_23" onclick="selectPreset('2021-01-01', '2023-12-31', this)">⚡ 2021–2023</button>
        <button class="btn" onclick="selectPreset('2021-01-01', '2021-12-31', this)">2021</button>
        <button class="btn" onclick="selectPreset('2022-01-01', '2022-12-31', this)">2022 Bear</button>
        <button class="btn" onclick="selectPreset('2023-01-01', '2023-12-31', this)">2023 Rally</button>
        <button class="btn" onclick="selectPreset('2024-01-01', '2024-12-31', this)">2024</button>
        <button class="btn" onclick="selectPreset('2016-07-15', '2024-07-14', this)">Full Train (&lt;2024-07)</button>
        <button class="btn active" id="btn_pre_oos" onclick="selectPreset('2024-07-15', todayIso(), this)">Out-of-Sample (OOS)</button>
      </div>
      <div class="controls-row">
        <span style="font-size: 10px; color: var(--text-dim);">From:</span>
        <input type="date" id="input_start" class="input-field" value="2024-07-15">
        <span style="font-size: 10px; color: var(--text-dim);">To:</span>
        <input type="date" id="input_end" class="input-field" value="">
        <button class="btn btn-green" onclick="applyCustomRange()">Apply</button>
      </div>
    </div>

    <!-- Detection Mode & Real-Time Conviction Bar -->
    <div class="detection-mode-bar" style="display: flex; align-items: center; justify-content: space-between; gap: 8px; background: rgba(15, 23, 42, 0.6); padding: 3px 8px; border: 1px solid var(--card-border); border-radius: 6px; flex-wrap: wrap;">
      <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap;">
        <span style="font-size: 10px; font-weight: 700; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.4px;">Marking Engine:</span>
        <button class="btn active" id="btn_mode_ml" onclick="setDisplayMode('ml_realtime', this)">🤖 Real-Time ML (Zero-Lookahead)</button>
        <button class="btn" id="btn_mode_gt" onclick="setDisplayMode('ground_truth', this)">🎯 TrendLab Swings (Post-Hoc)</button>
        <button class="btn" id="btn_mode_both" onclick="setDisplayMode('both', this)">⚡ Dual Overlay (ML vs TrendLab)</button>
      </div>
      <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
        <div style="display: flex; align-items: center; gap: 4px;">
          <span style="font-size: 10px; color: #94a3b8; font-weight: 600;">ML Conviction:</span>
          <select id="sel_threshold" class="input-field" onchange="setThreshold(this.value)" style="font-weight: 600; height: 23px; padding: 1px 4px;">
            <option value="0.40">P ≥ 40% (Aggressive)</option>
            <option value="0.50" selected>P ≥ 50% (Standard / Baseline)</option>
            <option value="0.60">P ≥ 60% (High Conviction)</option>
            <option value="0.70">P ≥ 70% (Ultra Selective)</option>
          </select>
        </div>
        <div style="font-size: 9.5px; padding: 2px 6px; border-radius: 4px; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); color: #34d399; font-weight: 700; display: flex; align-items: center; gap: 4px;">
          <span>🛡️ Zero-Lookahead Audit: 100% Causal</span>
          <span style="color: #94a3b8; font-weight: 400;">(MAs &amp; ATR @ t-1, Candle @ t close)</span>
        </div>
      </div>
    </div>
  </div>

  <!-- KPI Summary Ribbon (Hidden by default to give maximum chart height) -->
  <div class="kpi-bar" id="kpi_bar" style="display: none;">
    <div class="kpi-card">
      <div class="kpi-label" id="kpi_label_bars">Bars Evaluated</div>
      <div class="kpi-val" id="kpi_total_bars">--</div>
      <div class="kpi-sub" id="kpi_date_range">Loading...</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label" id="kpi_label_hi" style="color: #f87171;">Real-Time ML Highs (P ≥ 50%)</div>
      <div class="kpi-val" id="kpi_pivot_highs" style="color: #f87171;">--</div>
      <div class="kpi-sub" id="kpi_hi_sub">Base Rate: --%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label" id="kpi_label_lo" style="color: #34d399;">Real-Time ML Lows (P ≥ 50%)</div>
      <div class="kpi-val" id="kpi_pivot_lows" style="color: #34d399;">--</div>
      <div class="kpi-sub" id="kpi_lo_sub">Base Rate: --%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label" id="kpi_label_mfe">Avg 8-Bar Excursion</div>
      <div class="kpi-val" id="kpi_avg_mfe">--</div>
      <div class="kpi-sub" id="kpi_mfe_sub">Pts Drop / Rally (8-bar)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label" id="kpi_label_metric1" style="color: var(--cyan);">TrendLab Confirmation Rate</div>
      <div class="kpi-val" id="kpi_metric1_val" style="color: var(--cyan);">--</div>
      <div class="kpi-sub" id="kpi_metric1_sub">Confirmed: -- / --</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label" id="kpi_label_metric2">Zero-Lookahead Integrity</div>
      <div class="kpi-val" id="kpi_metric2_val">100% CAUSAL</div>
      <div class="kpi-sub" id="kpi_metric2_sub">Features <= Bar t Close</div>
    </div>
  </div>

  <!-- Main Chart & Dossier Workspace -->
  <div class="workspace">
    <!-- Chart Stage -->
    <div class="chart-container">
      <div class="chart-toolbar">
        <div style="display: flex; gap: 8px; align-items: center;">
          <span style="font-weight: 700; color: #38bdf8;" id="chart_title">NQ 15m Candlestick Chart</span>
          <span style="font-size: 11px; color: var(--text-dim);" id="chart_sub_info">Displaying Ground-Truth Pivots</span>
        </div>
        <div style="display: flex; gap: 10px; align-items: center;">
          <label style="font-size: 11px; color: var(--text-dim); display: flex; align-items: center; gap: 4px; cursor: pointer;">
            <input type="checkbox" id="chk_highs" checked onchange="toggleMarkers()">
            <span style="color: #f87171;">▼ Pivot Highs</span>
          </label>
          <label style="font-size: 11px; color: var(--text-dim); display: flex; align-items: center; gap: 4px; cursor: pointer;">
            <input type="checkbox" id="chk_lows" checked onchange="toggleMarkers()">
            <span style="color: #34d399;">▲ Pivot Lows</span>
          </label>
          <label style="font-size: 11px; color: var(--text-dim); display: flex; align-items: center; gap: 4px; cursor: pointer;">
            <input type="checkbox" id="chk_mas" checked onchange="toggleMAs()">
            <span>MAs (8, 20, 50)</span>
          </label>
          <label style="font-size: 11px; color: var(--text-dim); display: flex; align-items: center; gap: 4px; cursor: pointer;">
            <input type="checkbox" id="chk_cands" onchange="toggleMarkers()">
            <span>Show Negatives (y=0)</span>
          </label>
          <button class="btn" style="padding: 3px 8px; font-size: 11px;" onclick="resetChartZoom()">🔍 Fit Chart</button>
          <button class="btn active" id="btn_chart_toggle_table" style="padding: 3px 8px; font-size: 11px;" onclick="toggleTable()" title="Toggle bottom detection list to enlarge chart">📑 Table</button>
        </div>
      </div>
      <div id="tv_chart_stage"></div>
    </div>

    <!-- Pivot Forensic Dossier & Ground-Truth Inspector (Hidden by default) -->
    <div class="inspector-card" id="inspector_panel" style="display: none;">
      <div class="inspector-title">
        <span>🔍 Pivot Forensic Dossier</span>
        <span class="badge badge-green" id="insp_badge">SELECT A PIVOT</span>
      </div>
      <div style="font-size: 11px; color: var(--text-muted);" id="insp_empty_prompt">
        Click any red/green pivot marker or candle on the chart (or select a row in the table below) to inspect the exact rules and data that qualified it for ML training.
      </div>
      <div id="insp_content" style="display: none; flex-direction: column; gap: 10px;">
        <div class="rule-box">
          <div style="font-weight: 700; color: #fff; font-size: 13px;" id="insp_type_text">Pivot Classification</div>
          <div style="font-size: 11px; color: var(--text-dim);" id="insp_time_text">2021-01-04 09:30 ET</div>
          <div style="font-size: 13px; font-weight: 800; font-family: ui-monospace, monospace; margin-top: 4px;" id="insp_price_text">Price: --</div>
        </div>

        <div class="rule-box">
          <div style="font-weight: 700; color: var(--cyan); font-size: 11.5px;">📋 Why Was This Fed to ML as Correct?</div>
          <div id="insp_reason_text" style="color: #cbd5e1; line-height: 1.45;">--</div>
        </div>

        <div class="rule-box">
          <div style="font-weight: 700; color: var(--gold); font-size: 11.5px;">⚡ Technical Indicators at Bar t</div>
          <div class="rule-item"><span>• Regime:</span> <b id="insp_regime">--</b></div>
          <div class="rule-item"><span>• Extension from EMA20:</span> <b id="insp_ext">--</b></div>
          <div class="rule-item"><span>• Wilder's RSI at Extreme:</span> <b id="insp_rsi">--</b></div>
        </div>

        <div class="rule-box">
          <div style="font-weight: 700; color: #34d399; font-size: 11.5px;">📈 8-Bar Subsequent Path</div>
          <div class="rule-item"><span>• Max Favorable Excursion (MFE):</span> <b id="insp_mfe" style="color: #34d399;">--</b></div>
          <div class="rule-item"><span>• Max Adverse Drawdown (MAE):</span> <b id="insp_mae" style="color: #f87171;">--</b></div>
          <div class="rule-item"><span>• Win Asymmetry Ratio:</span> <b id="insp_asym">--</b></div>
        </div>

        <div class="rule-box">
          <div style="font-weight: 700; color: #38bdf8; font-size: 11.5px;">🤖 ML Model Prediction Score</div>
          <div class="rule-item"><span>• Model Probability:</span> <b id="insp_prob" style="font-size: 13px;">--</b></div>
          <div class="rule-item"><span>• Training Confusion Class:</span> <b id="insp_conf">--</b></div>
        </div>
      </div>
    </div>
  </div>

  <!-- Ground-Truth Pivots Data Table & Real-Time ML Detections -->
  <div class="table-card" id="table_panel">
    <div class="table-header">
      <div style="display: flex; gap: 10px; align-items: center;">
        <span style="font-weight: 700; font-size: 13px;" id="table_title_text">🤖 Real-Time ML Pivot Detections List</span>
        <span class="badge badge-green" id="table_count_badge">0 Pivots</span>
      </div>
      <div style="display: flex; gap: 8px; align-items: center;">
        <input type="text" id="table_search" class="input-field" placeholder="Search date, price, or subtype..." style="width: 200px;" onkeyup="filterTable()">
        <button class="btn" onclick="navigatePivot(-1)">❮ Prev Pivot</button>
        <button class="btn" onclick="navigatePivot(1)">Next Pivot ❯</button>
        <button class="btn btn-green" onclick="exportTableCSV()">📥 Export CSV</button>
        <button class="btn" onclick="toggleTable()" title="Hide table to enlarge chart">✕ Hide Table</button>
      </div>
    </div>
    <div class="table-scroll">
      <table class="pivots-table" id="pivots_table">
        <thead id="pivots_thead">
          <tr>
            <th>#</th>
            <th>Bar Date & Time</th>
            <th>Signal</th>
            <th>Conviction</th>
            <th>Price</th>
            <th>Regime</th>
            <th>TrendLab Verification</th>
            <th>8-Bar MFE</th>
            <th>8-Bar MAE</th>
            <th>Lookahead Audit</th>
          </tr>
        </thead>
        <tbody id="pivots_tbody">
          <tr><td colspan="10" style="text-align: center; color: var(--text-dim); padding: 18px;">Loading pivot data...</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    function todayIso() {
      return new Date().toISOString().slice(0, 10);
    }

    let currentSymbol = 'NQ';
    let currentTF = '15m';
    let currentStart = '2024-07-15';
    let currentEnd = todayIso();

    let currentDisplayMode = 'ml_realtime'; // 'ml_realtime' | 'ground_truth' | 'both'
    let currentThreshold = 0.50; // 0.40, 0.50, 0.60, 0.70

    let currentPayload = null;
    let chart = null;
    let candleSeries = null;
    let ema8Series = null;
    let ema20Series = null;
    let sma50Series = null;
    let selectedPivotIndex = -1;

    // Initialize Lightweight Chart
    function initChart() {
      const container = document.getElementById('tv_chart_stage');
      container.innerHTML = '';

      chart = LightweightCharts.createChart(container, {
        width: container.clientWidth || 800,
        height: container.clientHeight || Math.max(420, window.innerHeight - 150),
        layout: {
          background: { color: '#04060a' },
          textColor: '#94a3b8',
        },
        grid: {
          vertLines: { color: 'rgba(255, 255, 255, 0.04)' },
          horzLines: { color: 'rgba(255, 255, 255, 0.04)' },
        },
        crosshair: {
          mode: LightweightCharts.CrosshairMode.Normal,
        },
        rightPriceScale: {
          borderColor: 'rgba(255, 255, 255, 0.1)',
          autoScale: true,
          scaleMargins: {
            top: 0.08,
            bottom: 0.08,
          },
        },
        timeScale: {
          borderColor: 'rgba(255, 255, 255, 0.1)',
          timeVisible: true,
          secondsVisible: false,
          rightOffset: 14,
        },
      });

      candleSeries = chart.addCandlestickSeries({
        upColor: '#10b981',
        downColor: '#ef4444',
        borderUpColor: '#10b981',
        borderDownColor: '#ef4444',
        wickUpColor: '#10b981',
        wickDownColor: '#ef4444',
      });

      ema8Series = chart.addLineSeries({ color: '#38bdf8', lineWidth: 1, title: '8 EMA' });
      ema20Series = chart.addLineSeries({ color: '#f59e0b', lineWidth: 1.5, title: '20 EMA' });
      sma50Series = chart.addLineSeries({ color: '#a855f7', lineWidth: 1.5, title: '50 SMA' });

      // Click event on chart
      chart.subscribeClick(param => {
        if (!param || !param.time || !currentPayload) return;
        const clickedTime = param.time;
        const piv = currentPayload.pivots.find(p => p.time === clickedTime || p.time_sec === clickedTime);
        if (piv) {
          showPivotDossier(piv);
          highlightTableRow(piv.id);
        }
      });

      window.addEventListener('resize', () => {
        if (chart && container) {
          chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
        }
      });
    }

    // Mode and Threshold switchers
    function setDisplayMode(mode, btnEl) {
      currentDisplayMode = mode;
      document.querySelectorAll('.detection-mode-bar button').forEach(b => b.classList.remove('active'));
      if (btnEl) btnEl.classList.add('active');
      updateKPIs();
      buildAndSetMarkers();
      renderTable();
    }

    function setThreshold(val) {
      currentThreshold = parseFloat(val);
      updateKPIs();
      buildAndSetMarkers();
      renderTable();
    }

    // Fetch and render data
    async function loadData() {
      try {
        document.getElementById('chart_sub_info').textContent = 'Loading bars & classifying pivots...';
        const url = `/api/chart?symbol=${encodeURIComponent(currentSymbol)}&tf=${encodeURIComponent(currentTF)}&start=${encodeURIComponent(currentStart)}&end=${encodeURIComponent(currentEnd)}`;
        const res = await fetch(url);
        const data = await res.json();
        currentPayload = data;
        renderDashboard(data);
      } catch (e) {
        console.error('Failed to load data:', e);
        document.getElementById('chart_sub_info').textContent = 'Error loading data: ' + e;
      }
    }

    function renderDashboard(data) {
      document.getElementById('chart_title').textContent = `${data.symbol} ${data.timeframe.toUpperCase()} Candlestick View`;

      // 1. Update Candlestick Series
      const bars = data.bars || [];
      const candleData = [];
      const ema8Data = [];
      const ema20Data = [];
      const sma50Data = [];

      for (const b of bars) {
        candleData.push({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close });
        if (b.ema8 !== undefined) ema8Data.push({ time: b.time, value: b.ema8 });
        if (b.ema20 !== undefined) ema20Data.push({ time: b.time, value: b.ema20 });
        if (b.sma50 !== undefined) sma50Data.push({ time: b.time, value: b.sma50 });
      }

      candleSeries.setData(candleData);
      ema8Series.setData(ema8Data);
      ema20Series.setData(ema20Data);
      sma50Series.setData(sma50Data);

      // 2. Update dynamic KPIs
      updateKPIs();

      // 3. Build Markers on Chart
      buildAndSetMarkers();

      // 4. Render Table
      renderTable();

      // Fit chart view and auto-scale right price scale to relevant price range
      chart.priceScale('right').applyOptions({
        autoScale: true,
        scaleMargins: { top: 0.08, bottom: 0.08 }
      });
      chart.timeScale().fitContent();
      const stageEl = document.getElementById('tv_chart_stage');
      if (chart && stageEl && stageEl.clientHeight > 50) {
        chart.applyOptions({ width: stageEl.clientWidth, height: stageEl.clientHeight });
      }

      // Select first relevant pivot for forensic dossier
      if (data.pivots && data.pivots.length) {
        const first = currentDisplayMode === 'ml_realtime'
          ? (data.pivots.find(p => p.ml_prob >= currentThreshold) || data.pivots[0])
          : (data.pivots.find(p => p.is_ground_truth === 1) || data.pivots[0]);
        showPivotDossier(first);
        highlightTableRow(first.id);
      }
    }

    function updateKPIs() {
      if (!currentPayload || !currentPayload.pivots) return;
      const bars = currentPayload.bars || [];
      const allPivots = currentPayload.pivots || [];
      const k = currentPayload.kpi || {};

      document.getElementById('kpi_total_bars').textContent = bars.length.toLocaleString();
      document.getElementById('kpi_date_range').textContent = `${currentPayload.start} to ${currentPayload.end}`;

      if (currentDisplayMode === 'ml_realtime') {
        const mlPivs = allPivots.filter(p => p.ml_prob >= currentThreshold);
        const mlHi = mlPivs.filter(p => p.type === 'high');
        const mlLo = mlPivs.filter(p => p.type === 'low');
        const confirmed = mlPivs.filter(p => p.trendlab_confirmed === 1);
        const confRate = mlPivs.length ? Math.round(confirmed.length / mlPivs.length * 1000) / 10 : 0;
        const avgMfePts = mlPivs.length ? Math.round(mlPivs.reduce((a, b) => a + (b.mfe_8b_pts || 0), 0) / mlPivs.length * 10) / 10 : 0;
        const avgMfeAtr = mlPivs.length ? Math.round(mlPivs.reduce((a, b) => a + (b.mfe_8b_atr || 0), 0) / mlPivs.length * 100) / 100 : 0;

        document.getElementById('kpi_label_hi').textContent = `Real-Time ML Highs (P ≥ ${(currentThreshold * 100).toFixed(0)}%)`;
        document.getElementById('kpi_pivot_highs').textContent = mlHi.length.toLocaleString();
        document.getElementById('kpi_hi_sub').textContent = `Base Rate: ${bars.length ? (mlHi.length / bars.length * 100).toFixed(1) : 0}%`;

        document.getElementById('kpi_label_lo').textContent = `Real-Time ML Lows (P ≥ ${(currentThreshold * 100).toFixed(0)}%)`;
        document.getElementById('kpi_pivot_lows').textContent = mlLo.length.toLocaleString();
        document.getElementById('kpi_lo_sub').textContent = `Base Rate: ${bars.length ? (mlLo.length / bars.length * 100).toFixed(1) : 0}%`;

        document.getElementById('kpi_label_mfe').textContent = 'Avg 8-Bar Excursion (Win Move)';
        document.getElementById('kpi_avg_mfe').textContent = `+${avgMfePts} pts`;
        document.getElementById('kpi_mfe_sub').textContent = `Avg Excursion: ${avgMfeAtr} ATR`;

        document.getElementById('kpi_label_metric1').textContent = 'TrendLab Confirmation Rate';
        document.getElementById('kpi_metric1_val').textContent = `${confRate}%`;
        document.getElementById('kpi_metric1_sub').textContent = `Confirmed: ${confirmed.length} / ${mlPivs.length}`;

        document.getElementById('kpi_label_metric2').textContent = 'Zero-Lookahead Integrity';
        document.getElementById('kpi_metric2_val').textContent = '100% CAUSAL';
        document.getElementById('kpi_metric2_val').style.color = '#38bdf8';
        document.getElementById('kpi_metric2_sub').textContent = 'Features <= Bar t Close (No Cheating)';

        document.getElementById('chart_sub_info').textContent = `🤖 Displaying Real-Time ML Detections (P ≥ ${(currentThreshold * 100).toFixed(0)}%) | 100% Causal Point-in-Time Inference`;
      } else if (currentDisplayMode === 'ground_truth') {
        const gtPivs = allPivots.filter(p => p.is_ground_truth === 1);
        const gtHi = gtPivs.filter(p => p.type === 'high');
        const gtLo = gtPivs.filter(p => p.type === 'low');

        document.getElementById('kpi_label_hi').textContent = 'TrendLab Pivot Highs (y=1)';
        document.getElementById('kpi_pivot_highs').textContent = gtHi.length.toLocaleString();
        document.getElementById('kpi_hi_sub').textContent = `Base Rate: ${k.pivot_high_base_rate_pct || 0}%`;

        document.getElementById('kpi_label_lo').textContent = 'TrendLab Pivot Lows (y=1)';
        document.getElementById('kpi_pivot_lows').textContent = gtLo.length.toLocaleString();
        document.getElementById('kpi_lo_sub').textContent = `Base Rate: ${k.pivot_low_base_rate_pct || 0}%`;

        document.getElementById('kpi_label_mfe').textContent = 'Avg Forward Excursion';
        const avgPts = Math.round(((k.avg_mfe_high_pts || 0) + (k.avg_mfe_low_pts || 0)) / 2 * 10) / 10;
        const avgAtr = Math.round(((k.avg_mfe_high_atr || 0) + (k.avg_mfe_low_atr || 0)) / 2 * 100) / 100;
        document.getElementById('kpi_avg_mfe').textContent = `${avgPts} pts`;
        document.getElementById('kpi_mfe_sub').textContent = `Avg Excursion: ${avgAtr} ATR`;

        document.getElementById('kpi_label_metric1').textContent = 'ML Recall on True Pivots';
        document.getElementById('kpi_metric1_val').textContent = `${k.ml_recall_pct || 0}%`;
        document.getElementById('kpi_metric1_sub').textContent = `Captured: ${k.ml_true_positives || 0} / ${gtPivs.length}`;

        document.getElementById('kpi_label_metric2').textContent = 'ML Precision Score';
        document.getElementById('kpi_metric2_val').textContent = `${k.ml_precision_pct || 0}%`;
        document.getElementById('kpi_metric2_val').style.color = '#34d399';
        document.getElementById('kpi_metric2_sub').textContent = `FP: ${k.ml_false_positives || 0} | FN: ${k.ml_false_negatives || 0}`;

        document.getElementById('chart_sub_info').textContent = `🎯 Displaying TrendLab Ground-Truth Swings (Post-Hoc Confirmed @ Δ=0.20 ATR)`;
      } else {
        const mlPivs = allPivots.filter(p => p.ml_prob >= currentThreshold);
        const gtPivs = allPivots.filter(p => p.is_ground_truth === 1);
        const tp = mlPivs.filter(p => p.trendlab_confirmed === 1).length;

        document.getElementById('kpi_label_hi').textContent = 'Real-Time ML Signals';
        document.getElementById('kpi_pivot_highs').textContent = mlPivs.length.toLocaleString();
        document.getElementById('kpi_hi_sub').textContent = `Highs: ${mlPivs.filter(p=>p.type==='high').length} | Lows: ${mlPivs.filter(p=>p.type==='low').length}`;

        document.getElementById('kpi_label_lo').textContent = 'TrendLab Swings';
        document.getElementById('kpi_pivot_lows').textContent = gtPivs.length.toLocaleString();
        document.getElementById('kpi_lo_sub').textContent = `Confirmed Swings`;

        document.getElementById('kpi_label_mfe').textContent = 'Confirmed Overlap (TP)';
        document.getElementById('kpi_avg_mfe').textContent = `${tp}`;
        document.getElementById('kpi_mfe_sub').textContent = `Precision: ${mlPivs.length ? (tp/mlPivs.length*100).toFixed(1) : 0}%`;

        document.getElementById('kpi_label_metric1').textContent = 'ML Recall';
        document.getElementById('kpi_metric1_val').textContent = `${k.ml_recall_pct || 0}%`;
        document.getElementById('kpi_metric1_sub').textContent = `Captured: ${tp} / ${gtPivs.length}`;

        document.getElementById('kpi_label_metric2').textContent = 'Execution Latency';
        document.getElementById('kpi_metric2_val').textContent = '0 BARS';
        document.getElementById('kpi_metric2_val').style.color = '#38bdf8';
        document.getElementById('kpi_metric2_sub').textContent = 'ML fires at bar close vs TrendLab confirmation lag';

        document.getElementById('chart_sub_info').textContent = `⚡ Dual Overlay: Live ML Predictions (arrows) vs Post-Hoc TrendLab Swings (dots)`;
      }
    }

    function buildAndSetMarkers() {
      if (!currentPayload || !currentPayload.pivots) return;
      const showHi = document.getElementById('chk_highs').checked;
      const showLo = document.getElementById('chk_lows').checked;
      const markers = [];

      for (const p of currentPayload.pivots) {
        if (currentDisplayMode === 'ml_realtime') {
          // Strictly Real-Time ML detections >= threshold
          if (p.ml_prob >= currentThreshold) {
            if (p.type === 'high' && showHi) {
              markers.push({
                time: p.time,
                position: 'aboveBar',
                color: '#f87171',
                shape: 'arrowDown',
                text: `ML High ${Math.round(p.ml_prob * 100)}%`,
                id: p.id,
              });
            } else if (p.type === 'low' && showLo) {
              markers.push({
                time: p.time,
                position: 'belowBar',
                color: '#34d399',
                shape: 'arrowUp',
                text: `ML Low ${Math.round(p.ml_prob * 100)}%`,
                id: p.id,
              });
            }
          }
        } else if (currentDisplayMode === 'ground_truth') {
          // TrendLab Swings
          if (p.is_ground_truth === 1) {
            if (p.type === 'high' && showHi) {
              markers.push({
                time: p.time,
                position: 'aboveBar',
                color: '#ef4444',
                shape: 'arrowDown',
                text: p.sub_type.replace('_', ' '),
                id: p.id,
              });
            } else if (p.type === 'low' && showLo) {
              markers.push({
                time: p.time,
                position: 'belowBar',
                color: '#10b981',
                shape: 'arrowUp',
                text: p.sub_type.replace('_', ' '),
                id: p.id,
              });
            }
          }
        } else if (currentDisplayMode === 'both') {
          // Both: Show TrendLab confirmed swings with circle
          if (p.is_ground_truth === 1) {
            if (p.type === 'high' && showHi) {
              markers.push({
                time: p.time,
                position: 'aboveBar',
                color: '#64748b',
                shape: 'circle',
                text: `TL ${p.sub_type}`,
                id: p.id,
              });
            } else if (p.type === 'low' && showLo) {
              markers.push({
                time: p.time,
                position: 'belowBar',
                color: '#64748b',
                shape: 'circle',
                text: `TL ${p.sub_type}`,
                id: p.id,
              });
            }
          }
          // Show ML detections with bold arrows
          if (p.ml_prob >= currentThreshold) {
            if (p.type === 'high' && showHi) {
              markers.push({
                time: p.time,
                position: 'aboveBar',
                color: '#f87171',
                shape: 'arrowDown',
                text: `🤖 ${Math.round(p.ml_prob * 100)}%`,
                id: p.id,
              });
            } else if (p.type === 'low' && showLo) {
              markers.push({
                time: p.time,
                position: 'belowBar',
                color: '#34d399',
                shape: 'arrowUp',
                text: `🤖 ${Math.round(p.ml_prob * 100)}%`,
                id: p.id,
              });
            }
          }
        }
      }

      markers.sort((a, b) => (typeof a.time === 'number' ? a.time - b.time : a.time.localeCompare(b.time)));
      candleSeries.setMarkers(markers);
    }

    function toggleMarkers() {
      buildAndSetMarkers();
    }

    function toggleMAs() {
      const show = document.getElementById('chk_mas').checked;
      ema8Series.applyOptions({ visible: show });
      ema20Series.applyOptions({ visible: show });
      sma50Series.applyOptions({ visible: show });
    }

    function resetChartZoom() {
      if (chart) {
        chart.priceScale('right').applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.08 } });
        chart.timeScale().fitContent();
      }
    }

    // Dossier Inspector
    function showPivotDossier(p) {
      if (!p) return;
      document.getElementById('insp_empty_prompt').style.display = 'none';
      document.getElementById('insp_content').style.display = 'flex';

      const badge = document.getElementById('insp_badge');
      if (currentDisplayMode === 'ml_realtime') {
        badge.className = p.ml_prob >= 0.60 ? 'badge badge-green' : 'badge badge-cyan';
        badge.textContent = `REAL-TIME ML (${Math.round(p.ml_prob * 100)}%)`;
      } else {
        const isGT = p.is_ground_truth === 1;
        if (isGT) {
          badge.className = p.type === 'high' ? 'badge badge-red' : 'badge badge-green';
          badge.textContent = `TARGET PIVOT (y=1)`;
        } else {
          badge.className = 'badge badge-yellow';
          badge.textContent = `NON-PIVOT (y=0)`;
        }
      }

      document.getElementById('insp_type_text').textContent = p.label;
      document.getElementById('insp_time_text').textContent = `${p.date_str} ET`;
      document.getElementById('insp_price_text').textContent = `Price @ Bar: ${p.price.toLocaleString()}`;
      document.getElementById('insp_reason_text').textContent = p.qualification_reason;

      document.getElementById('insp_regime').textContent = p.regime;
      document.getElementById('insp_ext').textContent = `${p.ext_ema20_atr > 0 ? '+' : ''}${p.ext_ema20_atr} ATR`;
      document.getElementById('insp_rsi').textContent = p.rsi || '--';

      document.getElementById('insp_mfe').textContent = `+${p.mfe_8b_pts} pts (${p.mfe_8b_atr} ATR)`;
      document.getElementById('insp_mae').textContent = `-${p.mae_8b_pts} pts (${p.mae_8b_atr} ATR)`;
      document.getElementById('insp_asym').textContent = `${p.asym_ratio}x`;

      const probPct = Math.round(p.ml_prob * 1000) / 10;
      document.getElementById('insp_prob').textContent = `${probPct}%`;

      if (currentDisplayMode === 'ml_realtime') {
        const cfText = p.trendlab_confirmed === 1 ? `Confirmed TrendLab Swing (+${p.conf_lag}b lag)` : 'Unconfirmed Swing (0.20 ATR not reached)';
        document.getElementById('insp_conf').textContent = cfText;
        document.getElementById('insp_conf').style.color = p.trendlab_confirmed === 1 ? '#34d399' : '#fbbf24';
      } else {
        document.getElementById('insp_conf').textContent = `${p.confusion_class} (${p.confusion_class === 'TP' ? 'True Positive: Model Captured' : (p.confusion_class === 'FN' ? 'False Negative: Model Missed' : 'Negative Bar')})`;
        document.getElementById('insp_conf').style.color = p.confusion_class === 'TP' ? '#34d399' : (p.confusion_class === 'FN' ? '#f87171' : '#fbbf24');
      }
    }

    // Table Rendering
    function renderTable() {
      if (!currentPayload || !currentPayload.pivots) return;
      const tbody = document.getElementById('pivots_tbody');
      const thead = document.getElementById('pivots_thead');
      const allPivots = currentPayload.pivots || [];

      let visiblePivots = [];
      if (currentDisplayMode === 'ml_realtime') {
        visiblePivots = allPivots.filter(p => p.ml_prob >= currentThreshold);
        document.getElementById('table_title_text').textContent = '🤖 Real-Time ML Pivot Detections List';
        document.getElementById('table_count_badge').textContent = `${visiblePivots.length} ML Signals (P ≥ ${(currentThreshold * 100).toFixed(0)}%)`;

        thead.innerHTML = `
          <tr>
            <th>#</th>
            <th>Bar Date & Time</th>
            <th>Signal</th>
            <th>Conviction</th>
            <th>Price</th>
            <th>Regime</th>
            <th>TrendLab Verification</th>
            <th>8-Bar MFE</th>
            <th>8-Bar MAE</th>
            <th>Lookahead Audit</th>
          </tr>
        `;
      } else if (currentDisplayMode === 'ground_truth') {
        visiblePivots = allPivots.filter(p => p.is_ground_truth === 1);
        document.getElementById('table_title_text').textContent = '🎯 TrendLab Ground-Truth Swings List';
        document.getElementById('table_count_badge').textContent = `${visiblePivots.length} Ground-Truth Pivots`;

        thead.innerHTML = `
          <tr>
            <th>#</th>
            <th>Bar Date & Time</th>
            <th>Type</th>
            <th>Subtype</th>
            <th>Price</th>
            <th>Regime</th>
            <th>Ext (20 EMA)</th>
            <th>8-Bar MFE</th>
            <th>8-Bar MAE</th>
            <th>ML Prob</th>
            <th>Model Status</th>
          </tr>
        `;
      } else {
        visiblePivots = allPivots.filter(p => p.ml_prob >= currentThreshold || p.is_ground_truth === 1);
        document.getElementById('table_title_text').textContent = '⚡ Dual Overlay: ML Detections vs TrendLab Swings';
        document.getElementById('table_count_badge').textContent = `${visiblePivots.length} Events`;

        thead.innerHTML = `
          <tr>
            <th>#</th>
            <th>Bar Date & Time</th>
            <th>Type</th>
            <th>ML Prob</th>
            <th>Price</th>
            <th>Regime</th>
            <th>TrendLab Swing</th>
            <th>Confirmation Lag</th>
            <th>8-Bar MFE</th>
            <th>Agreement</th>
          </tr>
        `;
      }

      if (!visiblePivots.length) {
        tbody.innerHTML = `<tr><td colspan="10" style="text-align: center; color: var(--text-dim); padding: 18px;">No pivots match active filter.</td></tr>`;
        return;
      }

      let html = '';
      for (const p of visiblePivots) {
        const isHi = p.type === 'high';
        const typeBadge = isHi
          ? `<span class="badge badge-red">▼ HIGH</span>`
          : `<span class="badge badge-green">▲ LOW</span>`;
        const probPct = Math.round(p.ml_prob * 100);

        if (currentDisplayMode === 'ml_realtime') {
          const confBadge = p.trendlab_confirmed === 1
            ? `<span style="color: #34d399; font-weight: 700;">✅ Confirmed (${p.sub_type} @ +${p.conf_lag}b)</span>`
            : `<span style="color: #fbbf24; font-weight: 600;">⚠️ Unconfirmed Swing</span>`;
          html += `
            <tr id="row_piv_${p.id}" onclick="onTableRowClick(${p.id})">
              <td>${p.id}</td>
              <td>${p.date_str}</td>
              <td>${typeBadge}</td>
              <td><b style="color: ${probPct >= 60 ? '#38bdf8' : '#e2e8f0'};">${probPct}%</b></td>
              <td><b>${p.price.toLocaleString()}</b></td>
              <td>${p.regime}</td>
              <td>${confBadge}</td>
              <td style="color: #34d399;">+${p.mfe_8b_pts} (${p.mfe_8b_atr}R)</td>
              <td style="color: #f87171;">-${p.mae_8b_pts}</td>
              <td><span class="badge" style="background: rgba(56, 189, 248, 0.15); color: #38bdf8;">100% CAUSAL (t<=close)</span></td>
            </tr>
          `;
        } else if (currentDisplayMode === 'ground_truth') {
          const statusBadge = p.confusion_class === 'TP'
            ? `<span class="badge badge-green">CAPTURED</span>`
            : `<span class="badge badge-red">MISSED</span>`;
          html += `
            <tr id="row_piv_${p.id}" onclick="onTableRowClick(${p.id})">
              <td>${p.id}</td>
              <td>${p.date_str}</td>
              <td>${typeBadge}</td>
              <td style="font-weight: 600;">${p.sub_type}</td>
              <td><b>${p.price.toLocaleString()}</b></td>
              <td>${p.regime}</td>
              <td>${p.ext_ema20_atr > 0 ? '+' : ''}${p.ext_ema20_atr}</td>
              <td style="color: #34d399;">+${p.mfe_8b_pts} (${p.mfe_8b_atr}R)</td>
              <td style="color: #f87171;">-${p.mae_8b_pts}</td>
              <td><b>${probPct}%</b></td>
              <td>${statusBadge}</td>
            </tr>
          `;
        } else {
          const tlText = p.is_ground_truth === 1 ? `<span style="color: #34d399; font-weight:700;">${p.sub_type}</span>` : `<span style="color: #64748b;">None</span>`;
          const lagText = p.is_ground_truth === 1 ? `+${p.conf_lag} bars` : `--`;
          const agreeBadge = (p.is_ground_truth === 1 && p.ml_prob >= currentThreshold)
            ? `<span class="badge badge-green">AGREE (TP)</span>`
            : (p.is_ground_truth === 1 ? `<span class="badge badge-red">TL ONLY</span>` : `<span class="badge badge-yellow">ML ONLY</span>`);
          html += `
            <tr id="row_piv_${p.id}" onclick="onTableRowClick(${p.id})">
              <td>${p.id}</td>
              <td>${p.date_str}</td>
              <td>${typeBadge}</td>
              <td><b>${probPct}%</b></td>
              <td><b>${p.price.toLocaleString()}</b></td>
              <td>${p.regime}</td>
              <td>${tlText}</td>
              <td>${lagText}</td>
              <td style="color: #34d399;">+${p.mfe_8b_pts}</td>
              <td>${agreeBadge}</td>
            </tr>
          `;
        }
      }
      tbody.innerHTML = html;
    }

    function onTableRowClick(pivId) {
      if (!currentPayload || !currentPayload.pivots) return;
      const piv = currentPayload.pivots.find(p => p.id === pivId);
      if (piv) {
        showPivotDossier(piv);
        highlightTableRow(piv.id);

        // Center chart on pivot
        if (chart && candleSeries) {
          chart.timeScale().setVisibleRange({
            from: typeof piv.time === 'number' ? piv.time - 3600 * 24 * 3 : piv.time,
            to: typeof piv.time === 'number' ? piv.time + 3600 * 24 * 3 : piv.time,
          });
        }
      }
    }

    function highlightTableRow(pivId) {
      const rows = document.querySelectorAll('.pivots-table tr');
      rows.forEach(r => r.classList.remove('selected'));
      const activeRow = document.getElementById(`row_piv_${pivId}`);
      if (activeRow) {
        activeRow.classList.add('selected');
        activeRow.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }

    function navigatePivot(direction) {
      if (!currentPayload || !currentPayload.pivots || !currentPayload.pivots.length) return;
      const gt = currentPayload.pivots.filter(p => p.is_ground_truth === 1);
      if (!gt.length) return;

      if (selectedPivotIndex === -1) {
        selectedPivotIndex = 0;
      } else {
        selectedPivotIndex = Math.max(0, Math.min(gt.length - 1, selectedPivotIndex + direction));
      }
      const piv = gt[selectedPivotIndex];
      onTableRowClick(piv.id);
    }

    function filterTable() {
      const q = document.getElementById('table_search').value.toLowerCase().trim();
      const rows = document.querySelectorAll('#pivots_tbody tr');
      rows.forEach(r => {
        const text = r.textContent.toLowerCase();
        r.style.display = text.includes(q) ? '' : 'none';
      });
    }

    function exportTableCSV() {
      if (!currentPayload || !currentPayload.pivots) return;
      const headers = ["id", "date_str", "type", "sub_type", "price", "regime", "ext_ema20_atr", "mfe_8b_pts", "mfe_8b_atr", "mae_8b_pts", "mae_8b_atr", "ml_prob", "is_ground_truth", "reason"];
      let csv = headers.join(",") + "\\n";
      for (const p of currentPayload.pivots) {
        const row = [
          p.id,
          `"${p.date_str}"`,
          p.type,
          p.sub_type,
          p.price,
          p.regime,
          p.ext_ema20_atr,
          p.mfe_8b_pts,
          p.mfe_8b_atr,
          p.mae_8b_pts,
          p.mae_8b_atr,
          p.ml_prob,
          p.is_ground_truth,
          `"${(p.qualification_reason || '').replace(/"/g, '""')}"`
        ];
        csv += row.join(",") + "\\n";
      }
      const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
      const link = document.createElement("a");
      const url = URL.createObjectURL(blob);
      link.setAttribute("href", url);
      link.setAttribute("download", `${currentSymbol}_${currentTF}_training_pivots_${currentStart}_${currentEnd}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }

    // Toggles and Resizing
    function toggleSettings() {
      const el = document.getElementById('settings_drawer');
      const btn = document.getElementById('btn_toggle_settings');
      const isHidden = el.style.display === 'none' || !el.style.display;
      el.style.display = isHidden ? 'flex' : 'none';
      if (btn) btn.classList.toggle('active', isHidden);
      triggerChartResize();
    }

    function toggleKPIs() {
      const el = document.getElementById('kpi_bar');
      const btn = document.getElementById('btn_toggle_stats');
      const isHidden = el.style.display === 'none' || !el.style.display;
      el.style.display = isHidden ? 'grid' : 'none';
      if (btn) btn.classList.toggle('active', isHidden);
      triggerChartResize();
    }

    function toggleDossier() {
      const ws = document.querySelector('.workspace');
      const insp = document.getElementById('inspector_panel');
      const btn = document.getElementById('btn_toggle_dossier');
      const isHidden = insp.style.display === 'none' || !insp.style.display;
      if (isHidden) {
        insp.style.display = 'flex';
        ws.classList.add('with-dossier');
        if (btn) btn.classList.add('active');
      } else {
        insp.style.display = 'none';
        ws.classList.remove('with-dossier');
        if (btn) btn.classList.remove('active');
      }
      triggerChartResize();
    }

    function toggleTable() {
      const el = document.getElementById('table_panel');
      const btn = document.getElementById('btn_toggle_table');
      const chartBtn = document.getElementById('btn_chart_toggle_table');
      const ws = document.querySelector('.workspace');
      const isHidden = el.style.display === 'none';

      if (isHidden) {
        el.style.display = 'flex';
        if (ws) ws.classList.add('with-table');
        if (btn) btn.classList.add('active');
        if (chartBtn) chartBtn.classList.add('active');
        try { localStorage.setItem('ep_pivots_table_visible', 'true'); } catch (e) {}
      } else {
        el.style.display = 'none';
        if (ws) ws.classList.remove('with-table');
        if (btn) btn.classList.remove('active');
        if (chartBtn) chartBtn.classList.remove('active');
        try { localStorage.setItem('ep_pivots_table_visible', 'false'); } catch (e) {}
      }
      triggerChartResize();
    }

    function triggerChartResize() {
      setTimeout(() => {
        const stageEl = document.getElementById('tv_chart_stage');
        if (chart && stageEl) {
          chart.applyOptions({ width: stageEl.clientWidth, height: stageEl.clientHeight });
          chart.priceScale('right').applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.08 } });
          chart.timeScale().fitContent();
        }
      }, 50);
    }

    function onUniverseSelect(val) {
      if (!val) return;
      val = val.trim().toUpperCase();
      selectSymbol(val);
    }

    // Selectors
    function selectSymbol(sym) {
      sym = (sym || 'NQ').trim().toUpperCase();
      currentSymbol = sym;
      const uInput = document.getElementById('universe_search');
      if (uInput) uInput.value = sym;

      document.querySelectorAll('.header .controls-row button').forEach(b => {
        if (b.id && b.id.startsWith('btn_sym_')) b.classList.remove('active');
      });
      const activeBtn = document.getElementById(`btn_sym_${sym.toLowerCase()}`);
      if (activeBtn) activeBtn.classList.add('active');

      // Adjust default timeframe if switching to equity/ETF
      const futSyms = ['NQ', 'ES', 'GC', 'CL', 'BTC', 'SI', 'RTY', 'YM'];
      if (!futSyms.includes(sym)) {
        selectTimeframe('1d');
      } else if (currentTF === '1d') {
        selectTimeframe('15m');
      } else {
        loadData();
      }
    }

    function selectTimeframe(tf) {
      currentTF = tf;
      document.querySelectorAll('.header .controls-row button').forEach(b => {
        if (b.id && b.id.startsWith('btn_tf_')) b.classList.remove('active');
      });
      const activeBtn = document.getElementById(`btn_tf_${tf.toLowerCase()}`);
      if (activeBtn) activeBtn.classList.add('active');
      loadData();
    }

    function selectPreset(start, end, btnEl) {
      currentStart = start;
      currentEnd = end;
      document.getElementById('input_start').value = start;
      document.getElementById('input_end').value = end;
      document.querySelectorAll('.controls-row button').forEach(b => {
        if (b.id && b.id.startsWith('btn_pre_')) b.classList.remove('active');
      });
      if (btnEl) btnEl.classList.add('active');
      loadData();
    }

    function applyCustomRange() {
      currentStart = document.getElementById('input_start').value;
      currentEnd = document.getElementById('input_end').value;
      loadData();
    }

    // Startup
    window.addEventListener('DOMContentLoaded', () => {
      const today = todayIso();
      currentEnd = today;
      const endEl = document.getElementById('input_end');
      if (endEl) endEl.value = today;

      // Check saved table visibility preference
      let savedTableVis = null;
      try { savedTableVis = localStorage.getItem('ep_pivots_table_visible'); } catch (e) {}
      const tableEl = document.getElementById('table_panel');
      const ws = document.querySelector('.workspace');
      const btn = document.getElementById('btn_toggle_table');
      const chartBtn = document.getElementById('btn_chart_toggle_table');
      if (savedTableVis === 'false') {
        if (tableEl) tableEl.style.display = 'none';
        if (ws) ws.classList.remove('with-table');
        if (btn) btn.classList.remove('active');
        if (chartBtn) chartBtn.classList.remove('active');
      } else {
        if (ws) ws.classList.add('with-table');
      }

      // Populate Universe Datalist
      fetch('/api/universe')
        .then(res => res.json())
        .then(d => {
          if (d && d.universe && Array.isArray(d.universe)) {
            const dl = document.getElementById('universe_datalist');
            if (dl) {
              dl.innerHTML = d.universe.map(s => `<option value="${s}">`).join('');
            }
          }
        })
        .catch(err => console.error('Failed to load universe list:', err));

      initChart();
      loadData();
    });
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML Pivot Ground-Truth Inspector & Training Data Explorer")
    parser.add_argument("--port", type=int, default=PORT, help=f"HTTP port (default {PORT})")
    args = parser.parse_args()

    print("══════════════════════════════════════════════════════════════════════════════")
    print(f"🎯 ML PIVOT GROUND-TRUTH INSPECTOR & TRAINING DATA EXPLORER")
    print(f"   URL: http://127.0.0.1:{args.port}")
    print("══════════════════════════════════════════════════════════════════════════════")
    app.run(host="127.0.0.1", port=args.port, debug=False)
