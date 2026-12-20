#!/usr/bin/env python3
"""custom_scanner_engine.py — High-Performance Quantitative Trend & Alignment Scanner Engine.

Computes and scans technical metrics across the entire equity universe:
- All-Time High (ATH) & % distance from ATH: `((ATH - Close) / ATH) * 100`
- Minimum ATR ($ points) and ATR % of price: `(ATR14 / Close) * 100`
- 20-Day Median Dollar Volume ($M): `(Close * Volume).rolling(20).median() / 1M`
- EMA positioning: Price above/below EMA 9, 20, 21, 50, 150, 200
- EMA stacking configurations:
  * Bullish Stacking: `Price > EMA20 > EMA50`
  * Full Bullish Ribbon: `Price > EMA9 > EMA20 > EMA50 > EMA200`
  * Bearish Stacking: `Price < EMA20 < EMA50`
  * Full Bearish Ribbon: `Price < EMA9 < EMA20 < EMA50 < EMA200`
- Delisted/Stale guardrail: filters out symbols not trading on the latest active market session.
"""
from __future__ import annotations

import concurrent.futures
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import contraction_engine
import datastore
import labels
import undercut_detectors

ROOT = Path(__file__).resolve().parent
SNAPSHOT_FILE = ROOT / "data" / "simulations" / "custom_scanner_snapshot.parquet"

_LATEST_MARKET_DATE: Optional[str] = None
_EXCHANGE_MAP: Optional[Dict[str, str]] = None


def get_latest_market_date() -> str:
    """Retrieve the latest active market trading session date from SPY."""
    global _LATEST_MARKET_DATE
    if _LATEST_MARKET_DATE is None:
        try:
            spy_df = datastore.load_bars("SPY")
            if spy_df is not None and len(spy_df) > 0:
                _LATEST_MARKET_DATE = str(spy_df.index[-1])[:10]
        except Exception:
            pass
        if not _LATEST_MARKET_DATE:
            _LATEST_MARKET_DATE = ""
    return _LATEST_MARKET_DATE


def get_exchange_map() -> Dict[str, str]:
    """Load symbol-to-exchange mapping from universe.csv."""
    global _EXCHANGE_MAP
    if _EXCHANGE_MAP is None:
        uni_path = ROOT / "data" / "universe.csv"
        if uni_path.exists():
            try:
                df_uni = pd.read_csv(uni_path)
                _EXCHANGE_MAP = dict(zip(df_uni["symbol"].str.upper(), df_uni["exchange"]))
            except Exception:
                _EXCHANGE_MAP = {}
        else:
            _EXCHANGE_MAP = {}
    return _EXCHANGE_MAP


def compute_symbol_metrics(df: pd.DataFrame, clean_sym: str, latest_mkt_date: str) -> Optional[Dict[str, Any]]:
    """Compute all required quantitative, ATH, and EMA alignment metrics for a single stock."""
    if df is None or len(df) < 50:
        return None

    # Verify stock is actively trading on the latest market session
    last_dt = str(df.index[-1])[:10]
    if latest_mkt_date and last_dt < latest_mkt_date:
        return None

    c = df["close"]
    h = df["high"]
    l = df["low"]
    v = df["volume"]

    last_c = float(c.iloc[-1])
    if last_c < 1.0 or math.isnan(last_c):
        return None

    # 1. High benchmarks: 52-Week High (252 bars), 2-Year High (504 bars), and All-Time High
    w52_bars = min(len(h), 252)
    high_52w = float(h.tail(w52_bars).max())
    dist_52w_pct = max(0.0, ((high_52w - last_c) / high_52w) * 100.0)

    y2_bars = min(len(h), 504)
    high_2y = float(h.tail(y2_bars).max())
    dist_2y_pct = max(0.0, ((high_2y - last_c) / high_2y) * 100.0)

    # All-Time High across all available bars
    ath = float(h.max())
    if ath <= 0.0 or math.isnan(ath):
        ath = last_c
    dist_ath_pct = max(0.0, ((ath - last_c) / ath) * 100.0)

    # 1D % Change
    prev_c = float(c.iloc[-2]) if len(c) >= 2 else last_c
    pct_change = ((last_c - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0

    # ATR 14
    prev_close = c.shift(1)
    tr1 = h - l
    tr2 = (h - prev_close).abs()
    tr3 = (l - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1] or 0.0)
    atr_pct = (atr14 / last_c * 100.0) if last_c > 0 else 0.0

    # 20-Day Median Dollar Volume in Millions
    dv = c * v
    med_dv20 = float(dv.rolling(20).median().iloc[-1] or 0.0)
    dollar_vol_m = med_dv20 / 1_000_000.0

    # EMAs
    ema9 = float(c.ewm(span=9, adjust=False).mean().iloc[-1] or 0.0)
    ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1] or 0.0)
    ema21 = float(c.ewm(span=21, adjust=False).mean().iloc[-1] or 0.0)
    ema50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1] or 0.0)
    ema150 = float(c.ewm(span=150, adjust=False).mean().iloc[-1] if len(c) >= 150 else 0.0)
    ema200 = float(c.ewm(span=200, adjust=False).mean().iloc[-1] if len(c) >= 200 else 0.0)
    sma50 = float(c.rolling(50).mean().iloc[-1] if len(c) >= 50 else 0.0)
    sma200 = float(c.rolling(200).mean().iloc[-1] if len(c) >= 200 else 0.0)

    # Stacking logic
    # Bullish: Price > EMA20 > EMA50
    stack_bull_20_50 = bool(last_c > ema20 > ema50)
    # Full Bullish Ribbon: Price > EMA9 > EMA20 > EMA50 > EMA200
    stack_bull_full = bool(last_c > ema9 > ema20 > ema50 > ema200) if ema200 > 0 else False

    # Bearish: Price < EMA20 < EMA50
    stack_bear_20_50 = bool(last_c < ema20 < ema50)
    # Full Bearish Ribbon: Price < EMA9 < EMA20 < EMA50 < EMA200
    stack_bear_full = bool(last_c < ema9 < ema20 < ema50 < ema200) if ema200 > 0 else False

    exch_map = get_exchange_map()
    exch = exch_map.get(clean_sym, "NASDAQ")
    full_symbol = f"{exch}:{clean_sym}"

    sector = labels.sector(clean_sym) or "Unassigned"
    themes_list = labels.themes(clean_sym) or []
    theme = ", ".join(themes_list[:2]) if themes_list else "--"
    coil = contraction_engine.compute_latest_contraction(df)
    uc = undercut_detectors.compute_latest_pivot_low_undercut_state(df)

    return {
        "symbol": clean_sym,
        "full_symbol": full_symbol,
        "exchange": exch,
        "date": last_dt,
        "close": round(last_c, 2),
        "pct_change": round(pct_change, 2),
        "high_52w": round(high_52w, 2),
        "dist_52w_pct": round(dist_52w_pct, 2),
        "high_2y": round(high_2y, 2),
        "dist_2y_pct": round(dist_2y_pct, 2),
        "ath": round(ath, 2),
        "dist_ath_pct": round(dist_ath_pct, 2),
        "atr14": round(atr14, 2),
        "atr_pct": round(atr_pct, 2),
        "dollar_vol_m": round(dollar_vol_m, 1),
        "ema9": round(ema9, 2),
        "ema20": round(ema20, 2),
        "ema21": round(ema21, 2),
        "ema50": round(ema50, 2),
        "ema150": round(ema150, 2),
        "ema200": round(ema200, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2),
        "price_above_ema9": bool(last_c > ema9),
        "price_above_ema20": bool(last_c > ema20),
        "price_above_ema50": bool(last_c > ema50),
        "price_above_ema200": bool(last_c > ema200) if ema200 > 0 else False,
        "stack_bull_20_50": stack_bull_20_50,
        "stack_bull_full": stack_bull_full,
        "stack_bear_20_50": stack_bear_20_50,
        "stack_bear_full": stack_bear_full,
        "sector": sector,
        "theme": theme,
        "contraction_score": coil.get("contraction_score"),
        "contraction_tier": coil.get("contraction_tier", "Loose"),
        "squeeze_bars": coil.get("squeeze_bars", 0),
        "squeeze_ratio": coil.get("squeeze_ratio"),
        "bbw_pct_125": coil.get("bbw_pct_125"),
        "vpr_252": coil.get("vpr_252"),
        "vol_pct_60": coil.get("vol_pct_60"),
        "ols_env_ratio": coil.get("ols_env_ratio"),
        "accum_score": coil.get("accum_score"),
        "is_buyout_pin": bool(coil.get("is_buyout_pin", False)),
        **uc,
    }


def build_universe_snapshot(
    min_dollar_vol_floor: float = 10.0,
    force_refresh: bool = False,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Scan and compute the metrics snapshot across all active liquid symbols in the datastore.

    Caches results to parquet for instant (<10ms) parameterized querying.
    """
    if not force_refresh and SNAPSHOT_FILE.exists():
        try:
            df_cached = pd.read_parquet(SNAPSHOT_FILE)
            latest_mkt_date = get_latest_market_date()
            # If cache date matches latest market date and has rows, return cache
            if not df_cached.empty and "date" in df_cached.columns:
                if str(df_cached["date"].iloc[0])[:10] == latest_mkt_date:
                    dirty = False
                    if "contraction_score" not in df_cached.columns:
                        df_cached = contraction_engine.enrich_dataframe_with_contraction(df_cached)
                        dirty = True
                    if "uc_cur_depth_atr" not in df_cached.columns:
                        df_cached = undercut_detectors.enrich_dataframe_with_pivot_low_undercut(
                            df_cached, max_workers=max_workers
                        )
                        dirty = True
                    if dirty:
                        try:
                            SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
                            df_cached.to_parquet(SNAPSHOT_FILE, index=False)
                        except Exception:
                            pass
                    return df_cached
        except Exception:
            pass

    labels.load()
    latest_mkt_date = get_latest_market_date()
    all_syms = datastore.list_symbols()
    clean_syms = [s for s in all_syms if not s.endswith("=F") and not s.startswith("^") and "." not in s]

    def _worker(s: str) -> Optional[Dict[str, Any]]:
        df = datastore.load_bars(s)
        res = compute_symbol_metrics(df, s, latest_mkt_date)
        if res and res["dollar_vol_m"] >= min_dollar_vol_floor:
            return res
        return None

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for r in executor.map(_worker, clean_syms):
            if r is not None:
                results.append(r)

    if not results:
        return pd.DataFrame()

    df_res = pd.DataFrame(results)
    SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_parquet(SNAPSHOT_FILE, index=False)
    return df_res


def filter_snapshot(
    df: pd.DataFrame,
    high_benchmark: str = "52w", # "52w", "2y", or "ath"
    max_dist_ath_pct: Optional[float] = None,
    min_dist_ath_pct: Optional[float] = None,
    min_atr: Optional[float] = None,
    min_atr_pct: Optional[float] = None,
    min_dollar_vol_m: Optional[float] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    ema9_pos: str = "any",       # "above", "below", or "any"
    ema20_pos: str = "any",      # "above", "below", or "any"
    ema50_pos: str = "any",      # "above", "below", or "any"
    ema200_pos: str = "any",     # "above", "below", or "any"
    ema_stacking: str = "any",   # "any", "bull_20_50", "bull_full", "bear_20_50", "bear_full"
    sector: Optional[str] = None,
    min_contraction_score: Optional[float] = None,
    contraction_tier: str = "any", # "any", "coil_a_plus", "coiling_plus", "tightening_plus", "exclude_pinned"
    in_squeeze_only: bool = False,
    undercut_low_only: bool = False,
    undercut_threshold_atr: float = 0.0,
    sort_by: str = "dist_pct",
    ascending: bool = True,
    limit: int = 500,
) -> List[Dict[str, Any]]:
    """Filter the snapshot in-memory according to user parameters with sub-millisecond execution."""
    if df.empty:
        return []

    # Map distance and high benchmark column with graceful fallback
    dist_col = "dist_52w_pct" if (high_benchmark == "52w" and "dist_52w_pct" in df.columns) else (
        "dist_2y_pct" if (high_benchmark == "2y" and "dist_2y_pct" in df.columns) else "dist_ath_pct"
    )
    high_col = "high_52w" if (high_benchmark == "52w" and "high_52w" in df.columns) else (
        "high_2y" if (high_benchmark == "2y" and "high_2y" in df.columns) else "ath"
    )
    bench_label = "52W High" if high_benchmark == "52w" else ("2Y High" if high_benchmark == "2y" else "ATH")

    mask = pd.Series(True, index=df.index)

    # 1. Price Floor / Ceiling
    if min_price is not None:
        mask &= (df["close"] >= min_price)
    if max_price is not None:
        mask &= (df["close"] <= max_price)

    # 2. Distance from Selected High Benchmark %
    if dist_col in df.columns:
        if max_dist_ath_pct is not None:
            mask &= (df[dist_col] <= max_dist_ath_pct)
        if min_dist_ath_pct is not None:
            mask &= (df[dist_col] >= min_dist_ath_pct)

    # 3. Minimum ATR ($) and ATR %
    if min_atr is not None:
        mask &= (df["atr14"] >= min_atr)
    if min_atr_pct is not None:
        mask &= (df["atr_pct"] >= min_atr_pct)

    # 4. Minimum Dollar Volume ($M)
    if min_dollar_vol_m is not None:
        mask &= (df["dollar_vol_m"] >= min_dollar_vol_m)

    # 5. Position vs EMAs
    if ema9_pos == "above":
        mask &= (df["close"] > df["ema9"])
    elif ema9_pos == "below":
        mask &= (df["close"] < df["ema9"])

    if ema20_pos == "above":
        mask &= (df["close"] > df["ema20"])
    elif ema20_pos == "below":
        mask &= (df["close"] < df["ema20"])

    if ema50_pos == "above":
        mask &= (df["close"] > df["ema50"])
    elif ema50_pos == "below":
        mask &= (df["close"] < df["ema50"])

    if ema200_pos == "above":
        mask &= (df["ema200"] > 0) & (df["close"] > df["ema200"])
    elif ema200_pos == "below":
        mask &= (df["ema200"] > 0) & (df["close"] < df["ema200"])

    # 6. Stacking of EMAs
    if ema_stacking == "bull_20_50":
        # Price > EMA20 > EMA50
        mask &= (df["close"] > df["ema20"]) & (df["ema20"] > df["ema50"])
    elif ema_stacking == "bull_full":
        # Price > EMA9 > EMA20 > EMA50 > EMA200
        mask &= (df["close"] > df["ema9"]) & (df["ema9"] > df["ema20"]) & (df["ema20"] > df["ema50"]) & (df["ema50"] > df["ema200"]) & (df["ema200"] > 0)
    elif ema_stacking == "bear_20_50":
        # Price < EMA20 < EMA50
        mask &= (df["close"] < df["ema20"]) & (df["ema20"] < df["ema50"])
    elif ema_stacking == "bear_full":
        # Price < EMA9 < EMA20 < EMA50 < EMA200
        mask &= (df["close"] < df["ema9"]) & (df["ema9"] < df["ema20"]) & (df["ema20"] < df["ema50"]) & (df["ema50"] < df["ema200"]) & (df["ema200"] > 0)

    # 7. Sector Filter
    if sector and sector != "all":
        mask &= (df["sector"].str.lower() == sector.lower())

    # 8. Long-Horizon Contraction & Squeeze Filters (no-op if columns absent on synthetic frames)
    if min_contraction_score is not None and "contraction_score" in df.columns:
        mask &= df["contraction_score"].fillna(-1.0) >= float(min_contraction_score)

    if contraction_tier and contraction_tier != "any" and "contraction_score" in df.columns:
        not_pinned = (
            ~df["is_buyout_pin"].fillna(False).astype(bool)
            if "is_buyout_pin" in df.columns
            else pd.Series(True, index=df.index)
        )
        if contraction_tier == "coil_a_plus":
            mask &= not_pinned & (df["contraction_score"].fillna(-1.0) >= 80.0)
        elif contraction_tier == "coiling_plus":
            mask &= not_pinned & (df["contraction_score"].fillna(-1.0) >= 65.0)
        elif contraction_tier == "tightening_plus":
            mask &= not_pinned & (df["contraction_score"].fillna(-1.0) >= 50.0)
        elif contraction_tier == "exclude_pinned":
            if "contraction_tier" in df.columns:
                mask &= not_pinned & (df["contraction_tier"] != "Pinned")
            else:
                mask &= not_pinned

    if in_squeeze_only and "squeeze_bars" in df.columns:
        mask &= df["squeeze_bars"].fillna(0) > 0

    # 9. Daily SwingPivots First-Undercut Low Filter
    if undercut_low_only:
        mask &= undercut_detectors.filter_first_undercut_mask(df, threshold_atr=undercut_threshold_atr)

    filtered = df[mask].copy()

    if "uc_cur_depth_atr" in filtered.columns and not filtered.empty:
        filtered["uc_is_undercut"] = undercut_detectors.filter_first_undercut_mask(
            filtered, threshold_atr=undercut_threshold_atr
        ).to_numpy(dtype=bool)

    # Dynamic benchmark columns for clean UI rendering
    if dist_col in filtered.columns:
        filtered["dist_pct"] = filtered[dist_col]
    else:
        filtered["dist_pct"] = filtered.get("dist_ath_pct", 0.0)

    if high_col in filtered.columns:
        filtered["benchmark_high"] = filtered[high_col]
    else:
        filtered["benchmark_high"] = filtered.get("ath", 0.0)

    filtered["benchmark_label"] = bench_label

    actual_sort = dist_col if sort_by in ("dist_pct", "dist_ath_pct") else sort_by
    # Sort
    if actual_sort in filtered.columns:
        filtered = filtered.sort_values(by=actual_sort, ascending=ascending, na_position="last")

    if limit > 0:
        filtered = filtered.head(limit)

    return filtered.to_dict(orient="records")
