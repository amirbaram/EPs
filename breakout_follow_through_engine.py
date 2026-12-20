#!/usr/bin/env python3
"""breakout_follow_through_engine.py — Causal Breakout Follow-Through Engine & Landscape Gauge.

Analyzes causal breakout setups across the three Port 8796 breakout detectors:
  - ``qm_breakout``     : Qullamaggie Momentum Continuation Breakout
  - ``high_tight_flag`` : High Tight Flag Breakout
  - ``flat_base``       : Flat Base Breakout

Simulated trade mechanics (strictly causal, empirical research-validated):
  - Realistic Breakout Stop (``brk_real_bo``): avoids the ~39.5% false-kill rate of intraday
    breakout-low penny stops and ~18% false-kill rate of 1-day shakeout closes. Structure is
    considered broken only on:
      1) 2 consecutive daily closes below the 20 EMA, OR
      2) a daily close below the 50 SMA, OR
      3) a daily close below ``min(base_low - 0.25*ATR14, entry - 1.5*ATR14)``.
  - Unbiased Two-Layer Breakout Gauge (0–100):
      Layer 1 (Broad Tape): blends Fast 14d MTM R (35%), Core 35d MTM R (30%),
      % Active Intact & Positive (20%), and Strictly-Settled +2xATR Follow-Through (15%).
      Layer 2 (Working vs Broken Themes): multi-theme attribution via ``labels.py``
      requiring >= 3 breakouts AND >= 2 unique tickers so single-stock repeats cannot
      create fake theme signals.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import datastore
import follow_through_engine as ep_ft
import labels
import undercut_follow_through_engine as uc_ft
import universe

ROOT = Path(__file__).resolve().parent
SCAN_DIR = Path("/Users/amirbaram/Downloads/scan")
RS_HIST_DIR = ROOT / "data" / "rs_history"
CACHE_PARQUET_PATH = ROOT / "data" / "cache" / "follow_through_breakouts.parquet"
CACHE_META_PATH = ROOT / "data" / "cache" / "follow_through_breakouts_meta.json"
SCHEMA_VERSION = 1

_BO_LOCK = threading.RLock()
_SCAN_MOD_LOCK = threading.Lock()
_SCAN_MODS: Optional[Tuple[Any, Any, Any]] = None
_BO_EVENTS_CACHE: Optional[pd.DataFrame] = None
_BO_EVENTS_SIG: Optional[Dict[str, Any]] = None
_BO_BASELINES_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}
_BO_BRIEFING_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

BO_SETUP_LABELS: Dict[str, str] = {
    "qm_breakout": "QM Breakout",
    "high_tight_flag": "High Tight Flag",
    "flat_base": "Flat Base",
}

SETUP_TO_BO_TYPE: Dict[str, str] = {
    "breakouts": "all",
    "qm_breakout": "qm_breakout",
    "high_tight_flag": "high_tight_flag",
    "flat_base": "flat_base",
}

BREAKOUT_RULES: Dict[str, Dict[str, Any]] = {
    "bo_real_ft": {
        "id": "bo_real_ft",
        "name": "Real Breakout Follow-Through (2c<20E / Base Stop)",
        "short_label": "Breakout Worked (Real Stop)",
        "description": (
            "Unbiased breakout follow-through: hits +2.0×ATR14 within 15d strictly before Real Breakout Stop "
            "(2 consecutive closes < 20 EMA, close < 50 SMA, or close < hard base stop) and stays positive; "
            "flags structural breaks or <= -1.0R underwater breakouts immediately."
        ),
        "min_forward_bars": 2,
        "horizon_bars": 15,
        "mode": "real_breakout",
        "has_atr_mult": False,
        "supported_setups": ["breakouts", "qm_breakout", "high_tight_flag", "flat_base"],
        "outcomes": [
            {"id": "pass", "label": "Worked (+2×ATR / Intact)"},
            {"id": "held_short", "label": "Holding (Intact)"},
            {"id": "violated_low", "label": "Broke Structure"},
        ],
    },
    "bo_fast_15a10d": {
        "id": "bo_fast_15a10d",
        "name": "Fast 10D Thrust (+1.5×ATR Before Real Stop)",
        "short_label": "D+10 ≥ 1.5×ATR (Real Stop)",
        "description": "Strictly settled 10-day pulse: reaches +1.5×ATR14 within 10 sessions before Real Breakout Stop.",
        "min_forward_bars": 10,
        "horizon_bars": 10,
        "target_atr": 1.5,
        "mode": "horizon_bo",
        "has_atr_mult": False,
        "supported_setups": ["breakouts", "qm_breakout", "high_tight_flag", "flat_base"],
        "outcomes": [
            {"id": "pass", "label": "Worked (+1.5×ATR)"},
            {"id": "held_short", "label": "Held (< Target)"},
            {"id": "violated_low", "label": "Broke Structure"},
        ],
    },
    "bo_swing_2a20d": {
        "id": "bo_swing_2a20d",
        "name": "Swing 20D Durability (+2.0×ATR Before Real Stop)",
        "short_label": "D+20 ≥ 2.0×ATR (Real Stop)",
        "description": "Strictly settled 20-day swing durability: reaches +2.0×ATR14 within 20 sessions before Real Breakout Stop.",
        "min_forward_bars": 20,
        "horizon_bars": 20,
        "target_atr": 2.0,
        "mode": "horizon_bo",
        "has_atr_mult": False,
        "supported_setups": ["breakouts", "qm_breakout", "high_tight_flag", "flat_base"],
        "outcomes": [
            {"id": "pass", "label": "Worked (+2.0×ATR)"},
            {"id": "held_short", "label": "Held (< Target)"},
            {"id": "violated_low", "label": "Broke Structure"},
        ],
    },
}

BO_GROUP_BY_DIMENSIONS: List[Dict[str, str]] = [
    {"id": "eff_group", "label": "Theme / Sub-Industry"},
    {"id": "setup", "label": "Breakout Setup (QM / HTF / FB)"},
    {"id": "state", "label": "Volume Confirmation (Vol vs LowVol)"},
    {"id": "stk_life", "label": "Stock Lifecycle (52W High / Stage 2)"},
    {"id": "spdr_sector", "label": "Broad Sector (SPDR)"},
    {"id": "adr_bucket", "label": "ADR %"},
    {"id": "rs_bucket", "label": "RS Rating"},
    {"id": "close_pos_bucket", "label": "Breakout Day Close Pos"},
    {"id": "base_depth_bucket", "label": "Base Depth %"},
    {"id": "market_regime", "label": "Market Regime (SPY 50 SMA)"},
    {"id": "month", "label": "Month (YYYY-MM)"},
    {"id": "year", "label": "Year (YYYY)"},
]

BO_GROUP_COL_MAP: Dict[str, str] = {
    "eff_group": "eff_group",
    "theme": "eff_group",
    "setup": "setup_label",
    "state": "state_label",
    "stk_life": "stk_life",
    "spdr_sector": "spdr_sector",
    "sector": "sector",
    "adr_bucket": "adr_bucket",
    "rs_bucket": "rs_bucket",
    "close_pos_bucket": "close_pos_bucket",
    "base_depth_bucket": "base_depth_bucket",
    "market_regime": "market_regime",
    "month": "month",
    "year": "year",
}

BO_ORDERED_GROUPS: Dict[str, List[str]] = {
    "setup": ["QM Breakout", "High Tight Flag", "Flat Base"],
    "state": ["Vol-Confirmed", "Low-Vol Breakout"],
    "stk_life": [
        "Extended Leader (6M ≥ 60%)",
        "Established Near 52W (≤ 10%)",
        "Early Stage 2 (6M < 20%)",
        "Stage 2 Pullback (10–25% off)",
        "Deep Base / Below 200",
    ],
    "adr_bucket": ["Slow (< 3%)", "Moderate (3–5%)", "Leader (5–8%)", "High Beta (> 8%)"],
    "rs_bucket": ["< 70", "70 – 79", "80 – 89", "90+"],
    "close_pos_bucket": ["Weak (< 0.50)", "Mid (0.50 – 0.65)", "Strong (0.65 – 0.80)", "Elite (≥ 0.80)"],
    "base_depth_bucket": ["Tight (≤ 10%)", "Clean (10–18%)", "Wide (18–28%)", "Deep (> 28%)"],
    "market_regime": ["Bullish (SPY ≥ 50 SMA)", "Caution (SPY < 50 SMA)"],
}

BO_UNIVERSE_OPTIONS: List[Dict[str, str]] = [
    {"id": "primary", "label": "All Liquid Breakouts (Deduped)"},
    {"id": "vol_confirmed", "label": "Vol-Confirmed Only (state = breakout)"},
    {"id": "high_adr", "label": "High-ADR Leaders (ADR ≥ 4%)"},
    {"id": "leaders", "label": "RS ≥ 80 Leaders (Deduped)"},
    {"id": "all", "label": "All Raw Triggers (Undeduped)"},
]


def _bucket_adr(val: float) -> str:
    if not math.isfinite(val) or val < 3.0:
        return "Slow (< 3%)"
    if val < 5.0:
        return "Moderate (3–5%)"
    if val <= 8.0:
        return "Leader (5–8%)"
    return "High Beta (> 8%)"


def _bucket_depth(val: float) -> str:
    if not math.isfinite(val):
        return "Clean (10–18%)"
    if val <= 10.0:
        return "Tight (≤ 10%)"
    if val <= 18.0:
        return "Clean (10–18%)"
    if val <= 28.0:
        return "Wide (18–28%)"
    return "Deep (> 28%)"


def _load_scan_modules():
    """Loads external scan detector package in isolation without polluting global sys.path or sys.modules."""
    global _SCAN_MODS
    if _SCAN_MODS is not None:
        return _SCAN_MODS

    import importlib

    shadow_keys = ("config", "indicators", "setups", "trendlab", "regime", "patterns", "emarider")
    with _SCAN_MOD_LOCK:
        if _SCAN_MODS is not None:
            return _SCAN_MODS
        orig_path = list(sys.path)
        saved_mods = {k: sys.modules.pop(k) for k in shadow_keys if k in sys.modules}
        try:
            sys.path.insert(0, str(SCAN_DIR))
            scfg = importlib.import_module("config")
            sind = importlib.import_module("indicators")
            sdet = importlib.import_module("setups")
            # Cache unique refs and keep our own repo's sys.modules/sys.path intact
            _SCAN_MODS = (scfg, sind, sdet)
            return _SCAN_MODS
        finally:
            for k in shadow_keys:
                sys.modules.pop(k, None)
            sys.modules.update(saved_mods)
            sys.path[:] = orig_path


def simulate_breakout_trade(
    entry_i: int,
    entry_px: float,
    bo_low: float,
    base_low: float,
    atr_e: float,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    e20: np.ndarray,
    s50: np.ndarray,
    dates: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Computes strictly causal forward breakout metrics with the empirical Real Breakout Stop."""
    n = len(c)
    fwd_bars = max(0, n - 1 - int(entry_i))
    atr_e = float(atr_e)
    entry_px = float(entry_px)
    bo_low = float(bo_low)
    base_low = float(base_low) if (base_low is not None and math.isfinite(float(base_low)) and float(base_low) > 0) else bo_low
    atr_pct = (atr_e / entry_px) * 100.0 if (entry_px > 0 and atr_e > 0) else np.nan
    hard_stop = min(base_low - 0.25 * atr_e, entry_px - 1.5 * atr_e)

    def _pct(px: float) -> Optional[float]:
        return round(((float(px) / entry_px) - 1.0) * 100.0, 2) if entry_px > 0 else None

    out: Dict[str, Any] = {
        "fwd_bars": int(fwd_bars),
        "atr_pct": round(atr_pct, 3) if math.isfinite(atr_pct) else np.nan,
        "stop_px": round(hard_stop, 4),
        "struct_stop_px": round(hard_stop, 4),
        "d5_ret_pct": _pct(c[entry_i + 5]) if fwd_bars >= 5 else np.nan,
        "d10_ret_pct": _pct(c[entry_i + 10]) if fwd_bars >= 10 else np.nan,
        "d20_ret_pct": _pct(c[entry_i + 20]) if fwd_bars >= 20 else np.nan,
    }

    h20 = min(20, fwd_bars)
    if h20 <= 0 or not math.isfinite(atr_pct) or atr_pct <= 0:
        out.update({
            "brk_2c_ema20": 99,
            "brk_sma50": 99,
            "brk_hard": 99,
            "brk_real_bo": 99,
            "hit_15atr": 99,
            "hit_20atr": 99,
            "real_ret_pct": np.nan,
            "real_r": np.nan,
            "real_mfe_pct": np.nan,
            "real_max_high": np.nan,
            "real_max_ext_atr": np.nan,
            "real_end_date": dates[entry_i] if (dates and entry_i < len(dates)) else None,
            "real_bo_outcome": "pending",
            "real_settled_2d": False,
            "real_worked_15d": False,
            "real_broke_15d": False,
            "d10_elig": False,
            "d20_elig": False,
        })
        return out

    fh = h[entry_i + 1 : entry_i + 1 + h20]
    fc = c[entry_i + 1 : entry_i + 1 + h20]
    fe20 = e20[entry_i + 1 : entry_i + 1 + h20]
    fs50 = s50[entry_i + 1 : entry_i + 1 + h20]

    # 1) 2 consecutive closes below 20 EMA
    brk_2c_ema20 = 99
    below20 = np.isfinite(fe20) & (fc < fe20)
    for k in range(1, h20):
        if below20[k] and below20[k - 1]:
            brk_2c_ema20 = k + 1
            break

    # 2) Daily close below 50 SMA
    b50_idx = np.flatnonzero(np.isfinite(fs50) & (fc < fs50))
    brk_sma50 = int(b50_idx[0] + 1) if len(b50_idx) else 99

    # 3) Daily close below hard base / -1.5xATR stop
    bh_idx = np.flatnonzero(fc < hard_stop)
    brk_hard = int(bh_idx[0] + 1) if len(bh_idx) else 99

    brk_real_bo = min(brk_2c_ema20, brk_sma50, brk_hard)

    h15_idx = np.flatnonzero(fh >= entry_px + 1.5 * atr_e)
    h20_idx = np.flatnonzero(fh >= entry_px + 2.0 * atr_e)
    hit_15atr = int(h15_idx[0] + 1) if len(h15_idx) else 99
    hit_20atr = int(h20_idx[0] + 1) if len(h20_idx) else 99

    exit_off = min(brk_real_bo, h20)
    real_ret_pct = ((float(fc[exit_off - 1]) / entry_px) - 1.0) * 100.0
    real_r = real_ret_pct / atr_pct

    mfe_w = min(15, h20)
    real_max_high = float(np.max(fh[:mfe_w]))
    real_mfe_pct = ((real_max_high / entry_px) - 1.0) * 100.0
    real_max_ext_atr = (real_max_high - entry_px) / atr_e

    end_i = min(n - 1, entry_i + exit_off)
    real_end_date = dates[end_i] if (dates and end_i < len(dates)) else None

    h15_lim = min(15, fwd_bars)
    worked_flag = (hit_20atr <= h15_lim) and (hit_20atr < brk_real_bo) and (real_ret_pct > 0.0)
    broke_flag = ((brk_real_bo <= h15_lim) and (brk_real_bo <= hit_20atr)) or (real_r <= -1.0)

    if fwd_bars < 2:
        outcome = "pending"
    elif worked_flag:
        outcome = "pass"
    elif broke_flag:
        outcome = "violated_low"
    else:
        outcome = "held_short"

    out.update({
        "brk_2c_ema20": int(brk_2c_ema20),
        "brk_sma50": int(brk_sma50),
        "brk_hard": int(brk_hard),
        "brk_real_bo": int(brk_real_bo),
        "hit_15atr": int(hit_15atr),
        "hit_20atr": int(hit_20atr),
        "real_ret_pct": round(real_ret_pct, 2),
        "real_r": round(real_r, 3),
        "real_mfe_pct": round(real_mfe_pct, 2),
        "real_max_high": round(real_max_high, 4),
        "real_max_ext_atr": round(real_max_ext_atr, 3),
        "real_end_date": real_end_date,
        "real_bo_outcome": outcome,
        "real_settled_2d": bool(fwd_bars >= 2),
        "real_worked_15d": bool(fwd_bars >= 2 and outcome == "pass"),
        "real_broke_15d": bool(fwd_bars >= 2 and outcome == "violated_low"),
        "d10_elig": bool(fwd_bars >= 10),
        "d20_elig": bool(fwd_bars >= 20),
    })
    return out


def _scan_symbol_breakouts(sym: str) -> List[Dict[str, Any]]:
    """Scans one symbol causally (2020+) using exact Port 8796 breakout detectors."""
    try:
        scfg, sind, sdet = _load_scan_modules()
    except Exception:
        return []

    df = datastore.load_bars(sym)
    if df is None or len(df) < 260:
        return []
    df = df[df.index >= "2018-09-01"]
    if len(df) < 260:
        return []
    df = sind.add_indicators(df)

    dates_idx = df.index
    dates = [d.strftime("%Y-%m-%d") for d in dates_idx]
    start_i = int(np.searchsorted(dates_idx, pd.Timestamp("2020-01-01")))
    n = len(df)
    if start_i >= n:
        return []

    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    e10 = df["ema10"].to_numpy(float)
    e20 = df["ema20"].to_numpy(float)
    s50 = df["sma50"].to_numpy(float)
    s200 = df["sma200"].to_numpy(float)
    atr14 = df["atr14"].to_numpy(float)
    rvol = df["rvol"].to_numpy(float)
    hi52 = df["hi52"].to_numpy(float)
    off_hi52 = df["off_hi52_pct"].to_numpy(float)

    csum_v = np.concatenate([[0.0], np.cumsum(np.nan_to_num(v))])
    max_h25 = pd.Series(h).shift(1).rolling(scfg.FB_MIN_BARS).max().to_numpy(float)

    recs: List[Dict[str, Any]] = []
    last_emit = {"qm_breakout": -999, "high_tight_flag": -999, "flat_base": -999}
    cooldown = 10

    def _emit(i: int, setup_name: str, res: Dict[str, Any]) -> None:
        entry_px = float(c[i])
        atr_e = float(atr14[i])
        if not math.isfinite(atr_e) or atr_e <= 0 or entry_px <= 0:
            return
        bo_low = float(l[i])
        bo_hi = float(h[i])
        rng = bo_hi - bo_low
        cpos = (entry_px - bo_low) / rng if rng > 0 else 0.5
        trig = float(res.get("trigger") or entry_px)
        base_lo = float(res.get("level") or bo_low)
        day_chg = ((entry_px / c[i - 1]) - 1.0) * 100.0 if (i > 0 and c[i - 1] > 0) else 0.0
        state_val = str(res.get("state") or "")
        raw_depth = res.get("pullback_pct") if res.get("pullback_pct") is not None else res.get("depth_pct")
        depth_pct = float(raw_depth) if raw_depth is not None else np.nan
        raw_move = res.get("move_pct") if res.get("move_pct") is not None else (
            res.get("pole_gain_pct") if res.get("pole_gain_pct") is not None else res.get("prior_gain_pct")
        )
        move_pct = float(raw_move) if raw_move is not None else np.nan

        sim = simulate_breakout_trade(i, entry_px, bo_low, base_lo, atr_e, h, l, c, e20, s50, dates=dates)
        recs.append({
            "symbol": sym,
            "entry_date": dates[i],
            "ep_date": dates[i],
            "setup": setup_name,
            "setup_label": BO_SETUP_LABELS[setup_name],
            "state": state_val,
            "state_label": "Vol-Confirmed" if state_val == "breakout" else "Low-Vol Breakout",
            "entry_px": round(entry_px, 4),
            "d1_high": round(bo_hi, 4),
            "d1_low": round(bo_low, 4),
            "d1_close": round(entry_px, 4),
            "d1_atr14": round(atr_e, 4),
            "trigger": round(trig, 4),
            "base_low": round(base_lo, 4),
            "bo_day_chg_pct": round(day_chg, 2),
            "close_pos": round(float(cpos), 3),
            "rvol": round(float(rvol[i]), 2) if math.isfinite(rvol[i]) else np.nan,
            "cons_bars": int(res.get("cons_bars") or 0),
            "base_depth_pct": round(depth_pct, 1) if math.isfinite(depth_pct) else np.nan,
            "move_pct": round(move_pct, 1) if math.isfinite(move_pct) else np.nan,
            "pattern": str(res.get("pattern") or "flat_base"),
            **sim,
        })

    for i in range(max(start_i, 210), n):
        if c[i] < 5.0:
            continue

        # 1. QM Breakout
        if i - last_emit["qm_breakout"] >= cooldown and e10[i] > e20[i] and c[i] >= s50[i]:
            win_len = max(1, min(i, scfg.QMB_CONTRACT_WIN))
            vbase = (csum_v[i] - csum_v[max(0, i - scfg.QMB_CONTRACT_WIN)]) / win_len
            if vbase > 0 and v[i] >= scfg.QMB_BREAKOUT_VOL * vbase:
                w_start = max(0, i - (scfg.QMB_MOVE_LOOKBACK + scfg.QMB_CONS_MAX))
                hi_pos = w_start + int(np.argmax(h[w_start:i]))
                cons_bars = i - hi_pos
                if scfg.QMB_CONS_MIN <= cons_bars <= scfg.QMB_CONS_MAX:
                    mstart = max(0, hi_pos - scfg.QMB_MOVE_MAX_BARS)
                    mlo = float(np.min(l[mstart : hi_pos + 1]))
                    if mlo > 0 and (h[hi_pos] / mlo - 1.0) * 100.0 >= scfg.QMB_MIN_MOVE:
                        cons_lo = float(np.min(l[hi_pos : i + 1]))
                        if (1.0 - cons_lo / h[hi_pos]) * 100.0 <= scfg.QMB_MAX_PULLBACK:
                            if not np.any(c[hi_pos + 1 : i + 1] < s50[hi_pos + 1 : i + 1]) and s50[i] > s50[hi_pos + 1]:
                                try:
                                    res = sdet.detect_qm_breakout(df.iloc[max(0, i - 359) : i + 1])
                                except Exception:
                                    res = None
                                if res and res.get("state") == "breakout":
                                    _emit(i, "qm_breakout", res)
                                    last_emit["qm_breakout"] = i

        # 2. High Tight Flag
        if (
            i - last_emit["high_tight_flag"] >= cooldown
            and i >= 220
            and c[i] > s50[i] > s200[i]
            and s50[i] > s50[i - scfg.HTF_RISING_MA_BARS]
            and s200[i] > s200[i - scfg.HTF_RISING_MA_BARS]
            and math.isfinite(off_hi52[i])
            and off_hi52[i] >= -scfg.HTF_NEAR_HIGH
        ):
            w_start = max(0, i - scfg.HTF_LOOKBACK)
            hi_pos = w_start + int(np.argmax(h[w_start:i]))
            flag_bars = i - hi_pos
            if scfg.HTF_FLAG_MIN_BARS <= flag_bars <= scfg.HTF_FLAG_MAX_BARS:
                mstart = max(0, hi_pos - scfg.HTF_POLE_MAX_BARS)
                mlo = float(np.min(l[mstart : hi_pos + 1]))
                if mlo > 0 and (h[hi_pos] / mlo - 1.0) * 100.0 >= scfg.HTF_MIN_GAIN_PCT:
                    flo = float(np.min(l[hi_pos : i + 1]))
                    if (1.0 - flo / h[hi_pos]) * 100.0 <= scfg.HTF_MAX_PULLBACK_PCT:
                        try:
                            res = sdet.detect_high_tight_flag(df.iloc[max(0, i - 359) : i + 1])
                        except Exception:
                            res = None
                        if res and res.get("state") in ("breakout", "breakout_lowvol"):
                            _emit(i, "high_tight_flag", res)
                            last_emit["high_tight_flag"] = i

        # 3. Flat Base
        if (
            i - last_emit["flat_base"] >= cooldown
            and i >= 220
            and c[i] > s50[i] > s200[i]
            and s200[i] > s200[i - 20]
            and math.isfinite(max_h25[i])
            and c[i] > max_h25[i]
            and math.isfinite(hi52[i])
            and c[i] >= hi52[i] * (1.0 - scfg.FB_NEAR_HIGH / 100.0)
        ):
            try:
                res = sdet.detect_flat_base(df.iloc[max(0, i - 359) : i + 1])
            except Exception:
                res = None
            if res and res.get("state") in ("breakout", "breakout_lowvol"):
                _emit(i, "flat_base", res)
                last_emit["flat_base"] = i

    return recs


def _bo_cache_signature() -> Dict[str, Any]:
    spy_path = datastore.bar_path("SPY")
    spy_mtime = round(spy_path.stat().st_mtime, 2) if spy_path.exists() else None
    spy_df = datastore.load_bars("SPY")
    spy_latest = spy_df.index[-1].strftime("%Y-%m-%d") if (spy_df is not None and not spy_df.empty) else ""
    labels_path = ROOT / "data" / "labels.json"
    labels_mtime = round(labels_path.stat().st_mtime, 2) if labels_path.exists() else None
    return {
        "schema": SCHEMA_VERSION,
        "spy_latest": spy_latest,
        "spy_mtime": spy_mtime,
        "labels_mtime": labels_mtime,
    }


def _load_bo_disk_cache(sig: Dict[str, Any]) -> Optional[pd.DataFrame]:
    if not CACHE_PARQUET_PATH.exists() or not CACHE_META_PATH.exists():
        return None
    try:
        with open(CACHE_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta != sig:
            return None
        return pd.read_parquet(CACHE_PARQUET_PATH)
    except Exception:
        return None


def _save_bo_disk_cache(sig: Dict[str, Any], df: pd.DataFrame) -> None:
    try:
        CACHE_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(CACHE_PARQUET_PATH, index=False)
        with open(CACHE_META_PATH, "w", encoding="utf-8") as f:
            json.dump(sig, f, indent=2)
    except Exception:
        pass


def _build_breakout_events_df() -> pd.DataFrame:
    rs_files = sorted(glob.glob(str(RS_HIST_DIR / "rs_*.parquet")))
    rs_files = [f for f in rs_files if Path(f).stem.split("_")[-1].isdigit() and int(Path(f).stem.split("_")[-1]) >= 2020]
    if not rs_files:
        return pd.DataFrame()

    labels.load()
    rs_cols = [
        "date", "symbol", "close", "rs_score", "ret_1m", "ret_3m", "ret_6m",
        "dist_52w_high", "adr_pct", "dvol_m", "above_50", "above_200", "stage2",
        "is_etf", "sector", "theme",
    ]
    rs_df = pd.concat([pd.read_parquet(f, columns=rs_cols) for f in rs_files], ignore_index=True)
    rs_df = rs_df[rs_df["is_etf"] == False].copy()  # noqa: E712
    if rs_df.empty:
        return pd.DataFrame()

    rs_df["date"] = pd.to_datetime(rs_df["date"]).dt.strftime("%Y-%m-%d")
    rs_df["symbol"] = rs_df["symbol"].astype(str).str.upper()

    spy = datastore.load_bars("SPY")
    spy_above50_map: Dict[str, bool] = {}
    if spy is not None and not spy.empty:
        spy_c = spy["close"].astype(float)
        spy_sma50 = spy_c.rolling(50).mean()
        spy_above50_map = {str(d)[:10]: bool(cv >= sv) for d, cv, sv in zip(spy.index, spy_c, spy_sma50) if not math.isnan(sv)}

    active = universe.active_symbols()
    liq_syms = set(rs_df.loc[rs_df["dvol_m"] >= 25.0, "symbol"].unique())
    elig_syms = sorted(liq_syms & active) if active is not None else sorted(liq_syms)
    if not elig_syms:
        return pd.DataFrame()

    all_recs: List[Dict[str, Any]] = []
    _load_scan_modules()
    with ThreadPoolExecutor(max_workers=3) as ex:
        for chunk in ex.map(_scan_symbol_breakouts, elig_syms):
            if chunk:
                all_recs.extend(chunk)

    if not all_recs:
        return pd.DataFrame()

    ev_df = pd.DataFrame(all_recs)
    rs_key = rs_df[
        ["date", "symbol", "rs_score", "ret_1m", "ret_3m", "ret_6m",
         "dist_52w_high", "adr_pct", "dvol_m", "above_50", "above_200", "stage2", "sector", "theme"]
    ].rename(columns={"date": "entry_date"})
    ev_df = ev_df.merge(rs_key, on=["symbol", "entry_date"], how="inner")
    ev_df = ev_df[(ev_df["dvol_m"] >= 25.0) & (ev_df["entry_px"] >= 5.0)].copy()
    if ev_df.empty:
        return pd.DataFrame()

    ev_df["spy_above_50"] = ev_df["entry_date"].map(spy_above50_map).fillna(True).astype(bool)
    ev_df["market_regime"] = np.where(ev_df["spy_above_50"], "Bullish (SPY ≥ 50 SMA)", "Caution (SPY < 50 SMA)")

    sym_meta: Dict[str, Tuple[str, str, str, str, str]] = {}
    for sym, sec in zip(ev_df["symbol"], ev_df["sector"]):
        if sym in sym_meta:
            continue
        cur_sec = str(labels.sector(sym) or (sec if pd.notna(sec) else "") or "").strip()
        sp_c = (labels.spdr_of(cur_sec) if cur_sec else None) or "OTHER"
        sp_s = ep_ft.SPDR_LABELS.get(sp_c, "Other / Unknown")
        grps = uc_ft.resolve_all_groups(sym=sym, fallback_sector=cur_sec)
        prim_g = uc_ft.resolve_eff_group({"symbol": sym, "sector": cur_sec})
        sym_meta[sym] = (cur_sec, sp_c, sp_s, prim_g, "|".join(grps))

    ev_df["sector"] = ev_df["symbol"].map(lambda s: sym_meta[s][0])
    ev_df["spdr_code"] = ev_df["symbol"].map(lambda s: sym_meta[s][1])
    ev_df["spdr_sector"] = ev_df["symbol"].map(lambda s: sym_meta[s][2])
    ev_df["eff_group"] = ev_df["symbol"].map(lambda s: sym_meta[s][3])
    ev_df["all_groups"] = ev_df["symbol"].map(lambda s: sym_meta[s][4])

    # Mark causal 11-calendar-day deduplicated breakout episodes across all setups (HTF > QM > FB)
    prio = {"high_tight_flag": 0, "qm_breakout": 1, "flat_base": 2}
    ev_df["_prio"] = ev_df["setup"].map(prio).fillna(9)
    ev_df = ev_df.sort_values(by=["symbol", "entry_date", "_prio"], ascending=[True, True, True]).reset_index(drop=True)
    dt_ords = pd.to_datetime(ev_df["entry_date"]).to_numpy(dtype="datetime64[D]").astype(np.int64)
    syms_arr = ev_df["symbol"].to_numpy()
    prim_all = np.zeros(len(ev_df), dtype=bool)
    last_all: Dict[str, int] = {}
    for idx_r in range(len(ev_df)):
        s_r = syms_arr[idx_r]
        d_r = int(dt_ords[idx_r])
        if d_r - last_all.get(s_r, -9999) >= 11:
            prim_all[idx_r] = True
            last_all[s_r] = d_r
    ev_df["is_primary_all"] = prim_all
    ev_df = ev_df.drop(columns=["_prio"])

    a200 = ev_df["above_200"].fillna(False).astype(bool)
    a50 = ev_df["above_50"].fillna(False).astype(bool)
    dist = pd.to_numeric(ev_df["dist_52w_high"], errors="coerce").fillna(-99.0)
    r6 = pd.to_numeric(ev_df["ret_6m"], errors="coerce").fillna(0.0)
    ev_df["stk_life"] = np.select(
        [
            a200 & (r6 >= 60.0) & (dist >= -15.0),
            a200 & (dist >= -10.0) & (r6 >= 20.0) & (r6 < 60.0),
            a200 & a50 & (r6 < 20.0) & (dist >= -25.0),
            a200 & (dist < -10.0) & (dist >= -25.0),
        ],
        [
            "Extended Leader (6M ≥ 60%)",
            "Established Near 52W (≤ 10%)",
            "Early Stage 2 (6M < 20%)",
            "Stage 2 Pullback (10–25% off)",
        ],
        default="Deep Base / Below 200",
    )

    ev_df["year"] = ev_df["entry_date"].str[:4]
    ev_df["month"] = ev_df["entry_date"].str[:7]
    ev_df["rs_bucket"] = ev_df["rs_score"].astype(float).map(uc_ft._bucket_rs)
    ev_df["adr_bucket"] = ev_df["adr_pct"].astype(float).map(_bucket_adr)
    ev_df["close_pos_bucket"] = ev_df["close_pos"].astype(float).map(uc_ft._bucket_cpos)
    ev_df["base_depth_bucket"] = pd.to_numeric(ev_df["base_depth_pct"], errors="coerce").map(_bucket_depth)

    out = ev_df.sort_values(by=["entry_date", "symbol", "setup"], ascending=[False, True, True]).reset_index(drop=True)
    try:
        import gc
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
        gc.collect()
    except Exception:
        pass
    return out


def get_breakout_events_df(force_reload: bool = False) -> pd.DataFrame:
    """Returns cached causal breakout dataset, rebuilding automatically on bar/RS updates."""
    global _BO_EVENTS_CACHE, _BO_EVENTS_SIG
    sig = _bo_cache_signature()
    if _BO_EVENTS_CACHE is not None and not force_reload and _BO_EVENTS_SIG == sig:
        return _BO_EVENTS_CACHE

    with _BO_LOCK:
        if _BO_EVENTS_CACHE is not None and not force_reload and _BO_EVENTS_SIG == sig:
            return _BO_EVENTS_CACHE

        if not force_reload:
            disk_df = _load_bo_disk_cache(sig)
            if disk_df is not None:
                if _BO_EVENTS_SIG != sig:
                    _BO_BASELINES_CACHE.clear()
                    _BO_BRIEFING_CACHE.clear()
                _BO_EVENTS_CACHE = disk_df
                _BO_EVENTS_SIG = sig
                return _BO_EVENTS_CACHE

        df = _build_breakout_events_df()
        if _BO_EVENTS_SIG != sig:
            _BO_BASELINES_CACHE.clear()
            _BO_BRIEFING_CACHE.clear()
        _BO_EVENTS_CACHE = df
        _BO_EVENTS_SIG = sig
        if not df.empty:
            _save_bo_disk_cache(sig, df)
        return _BO_EVENTS_CACHE


def invalidate_cache() -> None:
    global _BO_EVENTS_CACHE, _BO_EVENTS_SIG
    with _BO_LOCK:
        _BO_EVENTS_CACHE = None
        _BO_EVENTS_SIG = None
        _BO_BASELINES_CACHE.clear()
        _BO_BRIEFING_CACHE.clear()


def _project_bo_rule_view(df: pd.DataFrame, rule_id: str) -> pd.DataFrame:
    if df.empty:
        return df
    rule_meta = BREAKOUT_RULES[rule_id]
    out = df.copy()
    entry_px = pd.to_numeric(out["entry_px"], errors="coerce")
    atr_e = pd.to_numeric(out["d1_atr14"], errors="coerce")

    if rule_meta["mode"] == "real_breakout":
        elig = out["real_settled_2d"].fillna(False).astype(bool)
        pass_mask = elig & (out["real_bo_outcome"].astype(str) == "pass")
        broke_s = out["real_bo_outcome"].astype(str) == "violated_low"
        low_held = elig & (~broke_s)
        target_px = entry_px + 2.0 * atr_e

        detail_arr = np.full(len(out), "pending", dtype=object)
        detail_arr[elig & pass_mask] = "pass"
        detail_arr[elig & (~pass_mask) & (~broke_s)] = "held_short"
        detail_arr[elig & broke_s] = "violated_low"

        out["horizon_max_high"] = out["real_max_high"]
        out["horizon_max_ext_atr"] = out["real_max_ext_atr"]
        out["horizon_mfe_pct"] = out["real_mfe_pct"]
        out["target_price"] = target_px.round(4)
        end_dates = out["real_end_date"]
        ret_series = pd.to_numeric(out["real_ret_pct"], errors="coerce")
    else:
        h = int(rule_meta["horizon_bars"])
        t_atr = float(rule_meta["target_atr"])
        elig = out[f"d{h}_elig"].fillna(False).astype(bool)
        hit_col = "hit_15atr" if h == 10 else "hit_20atr"
        hit_d = pd.to_numeric(out[hit_col], errors="coerce").fillna(99)
        brk_d = pd.to_numeric(out["brk_real_bo"], errors="coerce").fillna(99)

        pass_mask = elig & (hit_d <= h) & (hit_d < brk_d)
        broke_s = elig & (brk_d <= h) & (brk_d <= hit_d)
        low_held = elig & (~broke_s)
        target_px = entry_px + t_atr * atr_e

        detail_arr = np.full(len(out), "pending", dtype=object)
        detail_arr[pass_mask] = "pass"
        detail_arr[elig & (~pass_mask) & (~broke_s)] = "held_short"
        detail_arr[broke_s] = "violated_low"

        out["horizon_max_high"] = out["real_max_high"]
        out["horizon_max_ext_atr"] = out["real_max_ext_atr"]
        out["horizon_mfe_pct"] = out["real_mfe_pct"]
        out["target_price"] = target_px.round(4)
        end_dates = out["real_end_date"]
        ret_series = pd.to_numeric(out[f"d{h}_ret_pct"], errors="coerce")

    passed_arr = np.empty(len(out), dtype=object)
    passed_arr[:] = None
    passed_arr[elig & pass_mask] = True
    passed_arr[elig & (~pass_mask)] = False

    status_arr = np.full(len(out), "pending", dtype=object)
    status_arr[elig] = "evaluated"

    out["status"] = status_arr
    out["has_enough_info"] = elig
    out["passed"] = pd.Series(passed_arr, index=out.index, dtype=object)
    out["outcome_detail"] = pd.Series(detail_arr, index=out.index, dtype=object)
    out["horizon_low_held"] = low_held.where(elig, other=pd.NA)
    out["horizon_ret_pct"] = ret_series
    out["horizon_end_date"] = end_dates
    out["d2_date"] = end_dates
    return out


def _compute_bo_groups(
    df: pd.DataFrame,
    group_by: str,
    rule_meta: Dict[str, Any],
    min_group_n: int = 1,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    col = BO_GROUP_COL_MAP.get(group_by, "eff_group")
    if df.empty or col not in df.columns:
        return [], None, None

    outcome_ids = [o["id"] for o in rule_meta.get("outcomes", [])]
    rows: List[Dict[str, Any]] = []
    for cat, g in df.groupby(col, dropna=False):
        cat_str = str(cat) if (cat is not None and pd.notna(cat) and str(cat) != "") else "Unknown"
        elig = g[g["has_enough_info"] == True]  # noqa: E712
        elig_n = int(len(elig))
        if elig_n < max(0, int(min_group_n)):
            continue
        uniq_stocks = int(elig["symbol"].nunique()) if elig_n > 0 else int(g["symbol"].nunique())
        pend_n = int((g["status"] == "pending").sum())
        pass_n = int((elig["passed"] == True).sum()) if elig_n > 0 else 0  # noqa: E712
        fail_n = int((elig["passed"] == False).sum()) if elig_n > 0 else 0  # noqa: E712
        lh_n = int((elig["horizon_low_held"] == True).sum()) if elig_n > 0 else 0  # noqa: E712
        out_counts = {oid: (int((elig["outcome_detail"] == oid).sum()) if elig_n > 0 else 0) for oid in outcome_ids}

        s_ret = pd.to_numeric(elig["horizon_ret_pct"], errors="coerce").dropna() if elig_n > 0 else pd.Series(dtype=float)
        avg_ret = round(float(s_ret.mean()), 2) if not s_ret.empty else None
        higher_pct = round(float((s_ret > 0).mean() * 100.0), 1) if not s_ret.empty else None
        s_mfe = pd.to_numeric(elig["horizon_mfe_pct"], errors="coerce").dropna() if (elig_n > 0 and "horizon_mfe_pct" in elig.columns) else pd.Series(dtype=float)
        avg_mfe = round(float(s_mfe.mean()), 2) if not s_mfe.empty else None
        s_r = pd.to_numeric(elig["real_r"], errors="coerce").dropna() if (elig_n > 0 and "real_r" in elig.columns) else pd.Series(dtype=float)
        avg_r = round(float(s_r.mean()), 2) if not s_r.empty else None
        viol_n = out_counts.get("violated_low", 0)
        broke_pct = round((viol_n / elig_n) * 100.0, 1) if elig_n > 0 else None

        rows.append({
            "category": cat_str,
            "unique_stocks": uniq_stocks,
            "total_events": int(len(g)),
            "eligible_count": elig_n,
            "pending_count": pend_n,
            "passed_count": pass_n,
            "failed_count": fail_n,
            "follow_through_pct": round((pass_n / elig_n) * 100.0, 1) if elig_n > 0 else None,
            "low_held_pct": round((lh_n / elig_n) * 100.0, 1) if elig_n > 0 else None,
            "higher_pct": higher_pct,
            "broke_pct": broke_pct,
            "avg_mfe_pct": avg_mfe,
            "avg_r": avg_r,
            "outcome_counts": out_counts,
            "held_short_count": out_counts.get("held_short", 0),
            "violated_hit_count": 0,
            "violated_low_count": viol_n,
            "avg_horizon_ret_pct": avg_ret,
            "avg_d2_close_pct": avg_ret,
        })

    if group_by in BO_ORDERED_GROUPS:
        order_map = {name: i for i, name in enumerate(BO_ORDERED_GROUPS[group_by])}
        rows.sort(key=lambda r: (order_map.get(r["category"], 999), r["category"]))
    elif group_by in ("month", "year"):
        rows.sort(key=lambda r: r["category"], reverse=True)
    else:
        rows.sort(
            key=lambda r: (
                -(r["avg_r"] if r["avg_r"] is not None else -99.0),
                -(r["follow_through_pct"] if r["follow_through_pct"] is not None else -1.0),
                -r["eligible_count"],
                r["category"],
            )
        )

    valid_ext = [r for r in rows if r["follow_through_pct"] is not None and r["unique_stocks"] >= max(2, int(min_group_n))]
    if not valid_ext:
        valid_ext = [r for r in rows if r["follow_through_pct"] is not None and r["eligible_count"] >= 1]
    best_group = max(valid_ext, key=lambda r: (r["avg_r"] or -99.0, r["follow_through_pct"] or 0.0, r["eligible_count"])) if valid_ext else None
    worst_group = min(valid_ext, key=lambda r: (r["avg_r"] or 99.0, r["follow_through_pct"] or 100.0, -r["eligible_count"])) if valid_ext else None
    return rows, best_group, worst_group


def analyze_breakout_follow_through(
    setup: str = "breakouts",
    rule_id: str = "bo_real_ft",
    window: str = "35d",
    start_date: str = "",
    end_date: str = "",
    group_by: str = "eff_group",
    rolling_days: int = 10,
    spdr_sector: str = "all",
    stage2: str = "all",
    market_regime: str = "all",
    min_rs: float = 0.0,
    min_dvol_m: float = 0.0,
    min_adr: float = 0.0,
    min_close_pos: float = 0.0,
    search_q: str = "",
    drill_value: str = "",
    outcome_filter: str = "all",
    min_group_n: int = 1,
    max_events: int = 300,
    universe: str = "primary",
    force_reload: bool = False,
) -> Dict[str, Any]:
    """Computes Breakout follow-through summary, group table, rolling trend, and event list."""
    t0 = time.time()
    setup_clean = (setup or "breakouts").strip().lower()
    if setup_clean not in SETUP_TO_BO_TYPE:
        setup_clean = "breakouts"
    bo_type = SETUP_TO_BO_TYPE[setup_clean]

    rule_id_clean = (rule_id or "bo_real_ft").strip().lower()
    if rule_id_clean not in BREAKOUT_RULES:
        rule_id_clean = "bo_real_ft"
    rule_meta = BREAKOUT_RULES[rule_id_clean]

    group_by_clean = (group_by or "eff_group").strip().lower()
    if group_by_clean not in BO_GROUP_COL_MAP:
        group_by_clean = "eff_group"

    univ_clean = (universe or "primary").strip().lower()
    if univ_clean not in ("primary", "vol_confirmed", "high_adr", "leaders", "all"):
        univ_clean = "primary"

    df = get_breakout_events_df(force_reload=force_reload)
    if not df.empty and bo_type != "all":
        df = df[df["setup"] == bo_type].copy()
    else:
        df = df.copy()
    if not df.empty and "ep_date" not in df.columns:
        df["ep_date"] = df["entry_date"]

    if not df.empty and univ_clean != "all":
        if bo_type == "all" and "is_primary_all" in df.columns:
            df = df[df["is_primary_all"] == True]  # noqa: E712
        if univ_clean == "vol_confirmed":
            df = df[df["state"] == "breakout"]
        elif univ_clean == "high_adr":
            df = df[df["adr_pct"] >= 4.0]
        elif univ_clean == "leaders":
            df = df[df["rs_score"] >= 80.0]

    spy_dates = ep_ft._get_spy_trading_dates()
    df, eff_start, eff_end = ep_ft._apply_date_window(df, "all_eligible", window, start_date, end_date, spy_dates)

    if not df.empty:
        spdr_f = (spdr_sector or "all").strip()
        if spdr_f.lower() != "all":
            df = df[(df["spdr_sector"] == spdr_f) | (df["spdr_code"].str.lower() == spdr_f.lower())]
        s2_f = (stage2 or "all").strip().lower()
        if s2_f in ("1", "true", "stage2", "yes"):
            df = df[df["stage2"] == True]  # noqa: E712
        elif s2_f in ("0", "false", "non_stage2", "no"):
            df = df[df["stage2"] == False]  # noqa: E712
        reg_f = (market_regime or "all").strip().lower()
        if reg_f in ("bull", "bullish", "spy_50", "true"):
            df = df[df["spy_above_50"] == True]  # noqa: E712
        elif reg_f in ("caution", "bear", "bearish", "false"):
            df = df[df["spy_above_50"] == False]  # noqa: E712

        if min_rs and float(min_rs) > 0:
            df = df[df["rs_score"] >= float(min_rs)]
        if min_dvol_m and float(min_dvol_m) > 0:
            df = df[df["dvol_m"] >= float(min_dvol_m)]
        if min_adr and float(min_adr) > 0:
            df = df[df["adr_pct"] >= float(min_adr)]
        if min_close_pos and float(min_close_pos) > 0:
            df = df[df["close_pos"] >= float(min_close_pos)]

        q_clean = (search_q or "").strip().lower()
        if q_clean:
            all_g_col = df["all_groups"].astype(str) if "all_groups" in df.columns else df["eff_group"].astype(str)
            hay = (
                df["symbol"].astype(str)
                + " "
                + df["eff_group"].astype(str)
                + " "
                + all_g_col
                + " "
                + df["sector"].astype(str)
                + " "
                + df["theme"].astype(str)
                + " "
                + df["setup_label"].astype(str)
            ).str.lower()
            df = df[hay.str.contains(q_clean, regex=False)]

    df = _project_bo_rule_view(df, rule_id_clean)
    summary = ep_ft._compute_summary(df, rule_meta)
    elig_df = df[df["has_enough_info"] == True] if not df.empty else df  # noqa: E712
    summary["unique_stocks"] = int(elig_df["symbol"].nunique()) if not elig_df.empty else 0
    if not elig_df.empty:
        s_ret = pd.to_numeric(elig_df["horizon_ret_pct"], errors="coerce").dropna()
        s_mfe = pd.to_numeric(elig_df["horizon_mfe_pct"], errors="coerce").dropna() if "horizon_mfe_pct" in elig_df.columns else pd.Series(dtype=float)
        s_r = pd.to_numeric(elig_df["real_r"], errors="coerce").dropna()
        summary["higher_pct"] = round(float((s_ret > 0).mean() * 100.0), 1) if not s_ret.empty else None
        summary["avg_mfe_pct"] = round(float(s_mfe.mean()), 2) if not s_mfe.empty else None
        summary["avg_r"] = round(float(s_r.mean()), 2) if not s_r.empty else None
        summary["broke_pct"] = round(float((elig_df["outcome_detail"] == "violated_low").mean() * 100.0), 1)
    else:
        summary["higher_pct"] = None
        summary["avg_mfe_pct"] = None
        summary["avg_r"] = None
        summary["broke_pct"] = None

    groups, best_group, worst_group = _compute_bo_groups(df, group_by_clean, rule_meta, min_group_n=min_group_n)
    timeseries = ep_ft._compute_timeseries(df, rolling_days=rolling_days, spy_dates=spy_dates)

    ev_df = df.copy()
    drill_clean = (drill_value or "").strip()
    gcol = BO_GROUP_COL_MAP[group_by_clean]
    if not ev_df.empty and drill_clean and gcol in ev_df.columns:
        if group_by_clean in ("eff_group", "theme") and "all_groups" in ev_df.columns:
            has_grp = ev_df["all_groups"].astype(str).map(lambda x: drill_clean in x.split("|"))
            ev_df = ev_df[(ev_df[gcol].astype(str) == drill_clean) | has_grp]
        else:
            ev_df = ev_df[ev_df[gcol].astype(str) == drill_clean]

    out_f = (outcome_filter or "all").strip().lower()
    valid_outcomes = {o["id"] for o in rule_meta.get("outcomes", [])}
    if not ev_df.empty and out_f != "all":
        if out_f == "pass":
            ev_df = ev_df[(ev_df["has_enough_info"] == True) & (ev_df["passed"] == True)]  # noqa: E712
        elif out_f == "fail":
            ev_df = ev_df[(ev_df["has_enough_info"] == True) & (ev_df["passed"] == False)]  # noqa: E712
        elif out_f in valid_outcomes:
            ev_df = ev_df[ev_df["outcome_detail"] == out_f]
        elif out_f == "pending":
            ev_df = ev_df[ev_df["status"] == "pending"]

    events_total = int(len(ev_df))
    events = (
        ev_df.sort_values(by=["entry_date", "symbol"], ascending=[False, True]).head(max(1, int(max_events))).to_dict(orient="records")
        if not ev_df.empty
        else []
    )
    latest_data_date = spy_dates[-1].strftime("%Y-%m-%d") if len(spy_dates) > 0 else ""

    return ep_ft._sanitize_for_json({
        "setup": setup_clean,
        "universe": univ_clean,
        "rule": {
            "id": rule_meta["id"],
            "name": rule_meta["name"],
            "short_label": rule_meta["short_label"],
            "description": rule_meta["description"],
            "min_forward_bars": rule_meta["min_forward_bars"],
            "horizon_bars": rule_meta["horizon_bars"],
            "mode": rule_meta["mode"],
            "has_atr_mult": False,
            "outcomes": rule_meta.get("outcomes", []),
        },
        "atr_mult": 2.0,
        "scope": univ_clean,
        "survivorship_warning": False,
        "window": (window or "35d").strip().lower(),
        "effective_start_date": eff_start,
        "effective_end_date": eff_end,
        "latest_data_date": latest_data_date,
        "group_by": group_by_clean,
        "rolling_days": int(rolling_days),
        "drill_value": drill_clean,
        "outcome_filter": out_f,
        "summary": summary,
        "best_group": best_group,
        "worst_group": worst_group,
        "groups": groups,
        "timeseries": timeseries,
        "events_total_matched": events_total,
        "events": events,
        "compute_ms": round((time.time() - t0) * 1000.0, 1),
    })


def _summarize_bo_groups_for_briefing(
    active_df: pd.DataFrame,
    group_mode: str = "all_groups",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Builds Working, Watch (2-stock hot pocket), and Broken theme lists with unique_stocks >= 2 guard."""
    if active_df.empty:
        return [], [], []

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    if group_mode == "spdr_sector":
        for _, row in active_df.iterrows():
            name = str(row.get("spdr_sector") or "").strip()
            if not name or name in ("Unknown", "General", "Other / Unknown"):
                continue
            buckets.setdefault(name, []).append({
                "sym": row["symbol"],
                "worked": row.get("real_bo_outcome") == "pass",
                "broke": row.get("real_bo_outcome") == "violated_low",
                "ret": row.get("real_ret_pct"),
                "r": row.get("real_r"),
                "mfe": row.get("real_mfe_pct"),
            })
    else:
        has_all = "all_groups" in active_df.columns
        for _, row in active_df.iterrows():
            raw_gs = str(row.get("all_groups") if has_all else row.get("eff_group") or "")
            for name in [g.strip() for g in raw_gs.split("|") if g.strip()]:
                if name in ("Unknown", "General", "Other / Unknown"):
                    continue
                buckets.setdefault(name, []).append({
                    "sym": row["symbol"],
                    "worked": row.get("real_bo_outcome") == "pass",
                    "broke": row.get("real_bo_outcome") == "violated_low",
                    "ret": row.get("real_ret_pct"),
                    "r": row.get("real_r"),
                    "mfe": row.get("real_mfe_pct"),
                })

    leading: List[Dict[str, Any]] = []
    watch_thin: List[Dict[str, Any]] = []
    weak: List[Dict[str, Any]] = []

    for name, recs in buckets.items():
        stocks = len({r["sym"] for r in recs})
        n_ep = len(recs)
        if stocks < 2:
            continue

        rets = [float(r["ret"]) for r in recs if r["ret"] is not None and math.isfinite(float(r["ret"]))]
        rs = [float(r["r"]) for r in recs if r["r"] is not None and math.isfinite(float(r["r"]))]
        mfes = [float(r["mfe"]) for r in recs if r["mfe"] is not None and math.isfinite(float(r["mfe"]))]
        if not rets or not rs:
            continue

        higher_pct = round(sum(1 for x in rets if x > 0.0) / len(rets) * 100.0, 1)
        worked_pct = round(sum(1 for r in recs if r["worked"]) / n_ep * 100.0, 1)
        broke_pct = round(sum(1 for r in recs if r["broke"]) / n_ep * 100.0, 1)
        avg_ret = round(sum(rets) / len(rets), 2)
        avg_r = round(sum(rs) / len(rs), 2)
        avg_mfe = round(sum(mfes) / len(mfes), 2) if mfes else 0.0

        row_base = {
            "name": name,
            "kind": "sector" if group_mode == "spdr_sector" else "eff_group",
            "stocks": stocks,
            "episodes": n_ep,
            "worked_pct": worked_pct,
            "higher_pct": higher_pct,
            "broke_pct": broke_pct,
            "avg_ret_pct": avg_ret,
            "avg_r": avg_r,
            "avg_mfe_pct": avg_mfe,
            "sample_confidence": "High" if stocks >= 6 else ("Medium" if n_ep >= 3 else "Thin"),
            "is_thin_sample": n_ep < 3,
        }

        if n_ep >= 3 and higher_pct >= 60.0 and avg_r >= 0.35 and broke_pct <= 35.0:
            status = "Strong" if (avg_r >= 0.75 or worked_pct >= 50.0) else "Grinding"
            leading.append({**row_base, "status": status})
        elif n_ep == 2 and stocks == 2 and higher_pct >= 100.0 and avg_r >= 0.50 and broke_pct == 0.0:
            watch_thin.append({**row_base, "status": "Watch"})
        elif (n_ep >= 3 and (higher_pct < 40.0 or avg_r <= -0.35 or broke_pct >= 55.0)) or (n_ep >= 2 and broke_pct >= 80.0):
            status = "Failing" if (broke_pct >= 65.0 or avg_r <= -0.60) else "Weak"
            weak.append({**row_base, "status": status})

    leading.sort(key=lambda r: (0 if r["status"] == "Strong" else 1, -r["avg_r"], -r["stocks"], r["name"]))
    watch_thin.sort(key=lambda r: (-r["avg_r"], r["name"]))
    weak.sort(key=lambda r: (r["avg_r"], -r["broke_pct"], -r["stocks"], r["name"]))
    return leading, watch_thin, weak


def compute_breakout_state_briefing(
    bo_type: str = "all",
    state_mode: str = "all",
    force_reload: bool = False,
) -> Dict[str, Any]:
    """Computes unbiased Two-Layer Breakout Landscape Gauge (`BROAD TAILWIND` .. `BROAD HEADWIND`)."""
    t0 = time.time()
    bt = (bo_type or "all").strip().lower()
    if bt not in ("all", "qm_breakout", "high_tight_flag", "flat_base"):
        bt = "all"
    sm = (state_mode or "all").strip().lower()
    if sm not in ("all", "breakout", "high_adr"):
        sm = "all"

    base_df = get_breakout_events_df(force_reload=force_reload)
    sig_str = json.dumps(_BO_EVENTS_SIG or {}, sort_keys=True)
    bkey = (sig_str, bt, sm)
    if not force_reload:
        with _BO_LOCK:
            cached = _BO_BRIEFING_CACHE.get(bkey)
        if cached is not None:
            return dict(cached)

    spy_dates = ep_ft._get_spy_trading_dates()
    if base_df.empty:
        return ep_ft._sanitize_for_json({
            "setup": "breakouts", "bo_type": bt, "as_of_date": "",
            "verdict": "SELECTIVE", "color": "amber", "headline": "No breakout history loaded.",
            "gauge": {"score": None, "fast_score": None, "swing_score": None, "tier": "SELECTIVE / CHOP"},
            "action_guidance": {"sizing": "Wait for Data", "take_rules": [], "avoid_rules": []},
            "broad_stats": {}, "leader_stats": {},
            "by_type": {}, "lifecycle_insights": {},
            "leading_groups": [], "weak_groups": [], "watch_thin_groups": [],
            "leading_sectors": [], "weak_sectors": [], "takeaways": [],
        })

    as_of_ts = spy_dates[-1] if len(spy_dates) > 0 else pd.to_datetime(base_df["entry_date"]).max()
    as_of_str = as_of_ts.strftime("%Y-%m-%d")

    pool = base_df.copy()
    if bt == "all" and "is_primary_all" in pool.columns:
        pool = pool[pool["is_primary_all"] == True]  # noqa: E712
    elif bt != "all":
        pool = pool[pool["setup"] == bt]
    if sm == "breakout":
        pool = pool[pool["state"] == "breakout"]
    elif sm == "high_adr":
        pool = pool[pool["adr_pct"] >= 4.0]

    entry_dt = pd.to_datetime(pool["entry_date"], errors="coerce")
    active35 = pool[
        (pool["real_settled_2d"] == True)  # noqa: E712
        & (entry_dt >= as_of_ts - pd.Timedelta(days=35))
        & (entry_dt <= as_of_ts)
    ].copy()
    lb_used = 35
    if len(active35) < 12:
        active35 = pool[
            (pool["real_settled_2d"] == True)  # noqa: E712
            & (entry_dt >= as_of_ts - pd.Timedelta(days=45))
            & (entry_dt <= as_of_ts)
        ].copy()
        lb_used = 45

    def _agg_bo(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {"n": 0, "stocks": 0, "worked_pct": None, "broke_pct": None, "higher_pct": None, "avg_ret_pct": None, "avg_mfe_pct": None, "avg_r": None}
        rets = pd.to_numeric(sub["real_ret_pct"], errors="coerce").dropna()
        mfes = pd.to_numeric(sub["real_mfe_pct"], errors="coerce").dropna()
        rs = pd.to_numeric(sub["real_r"], errors="coerce").dropna()
        pos_intact = ((sub["real_bo_outcome"].isin(["pass", "held_short"])) & (pd.to_numeric(sub["real_ret_pct"], errors="coerce") > 0)).mean() * 100.0
        return {
            "n": int(len(sub)),
            "stocks": int(sub["symbol"].nunique()),
            "worked_pct": round(float(pos_intact), 1),
            "broke_pct": round(float((sub["real_bo_outcome"] == "violated_low").mean() * 100.0), 1),
            "higher_pct": round(float((rets > 0).mean() * 100.0), 1) if not rets.empty else None,
            "avg_ret_pct": round(float(rets.mean()), 2) if not rets.empty else None,
            "avg_mfe_pct": round(float(mfes.mean()), 2) if not mfes.empty else None,
            "avg_r": round(float(rs.mean()), 2) if not rs.empty else None,
        }

    broad_stats = _agg_bo(active35)
    r35 = float(broad_stats["avg_r"] or 0.0)
    pos_intact_pct = float(broad_stats["worked_pct"] or 50.0)

    active35_dt = pd.to_datetime(active35["entry_date"], errors="coerce") if not active35.empty else pd.Series(dtype="datetime64[ns]")
    rec14 = active35[active35_dt >= as_of_ts - pd.Timedelta(days=14)] if not active35.empty else pd.DataFrame()
    r14 = float(pd.to_numeric(rec14["real_r"], errors="coerce").dropna().mean()) if len(rec14) >= 4 else r35

    s15 = active35[active35["fwd_bars"] >= 15] if not active35.empty else pd.DataFrame()
    if len(s15) >= 5:
        settled_2a_pct = float(((s15["hit_20atr"] <= 15) & (s15["hit_20atr"] < s15["brk_real_bo"])).mean() * 100.0)
    else:
        s10 = active35[active35["fwd_bars"] >= 10] if not active35.empty else pd.DataFrame()
        if len(s10) >= 5:
            settled_2a_pct = float(((s10["hit_15atr"] <= 10) & (s10["hit_15atr"] < s10["brk_real_bo"])).mean() * 100.0)
        else:
            settled_2a_pct = 45.0

    sc_r14 = max(0.0, min(100.0, (r14 + 1.0) / 2.0 * 100.0))
    sc_r35 = max(0.0, min(100.0, (r35 + 1.0) / 2.0 * 100.0))
    sc_pos = max(0.0, min(100.0, (pos_intact_pct - 25.0) / 50.0 * 100.0))
    sc_set = max(0.0, min(100.0, (settled_2a_pct - 25.0) / 40.0 * 100.0))
    gauge_score = round(0.35 * sc_r14 + 0.30 * sc_r35 + 0.20 * sc_pos + 0.15 * sc_set, 1)

    fast_score = round(0.55 * sc_r14 + 0.45 * sc_pos, 1)
    swing_score = round(0.55 * sc_r35 + 0.45 * sc_set, 1)

    leading_groups, watch_thin_groups, weak_groups = _summarize_bo_groups_for_briefing(active35, group_mode="all_groups")
    leading_sectors, _, weak_sectors = _summarize_bo_groups_for_briefing(active35, group_mode="spdr_sector")
    strong_groups = [r for r in leading_groups if r["status"] == "Strong"]

    work_names = {r["name"] for r in leading_groups}
    has_all_col = "all_groups" in active35.columns

    def _in_names(sub: pd.DataFrame, names: set) -> pd.Series:
        if sub.empty or not names:
            return pd.Series(False, index=sub.index)
        if has_all_col:
            return sub["all_groups"].astype(str).map(lambda x: any(g in names for g in x.split("|")))
        return sub["eff_group"].isin(names)

    leader_sub = active35[_in_names(active35, work_names)] if work_names else pd.DataFrame()
    leader_stats = _agg_bo(leader_sub)
    leader_stats["theme_count"] = int(len(leading_groups))

    wk_cnt = len(leading_groups)
    if gauge_score >= 62.0 and wk_cnt >= 3:
        tier, verdict, color = "BROAD TAILWIND", "FAVORABLE", "green"
        sizing = "Full Size (75–100% normal risk — press QM & High Tight Flags in leaders)"
    elif gauge_score >= 50.0 and wk_cnt >= 2:
        tier, verdict, color = "CONSTRUCTIVE", "FAVORABLE", "green"
        sizing = "Normal Size (60–85% risk — focus on Working Themes & ADR ≥ 4%)"
    elif wk_cnt >= 2 and gauge_score >= 35.0:
        tier, verdict, color = "ROTATION / LEADERS", "SELECTIVE", "cyan"
        sizing = "Selective (50–75% strictly inside Working Themes; Flat Base / QM leaders only)"
    elif gauge_score >= 40.0:
        tier, verdict, color = "SELECTIVE / CHOP", "SELECTIVE", "amber"
        sizing = "Small Size (25–50% — skip HTFs, demand tight bases in top RS ≥ 80)"
    else:
        tier, verdict, color = "BROAD HEADWIND", "AVOID", "red"
        sizing = "Stand Aside / Pilot Size Only (0–25% — wait for 14d thrust > 0R)"

    # By-Setup breakdown (always computed on full deduped pool across QM / HTF / Flat Base)
    type_pool = base_df[
        (base_df["real_settled_2d"] == True)  # noqa: E712
    ]
    if sm == "breakout":
        type_pool = type_pool[type_pool["state"] == "breakout"]
    elif sm == "high_adr":
        type_pool = type_pool[type_pool["adr_pct"] >= 4.0]
    tp_dt = pd.to_datetime(type_pool["entry_date"], errors="coerce")
    by_type: Dict[str, Dict[str, Any]] = {}
    for s_key in ("qm_breakout", "high_tight_flag", "flat_base"):
        g_s = type_pool[(type_pool["setup"] == s_key) & (tp_dt >= as_of_ts - pd.Timedelta(days=lb_used)) & (tp_dt <= as_of_ts)]
        ts = _agg_bo(g_s)
        by_type[s_key] = {
            "label": BO_SETUP_LABELS[s_key],
            "n": ts["n"],
            "stocks": ts["stocks"],
            "worked_pct": ts["worked_pct"],
            "higher_pct": ts["higher_pct"],
            "broke_pct": ts["broke_pct"],
            "avg_ret_pct": ts["avg_ret_pct"],
            "avg_mfe_pct": ts["avg_mfe_pct"],
            "avg_r": ts["avg_r"],
        }

    # Lifecycle & ADR Style Comparison (35d/60d inside active breakouts)
    style_pool = active35 if len(active35) >= 25 else pool[
        (pool["real_settled_2d"] == True) & (entry_dt >= as_of_ts - pd.Timedelta(days=60)) & (entry_dt <= as_of_ts)  # noqa: E712
    ]

    def _bo_style_slice(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {}
        d52 = pd.to_numeric(sub["dist_52w_high"], errors="coerce").fillna(-99.0)
        r6m = pd.to_numeric(sub["ret_6m"], errors="coerce").fillna(0.0)
        adr_s = pd.to_numeric(sub["adr_pct"], errors="coerce").fillna(0.0)
        rs_s = pd.to_numeric(sub["rs_score"], errors="coerce").fillna(0.0)
        specs = [
            ("High-ADR Leaders (≥4%)", adr_s >= 4.0),
            ("Slow Stocks (<4% ADR)", adr_s < 4.0),
            ("Near 52W High (≤10% off)", d52 >= -10.0),
            ("RS ≥ 85 Leaders", (rs_s >= 85.0) & (r6m >= 20.0)),
        ]
        out_s: Dict[str, Any] = {}
        for lbl, mask in specs:
            st_s = _agg_bo(sub[mask])
            if st_s["n"] >= 4:
                out_s[lbl] = st_s
        return out_s

    mkt_life = _bo_style_slice(style_pool)
    work_life = _bo_style_slice(style_pool[_in_names(style_pool, work_names)] if work_names else pd.DataFrame())
    style_src = work_life or mkt_life
    h_adr = style_src.get("High-ADR Leaders (≥4%)")
    l_adr = style_src.get("Slow Stocks (<4% ADR)")
    if h_adr and l_adr:
        style_verdict = (
            f"ADR ≥ 4%: {h_adr['worked_pct']:.0f}% intact+pos ({h_adr['avg_r']:+.2f}R, {h_adr['avg_ret_pct']:+.1f}%) "
            f"vs < 4% ADR: {l_adr['worked_pct']:.0f}% ({l_adr['avg_r']:+.2f}R, {l_adr['avg_ret_pct']:+.1f}%)"
        )
    elif style_src:
        best_s = max(style_src.items(), key=lambda kv: (kv[1]["avg_r"] or -9.0))
        style_verdict = f"{best_s[0]} leads at {best_s[1]['worked_pct']:.0f}% intact ({best_s[1]['avg_r']:+.2f}R, n={best_s[1]['n']})"
    else:
        style_verdict = "Insufficient recent breakout style sample"

    work_txt = ", ".join(f"{r['name']} ({r['avg_r']:+.1f}R, {r['stocks']} stks)" for r in leading_groups[:4])
    weak_txt = ", ".join(f"{r['name']} ({r['avg_r']:+.1f}R, {r['broke_pct']:.0f}% broke)" for r in weak_groups[:4])
    l_pos_s = f"{leader_stats['worked_pct']:.0f}%" if leader_stats.get("worked_pct") is not None else "—"
    l_r_s = f"{leader_stats['avg_r']:+.2f}R" if leader_stats.get("avg_r") is not None else "—"

    if tier == "BROAD TAILWIND":
        headline = f"Broad breakout tailwind ({pos_intact_pct:.0f}% intact+pos, {r35:+.2f}R over {lb_used}d) — {wk_cnt} themes working; press QM & HTF breakouts."
    elif tier == "CONSTRUCTIVE":
        headline = f"Constructive breakout tape (14d {r14:+.2f}R / 35d {r35:+.2f}R, {pos_intact_pct:.0f}% intact+pos) — {wk_cnt} Working Themes ({l_pos_s} intact, {l_r_s})."
    elif tier == "ROTATION / LEADERS":
        headline = f"Rotation market: broad breakouts mixed ({r35:+.2f}R), but {wk_cnt} Working Themes hold {l_pos_s} positive ({l_r_s}) — focus strictly on leaders."
    elif tier == "SELECTIVE / CHOP":
        headline = f"Choppy / selective breakout tape ({pos_intact_pct:.0f}% intact, {r35:+.2f}R) — skip aggressive HTFs, keep size small in best Flat Base / QM leaders."
    else:
        headline = f"Broad breakout headwind ({pos_intact_pct:.0f}% intact, {r35:+.2f}R, 14d {r14:+.2f}R) — breakouts are squatting/failing; wait for 14d pulse > 0R."

    htf_note = (
        "High Tight Flags cleared for aggressive entries inside Working Themes."
        if tier in ("BROAD TAILWIND", "CONSTRUCTIVE")
        else "Skip High Tight Flags in chop/headwinds (historically -0.44R to -0.53R); prefer Flat Base / top QM leaders."
    )
    take_rules = [
        f"Trade breakouts in Working Themes: {work_txt}." if work_txt else "No 3+ breakout Working Themes yet — watch 2-stock emerging pockets or stay patient.",
        f"Use Real Breakout Stop (2 closes < 20 EMA, < 50 SMA, or hard base stop) to avoid intraday shakeouts; favor ADR ≥ 4%. {htf_note}",
    ]
    avoid_rules = [
        f"Avoid Weak / Broken themes: {weak_txt}." if weak_txt else "Avoid low-RS (<70) or slow (<3% ADR) breakouts that lack theme sponsorship.",
        style_verdict,
    ]

    out_payload = ep_ft._sanitize_for_json({
        "setup": {v: k for k, v in SETUP_TO_BO_TYPE.items()}.get(bt, "breakouts"),
        "bo_type": bt,
        "as_of_date": as_of_str,
        "lookback_days": lb_used,
        "theme_basis": f"Liquid Breakouts ($25M+) · Real 2c<20E/Base Stop ({lb_used}d)",
        "verdict": verdict,
        "color": color,
        "headline": headline,
        "broad_stats": broad_stats,
        "leader_stats": leader_stats,
        "gauge": {
            "score": gauge_score,
            "fast_score": fast_score,
            "swing_score": swing_score,
            "tier": tier,
            "sizing_posture": sizing,
            "r14": round(r14, 2),
            "r35": round(r35, 2),
            "pos_intact_pct": round(pos_intact_pct, 1),
            "settled_2a_pct": round(settled_2a_pct, 1),
        },
        "action_guidance": {
            "sizing": sizing,
            "take_rules": take_rules,
            "avoid_rules": avoid_rules,
        },
        "by_type": by_type,
        "lifecycle_insights": {
            "market_wide": mkt_life,
            "in_working_groups": work_life,
            "style_verdict": style_verdict,
        },
        "leading_groups": leading_groups,
        "weak_groups": weak_groups,
        "watch_thin_groups": watch_thin_groups,
        "leading_sectors": leading_sectors,
        "weak_sectors": weak_sectors,
        "takeaways": [headline, style_verdict],
        "compute_ms": round((time.time() - t0) * 1000.0, 1),
    })
    with _BO_LOCK:
        if len(_BO_BRIEFING_CACHE) >= 32:
            _BO_BRIEFING_CACHE.clear()
        _BO_BRIEFING_CACHE[bkey] = out_payload
    return dict(out_payload)


def get_bo_ft_filter_context(bo_type: str = "all") -> Dict[str, Any]:
    """Extracts live Working / Weak theme lookup sets for Port 8796 breakout setup tabs."""
    st = compute_breakout_state_briefing(bo_type=bo_type)
    gauge = st.get("gauge") or {}
    act = st.get("action_guidance") or {}
    return {
        "bo_type": st.get("bo_type", "all"),
        "tier": str(gauge.get("tier") or "SELECTIVE / CHOP"),
        "score": gauge.get("score"),
        "fast_score": gauge.get("fast_score"),
        "swing_score": gauge.get("swing_score"),
        "verdict": str(st.get("verdict") or "SELECTIVE"),
        "color": str(st.get("color") or "amber"),
        "as_of_date": str(st.get("as_of_date") or ""),
        "sizing": str(act.get("sizing") or ""),
        "strong_groups": {str(r["name"]).strip().lower() for r in st.get("leading_groups", []) if r.get("status") == "Strong"},
        "grinding_groups": {str(r["name"]).strip().lower() for r in st.get("leading_groups", []) if r.get("status") == "Grinding"},
        "weak_groups": {str(r["name"]).strip().lower() for r in st.get("weak_groups", [])},
        "thin_groups": {str(r["name"]).strip().lower() for r in st.get("watch_thin_groups", [])},
        "strong_sectors": {str(r["name"]) for r in st.get("leading_sectors", []) if r.get("status") == "Strong"},
        "grinding_sectors": {str(r["name"]) for r in st.get("leading_sectors", []) if r.get("status") == "Grinding"},
        "weak_sectors": {str(r["name"]) for r in st.get("weak_sectors", [])},
    }


def classify_bo_item_ft(item: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, str]:
    """Classifies one live breakout setup item against live multi-theme Working/Weak group health."""
    sym = str(item.get("symbol") or "").strip().upper()
    sec_raw = str(item.get("sector") or "").strip()
    if not sec_raw or sec_raw.lower() == "unknown":
        sec_raw = str(labels.sector(sym) or "")
    spdr_code = labels.spdr_of(sec_raw) if sec_raw else None
    spdr_sector = ep_ft.SPDR_LABELS.get(spdr_code, "Other / Unknown") if spdr_code else "Other / Unknown"

    all_g = uc_ft.resolve_all_groups(sym=sym, fallback_sector=sec_raw, explicit_theme=str(item.get("theme") or ""))
    eff_g = uc_ft.resolve_eff_group({**item, "sector": sec_raw})

    strong_match = next((g for g in all_g if g.strip().lower() in ctx.get("strong_groups", ())), None)
    grind_match = next((g for g in all_g if g.strip().lower() in ctx.get("grinding_groups", ())), None)
    thin_match = next((g for g in all_g if g.strip().lower() in ctx.get("thin_groups", ())), None)
    weak_match = next((g for g in all_g if g.strip().lower() in ctx.get("weak_groups", ())), None)

    if strong_match:
        bucket, label, reason = "strong", "Strong", f"Working Theme ({strong_match})"
    elif grind_match:
        bucket, label, reason = "grinding", "Grinding", f"Grinding Theme ({grind_match})"
    elif thin_match:
        bucket, label, reason = "watch_thin", "Watch (Thin)", f"Thin Theme ({thin_match})"
    elif weak_match:
        bucket, label, reason = "avoid", "Avoid", f"Broken Theme ({weak_match})"
    elif spdr_sector in ctx.get("strong_sectors", ()):
        bucket, label, reason = "strong", "Strong", f"Strong Sector ({spdr_sector})"
    elif spdr_sector in ctx.get("grinding_sectors", ()):
        bucket, label, reason = "grinding", "Grinding", f"Grinding Sector ({spdr_sector})"
    elif spdr_sector in ctx.get("weak_sectors", ()):
        bucket, label, reason = "avoid", "Avoid", f"Weak Sector ({spdr_sector})"
    else:
        bucket, label, reason = "neutral", "Neutral", f"Neutral ({eff_g})"

    return {
        "ft_bucket": bucket,
        "ft_label": label,
        "ft_reason": reason,
        "ft_group": eff_g,
        "ft_eff_group": eff_g,
        "ft_spdr_sector": spdr_sector,
    }


def matches_bo_ft_filter(
    ft_bucket: str,
    is_breakout: bool,
    adr_pct: float,
    rs_score: float,
    ft_filter: str,
    gauge_tier: str,
) -> bool:
    """Evaluates whether a live breakout setup passes the requested FT GUIDE filter."""
    f = (ft_filter or "all").strip().lower()
    if f in ("", "all"):
        return True
    adr = 0.0 if adr_pct is None else float(adr_pct)
    rs = 0.0 if rs_score is None else float(rs_score)
    tier = (gauge_tier or "SELECTIVE / CHOP").strip().upper()

    if f == "suggested":
        if tier == "BROAD HEADWIND":
            return ft_bucket == "strong" and rs >= 80.0 and adr >= 4.0 and bool(is_breakout)
        if tier in ("SELECTIVE / CHOP", "SELECTIVE"):
            return ft_bucket == "strong" and rs >= 75.0
        if tier == "ROTATION / LEADERS":
            return ft_bucket in ("strong", "grinding") and rs >= 70.0
        if tier == "CONSTRUCTIVE":
            return ft_bucket != "avoid" and rs >= 70.0
        return ft_bucket != "avoid"
    if f == "strong":
        return ft_bucket == "strong"
    if f == "strong_grinding":
        return ft_bucket in ("strong", "grinding")
    if f == "high_adr_leaders":
        return ft_bucket != "avoid" and adr >= 4.0 and rs >= 75.0
    if f == "exclude_avoid":
        return ft_bucket != "avoid"
    if f == "avoid_only":
        return ft_bucket == "avoid"
    return True


def get_bo_meta() -> Dict[str, Any]:
    rules = [
        {
            "id": r["id"],
            "name": r["name"],
            "short_label": r["short_label"],
            "description": r["description"],
            "min_forward_bars": r["min_forward_bars"],
            "horizon_bars": r["horizon_bars"],
            "mode": r["mode"],
            "has_atr_mult": False,
            "supported_setups": r["supported_setups"],
            "outcomes": r.get("outcomes", []),
        }
        for r in BREAKOUT_RULES.values()
    ]
    return {
        "rules": rules,
        "group_by_dimensions": BO_GROUP_BY_DIMENSIONS,
        "universes": BO_UNIVERSE_OPTIONS,
    }
