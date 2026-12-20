#!/usr/bin/env python3
"""follow_through_engine.py — Extensible Setup Follow-Through Analytics Engine.

Currently supports Episodic Pivots (EPs) with three follow-through rules:
  - ``next_day_hh_no_ll``: Day +1 makes a strictly higher daily bar high
    (High[D+1] > High[D1]), strictly higher daily close (Close[D+1] > Close[D1]),
    and no lower daily bar low (Low[D+1] >= Low[D1]).
  - ``d5_atr_ext``: Over D+1..D+5, EP day low is never violated
    (MinLow[D+1..D+5] >= Low[D1]) and price reaches at least N*ATR14 above EP day
    high (MaxHigh[D+1..D+5] >= High[D1] + N*ATR14), default N=1.5.
  - ``d10_atr_ext``: Over D+1..D+10, EP day low is never violated
    (MinLow[D+1..D+10] >= Low[D1]) and price reaches at least N*ATR14 above EP day
    high (MaxHigh[D+1..D+10] >= High[D1] + N*ATR14), default N=2.0.

Designed to generalize cleanly across additional rules and additional Port 8796 setups
(QM Breakout, High Tight Flag, Flat Base, Uptrend, Undercut Uptrend).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import datastore
import labels
import serve_optimized_ep as ep8787
import thematic_engine
import trading_calendar

ROOT = Path(__file__).resolve().parent
EP_SCORED_PATH = ROOT / "data" / "simulations" / "ep_combined_study_scored.parquet"
CACHE_PARQUET_PATH = ROOT / "data" / "cache" / "follow_through_ep_events.parquet"
CACHE_META_PATH = ROOT / "data" / "cache" / "follow_through_ep_meta.json"
SCHEMA_VERSION = 4

SPDR_LABELS: Dict[str, str] = {
    "XLK": "XLK · Technology",
    "XLV": "XLV · Healthcare",
    "XLF": "XLF · Financials",
    "XLI": "XLI · Industrials",
    "XLY": "XLY · Consumer Disc",
    "XLC": "XLC · Comm Services",
    "XLE": "XLE · Energy",
    "XLB": "XLB · Materials",
    "XLP": "XLP · Consumer Staples",
    "XLRE": "XLRE · Real Estate",
    "XLU": "XLU · Utilities",
}

SUBTYPE_LABELS: Dict[str, str] = {
    "classic": "Classic EP",
    "ep9m": "9M Volume EP",
    "bigmove": "Big Move EP",
    "dre": "Delayed Reaction (DRE)",
}

SUBTYPE_ORDER: List[str] = [
    "Classic EP",
    "9M Volume EP",
    "Big Move EP",
    "Delayed Reaction (DRE)",
    "Other",
]

FOLLOW_THROUGH_SETUPS: List[Dict[str, Any]] = [
    {"id": "ep", "label": "Episodic Pivots (EP)", "enabled": True},
    {"id": "qm_breakout", "label": "QM Breakout (Soon)", "enabled": False},
    {"id": "high_tight_flag", "label": "High Tight Flag (Soon)", "enabled": False},
    {"id": "flat_base", "label": "Flat Base (Soon)", "enabled": False},
    {"id": "uptrend", "label": "Uptrend (Soon)", "enabled": False},
    {"id": "undercut_uptrend", "label": "Undercut Uptrend (Soon)", "enabled": False},
]

SCOPE_OPTIONS: List[Dict[str, str]] = [
    {"id": "all_eligible", "label": "8796-Eligible EPs (Unbiased)"},
    {"id": "watchlist", "label": "8796 Live Watchlist Only"},
    {"id": "raw_study", "label": "Raw EP Study (All DRE)"},
]

WINDOW_OPTIONS: List[Dict[str, str]] = [
    {"id": "5d", "label": "Last 5 Sessions"},
    {"id": "10d", "label": "Last 10 Sessions"},
    {"id": "20d", "label": "Last 20 Sessions"},
    {"id": "35d", "label": "Last 35 Days (8796 Window)"},
    {"id": "60d", "label": "Last 60 Sessions"},
    {"id": "6m", "label": "Last 6 Months"},
    {"id": "1y", "label": "Last 1 Year"},
    {"id": "ytd", "label": "Year to Date"},
    {"id": "all", "label": "All History"},
]

OUTCOME_FILTERS: List[Dict[str, str]] = [
    {"id": "all", "label": "All"},
    {"id": "pass", "label": "Pass"},
    {"id": "fail", "label": "Fail"},
    {"id": "hh_no_hc", "label": "HH, Weak Close"},
    {"id": "inside_bar", "label": "Inside Bar"},
    {"id": "outside_bar", "label": "Outside Bar"},
    {"id": "lower_low", "label": "Lower Low"},
    {"id": "held_short", "label": "Held Low (< Target)"},
    {"id": "violated_hit", "label": "Violated Low + Hit"},
    {"id": "violated_low", "label": "Violated EP Low"},
    {"id": "pending", "label": "Pending"},
]

GROUP_BY_DIMENSIONS: List[Dict[str, str]] = [
    {"id": "eff_group", "label": "Theme / Industry"},
    {"id": "subtype", "label": "EP Type / Subtype"},
    {"id": "spdr_sector", "label": "Broad Sector (SPDR)"},
    {"id": "sector", "label": "Industry / Sub-Sector"},
    {"id": "theme", "label": "Theme"},
    {"id": "archetype", "label": "Institutional Archetype"},
    {"id": "stage2", "label": "Stage 2 Posture"},
    {"id": "market_regime", "label": "Market Regime (SPY 50 SMA)"},
    {"id": "quality_gate", "label": "8796 Quality Gate"},
    {"id": "gap_bucket", "label": "Day 1 Gap %"},
    {"id": "rvol_bucket", "label": "Day 1 RVOL"},
    {"id": "close_pos_bucket", "label": "Day 1 Close Pos"},
    {"id": "rs_bucket", "label": "RS Rating"},
    {"id": "dvol_bucket", "label": "Liquidity ($M)"},
    {"id": "adr_bucket", "label": "ADR %"},
    {"id": "calendar_clean", "label": "Calendar Cleanliness"},
    {"id": "month", "label": "Month (YYYY-MM)"},
    {"id": "year", "label": "Year (YYYY)"},
]

GROUP_COL_MAP: Dict[str, str] = {
    "eff_group": "eff_group",
    "subtype": "subtype_label",
    "spdr_sector": "spdr_sector",
    "sector": "sector",
    "theme": "theme",
    "archetype": "archetype",
    "stage2": "stage2_label",
    "market_regime": "market_regime",
    "quality_gate": "quality_gate_label",
    "gap_bucket": "gap_bucket",
    "rvol_bucket": "rvol_bucket",
    "close_pos_bucket": "close_pos_bucket",
    "rs_bucket": "rs_bucket",
    "dvol_bucket": "dvol_bucket",
    "adr_bucket": "adr_bucket",
    "calendar_clean": "calendar_clean",
    "month": "month",
    "year": "year",
}

ORDERED_GROUPS: Dict[str, List[str]] = {
    "subtype": SUBTYPE_ORDER,
    "gap_bucket": ["< 0%", "0% – 5%", "5% – 10%", "10% – 20%", "20%+"],
    "rvol_bucket": ["< 2x", "2x – 3x", "3x – 5x", "5x – 10x", "10x+"],
    "close_pos_bucket": [
        "Weak (< 0.40)",
        "Mid (0.40 – 0.65)",
        "Strong (0.65 – 0.80)",
        "Elite (≥ 0.80)",
    ],
    "rs_bucket": ["< 70", "70 – 79", "80 – 89", "90+"],
    "dvol_bucket": ["< $25M", "$25M – $100M", "$100M – $250M", "$250M+"],
    "adr_bucket": ["< 3%", "3% – 5%", "5% – 8%", "8%+"],
    "stage2": ["Stage 2", "Non-Stage 2"],
    "market_regime": ["Bullish (SPY ≥ 50 SMA)", "Caution (SPY < 50 SMA)"],
    "quality_gate": ["Passes 8796 Gate", "Below 8796 Gate"],
    "calendar_clean": ["Clean Session", "Mechanical Vol Date"],
}

_FT_LOCK = threading.Lock()
_EP_EVENTS_CACHE: Optional[pd.DataFrame] = None
_EP_EVENTS_SIG: Optional[Dict[str, Any]] = None
_STATE_BASELINES_CACHE: Dict[Tuple[str, float], Dict[str, Any]] = {}
_STATE_BRIEFING_CACHE: Dict[Tuple[str, float], Dict[str, Any]] = {}

EP_FT_FILTER_OPTIONS: Tuple[str, ...] = (
    "all",
    "suggested",
    "strong",
    "strong_grinding",
    "exclude_avoid",
    "avoid_only",
)


def _safe_float(val: Any, default: Optional[float] = 0.0) -> Optional[float]:
    try:
        if val is None or pd.isna(val):
            return default
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def _finite_pos(val: Any) -> Optional[float]:
    f = _safe_float(val, None)
    if f is None or f <= 0.0:
        return None
    return f


def _finite_num(val: Any) -> Optional[float]:
    return _safe_float(val, None)


def _round_or_none(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    if isinstance(obj, (pd.Timestamp, dt.date, dt.datetime)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _empty_eval_payload(status: str, outcome_detail: str) -> Dict[str, Any]:
    return {
        "status": status,
        "has_enough_info": False,
        "passed": None,
        "outcome_detail": outcome_detail,
        "d1_open": None,
        "d1_high": None,
        "d1_low": None,
        "d1_close": None,
        "d2_date": None,
        "d2_open": None,
        "d2_high": None,
        "d2_low": None,
        "d2_close": None,
        "d2_high_vs_d1_high_pct": None,
        "d2_low_vs_d1_low_pct": None,
        "d2_close_vs_d1_close_pct": None,
    }


def evaluate_next_day_hh_no_ll(bars: Optional[pd.DataFrame], setup_idx: Optional[int]) -> Dict[str, Any]:
    """Evaluate D+1 higher high, higher close, and no lower low vs setup bar.

    Rule:
      - Higher High: High[D+1] > High[D1] (strictly greater)
      - Higher Close: Close[D+1] > Close[D1] (strictly greater)
      - No Lower Low: Low[D+1] >= Low[D1] (equal low passes; strictly lower low fails)
    """
    if bars is None or bars.empty or setup_idx is None or setup_idx < 0 or setup_idx >= len(bars):
        return _empty_eval_payload("missing_bars", "missing_bars")

    d1 = bars.iloc[setup_idx]
    d1_open = _finite_pos(d1.get("open"))
    d1_high = _finite_pos(d1.get("high"))
    d1_low = _finite_pos(d1.get("low"))
    d1_close = _finite_pos(d1.get("close"))

    if setup_idx + 1 >= len(bars):
        out = _empty_eval_payload("pending", "pending")
        out.update({
            "d1_open": _round_or_none(d1_open, 4),
            "d1_high": _round_or_none(d1_high, 4),
            "d1_low": _round_or_none(d1_low, 4),
            "d1_close": _round_or_none(d1_close, 4),
        })
        return out

    d2 = bars.iloc[setup_idx + 1]
    d2_idx_val = bars.index[setup_idx + 1]
    d2_date = d2_idx_val.strftime("%Y-%m-%d") if hasattr(d2_idx_val, "strftime") else str(d2_idx_val)[:10]
    d2_open = _finite_pos(d2.get("open"))
    d2_high = _finite_pos(d2.get("high"))
    d2_low = _finite_pos(d2.get("low"))
    d2_close = _finite_pos(d2.get("close"))

    if (
        d1_high is None
        or d1_low is None
        or d1_close is None
        or d2_high is None
        or d2_low is None
        or d2_close is None
    ):
        out = _empty_eval_payload("missing_bars", "missing_bars")
        out.update({
            "d1_open": _round_or_none(d1_open, 4),
            "d1_high": _round_or_none(d1_high, 4),
            "d1_low": _round_or_none(d1_low, 4),
            "d1_close": _round_or_none(d1_close, 4),
            "d2_date": d2_date,
        })
        return out

    higher_high = bool(d2_high > d1_high)
    no_lower_low = bool(d2_low >= d1_low)
    higher_close = bool(d2_close > d1_close)
    passed = bool(higher_high and no_lower_low and higher_close)

    if passed:
        outcome_detail = "pass"
    elif higher_high and no_lower_low and not higher_close:
        outcome_detail = "hh_no_hc"
    elif higher_high and not no_lower_low:
        outcome_detail = "outside_bar"
    elif (not higher_high) and no_lower_low:
        outcome_detail = "inside_bar"
    else:
        outcome_detail = "lower_low"

    d2_high_pct = round(((d2_high / d1_high) - 1.0) * 100.0, 2)
    d2_low_pct = round(((d2_low / d1_low) - 1.0) * 100.0, 2)
    d2_close_pct = round(((d2_close / d1_close) - 1.0) * 100.0, 2)

    return {
        "status": "evaluated",
        "has_enough_info": True,
        "passed": passed,
        "outcome_detail": outcome_detail,
        "d1_open": _round_or_none(d1_open, 4),
        "d1_high": _round_or_none(d1_high, 4),
        "d1_low": _round_or_none(d1_low, 4),
        "d1_close": _round_or_none(d1_close, 4),
        "d2_date": d2_date,
        "d2_open": _round_or_none(d2_open, 4),
        "d2_high": _round_or_none(d2_high, 4),
        "d2_low": _round_or_none(d2_low, 4),
        "d2_close": _round_or_none(d2_close, 4),
        "d2_high_vs_d1_high_pct": d2_high_pct,
        "d2_low_vs_d1_low_pct": d2_low_pct,
        "d2_close_vs_d1_close_pct": d2_close_pct,
    }


def _compute_atr14_series(bars: Optional[pd.DataFrame]) -> pd.Series:
    """Computes 14-day SMA True Range matching indicators.py (with <14 bar fallback)."""
    if bars is None or bars.empty:
        return pd.Series(dtype=float)
    h = pd.to_numeric(bars["high"], errors="coerce")
    l = pd.to_numeric(bars["low"], errors="coerce")
    c = pd.to_numeric(bars["close"], errors="coerce")
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.rolling(14, min_periods=1).mean()


def _empty_horizon_features(prefix: str, status: str) -> Dict[str, Any]:
    return {
        "d1_atr14": None,
        f"{prefix}_status": status,
        f"{prefix}_has_enough_info": False,
        f"{prefix}_end_date": None,
        f"{prefix}_max_high": None,
        f"{prefix}_min_low": None,
        f"{prefix}_close": None,
        f"{prefix}_low_held": None,
        f"{prefix}_max_ext_atr": None,
        f"{prefix}_max_high_vs_d1_high_pct": None,
        f"{prefix}_close_vs_d1_close_pct": None,
    }


def _extract_horizon_features(
    bars: Optional[pd.DataFrame],
    setup_idx: Optional[int],
    horizon_bars: int,
    prefix: str,
    atr14_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Extracts threshold-independent D+1..D+H excursion features for caching & ATR-multiple queries."""
    if bars is None or bars.empty or setup_idx is None or setup_idx < 0 or setup_idx >= len(bars):
        return _empty_horizon_features(prefix, "missing_bars")

    d1 = bars.iloc[setup_idx]
    d1_high = _finite_pos(d1.get("high"))
    d1_low = _finite_pos(d1.get("low"))
    d1_close = _finite_pos(d1.get("close"))

    atr_s = atr14_series if atr14_series is not None else _compute_atr14_series(bars)
    d1_atr14 = _finite_pos(atr_s.iloc[setup_idx]) if len(atr_s) > setup_idx else None

    if setup_idx + horizon_bars >= len(bars):
        out = _empty_horizon_features(prefix, "pending")
        out["d1_atr14"] = _round_or_none(d1_atr14, 4)
        return out

    fwd = bars.iloc[setup_idx + 1 : setup_idx + 1 + horizon_bars]
    highs = pd.to_numeric(fwd["high"], errors="coerce")
    lows = pd.to_numeric(fwd["low"], errors="coerce")
    if (
        d1_high is None
        or d1_low is None
        or d1_atr14 is None
        or highs.isna().any()
        or lows.isna().any()
        or (highs <= 0).any()
        or (lows <= 0).any()
    ):
        out = _empty_horizon_features(prefix, "missing_bars")
        out["d1_atr14"] = _round_or_none(d1_atr14, 4)
        return out

    end_idx_val = bars.index[setup_idx + horizon_bars]
    end_date = end_idx_val.strftime("%Y-%m-%d") if hasattr(end_idx_val, "strftime") else str(end_idx_val)[:10]
    max_high = float(highs.max())
    min_low = float(lows.min())
    end_close = _finite_pos(fwd["close"].iloc[-1])
    low_held = bool(min_low >= d1_low)
    max_ext_atr = (max_high - d1_high) / d1_atr14
    max_high_pct = round(((max_high / d1_high) - 1.0) * 100.0, 2)
    close_pct = (
        round(((end_close / d1_close) - 1.0) * 100.0, 2)
        if (d1_close is not None and end_close is not None)
        else None
    )

    return {
        "d1_atr14": _round_or_none(d1_atr14, 4),
        f"{prefix}_status": "evaluated",
        f"{prefix}_has_enough_info": True,
        f"{prefix}_end_date": end_date,
        f"{prefix}_max_high": _round_or_none(max_high, 4),
        f"{prefix}_min_low": _round_or_none(min_low, 4),
        f"{prefix}_close": _round_or_none(end_close, 4),
        f"{prefix}_low_held": low_held,
        f"{prefix}_max_ext_atr": _round_or_none(max_ext_atr, 4),
        f"{prefix}_max_high_vs_d1_high_pct": max_high_pct,
        f"{prefix}_close_vs_d1_close_pct": close_pct,
    }


def _evaluate_horizon_atr_ext(
    bars: Optional[pd.DataFrame],
    setup_idx: Optional[int],
    horizon_bars: int,
    prefix: str,
    atr_mult: float,
    default_mult: float,
    atr14_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Evaluate N-day follow-through: EP day low held + max high >= High[D1] + atr_mult * ATR14."""
    mult = _safe_float(atr_mult, default_mult)
    if mult is None or mult < 0.0:
        mult = default_mult

    feats = _extract_horizon_features(bars, setup_idx, horizon_bars, prefix, atr14_series=atr14_series)
    d1_high = None
    if bars is not None and not bars.empty and setup_idx is not None and 0 <= setup_idx < len(bars):
        d1_high = _finite_pos(bars.iloc[setup_idx].get("high"))
    d1_atr14 = feats.get("d1_atr14")
    target_px = (
        round(float(d1_high) + mult * float(d1_atr14), 4)
        if (d1_high is not None and d1_atr14 is not None)
        else None
    )

    if not feats[f"{prefix}_has_enough_info"]:
        return {
            "status": feats[f"{prefix}_status"],
            "has_enough_info": False,
            "passed": None,
            "outcome_detail": feats[f"{prefix}_status"],
            f"{prefix}_target_price": target_px,
            **feats,
        }

    max_high = float(feats[f"{prefix}_max_high"])
    low_held = bool(feats[f"{prefix}_low_held"])
    reached_target = bool(target_px is not None and max_high >= (float(d1_high) + mult * float(d1_atr14) - 1e-9))
    passed = bool(low_held and reached_target)

    if passed:
        outcome_detail = "pass"
    elif low_held and not reached_target:
        outcome_detail = "held_short"
    elif (not low_held) and reached_target:
        outcome_detail = "violated_hit"
    else:
        outcome_detail = "violated_low"

    return {
        "status": "evaluated",
        "has_enough_info": True,
        "passed": passed,
        "outcome_detail": outcome_detail,
        f"{prefix}_target_price": target_px,
        **feats,
    }


def extract_d5_features(
    bars: Optional[pd.DataFrame],
    setup_idx: Optional[int],
    atr14_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Extracts threshold-independent D+1..D+5 excursion features."""
    return _extract_horizon_features(bars, setup_idx, 5, "d5", atr14_series=atr14_series)


def extract_d10_features(
    bars: Optional[pd.DataFrame],
    setup_idx: Optional[int],
    atr14_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Extracts threshold-independent D+1..D+10 excursion features."""
    return _extract_horizon_features(bars, setup_idx, 10, "d10", atr14_series=atr14_series)


def _get_uc_group_resolvers() -> Tuple[Callable[..., List[str]], Callable[..., str]]:
    """Lazy import of multi-theme resolvers from undercut_follow_through_engine to avoid circular imports."""
    import undercut_follow_through_engine as uc_ft
    return uc_ft.resolve_all_groups, uc_ft.resolve_eff_group


def _empty_real_ep_features(status: str = "pending") -> Dict[str, Any]:
    return {
        "struct_stop_px": None,
        "brk_2c_d1l": 99,
        "brk_close_struct": 99,
        "brk_real_ep": 99,
        "hit_15atr": 99,
        "hit_20atr": 99,
        "real_ret_pct": None,
        "real_r": None,
        "real_max_high": None,
        "real_mfe_pct": None,
        "real_max_ext_atr": None,
        "real_end_date": None,
        "d10_elig": False,
        "d20_elig": False,
        "d10_real_ret_pct": None,
        "d20_real_ret_pct": None,
        "fwd_bars": 0,
        "real_settled_2d": False,
        "real_ep_outcome": status,
    }


def simulate_real_ep_trade(
    bars: Optional[pd.DataFrame],
    setup_idx: Optional[int],
    atr14_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Simulate EP follow-through with realistic close-based base stop and zero early-winner bias.

    Real EP Stop (`brk_real_ep`):
      - `brk_2c_d1l`: 2 consecutive closes strictly below Day 1 Low (`D1 Low`)
      - `brk_close_struct`: 1 close strictly below `min(D1 Low - 0.25*ATR14, D1 Close - 1.5*ATR14)`
    """
    if bars is None or bars.empty or setup_idx is None or setup_idx < 0 or setup_idx >= len(bars):
        return _empty_real_ep_features("missing_bars")

    d1 = bars.iloc[setup_idx]
    d1_close = _finite_pos(d1.get("close"))
    d1_low = _finite_pos(d1.get("low"))
    d1_high = _finite_pos(d1.get("high"))
    atr_s = atr14_series if atr14_series is not None else _compute_atr14_series(bars)
    d1_atr14 = _finite_pos(atr_s.iloc[setup_idx]) if len(atr_s) > setup_idx else None

    if d1_close is None or d1_low is None or d1_high is None or d1_atr14 is None:
        return _empty_real_ep_features("missing_bars")

    struct_stop_px = min(d1_low - 0.25 * d1_atr14, d1_close - 1.5 * d1_atr14)
    fwd_bars = min(20, len(bars) - 1 - setup_idx)
    if fwd_bars <= 0:
        out = _empty_real_ep_features("pending")
        out["struct_stop_px"] = _round_or_none(struct_stop_px, 4)
        return out

    fwd = bars.iloc[setup_idx + 1 : setup_idx + 1 + fwd_bars]
    highs = pd.to_numeric(fwd["high"], errors="coerce").to_numpy(dtype=np.float64)
    closes = pd.to_numeric(fwd["close"], errors="coerce").to_numpy(dtype=np.float64)
    if np.isnan(highs).any() or np.isnan(closes).any() or (highs <= 0).any() or (closes <= 0).any():
        return _empty_real_ep_features("missing_bars")

    brk_2c_d1l = 99
    brk_close_struct = 99
    hit_15atr = 99
    hit_20atr = 99
    tgt_15 = d1_close + 1.5 * d1_atr14
    tgt_20 = d1_close + 2.0 * d1_atr14

    consec_below_d1l = 0
    for idx_t in range(fwd_bars):
        t = idx_t + 1
        h_v = float(highs[idx_t])
        c_v = float(closes[idx_t])
        if hit_15atr == 99 and h_v >= tgt_15 - 1e-9:
            hit_15atr = t
        if hit_20atr == 99 and h_v >= tgt_20 - 1e-9:
            hit_20atr = t
        if brk_close_struct == 99 and c_v < struct_stop_px - 1e-9:
            brk_close_struct = t
        if c_v < d1_low - 1e-9:
            consec_below_d1l += 1
            if brk_2c_d1l == 99 and consec_below_d1l >= 2:
                brk_2c_d1l = t
        else:
            consec_below_d1l = 0

    brk_real_ep = min(brk_2c_d1l, brk_close_struct)
    end_k = brk_real_ep if brk_real_ep <= fwd_bars else fwd_bars
    end_close = float(closes[end_k - 1])
    real_ret_pct = ((end_close / d1_close) - 1.0) * 100.0
    real_r = (end_close - d1_close) / d1_atr14

    eval_highs = highs[:end_k]
    real_max_high = float(np.max(eval_highs))
    real_mfe_pct = ((real_max_high / d1_close) - 1.0) * 100.0
    real_max_ext_atr = (real_max_high - d1_close) / d1_atr14

    end_ts = bars.index[setup_idx + end_k]
    real_end_date = end_ts.strftime("%Y-%m-%d") if hasattr(end_ts, "strftime") else str(end_ts)[:10]

    d10_elig = bool(fwd_bars >= 10)
    d20_elig = bool(fwd_bars >= 20)
    d10_real_ret_pct: Optional[float] = None
    if d10_elig:
        k10 = min(brk_real_ep, 10)
        d10_real_ret_pct = round(((float(closes[k10 - 1]) / d1_close) - 1.0) * 100.0, 2)
    d20_real_ret_pct: Optional[float] = None
    if d20_elig:
        k20 = min(brk_real_ep, 20)
        d20_real_ret_pct = round(((float(closes[k20 - 1]) / d1_close) - 1.0) * 100.0, 2)

    real_settled_2d = bool(fwd_bars >= 2)
    if not real_settled_2d:
        outcome = "pending"
    elif (brk_real_ep <= fwd_bars) or (real_r <= -1.0):
        outcome = "violated_low"
    elif (hit_15atr <= min(15, fwd_bars) and hit_15atr < brk_real_ep and real_ret_pct > 0.0) or (real_r >= 1.5):
        outcome = "pass"
    else:
        outcome = "held_short"

    return {
        "struct_stop_px": _round_or_none(struct_stop_px, 4),
        "brk_2c_d1l": int(brk_2c_d1l),
        "brk_close_struct": int(brk_close_struct),
        "brk_real_ep": int(brk_real_ep),
        "hit_15atr": int(hit_15atr),
        "hit_20atr": int(hit_20atr),
        "real_ret_pct": round(real_ret_pct, 2),
        "real_r": round(real_r, 3),
        "real_max_high": _round_or_none(real_max_high, 4),
        "real_mfe_pct": round(real_mfe_pct, 2),
        "real_max_ext_atr": round(real_max_ext_atr, 3),
        "real_end_date": real_end_date,
        "d10_elig": d10_elig,
        "d20_elig": d20_elig,
        "d10_real_ret_pct": d10_real_ret_pct,
        "d20_real_ret_pct": d20_real_ret_pct,
        "fwd_bars": int(fwd_bars),
        "real_settled_2d": real_settled_2d,
        "real_ep_outcome": outcome,
    }


def evaluate_d5_atr_ext(
    bars: Optional[pd.DataFrame],
    setup_idx: Optional[int],
    atr_mult: float = 1.5,
    atr14_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Evaluate D+5 follow-through: EP day low held + max high >= High[D1] + atr_mult * ATR14."""
    return _evaluate_horizon_atr_ext(bars, setup_idx, 5, "d5", atr_mult, 1.5, atr14_series=atr14_series)


def evaluate_d10_atr_ext(
    bars: Optional[pd.DataFrame],
    setup_idx: Optional[int],
    atr_mult: float = 2.0,
    atr14_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Evaluate D+10 follow-through: EP day low held + max high >= High[D1] + atr_mult * ATR14."""
    return _evaluate_horizon_atr_ext(bars, setup_idx, 10, "d10", atr_mult, 2.0, atr14_series=atr14_series)


_REAL_EP_OUTCOMES = [
    {"id": "pass", "label": "Worked", "short": "WORKED", "color": "#4ade80"},
    {"id": "held_short", "label": "Holding", "short": "HOLD", "color": "#fbbf24"},
    {"id": "violated_low", "label": "Broke Base Stop", "short": "BROKE", "color": "#f87171"},
]

_HORIZON_OUTCOMES = [
    {"id": "pass", "label": "Pass", "short": "PASS", "color": "#4ade80"},
    {"id": "held_short", "label": "Held Low (< Target)", "short": "SHORT", "color": "#fbbf24"},
    {"id": "violated_hit", "label": "Violated Low + Hit", "short": "V+HIT", "color": "#fb923c"},
    {"id": "violated_low", "label": "Violated EP Low", "short": "VIOL", "color": "#f87171"},
]

FOLLOW_THROUGH_RULES: Dict[str, Dict[str, Any]] = {
    "ep_real_ft": {
        "id": "ep_real_ft",
        "name": "Real EP Follow-Through (2c<D1Low / Base Stop)",
        "short_label": "Real EP Worked (2c<D1Low / Base Stop)",
        "description": "Causal EP swing evaluation anchored to Day 1 Close with realistic close-based stop (2 consecutive closes < D1 Low OR 1 close < min(D1 Low - 0.25×ATR14, D1 Close - 1.5×ATR14)). Worked if +1.5×ATR reached before stop and closed positive, or ≥ +1.5R.",
        "min_forward_bars": 2,
        "horizon_bars": 20,
        "mode": "real_ep",
        "has_atr_mult": False,
        "supported_setups": ["ep"],
        "outcomes": _REAL_EP_OUTCOMES,
    },
    "ep_fast_15a10d": {
        "id": "ep_fast_15a10d",
        "name": "Fast 10D Thrust (+1.5×ATR Before Real Stop)",
        "short_label": "Fast 10D Thrust (+1.5×ATR)",
        "description": "Over D+1..D+10, price reaches ≥ +1.5×ATR14 above EP Close before triggering Real EP Stop.",
        "min_forward_bars": 10,
        "horizon_bars": 10,
        "target_atr": 1.5,
        "mode": "ep_horizon",
        "has_atr_mult": False,
        "supported_setups": ["ep"],
        "outcomes": _REAL_EP_OUTCOMES,
    },
    "ep_swing_2a20d": {
        "id": "ep_swing_2a20d",
        "name": "Swing 20D Durability (+2.0×ATR Before Real Stop)",
        "short_label": "Swing 20D (+2.0×ATR)",
        "description": "Over D+1..D+20, price reaches ≥ +2.0×ATR14 above EP Close before triggering Real EP Stop.",
        "min_forward_bars": 20,
        "horizon_bars": 20,
        "target_atr": 2.0,
        "mode": "ep_horizon",
        "has_atr_mult": False,
        "supported_setups": ["ep"],
        "outcomes": _REAL_EP_OUTCOMES,
    },
    "next_day_hh_no_ll": {
        "id": "next_day_hh_no_ll",
        "name": "D+1 Higher High, Higher Close, No Lower Low",
        "short_label": "D+1 HH+HC / No LL",
        "description": "Day +1 makes a strictly higher daily high (High[D+1] > High[D1]), strictly higher daily close (Close[D+1] > Close[D1]), and no lower daily low (Low[D+1] >= Low[D1]).",
        "min_forward_bars": 1,
        "has_atr_mult": False,
        "supported_setups": ["ep"],
        "evaluator": evaluate_next_day_hh_no_ll,
        "outcomes": [
            {"id": "pass", "label": "Pass", "short": "PASS", "color": "#4ade80"},
            {"id": "hh_no_hc", "label": "HH, Weak Close", "short": "WEAK C", "color": "#a78bfa"},
            {"id": "inside_bar", "label": "Inside Bar", "short": "INS", "color": "#fbbf24"},
            {"id": "outside_bar", "label": "Outside Bar", "short": "OUT", "color": "#fb923c"},
            {"id": "lower_low", "label": "Lower Low", "short": "LL", "color": "#f87171"},
        ],
    },
    "d5_atr_ext": {
        "id": "d5_atr_ext",
        "name": "D+5 Low Held + ≥ N×ATR Above EP High",
        "short_label": "D+5 ≥ N×ATR / Low Held",
        "description": "Over D+1..D+5, EP day low is never violated (MinLow[D+1..D+5] >= Low[D1]) and price reaches at least N×ATR14 above EP day high (MaxHigh[D+1..D+5] >= High[D1] + N×ATR14). Requires 5 forward trading days.",
        "min_forward_bars": 5,
        "has_atr_mult": True,
        "default_atr_mult": 1.5,
        "supported_setups": ["ep"],
        "evaluator": evaluate_d5_atr_ext,
        "outcomes": _HORIZON_OUTCOMES,
    },
    "d10_atr_ext": {
        "id": "d10_atr_ext",
        "name": "D+10 Low Held + ≥ N×ATR Above EP High",
        "short_label": "D+10 ≥ N×ATR / Low Held",
        "description": "Over D+1..D+10, EP day low is never violated (MinLow[D+1..D+10] >= Low[D1]) and price reaches at least N×ATR14 above EP day high (MaxHigh[D+1..D+10] >= High[D1] + N×ATR14). Requires 10 forward trading days.",
        "min_forward_bars": 10,
        "has_atr_mult": True,
        "default_atr_mult": 2.0,
        "supported_setups": ["ep"],
        "evaluator": evaluate_d10_atr_ext,
        "outcomes": _HORIZON_OUTCOMES,
    },
}


def _bucket_gap(val: Optional[float]) -> str:
    v = 0.0 if val is None else float(val)
    if v < 0.0:
        return "< 0%"
    if v < 5.0:
        return "0% – 5%"
    if v < 10.0:
        return "5% – 10%"
    if v < 20.0:
        return "10% – 20%"
    return "20%+"


def _bucket_rvol(val: Optional[float]) -> str:
    v = 0.0 if val is None else float(val)
    if v < 2.0:
        return "< 2x"
    if v < 3.0:
        return "2x – 3x"
    if v < 5.0:
        return "3x – 5x"
    if v < 10.0:
        return "5x – 10x"
    return "10x+"


def _bucket_close_pos(val: Optional[float]) -> str:
    v = 0.5 if val is None else float(val)
    if v < 0.40:
        return "Weak (< 0.40)"
    if v < 0.65:
        return "Mid (0.40 – 0.65)"
    if v < 0.80:
        return "Strong (0.65 – 0.80)"
    return "Elite (≥ 0.80)"


def _bucket_rs(val: Optional[float]) -> str:
    v = 50.0 if val is None else float(val)
    if v < 70.0:
        return "< 70"
    if v < 80.0:
        return "70 – 79"
    if v < 90.0:
        return "80 – 89"
    return "90+"


def _bucket_dvol(val: Optional[float]) -> str:
    v = 0.0 if val is None else float(val)
    if v < 25.0:
        return "< $25M"
    if v < 100.0:
        return "$25M – $100M"
    if v < 250.0:
        return "$100M – $250M"
    return "$250M+"


def _bucket_adr(val: Optional[float]) -> str:
    v = 0.0 if val is None else float(val)
    if v < 3.0:
        return "< 3%"
    if v < 5.0:
        return "3% – 5%"
    if v < 8.0:
        return "5% – 8%"
    return "8%+"


def _ep_cache_signature() -> Dict[str, Any]:
    ep_mtime = round(EP_SCORED_PATH.stat().st_mtime, 2) if EP_SCORED_PATH.exists() else 0.0
    ep_size = int(EP_SCORED_PATH.stat().st_size) if EP_SCORED_PATH.exists() else 0
    spy_p = datastore.bar_path("SPY")
    spy_mtime = round(spy_p.stat().st_mtime, 2) if spy_p.exists() else 0.0
    spy_latest = ""
    try:
        spy_df = datastore.load_bars("SPY")
        if spy_df is not None and not spy_df.empty:
            spy_latest = str(spy_df.index[-1].date())
    except Exception:
        pass
    try:
        labels_sig = str(labels.sig())
    except Exception:
        labels_sig = ""
    return {
        "ep_mtime": ep_mtime,
        "ep_size": ep_size,
        "spy_mtime": spy_mtime,
        "spy_latest": spy_latest,
        "labels_sig": labels_sig,
        "schema_version": SCHEMA_VERSION,
    }


def invalidate_cache() -> None:
    """Clears in-memory and on-disk follow-through caches so next query rebuilds cleanly."""
    global _EP_EVENTS_CACHE, _EP_EVENTS_SIG
    with _FT_LOCK:
        _EP_EVENTS_CACHE = None
        _EP_EVENTS_SIG = None
        _STATE_BASELINES_CACHE.clear()
        _STATE_BRIEFING_CACHE.clear()
        for p in (CACHE_PARQUET_PATH, CACHE_META_PATH):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


def _load_ep_disk_cache(sig: Dict[str, Any]) -> Optional[pd.DataFrame]:
    if not CACHE_PARQUET_PATH.exists() or not CACHE_META_PATH.exists():
        return None
    try:
        meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
        if meta.get("signature") != sig:
            return None
        df = pd.read_parquet(CACHE_PARQUET_PATH)
        if (
            not df.empty
            and "ep_date" in df.columns
            and "d5_has_enough_info" in df.columns
            and "d10_has_enough_info" in df.columns
            and "real_ep_outcome" in df.columns
            and "eff_group" in df.columns
            and "all_groups" in df.columns
        ):
            return df
    except Exception:
        return None
    return None


def _save_ep_disk_cache(sig: Dict[str, Any], df: pd.DataFrame) -> None:
    try:
        CACHE_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_pq = CACHE_PARQUET_PATH.with_suffix(".tmp.parquet")
        df.to_parquet(tmp_pq, index=False)
        tmp_pq.replace(CACHE_PARQUET_PATH)

        tmp_meta = CACHE_META_PATH.with_suffix(".tmp.json")
        tmp_meta.write_text(
            json.dumps({"signature": sig, "rows": int(len(df)), "updated_at": dt.datetime.now().isoformat()}),
            encoding="utf-8",
        )
        tmp_meta.replace(CACHE_META_PATH)
    except Exception:
        pass


def _build_ep_events_df() -> pd.DataFrame:
    if not EP_SCORED_PATH.exists():
        return pd.DataFrame()

    df_ep = pd.read_parquet(EP_SCORED_PATH)
    if df_ep.empty:
        return pd.DataFrame()

    df_ep = df_ep.copy()
    df_ep["dt"] = pd.to_datetime(df_ep["date"])
    df_ep["sym_upper"] = df_ep["symbol"].astype(str).str.strip().str.upper()

    labels.load()
    eng = thematic_engine.get_thematic_engine()
    mkt_lookup = ep8787.get_market_lookup()
    resolve_all_groups, resolve_eff_group = _get_uc_group_resolvers()

    sym_meta_cache: Dict[str, Tuple[str, str, str, Dict[str, Any]]] = {}
    records: List[Dict[str, Any]] = []

    for sym, grp in df_ep.groupby("sym_upper", sort=False):
        bars = datastore.load_bars(sym)
        pos_map: Dict[pd.Timestamp, int] = {}
        atr14_s: Optional[pd.Series] = None
        if bars is not None and not bars.empty:
            idx_norm = bars.index.normalize()
            pos_map = {d: i for i, d in enumerate(idx_norm)}
            atr14_s = _compute_atr14_series(bars)

        if sym not in sym_meta_cache:
            thm_eval = eng.evaluate_symbol(sym)
            lbl_sec = labels.sector(sym)
            thm_sec = thm_eval.get("sector")
            lbl_themes = labels.themes(sym)
            thm_name = thm_eval.get("theme")
            sym_meta_cache[sym] = (
                str(lbl_sec or thm_sec or ""),
                str(thm_name or (lbl_themes[0] if lbl_themes else "")),
                str(thm_eval.get("primary_archetype") or ""),
                thm_eval,
            )
        base_sec, base_thm, _, thm_eval = sym_meta_cache[sym]

        for row in grp.to_dict(orient="records"):
            dt_val: pd.Timestamp = row["dt"]
            ep_dt = dt_val.strftime("%Y-%m-%d")
            ep_idx = pos_map.get(dt_val.normalize())
            ev = evaluate_next_day_hh_no_ll(bars, ep_idx)
            d5_feats = extract_d5_features(bars, ep_idx, atr14_series=atr14_s)
            d10_feats = extract_d10_features(bars, ep_idx, atr14_series=atr14_s)
            real_feats = simulate_real_ep_trade(bars, ep_idx, atr14_series=atr14_s)

            subtype_raw = str(row.get("subtype") or row.get("ep_subtype") or "").strip().lower()
            subtype_label = SUBTYPE_LABELS.get(subtype_raw, "Other")

            gap_pct = float(_safe_float(row.get("gap_pct"), 0.0) or 0.0)
            rvol = float(_safe_float(row.get("rvol"), 0.0) or 0.0)
            dvol_m = float(_safe_float(row.get("dvol_m"), 0.0) or 0.0)
            adr_pct = float(_safe_float(row.get("adr_pct"), 0.0) or 0.0)
            close_pos = float(_safe_float(row.get("close_pos"), 0.5) or 0.5)
            rs_score = float(_safe_float(row.get("rs_score"), 50.0) or 50.0)
            stage2 = bool(row.get("stage2", False))

            # Compute Day 1 % change from bars for exact parity with 8796 candidate filter
            d1_chg_pct = gap_pct
            if ep_idx is not None and ep_idx > 0 and bars is not None:
                prev_close = _finite_pos(bars["close"].iloc[ep_idx - 1])
                d1_close = ev.get("d1_close")
                if prev_close is not None and d1_close is not None:
                    d1_chg_pct = round(((float(d1_close) / prev_close) - 1.0) * 100.0, 2)

            if subtype_raw in ("classic", "ep9m", "bigmove"):
                is_eligible = True
            else:
                is_eligible = bool((gap_pct >= 5.0 or d1_chg_pct >= 4.0) and d1_chg_pct >= -2.0)

            sector_name = base_sec or str(row.get("sector") or "") or "Unknown"
            if sector_name == "Unknown" and row.get("sector"):
                sector_name = str(row.get("sector"))
            spdr_code = labels.spdr_of(sector_name if sector_name != "Unknown" else None)
            spdr_sector = SPDR_LABELS.get(spdr_code, "Other / Unknown") if spdr_code else "Other / Unknown"

            theme_name = base_thm or str(row.get("theme") or "") or "General"
            if theme_name == "Unknown":
                theme_name = "General"

            all_g = resolve_all_groups(sym=sym, fallback_sector=sector_name, explicit_theme=theme_name)
            eff_g = resolve_eff_group({"symbol": sym, "sector": sector_name, "theme": theme_name})
            all_groups_str = "|".join(all_g) if all_g else eff_g

            arch_name, _, _, _ = ep8787.classify_institutional_archetype(
                {"rvol": rvol, "gap_pct": gap_pct, "close_pos": close_pos},
                thm_eval,
                rs_score,
                stage2,
            )

            m_info = mkt_lookup.get(ep_dt, {})
            spy_above_50 = bool(m_info.get("spy_above_50", True))
            market_regime = "Bullish (SPY ≥ 50 SMA)" if spy_above_50 else "Caution (SPY < 50 SMA)"
            passes_quality_gate = bool((rs_score >= 70.0) or stage2 or (gap_pct >= 8.0 and rvol >= 2.5))

            raw_mech = row.get("is_mechanical_volume_date")
            if raw_mech is not None and pd.notna(raw_mech):
                is_mech_vol = bool(raw_mech)
            else:
                try:
                    is_mech_vol = bool(trading_calendar.is_mechanical_volume_date(ep_dt))
                except Exception:
                    is_mech_vol = False

            records.append({
                "symbol": sym,
                "ep_date": ep_dt,
                "month": ep_dt[:7],
                "year": ep_dt[:4],
                "subtype": subtype_raw or "other",
                "subtype_label": subtype_label,
                "is_8796_eligible": is_eligible,
                "sector": sector_name,
                "spdr_code": spdr_code or "OTHER",
                "spdr_sector": spdr_sector,
                "theme": theme_name,
                "eff_group": eff_g,
                "all_groups": all_groups_str,
                "archetype": arch_name,
                "gap_pct": round(gap_pct, 2),
                "d1_chg_pct": round(d1_chg_pct, 2),
                "rvol": round(rvol, 2),
                "dvol_m": round(dvol_m, 2),
                "adr_pct": round(adr_pct, 2),
                "close_pos": round(close_pos, 2),
                "rs_score": round(rs_score, 1),
                "stage2": stage2,
                "stage2_label": "Stage 2" if stage2 else "Non-Stage 2",
                "spy_above_50": spy_above_50,
                "market_regime": market_regime,
                "passes_quality_gate": passes_quality_gate,
                "quality_gate_label": "Passes 8796 Gate" if passes_quality_gate else "Below 8796 Gate",
                "is_mechanical_volume_date": is_mech_vol,
                "calendar_clean": "Mechanical Vol Date" if is_mech_vol else "Clean Session",
                "gap_bucket": _bucket_gap(gap_pct),
                "rvol_bucket": _bucket_rvol(rvol),
                "close_pos_bucket": _bucket_close_pos(close_pos),
                "rs_bucket": _bucket_rs(rs_score),
                "dvol_bucket": _bucket_dvol(dvol_m),
                "adr_bucket": _bucket_adr(adr_pct),
                **ev,
                **d5_feats,
                **d10_feats,
                **real_feats,
            })

    out_df = pd.DataFrame(records)
    if not out_df.empty:
        out_df = out_df.sort_values(by=["ep_date", "symbol"], ascending=[False, True]).reset_index(drop=True)
    return out_df


def get_ep_events_df(force_reload: bool = False) -> pd.DataFrame:
    """Returns cached EP event table with next-day follow-through evaluations."""
    global _EP_EVENTS_CACHE, _EP_EVENTS_SIG
    sig = _ep_cache_signature()

    if _EP_EVENTS_CACHE is not None and not force_reload and _EP_EVENTS_SIG == sig:
        return _EP_EVENTS_CACHE

    with _FT_LOCK:
        if _EP_EVENTS_CACHE is not None and not force_reload and _EP_EVENTS_SIG == sig:
            return _EP_EVENTS_CACHE

        if not force_reload:
            disk_df = _load_ep_disk_cache(sig)
            if disk_df is not None:
                if _EP_EVENTS_SIG != sig:
                    _STATE_BASELINES_CACHE.clear()
                    _STATE_BRIEFING_CACHE.clear()
                _EP_EVENTS_CACHE = disk_df
                _EP_EVENTS_SIG = sig
                return _EP_EVENTS_CACHE

        df = _build_ep_events_df()
        if _EP_EVENTS_SIG != sig:
            _STATE_BASELINES_CACHE.clear()
            _STATE_BRIEFING_CACHE.clear()
        _EP_EVENTS_CACHE = df
        _EP_EVENTS_SIG = sig
        if not df.empty:
            _save_ep_disk_cache(sig, df)
        return _EP_EVENTS_CACHE


def _build_watchlist_events_df(base_df: pd.DataFrame) -> pd.DataFrame:
    """Builds event table matching the live Port 8796 EP active/coiling watchlist."""
    wl_items = ep8787.get_active_watchlist()
    if not wl_items:
        return pd.DataFrame(columns=base_df.columns if not base_df.empty else [])

    # Prefer non-DRE row when (symbol, ep_date) appears multiple times in raw study
    lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not base_df.empty:
        prio_df = base_df.copy()
        prio_df["_prio"] = prio_df["subtype"].apply(lambda s: 0 if s in ("classic", "ep9m", "bigmove") else 1)
        prio_df = prio_df.sort_values(by=["_prio"], ascending=[True])
        for rec in prio_df.drop(columns=["_prio"]).to_dict(orient="records"):
            key = (str(rec["symbol"]).upper(), str(rec["ep_date"]))
            if key not in lookup:
                lookup[key] = rec

    labels.load()
    resolve_all_groups, resolve_eff_group = _get_uc_group_resolvers()
    rows: List[Dict[str, Any]] = []
    for it in wl_items:
        sym = str(it.get("symbol", "")).strip().upper()
        ep_dt = str(it.get("ep_date", "")).strip()
        if not sym or not ep_dt:
            continue
        base_rec = lookup.get((sym, ep_dt))
        if base_rec is not None:
            rec = dict(base_rec)
        else:
            bars = datastore.load_bars(sym)
            ep_idx: Optional[int] = None
            atr14_s: Optional[pd.Series] = None
            if bars is not None and not bars.empty:
                atr14_s = _compute_atr14_series(bars)
                locs = np.where(bars.index.strftime("%Y-%m-%d") == ep_dt)[0]
                if len(locs) > 0:
                    ep_idx = int(locs[0])
            ev = evaluate_next_day_hh_no_ll(bars, ep_idx)
            d5_feats = extract_d5_features(bars, ep_idx, atr14_series=atr14_s)
            d10_feats = extract_d10_features(bars, ep_idx, atr14_series=atr14_s)
            real_feats = simulate_real_ep_trade(bars, ep_idx, atr14_series=atr14_s)
            sec = str(it.get("sector") or labels.sector(sym) or "Unknown")
            spdr_code = labels.spdr_of(sec if sec != "Unknown" else None)
            spdr_sector = SPDR_LABELS.get(spdr_code, "Other / Unknown") if spdr_code else "Other / Unknown"
            thm_raw = str(it.get("theme") or "General")
            all_g = resolve_all_groups(sym=sym, fallback_sector=sec, explicit_theme=thm_raw)
            eff_g = resolve_eff_group({"symbol": sym, "sector": sec, "theme": thm_raw})
            all_groups_str = "|".join(all_g) if all_g else eff_g
            gap_pct = float(_safe_float(it.get("gap_pct"), 0.0) or 0.0)
            rvol = float(_safe_float(it.get("rvol"), 0.0) or 0.0)
            dvol_m = float(_safe_float(it.get("dvol_m"), 0.0) or 0.0)
            adr_pct = float(_safe_float(it.get("adr_pct"), 0.0) or 0.0)
            close_pos = float(_safe_float(it.get("close_pos"), 0.5) or 0.5)
            rs_score = float(_safe_float(it.get("rs_score"), 50.0) or 50.0)
            stage2 = bool(it.get("stage2", False))
            spy_50 = bool(it.get("spy_above_50_entry", True))
            qgate = bool(it.get("passes_quality_gate", False))
            mech = bool(it.get("is_mechanical_volume_date", False))
            rec = {
                "symbol": sym,
                "ep_date": ep_dt,
                "month": ep_dt[:7],
                "year": ep_dt[:4],
                "subtype": "other",
                "subtype_label": "Other",
                "is_8796_eligible": True,
                "sector": sec,
                "spdr_code": spdr_code or "OTHER",
                "spdr_sector": spdr_sector,
                "theme": thm_raw,
                "eff_group": eff_g,
                "all_groups": all_groups_str,
                "archetype": str(it.get("archetype") or "🏛️ Institutional Core"),
                "gap_pct": round(gap_pct, 2),
                "d1_chg_pct": round(gap_pct, 2),
                "rvol": round(rvol, 2),
                "dvol_m": round(dvol_m, 2),
                "adr_pct": round(adr_pct, 2),
                "close_pos": round(close_pos, 2),
                "rs_score": round(rs_score, 1),
                "stage2": stage2,
                "stage2_label": "Stage 2" if stage2 else "Non-Stage 2",
                "spy_above_50": spy_50,
                "market_regime": "Bullish (SPY ≥ 50 SMA)" if spy_50 else "Caution (SPY < 50 SMA)",
                "passes_quality_gate": qgate,
                "quality_gate_label": "Passes 8796 Gate" if qgate else "Below 8796 Gate",
                "is_mechanical_volume_date": mech,
                "calendar_clean": "Mechanical Vol Date" if mech else "Clean Session",
                "gap_bucket": _bucket_gap(gap_pct),
                "rvol_bucket": _bucket_rvol(rvol),
                "close_pos_bucket": _bucket_close_pos(close_pos),
                "rs_bucket": _bucket_rs(rs_score),
                "dvol_bucket": _bucket_dvol(dvol_m),
                "adr_bucket": _bucket_adr(adr_pct),
                **ev,
                **d5_feats,
                **d10_feats,
                **real_feats,
            }

        # Overlay live watchlist fields
        rec["watchlist_status"] = str(it.get("status") or "")
        rec["tier"] = str(it.get("tier") or "")
        rec["expected_value_r"] = _safe_float(it.get("expected_value_r"), None)
        if it.get("archetype"):
            rec["archetype"] = str(it.get("archetype"))
        if it.get("rs_score") is not None:
            rec["rs_score"] = round(float(_safe_float(it.get("rs_score"), rec["rs_score"]) or 50.0), 1)
            rec["rs_bucket"] = _bucket_rs(rec["rs_score"])
        if it.get("dvol_m") is not None:
            rec["dvol_m"] = round(float(_safe_float(it.get("dvol_m"), rec["dvol_m"]) or 0.0), 2)
            rec["dvol_bucket"] = _bucket_dvol(rec["dvol_m"])
        if it.get("adr_pct") is not None:
            rec["adr_pct"] = round(float(_safe_float(it.get("adr_pct"), rec["adr_pct"]) or 0.0), 2)
            rec["adr_bucket"] = _bucket_adr(rec["adr_pct"])
        rows.append(rec)

    if not rows:
        return pd.DataFrame(columns=base_df.columns if not base_df.empty else [])
    return pd.DataFrame(rows).sort_values(by=["ep_date", "symbol"], ascending=[False, True]).reset_index(drop=True)


def _get_spy_trading_dates() -> pd.DatetimeIndex:
    spy = datastore.load_bars("SPY")
    if spy is not None and not spy.empty:
        return pd.DatetimeIndex(spy.index.normalize().unique()).sort_values()
    return pd.DatetimeIndex([])


def _apply_date_window(
    df: pd.DataFrame,
    scope: str,
    window: str,
    start_date: str,
    end_date: str,
    spy_dates: pd.DatetimeIndex,
) -> Tuple[pd.DataFrame, str, str]:
    if df.empty:
        return df, "", ""

    dt_series = pd.to_datetime(df["ep_date"])
    max_ref = spy_dates[-1] if len(spy_dates) > 0 else dt_series.max()

    eff_start = start_date.strip() if start_date else ""
    eff_end = end_date.strip() if end_date else ""
    win_l = (window or "35d").strip().lower()

    if scope == "watchlist" and not eff_start and not eff_end and win_l == "35d":
        min_d = df["ep_date"].min()
        max_d = df["ep_date"].max()
        return df, str(min_d), str(max_d)

    mask = pd.Series(True, index=df.index)
    if eff_start:
        start_ts = pd.to_datetime(eff_start)
        mask &= dt_series >= start_ts
    elif win_l != "all":
        cutoff_ts: Optional[pd.Timestamp] = None
        if win_l in ("5d", "10d", "20d", "60d"):
            n_sess = int(win_l[:-1])
            if len(spy_dates) >= n_sess:
                cutoff_ts = spy_dates[-n_sess]
            else:
                uniq = dt_series.drop_duplicates().sort_values()
                cutoff_ts = uniq.iloc[-min(n_sess, len(uniq))]
        elif win_l == "35d":
            cutoff_ts = max_ref - pd.Timedelta(days=35)
        elif win_l == "6m":
            cutoff_ts = max_ref - pd.Timedelta(days=183)
        elif win_l == "1y":
            cutoff_ts = max_ref - pd.Timedelta(days=365)
        elif win_l == "ytd":
            cutoff_ts = pd.Timestamp(year=max_ref.year, month=1, day=1)
        if cutoff_ts is not None:
            mask &= dt_series >= cutoff_ts
            eff_start = cutoff_ts.strftime("%Y-%m-%d")

    if eff_end:
        end_ts = pd.to_datetime(eff_end)
        mask &= dt_series <= end_ts
    else:
        eff_end = max_ref.strftime("%Y-%m-%d")

    out = df[mask].copy()
    if not eff_start and not out.empty:
        eff_start = str(out["ep_date"].min())
    return out, eff_start, eff_end


def _project_rule_view(df: pd.DataFrame, rule_id: str, atr_mult: float) -> pd.DataFrame:
    """Projects cached rule-agnostic event columns onto active rule's status/passed/outcome_detail."""
    if df.empty:
        return df

    out = df.copy()
    if rule_id == "ep_real_ft":
        elig = out["real_settled_2d"].fillna(False).astype(bool)
        outcome_s = out["real_ep_outcome"].astype(str)
        pass_mask = elig & (outcome_s == "pass")
        broke_s = outcome_s == "violated_low"
        low_held = elig & (~broke_s)
        d1_close = pd.to_numeric(out["d1_close"], errors="coerce")
        d1_atr = pd.to_numeric(out["d1_atr14"], errors="coerce")
        target_px = (d1_close + 1.5 * d1_atr).round(4)

        passed_arr = np.empty(len(out), dtype=object)
        passed_arr[:] = None
        passed_arr[elig & pass_mask] = True
        passed_arr[elig & (~pass_mask)] = False

        detail_arr = np.full(len(out), "pending", dtype=object)
        detail_arr[elig & pass_mask] = "pass"
        detail_arr[elig & (~pass_mask) & (~broke_s)] = "held_short"
        detail_arr[elig & broke_s] = "violated_low"

        status_arr = np.full(len(out), "pending", dtype=object)
        status_arr[elig] = "evaluated"
        miss_mask = outcome_s == "missing_bars"
        status_arr[miss_mask] = "missing_bars"

        out["status"] = status_arr
        out["has_enough_info"] = elig
        out["passed"] = pd.Series(passed_arr, index=out.index, dtype=object)
        out["outcome_detail"] = pd.Series(detail_arr, index=out.index, dtype=object)
        out["target_price"] = target_px
        out["horizon_low_held"] = low_held.where(elig, other=pd.NA)
        out["horizon_max_high"] = out["real_max_high"]
        out["horizon_max_ext_atr"] = out["real_max_ext_atr"]
        out["horizon_mfe_pct"] = out["real_mfe_pct"]
        out["horizon_ret_pct"] = pd.to_numeric(out["real_ret_pct"], errors="coerce")
        out["horizon_end_date"] = out["real_end_date"]
        return out

    if rule_id in ("ep_fast_15a10d", "ep_swing_2a20d"):
        h = 10 if rule_id == "ep_fast_15a10d" else 20
        t_atr = 1.5 if h == 10 else 2.0
        elig = out[f"d{h}_elig"].fillna(False).astype(bool)
        hit_col = "hit_15atr" if h == 10 else "hit_20atr"
        hit_d = pd.to_numeric(out[hit_col], errors="coerce").fillna(99)
        brk_d = pd.to_numeric(out["brk_real_ep"], errors="coerce").fillna(99)

        pass_mask = elig & (hit_d <= h) & (hit_d < brk_d)
        broke_s = elig & (brk_d <= h) & (brk_d <= hit_d)
        low_held = elig & (~broke_s)
        d1_close = pd.to_numeric(out["d1_close"], errors="coerce")
        d1_atr = pd.to_numeric(out["d1_atr14"], errors="coerce")
        target_px = (d1_close + t_atr * d1_atr).round(4)

        passed_arr = np.empty(len(out), dtype=object)
        passed_arr[:] = None
        passed_arr[elig & pass_mask] = True
        passed_arr[elig & (~pass_mask)] = False

        detail_arr = np.full(len(out), "pending", dtype=object)
        detail_arr[pass_mask] = "pass"
        detail_arr[elig & (~pass_mask) & (~broke_s)] = "held_short"
        detail_arr[broke_s] = "violated_low"

        status_arr = np.full(len(out), "pending", dtype=object)
        status_arr[elig] = "evaluated"
        miss_mask = out["real_ep_outcome"].astype(str) == "missing_bars"
        status_arr[miss_mask] = "missing_bars"

        out["status"] = status_arr
        out["has_enough_info"] = elig
        out["passed"] = pd.Series(passed_arr, index=out.index, dtype=object)
        out["outcome_detail"] = pd.Series(detail_arr, index=out.index, dtype=object)
        out["target_price"] = target_px
        out["horizon_low_held"] = low_held.where(elig, other=pd.NA)
        out["horizon_max_high"] = out["real_max_high"]
        out["horizon_max_ext_atr"] = out["real_max_ext_atr"]
        out["horizon_mfe_pct"] = out["real_mfe_pct"]
        out["horizon_ret_pct"] = pd.to_numeric(out[f"d{h}_real_ret_pct"], errors="coerce")
        out["horizon_end_date"] = out["real_end_date"]
        return out

    if rule_id in ("d5_atr_ext", "d10_atr_ext"):
        prefix = "d5" if rule_id == "d5_atr_ext" else "d10"
        elig = out[f"{prefix}_has_enough_info"].fillna(False).astype(bool)
        d1_hi = pd.to_numeric(out["d1_high"], errors="coerce")
        d1_atr = pd.to_numeric(out["d1_atr14"], errors="coerce")
        max_hi = pd.to_numeric(out[f"{prefix}_max_high"], errors="coerce")
        low_held = out[f"{prefix}_low_held"].fillna(False).astype(bool)

        target_px = d1_hi + float(atr_mult) * d1_atr
        reached = elig & (max_hi >= (target_px - 1e-9))
        pass_mask = elig & low_held & reached

        passed_arr = np.empty(len(out), dtype=object)
        passed_arr[:] = None
        passed_arr[elig & pass_mask] = True
        passed_arr[elig & (~pass_mask)] = False

        detail_arr = out[f"{prefix}_status"].astype(object).to_numpy().copy()
        detail_arr[elig & low_held & reached] = "pass"
        detail_arr[elig & low_held & (~reached)] = "held_short"
        detail_arr[elig & (~low_held) & reached] = "violated_hit"
        detail_arr[elig & (~low_held) & (~reached)] = "violated_low"

        out["status"] = out[f"{prefix}_status"]
        out["has_enough_info"] = elig
        out["passed"] = pd.Series(passed_arr, index=out.index, dtype=object)
        out["outcome_detail"] = pd.Series(detail_arr, index=out.index, dtype=object)
        out[f"{prefix}_target_price"] = target_px.round(4)
        out["target_price"] = target_px.round(4)
        out["horizon_low_held"] = low_held.where(elig, other=pd.NA)
        out["horizon_max_high"] = out[f"{prefix}_max_high"]
        out["horizon_max_ext_atr"] = out[f"{prefix}_max_ext_atr"]
        out["horizon_ret_pct"] = out[f"{prefix}_close_vs_d1_close_pct"]
        out["horizon_end_date"] = out[f"{prefix}_end_date"]
        return out

    # Rule 1: next_day_hh_no_ll
    elig = out["has_enough_info"].fillna(False).astype(bool)
    d2_lo = pd.to_numeric(out["d2_low"], errors="coerce")
    d1_lo = pd.to_numeric(out["d1_low"], errors="coerce")
    low_held = elig & (d2_lo >= d1_lo)
    out["target_price"] = None
    out["horizon_low_held"] = low_held.where(elig, other=pd.NA)
    out["horizon_max_high"] = out["d2_high"]
    out["horizon_max_ext_atr"] = None
    out["horizon_ret_pct"] = out["d2_close_vs_d1_close_pct"]
    out["horizon_end_date"] = out["d2_date"]
    return out


def _compute_summary(df: pd.DataFrame, rule_meta: Dict[str, Any]) -> Dict[str, Any]:
    outcomes = rule_meta.get("outcomes", [])
    outcome_ids = [o["id"] for o in outcomes]
    total_events = int(len(df))
    if df.empty:
        return {
            "total_events": 0,
            "unique_stocks": 0,
            "eligible_count": 0,
            "pending_count": 0,
            "missing_bars_count": 0,
            "passed_count": 0,
            "failed_count": 0,
            "follow_through_pct": None,
            "higher_pct": None,
            "broke_pct": None,
            "low_held_pct": None,
            "outcome_breakdown": {k: {"count": 0, "pct": 0.0} for k in outcome_ids},
            "avg_horizon_ret_pct": None,
            "avg_horizon_ret_pass_pct": None,
            "avg_horizon_ret_fail_pct": None,
            "avg_mfe_pct": None,
            "avg_r": None,
            "avg_d2_close_pct": None,
            "avg_d2_close_pass_pct": None,
            "avg_d2_close_fail_pct": None,
            "avg_d2_high_ext_pass_pct": None,
        }

    elig_df = df[df["has_enough_info"] == True]  # noqa: E712
    pending_count = int((df["status"] == "pending").sum())
    missing_count = int((df["status"] == "missing_bars").sum())
    eligible_count = int(len(elig_df))
    unique_stocks = int(elig_df["symbol"].nunique()) if (eligible_count > 0 and "symbol" in elig_df.columns) else 0
    passed_df = elig_df[elig_df["passed"] == True]  # noqa: E712
    failed_df = elig_df[elig_df["passed"] == False]  # noqa: E712
    passed_count = int(len(passed_df))
    failed_count = int(len(failed_df))

    ft_pct = round((passed_count / eligible_count) * 100.0, 1) if eligible_count > 0 else None
    if eligible_count > 0 and "horizon_low_held" in elig_df.columns:
        lh_cnt = int((elig_df["horizon_low_held"] == True).sum())  # noqa: E712
        low_held_pct = round((lh_cnt / eligible_count) * 100.0, 1)
    else:
        low_held_pct = None

    def _mean_col(sub: pd.DataFrame, col: str) -> Optional[float]:
        if sub.empty or col not in sub.columns:
            return None
        s = pd.to_numeric(sub[col], errors="coerce").dropna()
        return round(float(s.mean()), 2) if not s.empty else None

    breakdown: Dict[str, Dict[str, Any]] = {}
    for k in outcome_ids:
        cnt = int((elig_df["outcome_detail"] == k).sum()) if eligible_count > 0 else 0
        pct = round((cnt / eligible_count) * 100.0, 1) if eligible_count > 0 else 0.0
        breakdown[k] = {"count": cnt, "pct": pct}

    ret_col = "horizon_ret_pct" if "horizon_ret_pct" in df.columns else "d2_close_vs_d1_close_pct"
    avg_h = _mean_col(elig_df, ret_col)
    avg_h_pass = _mean_col(passed_df, ret_col)
    avg_h_fail = _mean_col(failed_df, ret_col)

    s_ret_elig = pd.to_numeric(elig_df[ret_col], errors="coerce").dropna() if eligible_count > 0 else pd.Series(dtype=float)
    higher_pct = round(float((s_ret_elig > 0.0).mean() * 100.0), 1) if not s_ret_elig.empty else None
    broke_pct = round((breakdown.get("violated_low", {}).get("count", 0) / eligible_count) * 100.0, 1) if eligible_count > 0 else None
    avg_mfe = _mean_col(elig_df, "horizon_mfe_pct" if "horizon_mfe_pct" in elig_df.columns else "real_mfe_pct")
    avg_r = _mean_col(elig_df, "real_r")

    return {
        "total_events": total_events,
        "unique_stocks": unique_stocks,
        "eligible_count": eligible_count,
        "pending_count": pending_count,
        "missing_bars_count": missing_count,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "follow_through_pct": ft_pct,
        "higher_pct": higher_pct,
        "broke_pct": broke_pct,
        "low_held_pct": low_held_pct,
        "outcome_breakdown": breakdown,
        "avg_horizon_ret_pct": avg_h,
        "avg_horizon_ret_pass_pct": avg_h_pass,
        "avg_horizon_ret_fail_pct": avg_h_fail,
        "avg_mfe_pct": avg_mfe,
        "avg_r": avg_r,
        "avg_d2_close_pct": avg_h,
        "avg_d2_close_pass_pct": avg_h_pass,
        "avg_d2_close_fail_pct": avg_h_fail,
        "avg_d2_high_ext_pass_pct": _mean_col(passed_df, "d2_high_vs_d1_high_pct"),
    }


def _compute_groups(
    df: pd.DataFrame,
    group_by: str,
    rule_meta: Dict[str, Any],
    min_group_n: int = 1,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    col = GROUP_COL_MAP.get(group_by, "subtype_label")
    if df.empty or col not in df.columns:
        return [], None, None

    outcome_ids = [o["id"] for o in rule_meta.get("outcomes", [])]
    ret_col = "horizon_ret_pct" if "horizon_ret_pct" in df.columns else "d2_close_vs_d1_close_pct"
    rows: List[Dict[str, Any]] = []
    for cat, g in df.groupby(col, dropna=False):
        cat_str = str(cat) if (cat is not None and pd.notna(cat) and str(cat) != "") else "Unknown"
        elig = g[g["has_enough_info"] == True]  # noqa: E712
        elig_n = int(len(elig))
        if elig_n < max(0, int(min_group_n)):
            continue
        pend_n = int((g["status"] == "pending").sum())
        pass_n = int((elig["passed"] == True).sum()) if elig_n > 0 else 0  # noqa: E712
        fail_n = int((elig["passed"] == False).sum()) if elig_n > 0 else 0  # noqa: E712
        lh_n = int((elig["horizon_low_held"] == True).sum()) if (elig_n > 0 and "horizon_low_held" in elig.columns) else 0  # noqa: E712

        out_counts = {
            oid: (int((elig["outcome_detail"] == oid).sum()) if elig_n > 0 else 0)
            for oid in outcome_ids
        }
        ft_pct = round((pass_n / elig_n) * 100.0, 1) if elig_n > 0 else None
        lh_pct = round((lh_n / elig_n) * 100.0, 1) if elig_n > 0 else None
        s_ret = pd.to_numeric(elig[ret_col], errors="coerce").dropna() if elig_n > 0 else pd.Series(dtype=float)
        avg_ret = round(float(s_ret.mean()), 2) if not s_ret.empty else None
        unique_stocks = int(elig["symbol"].nunique()) if (elig_n > 0 and "symbol" in elig.columns) else 0
        higher_pct = round(float((s_ret > 0.0).mean() * 100.0), 1) if not s_ret.empty else None
        broke_pct = round((out_counts.get("violated_low", 0) / elig_n) * 100.0, 1) if elig_n > 0 else None
        mfe_col = "horizon_mfe_pct" if "horizon_mfe_pct" in elig.columns else "real_mfe_pct"
        s_mfe = pd.to_numeric(elig[mfe_col], errors="coerce").dropna() if (elig_n > 0 and mfe_col in elig.columns) else pd.Series(dtype=float)
        avg_mfe = round(float(s_mfe.mean()), 2) if not s_mfe.empty else None
        s_r = pd.to_numeric(elig["real_r"], errors="coerce").dropna() if (elig_n > 0 and "real_r" in elig.columns) else pd.Series(dtype=float)
        avg_r = round(float(s_r.mean()), 2) if not s_r.empty else None

        row_dict: Dict[str, Any] = {
            "category": cat_str,
            "total_events": int(len(g)),
            "unique_stocks": unique_stocks,
            "eligible_count": elig_n,
            "pending_count": pend_n,
            "passed_count": pass_n,
            "failed_count": fail_n,
            "follow_through_pct": ft_pct,
            "higher_pct": higher_pct,
            "broke_pct": broke_pct,
            "low_held_pct": lh_pct,
            "outcome_counts": out_counts,
            "hh_no_hc_count": out_counts.get("hh_no_hc", 0),
            "inside_count": out_counts.get("inside_bar", 0),
            "outside_count": out_counts.get("outside_bar", 0),
            "lower_low_count": out_counts.get("lower_low", 0),
            "held_short_count": out_counts.get("held_short", 0),
            "violated_hit_count": out_counts.get("violated_hit", 0),
            "violated_low_count": out_counts.get("violated_low", 0),
            "avg_horizon_ret_pct": avg_ret,
            "avg_mfe_pct": avg_mfe,
            "avg_r": avg_r,
            "avg_d2_close_pct": avg_ret,
        }
        rows.append(row_dict)

    if group_by in ORDERED_GROUPS:
        order_map = {name: i for i, name in enumerate(ORDERED_GROUPS[group_by])}
        rows.sort(key=lambda r: (order_map.get(r["category"], 999), r["category"]))
    elif group_by in ("month", "year"):
        rows.sort(key=lambda r: r["category"], reverse=True)
    else:
        rows.sort(
            key=lambda r: (
                -(r["follow_through_pct"] if r["follow_through_pct"] is not None else -1.0),
                -r["eligible_count"],
                r["category"],
            )
        )

    valid_for_extrema = [r for r in rows if r["follow_through_pct"] is not None and r["eligible_count"] >= max(3, int(min_group_n))]
    if not valid_for_extrema:
        valid_for_extrema = [r for r in rows if r["follow_through_pct"] is not None and r["eligible_count"] >= 1]
    best_group = max(valid_for_extrema, key=lambda r: (r["follow_through_pct"], r["eligible_count"])) if valid_for_extrema else None
    worst_group = min(valid_for_extrema, key=lambda r: (r["follow_through_pct"], -r["eligible_count"])) if valid_for_extrema else None

    return rows, best_group, worst_group


def _compute_timeseries(df: pd.DataFrame, rolling_days: int, spy_dates: pd.DatetimeIndex) -> List[Dict[str, Any]]:
    elig = df[df["has_enough_info"] == True].copy()  # noqa: E712
    if elig.empty:
        return []

    elig["dt"] = pd.to_datetime(elig["ep_date"]).dt.normalize()
    elig["pass_int"] = elig["passed"].astype(int)
    daily = elig.groupby("dt").agg(
        daily_eligible=("pass_int", "count"),
        daily_passed=("pass_int", "sum"),
    ).sort_index()

    first_dt = daily.index.min()
    last_dt = daily.index.max()
    if len(spy_dates) > 0:
        span_dates = spy_dates[(spy_dates >= first_dt) & (spy_dates <= last_dt)]
        if len(span_dates) > 0:
            full_idx = span_dates.union(daily.index).sort_values()
        else:
            full_idx = daily.index
    else:
        full_idx = daily.index

    daily_full = daily.reindex(full_idx, fill_value=0)
    win_n = max(1, int(rolling_days))
    roll_elig = daily_full["daily_eligible"].rolling(win_n, min_periods=1).sum()
    roll_pass = daily_full["daily_passed"].rolling(win_n, min_periods=1).sum()

    points: List[Dict[str, Any]] = []
    for ts in full_idx:
        r_e = int(roll_elig.loc[ts])
        if r_e <= 0:
            continue
        r_p = int(roll_pass.loc[ts])
        d_e = int(daily_full.loc[ts, "daily_eligible"])
        d_p = int(daily_full.loc[ts, "daily_passed"])
        points.append({
            "time": ts.strftime("%Y-%m-%d"),
            "daily_eligible": d_e,
            "daily_passed": d_p,
            "daily_ft_pct": round((d_p / d_e) * 100.0, 1) if d_e > 0 else None,
            "rolling_eligible": r_e,
            "rolling_passed": r_p,
            "rolling_ft_pct": round((r_p / r_e) * 100.0, 1),
        })
    return points


def get_meta() -> Dict[str, Any]:
    rules = [
        {
            "id": r["id"],
            "name": r["name"],
            "short_label": r["short_label"],
            "description": r["description"],
            "min_forward_bars": r["min_forward_bars"],
            "has_atr_mult": bool(r.get("has_atr_mult", False)),
            "default_atr_mult": r.get("default_atr_mult"),
            "supported_setups": r["supported_setups"],
            "outcomes": r.get("outcomes", []),
        }
        for r in FOLLOW_THROUGH_RULES.values()
    ]
    return {
        "setups": FOLLOW_THROUGH_SETUPS,
        "rules": rules,
        "scopes": SCOPE_OPTIONS,
        "windows": WINDOW_OPTIONS,
        "group_by_dimensions": GROUP_BY_DIMENSIONS,
        "outcome_filters": OUTCOME_FILTERS,
        "spdr_sectors": list(SPDR_LABELS.values()) + ["Other / Unknown"],
        "subtypes": [
            {"id": k, "label": v} for k, v in SUBTYPE_LABELS.items()
        ],
    }


def analyze_ep_follow_through(
    rule_id: str = "next_day_hh_no_ll",
    atr_mult: Optional[float] = None,
    scope: str = "all_eligible",
    window: str = "35d",
    start_date: str = "",
    end_date: str = "",
    group_by: str = "subtype",
    rolling_days: int = 10,
    subtype: str = "all",
    spdr_sector: str = "all",
    sector: str = "all",
    theme: str = "all",
    archetype: str = "all",
    stage2: str = "all",
    market_regime: str = "all",
    quality_gate: bool = False,
    exclude_mech_vol: bool = False,
    min_rs: float = 0.0,
    min_dvol_m: float = 0.0,
    min_adr: float = 0.0,
    min_close_pos: float = 0.0,
    min_gap: Optional[float] = None,
    search_q: str = "",
    drill_value: str = "",
    outcome_filter: str = "all",
    min_group_n: int = 1,
    max_events: int = 300,
    force_reload: bool = False,
) -> Dict[str, Any]:
    """Compute EP follow-through summary, grouped breakdown, rolling trend, and event list."""
    t0 = time.time()
    rule_id_clean = (rule_id or "next_day_hh_no_ll").strip().lower()
    if rule_id_clean not in FOLLOW_THROUGH_RULES:
        rule_id_clean = "next_day_hh_no_ll"
    rule_meta = FOLLOW_THROUGH_RULES[rule_id_clean]

    default_mult = float(rule_meta.get("default_atr_mult", 2.0) or 2.0)
    atr_mult_clean = _safe_float(atr_mult, default_mult)
    if atr_mult_clean is None or atr_mult_clean < 0.0:
        atr_mult_clean = default_mult

    scope_clean = (scope or "all_eligible").strip().lower()
    if scope_clean not in ("all_eligible", "watchlist", "raw_study"):
        scope_clean = "all_eligible"

    group_by_clean = (group_by or "subtype").strip().lower()
    if group_by_clean not in GROUP_COL_MAP:
        group_by_clean = "subtype"

    base_df = get_ep_events_df(force_reload=force_reload)
    if scope_clean == "watchlist":
        df = _build_watchlist_events_df(base_df)
    elif scope_clean == "raw_study":
        df = base_df.copy()
    else:
        df = base_df[base_df["is_8796_eligible"] == True].copy() if not base_df.empty else base_df.copy()  # noqa: E712

    spy_dates = _get_spy_trading_dates()
    df, eff_start, eff_end = _apply_date_window(df, scope_clean, window, start_date, end_date, spy_dates)

    # Cross-filters
    if not df.empty:
        sub_f = (subtype or "all").strip().lower()
        if sub_f != "all":
            df = df[(df["subtype"] == sub_f) | (df["subtype_label"].str.lower() == sub_f)]

        spdr_f = (spdr_sector or "all").strip()
        if spdr_f.lower() != "all":
            df = df[(df["spdr_sector"] == spdr_f) | (df["spdr_code"].str.lower() == spdr_f.lower())]

        sec_f = (sector or "all").strip()
        if sec_f.lower() != "all":
            df = df[df["sector"].str.lower() == sec_f.lower()]

        thm_f = (theme or "all").strip()
        if thm_f.lower() != "all":
            df = df[df["theme"].str.lower() == thm_f.lower()]

        arch_f = (archetype or "all").strip()
        if arch_f.lower() != "all":
            df = df[df["archetype"].str.lower() == arch_f.lower()]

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

        if quality_gate:
            df = df[df["passes_quality_gate"] == True]  # noqa: E712
        if exclude_mech_vol:
            df = df[df["is_mechanical_volume_date"] == False]  # noqa: E712
        if min_rs and float(min_rs) > 0:
            df = df[df["rs_score"] >= float(min_rs)]
        if min_dvol_m and float(min_dvol_m) > 0:
            df = df[df["dvol_m"] >= float(min_dvol_m)]
        if min_adr and float(min_adr) > 0:
            df = df[df["adr_pct"] >= float(min_adr)]
        if min_close_pos and float(min_close_pos) > 0:
            df = df[df["close_pos"] >= float(min_close_pos)]
        if min_gap is not None:
            df = df[df["gap_pct"] >= float(min_gap)]

        q_clean = (search_q or "").strip().lower()
        if q_clean:
            eff_s = df["eff_group"].astype(str) if "eff_group" in df.columns else ""
            all_s = df["all_groups"].astype(str) if "all_groups" in df.columns else ""
            hay = (
                df["symbol"].astype(str)
                + " "
                + df["sector"].astype(str)
                + " "
                + df["theme"].astype(str)
                + " "
                + eff_s
                + " "
                + all_s
                + " "
                + df["spdr_sector"].astype(str)
                + " "
                + df["subtype_label"].astype(str)
            ).str.lower()
            df = df[hay.str.contains(q_clean, regex=False)]

    # Project active rule onto status/has_enough_info/passed/outcome_detail
    df = _project_rule_view(df, rule_id_clean, atr_mult_clean)

    summary = _compute_summary(df, rule_meta)
    groups, best_group, worst_group = _compute_groups(df, group_by_clean, rule_meta, min_group_n=min_group_n)
    timeseries = _compute_timeseries(df, rolling_days=rolling_days, spy_dates=spy_dates)

    # Event-level table (with optional category drill-down + outcome filter)
    ev_df = df.copy()
    drill_clean = (drill_value or "").strip()
    group_col = GROUP_COL_MAP[group_by_clean]
    if not ev_df.empty and drill_clean and group_col in ev_df.columns:
        if group_by_clean == "eff_group" and "all_groups" in ev_df.columns:
            drill_mask = (
                (ev_df["eff_group"].astype(str) == drill_clean)
                | ev_df["all_groups"].astype(str).map(lambda x: drill_clean in [p.strip() for p in x.split("|")])
            )
            ev_df = ev_df[drill_mask]
        else:
            ev_df = ev_df[ev_df[group_col].astype(str) == drill_clean]

    valid_outcomes = {o["id"] for o in rule_meta.get("outcomes", [])}
    out_f = (outcome_filter or "all").strip().lower()
    if not ev_df.empty and out_f != "all":
        if out_f == "pass":
            ev_df = ev_df[(ev_df["has_enough_info"] == True) & (ev_df["passed"] == True)]  # noqa: E712
        elif out_f == "fail":
            ev_df = ev_df[(ev_df["has_enough_info"] == True) & (ev_df["passed"] == False)]  # noqa: E712
        elif out_f in valid_outcomes:
            ev_df = ev_df[ev_df["outcome_detail"] == out_f]
        elif out_f == "pending":
            ev_df = ev_df[ev_df["status"] == "pending"]
        elif out_f == "missing_bars":
            ev_df = ev_df[ev_df["status"] == "missing_bars"]

    events_total_matched = int(len(ev_df))
    if not ev_df.empty:
        ev_df = ev_df.sort_values(by=["ep_date", "symbol"], ascending=[False, True]).head(max(1, int(max_events)))
        events = ev_df.to_dict(orient="records")
    else:
        events = []

    latest_data_date = spy_dates[-1].strftime("%Y-%m-%d") if len(spy_dates) > 0 else (
        str(base_df["ep_date"].max()) if not base_df.empty else ""
    )

    short_lbl = rule_meta["short_label"]
    if rule_id_clean == "d5_atr_ext":
        short_lbl = f"D+5 ≥ {atr_mult_clean:g}×ATR / Low Held"
    elif rule_id_clean == "d10_atr_ext":
        short_lbl = f"D+10 ≥ {atr_mult_clean:g}×ATR / Low Held"

    payload = {
        "setup": "ep",
        "rule": {
            "id": rule_meta["id"],
            "name": rule_meta["name"],
            "short_label": short_lbl,
            "description": rule_meta["description"],
            "min_forward_bars": rule_meta["min_forward_bars"],
            "horizon_bars": rule_meta.get("horizon_bars", rule_meta["min_forward_bars"]),
            "mode": rule_meta.get("mode", "legacy"),
            "has_atr_mult": bool(rule_meta.get("has_atr_mult", False)),
            "outcomes": rule_meta.get("outcomes", []),
        },
        "atr_mult": atr_mult_clean,
        "scope": scope_clean,
        "survivorship_warning": scope_clean == "watchlist",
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
        "events_total_matched": events_total_matched,
        "events": events,
        "compute_ms": round((time.time() - t0) * 1000.0, 1),
    }
    return _sanitize_for_json(payload)


def _classify_group_health(
    d1_ft: float,
    d5_15atr: float,
    low_held: float,
    avg_ret: float,
    eligible_n: int = 10,
    hist_d5_15_p50: float = 32.4,
) -> Tuple[str, float]:
    """Scores and classifies a sector/theme against historical benchmarks with thin-sample shrinkage."""
    if d5_15atr >= (hist_d5_15_p50 + 8.0) and low_held >= 70.0 and avg_ret >= 1.0:
        status = "Strong"
    elif low_held >= 75.0 and avg_ret >= 1.0:
        status = "Grinding"
    elif d1_ft >= 40.0 and (low_held < 65.0 or (d5_15atr < (hist_d5_15_p50 - 8.0) and avg_ret < 0.5)):
        status = "Pop & Fade"
    elif low_held < 60.0 and avg_ret < 0.0:
        status = "Failing"
    elif avg_ret < -0.5 and d5_15atr < (hist_d5_15_p50 - 5.0):
        status = "Weak"
    else:
        status = "Mediocre"

    raw_score = 50.0 + 0.9 * (d5_15atr - hist_d5_15_p50) + 0.7 * (low_held - 75.0) + 2.2 * avg_ret + 0.15 * (d1_ft - 46.0)
    shrink = min(1.0, float(eligible_n) / 6.0)
    score = 50.0 + shrink * (raw_score - 50.0)
    return status, score


def _summarize_group_health(
    df_all: pd.DataFrame,
    group_col: str,
    as_of_ts: pd.Timestamp,
    lookback_days: int,
    min_n: int,
    hist_d5_15_p50: float = 32.4,
    min_tradeable_n: int = 6,
    exclude_vals: Tuple[str, ...] = ("Unknown", "Other / Unknown"),
) -> List[Dict[str, Any]]:
    if df_all.empty or group_col not in df_all.columns:
        return []

    cutoff_ts = as_of_ts - pd.Timedelta(days=lookback_days)
    d5_proj = _project_rule_view(df_all, "d5_atr_ext", 1.5)
    d5_end = pd.to_datetime(d5_proj["d5_end_date"], errors="coerce")
    d2_end = pd.to_datetime(d5_proj["d2_date"], errors="coerce")
    ep_dt = pd.to_datetime(d5_proj["ep_date"], errors="coerce")

    settled_d5 = d5_proj[(d5_proj["has_enough_info"] == True) & (d5_end >= cutoff_ts) & (d5_end <= as_of_ts)]  # noqa: E712
    settled_d1 = df_all[(df_all["has_enough_info"] == True) & (d2_end >= cutoff_ts) & (d2_end <= as_of_ts)]  # noqa: E712
    pending_d5 = d5_proj[(d5_proj["status"] == "pending") & (ep_dt >= as_of_ts - pd.Timedelta(days=14))]

    rows: List[Dict[str, Any]] = []
    for cat, g5 in settled_d5.groupby(group_col):
        name = str(cat or "").strip()
        if not name or name in exclude_vals:
            continue
        n5 = int(len(g5))
        if n5 < min_n:
            continue

        low_held_s = g5["horizon_low_held"] == True  # noqa: E712
        d5_15atr = round(float((g5["passed"] == True).mean() * 100.0), 1)  # noqa: E712
        ext_s = pd.to_numeric(g5["horizon_max_ext_atr"], errors="coerce")
        d5_2atr = round(float((low_held_s & (ext_s >= 2.0 - 1e-9)).mean() * 100.0), 1)
        low_held = round(float(low_held_s.mean() * 100.0), 1)
        ret_s = pd.to_numeric(g5["horizon_ret_pct"], errors="coerce").dropna()
        avg_ret = round(float(ret_s.mean()), 2) if not ret_s.empty else 0.0

        g1 = settled_d1[settled_d1[group_col] == cat]
        n1 = int(len(g1))
        d1_ft = round(float((g1["passed"] == True).mean() * 100.0), 1) if n1 > 0 else 0.0  # noqa: E712
        pend_n = int((pending_d5[group_col] == cat).sum())

        status, score = _classify_group_health(
            d1_ft=d1_ft,
            d5_15atr=d5_15atr,
            low_held=low_held,
            avg_ret=avg_ret,
            eligible_n=n5,
            hist_d5_15_p50=hist_d5_15_p50,
        )
        is_thin = bool(n5 < min_tradeable_n)
        conf = "High" if n5 >= 10 else ("Medium" if n5 >= min_tradeable_n else "Thin")
        rows.append({
            "name": name,
            "kind": "sector" if group_col == "spdr_sector" else "theme",
            "status": status,
            "health_score": round(score, 1),
            "eligible_d5": n5,
            "pending_d5": pend_n,
            "is_thin_sample": is_thin,
            "sample_confidence": conf,
            "d1_ft_pct": d1_ft,
            "d5_15atr_pct": d5_15atr,
            "d5_2atr_pct": d5_2atr,
            "vs_hist_median_pp": round(d5_15atr - hist_d5_15_p50, 1),
            "low_held_pct": low_held,
            "avg_d5_ret_pct": avg_ret,
        })

    rows.sort(key=lambda r: (r["is_thin_sample"], -r["health_score"], -r["eligible_d5"]))
    return rows


def _pct_rank(arr: Optional[np.ndarray], val: Optional[float]) -> Optional[float]:
    if arr is None or len(arr) == 0 or val is None or not math.isfinite(float(val)):
        return None
    return round(float(np.mean(arr <= float(val)) * 100.0), 1)


def _metric_quantiles(arr: Optional[np.ndarray]) -> Dict[str, Optional[float]]:
    if arr is None or len(arr) == 0:
        return {"p10": None, "p25": None, "p50": None, "p75": None, "p90": None}
    qs = np.nanpercentile(arr, [10.0, 25.0, 50.0, 75.0, 90.0])
    return {
        "p10": round(float(qs[0]), 1),
        "p25": round(float(qs[1]), 1),
        "p50": round(float(qs[2]), 1),
        "p75": round(float(qs[3]), 1),
        "p90": round(float(qs[4]), 1),
    }


def _compute_historical_regime_baselines(
    cohort: pd.DataFrame,
    as_of_ts: pd.Timestamp,
    cache_key: Tuple[str, float],
) -> Dict[str, Any]:
    """Computes settled 10-year rolling distributions and YTD gauge trajectory in O(N) via cumsums."""
    with _FT_LOCK:
        cached = _STATE_BASELINES_CACHE.get(cache_key)
    if cached is not None:
        return cached

    empty_res: Dict[str, Any] = {
        "snapshot_count": 0,
        "arrays": {},
        "quantiles": {},
        "ytd_peak_score": None,
        "ytd_peak_date": "",
        "ytd_peak_d5_month": "",
        "ytd_peak_d5_pct": None,
        "gauge_4w_ago": None,
    }
    if cohort.empty or len(cohort) < 30:
        return empty_res

    ep_dt = pd.to_datetime(cohort["ep_date"], errors="coerce")
    modern = cohort[ep_dt >= pd.Timestamp("2016-01-01")].copy()
    if len(modern) < 60:
        modern = cohort.copy()
        modern_ep = pd.to_datetime(modern["ep_date"], errors="coerce")
    else:
        modern_ep = ep_dt[ep_dt >= pd.Timestamp("2016-01-01")]

    # Pre-sort settled D+1, D+5, D+10 arrays for cumulative range queries
    d1_mask = (modern["has_enough_info"] == True) & pd.to_datetime(modern["d2_date"], errors="coerce").notna()  # noqa: E712
    d1_sub = modern[d1_mask].copy()
    d1_dt = pd.to_datetime(d1_sub["d2_date"]).to_numpy(dtype="datetime64[ns]")
    ord1 = np.argsort(d1_dt)
    d1_dt = d1_dt[ord1]
    d1_p = (d1_sub["passed"] == True).to_numpy(dtype=np.float64)[ord1]  # noqa: E712
    d1_cs = np.concatenate(([0.0], np.cumsum(d1_p)))

    d5_mask = (modern["d5_has_enough_info"] == True) & pd.to_datetime(modern["d5_end_date"], errors="coerce").notna()  # noqa: E712
    d5_sub = modern[d5_mask].copy()
    d5_dt = pd.to_datetime(d5_sub["d5_end_date"]).to_numpy(dtype="datetime64[ns]")
    ord5 = np.argsort(d5_dt)
    d5_dt = d5_dt[ord5]
    d5_lh = (d5_sub["d5_low_held"] == True).to_numpy(dtype=bool)[ord5]  # noqa: E712
    d5_ext = pd.to_numeric(d5_sub["d5_max_ext_atr"], errors="coerce").fillna(-999.0).to_numpy(dtype=np.float64)[ord5]
    d5_ret = pd.to_numeric(d5_sub["d5_close_vs_d1_close_pct"], errors="coerce").to_numpy(dtype=np.float64)[ord5]
    d5_ret_v = np.isfinite(d5_ret)
    d5_15_cs = np.concatenate(([0.0], np.cumsum((d5_lh & (d5_ext >= 1.5 - 1e-9)).astype(np.float64))))
    d5_20_cs = np.concatenate(([0.0], np.cumsum((d5_lh & (d5_ext >= 2.0 - 1e-9)).astype(np.float64))))
    d5_lh_cs = np.concatenate(([0.0], np.cumsum(d5_lh.astype(np.float64))))
    d5_ret_cs = np.concatenate(([0.0], np.cumsum(np.where(d5_ret_v, d5_ret, 0.0))))
    d5_ret_cnt_cs = np.concatenate(([0], np.cumsum(d5_ret_v.astype(np.int64))))

    d10_mask = (modern["d10_has_enough_info"] == True) & pd.to_datetime(modern["d10_end_date"], errors="coerce").notna()  # noqa: E712
    d10_sub = modern[d10_mask].copy()
    d10_dt = pd.to_datetime(d10_sub["d10_end_date"]).to_numpy(dtype="datetime64[ns]")
    ord10 = np.argsort(d10_dt)
    d10_dt = d10_dt[ord10]
    d10_lh = (d10_sub["d10_low_held"] == True).to_numpy(dtype=bool)[ord10]  # noqa: E712
    d10_ext = pd.to_numeric(d10_sub["d10_max_ext_atr"], errors="coerce").fillna(-999.0).to_numpy(dtype=np.float64)[ord10]
    d10_ret = pd.to_numeric(d10_sub["d10_close_vs_d1_close_pct"], errors="coerce").to_numpy(dtype=np.float64)[ord10]
    d10_ret_v = np.isfinite(d10_ret)
    d10_20_cs = np.concatenate(([0.0], np.cumsum((d10_lh & (d10_ext >= 2.0 - 1e-9)).astype(np.float64))))
    d10_30_cs = np.concatenate(([0.0], np.cumsum((d10_lh & (d10_ext >= 3.0 - 1e-9)).astype(np.float64))))
    d10_50_cs = np.concatenate(([0.0], np.cumsum((d10_lh & (d10_ext >= 5.0 - 1e-9)).astype(np.float64))))
    d10_lh_cs = np.concatenate(([0.0], np.cumsum(d10_lh.astype(np.float64))))
    d10_ret_cs = np.concatenate(([0.0], np.cumsum(np.where(d10_ret_v, d10_ret, 0.0))))
    d10_ret_cnt_cs = np.concatenate(([0], np.cumsum(d10_ret_v.astype(np.int64))))

    min_ep = modern_ep.min()
    if pd.isna(min_ep):
        return empty_res
    start_eval = max(pd.Timestamp("2016-06-01"), min_ep + pd.Timedelta(days=30))
    if start_eval > as_of_ts:
        start_eval = as_of_ts
    eval_dates = list(pd.date_range(start_eval, as_of_ts, freq="5B"))
    if as_of_ts not in eval_dates:
        eval_dates.append(as_of_ts)

    d14_ns = np.timedelta64(14, "D")
    d25_ns = np.timedelta64(25, "D")
    d30_ns = np.timedelta64(30, "D")

    snap_dates: List[pd.Timestamp] = []
    cols_vals: Dict[str, List[float]] = {
        "d1": [], "d5_15": [], "d5_20": [], "d5_lh": [], "d5_ret": [],
        "d10_20": [], "d10_30": [], "d10_50": [], "d10_lh": [], "d10_ret": [],
    }
    for dt_t in eval_dates:
        hi_ns = np.datetime64(dt_t)
        lo1 = int(np.searchsorted(d1_dt, hi_ns - d14_ns, side="left"))
        hi1 = int(np.searchsorted(d1_dt, hi_ns, side="right"))
        lo5 = int(np.searchsorted(d5_dt, hi_ns - d25_ns, side="left"))
        hi5 = int(np.searchsorted(d5_dt, hi_ns, side="right"))
        lo10 = int(np.searchsorted(d10_dt, hi_ns - d30_ns, side="left"))
        hi10 = int(np.searchsorted(d10_dt, hi_ns, side="right"))

        n1, n5, n10 = hi1 - lo1, hi5 - lo5, hi10 - lo10
        if n1 < 8 or n5 < 12 or n10 < 12:
            continue
        rc5 = int(d5_ret_cnt_cs[hi5] - d5_ret_cnt_cs[lo5])
        rc10 = int(d10_ret_cnt_cs[hi10] - d10_ret_cnt_cs[lo10])
        if rc5 == 0 or rc10 == 0:
            continue

        snap_dates.append(dt_t)
        cols_vals["d1"].append(((d1_cs[hi1] - d1_cs[lo1]) / n1) * 100.0)
        cols_vals["d5_15"].append(((d5_15_cs[hi5] - d5_15_cs[lo5]) / n5) * 100.0)
        cols_vals["d5_20"].append(((d5_20_cs[hi5] - d5_20_cs[lo5]) / n5) * 100.0)
        cols_vals["d5_lh"].append(((d5_lh_cs[hi5] - d5_lh_cs[lo5]) / n5) * 100.0)
        cols_vals["d5_ret"].append((d5_ret_cs[hi5] - d5_ret_cs[lo5]) / rc5)
        cols_vals["d10_20"].append(((d10_20_cs[hi10] - d10_20_cs[lo10]) / n10) * 100.0)
        cols_vals["d10_30"].append(((d10_30_cs[hi10] - d10_30_cs[lo10]) / n10) * 100.0)
        cols_vals["d10_50"].append(((d10_50_cs[hi10] - d10_50_cs[lo10]) / n10) * 100.0)
        cols_vals["d10_lh"].append(((d10_lh_cs[hi10] - d10_lh_cs[lo10]) / n10) * 100.0)
        cols_vals["d10_ret"].append((d10_ret_cs[hi10] - d10_ret_cs[lo10]) / rc10)

    if len(snap_dates) < 10:
        return empty_res

    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in cols_vals.items()}
    quantiles = {k: _metric_quantiles(arr) for k, arr in arrays.items()}

    def _vec_pct(arr: np.ndarray) -> np.ndarray:
        # Rank percentage against all settled snapshots up to as_of_ts
        s = np.sort(arr)
        idx = np.searchsorted(s, arr, side="right")
        return (idx / float(len(s))) * 100.0

    g_series = (
        0.20 * _vec_pct(arrays["d1"])
        + 0.25 * _vec_pct(arrays["d5_15"])
        + 0.25 * _vec_pct(arrays["d5_lh"])
        + 0.15 * _vec_pct(arrays["d10_lh"])
        + 0.10 * _vec_pct(arrays["d10_20"])
        + 0.05 * _vec_pct(arrays["d10_ret"])
    )

    ytd_year = as_of_ts.year
    ytd_idx = [i for i, d in enumerate(snap_dates) if d.year == ytd_year]
    ytd_peak_score = None
    ytd_peak_date = ""
    if ytd_idx:
        best_i = max(ytd_idx, key=lambda i: g_series[i])
        ytd_peak_score = round(float(g_series[best_i]), 1)
        ytd_peak_date = snap_dates[best_i].strftime("%Y-%m-%d")

    cutoff_4w = as_of_ts - pd.Timedelta(days=28)
    prior_idx = [i for i, d in enumerate(snap_dates) if d <= cutoff_4w]
    gauge_4w_ago = round(float(g_series[prior_idx[-1]]), 1) if prior_idx else None

    # YTD monthly peak on D+5 1.5xATR (months with >= 10 settled events)
    d5_ytd = d5_sub[pd.to_datetime(d5_sub["ep_date"], errors="coerce").dt.year == ytd_year].copy()
    ytd_peak_d5_month = ""
    ytd_peak_d5_pct = None
    if not d5_ytd.empty:
        d5_ytd["p15"] = (d5_ytd["d5_low_held"] == True) & (pd.to_numeric(d5_ytd["d5_max_ext_atr"], errors="coerce") >= 1.5 - 1e-9)  # noqa: E712
        m_grp = d5_ytd.groupby("month")["p15"].agg(["count", "mean"])
        m_grp = m_grp[m_grp["count"] >= 10]
        if not m_grp.empty:
            top_m = str(m_grp["mean"].idxmax())
            ytd_peak_d5_month = top_m
            ytd_peak_d5_pct = round(float(m_grp.loc[top_m, "mean"] * 100.0), 1)

    result = {
        "snapshot_count": len(snap_dates),
        "arrays": arrays,
        "quantiles": quantiles,
        "ytd_peak_score": ytd_peak_score,
        "ytd_peak_date": ytd_peak_date,
        "ytd_peak_d5_month": ytd_peak_d5_month,
        "ytd_peak_d5_pct": ytd_peak_d5_pct,
        "gauge_4w_ago": gauge_4w_ago,
    }
    with _FT_LOCK:
        if len(_STATE_BASELINES_CACHE) >= 32:
            _STATE_BASELINES_CACHE.clear()
        _STATE_BASELINES_CACHE[cache_key] = result
    return result


def _summarize_ep_groups_for_briefing(
    active_df: pd.DataFrame,
    group_mode: str = "all_groups",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Builds Working, Watch (2-stock emerging pocket), and Broken EP theme lists with unique_stocks >= 2 guard."""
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
                "worked": row.get("real_ep_outcome") == "pass",
                "broke": row.get("real_ep_outcome") == "violated_low",
                "ret": row.get("real_ret_pct"),
                "r": row.get("real_r"),
                "mfe": row.get("real_mfe_pct"),
            })
    else:
        has_all = "all_groups" in active_df.columns
        for _, row in active_df.iterrows():
            raw_gs = str(row.get("all_groups") if has_all else (row.get("eff_group") or ""))
            for name in [g.strip() for g in raw_gs.split("|") if g.strip()]:
                if name in ("Unknown", "General", "Other / Unknown"):
                    continue
                buckets.setdefault(name, []).append({
                    "sym": row["symbol"],
                    "worked": row.get("real_ep_outcome") == "pass",
                    "broke": row.get("real_ep_outcome") == "violated_low",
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

        if n_ep >= 3 and higher_pct >= 55.0 and avg_r >= 0.35 and broke_pct <= 35.0:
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


def compute_live_state_briefing(
    min_close_pos: float = 0.0,
    force_reload: bool = False,
) -> Dict[str, Any]:
    """Computes unbiased Two-Layer EP Landscape Gauge (`BROAD TAILWIND` .. `BROAD HEADWIND`)."""
    t0 = time.time()
    cpos_raw = _safe_float(min_close_pos, 0.0)
    cpos = 0.0 if cpos_raw is None else float(cpos_raw)
    base_df = get_ep_events_df(force_reload=force_reload)
    sig_str = json.dumps(_EP_EVENTS_SIG or {}, sort_keys=True)
    brief_key = (sig_str, round(cpos, 4))
    if not force_reload:
        with _FT_LOCK:
            cached_brief = _STATE_BRIEFING_CACHE.get(brief_key)
        if cached_brief is not None:
            return dict(cached_brief)

    spy_dates = _get_spy_trading_dates()

    if base_df.empty:
        return _sanitize_for_json({
            "setup": "ep",
            "as_of_date": "",
            "lookback_days": 35,
            "min_close_pos": cpos,
            "theme_basis": "",
            "verdict": "SELECTIVE",
            "color": "amber",
            "headline": "No EP data loaded.",
            "broad_stats": {},
            "leader_stats": {},
            "gauge": {"score": None, "fast_score": None, "swing_score": None, "tier": "SELECTIVE / CHOP", "trend_4w": "Stable", "delta_4w": None, "ytd_peak_score": None, "ytd_peak_date": ""},
            "action_guidance": {"sizing": "Wait for Data", "take_rules": [], "avoid_rules": []},
            "by_type": {},
            "lifecycle_insights": {},
            "horizons": {},
            "leading_groups": [],
            "weak_groups": [],
            "leading_sectors": [],
            "weak_sectors": [],
            "leading_themes": [],
            "weak_themes": [],
            "watch_thin_groups": [],
            "takeaways": [],
        })

    as_of_ts = spy_dates[-1] if len(spy_dates) > 0 else pd.to_datetime(base_df["ep_date"]).max()
    as_of_str = as_of_ts.strftime("%Y-%m-%d")

    elig_pool = base_df[base_df["is_8796_eligible"] == True].copy()  # noqa: E712
    cohort = elig_pool[elig_pool["close_pos"] >= cpos].copy() if cpos > 0 else elig_pool.copy()

    # Keep lightweight 10Y percentile horizon telemetry for callers inspecting `horizons`
    baselines = _compute_historical_regime_baselines(cohort, as_of_ts, (as_of_str, round(cpos, 4)))
    if baselines["snapshot_count"] == 0 and cpos > 0:
        baselines = _compute_historical_regime_baselines(elig_pool, as_of_ts, (as_of_str, 0.0))
    arrs = baselines["arrays"]
    quants = baselines["quantiles"]

    d2_end = pd.to_datetime(cohort["d2_date"], errors="coerce")
    d1_cur = cohort[(cohort["has_enough_info"] == True) & (d2_end >= as_of_ts - pd.Timedelta(days=14)) & (d2_end <= as_of_ts)]  # noqa: E712
    d1_prev = cohort[(cohort["has_enough_info"] == True) & (d2_end >= as_of_ts - pd.Timedelta(days=28)) & (d2_end < as_of_ts - pd.Timedelta(days=14))]  # noqa: E712
    d1_pend = int((cohort["status"] == "pending").sum())
    d1_ft = round(float((d1_cur["passed"] == True).mean() * 100.0), 1) if not d1_cur.empty else None  # noqa: E712
    d1_prev_ft = round(float((d1_prev["passed"] == True).mean() * 100.0), 1) if not d1_prev.empty else None  # noqa: E712
    d1_delta = round(d1_ft - d1_prev_ft, 1) if (d1_ft is not None and d1_prev_ft is not None) else None
    d1_pctile = _pct_rank(arrs.get("d1"), d1_ft)

    d5_15 = _project_rule_view(cohort, "d5_atr_ext", 1.5)
    d5_end = pd.to_datetime(d5_15["d5_end_date"], errors="coerce")
    d5_cur = d5_15[(d5_15["has_enough_info"] == True) & (d5_end >= as_of_ts - pd.Timedelta(days=25)) & (d5_end <= as_of_ts)]  # noqa: E712
    d5_prev = d5_15[(d5_15["has_enough_info"] == True) & (d5_end >= as_of_ts - pd.Timedelta(days=50)) & (d5_end < as_of_ts - pd.Timedelta(days=25))]  # noqa: E712
    d5_pend = int((d5_15["status"] == "pending").sum())
    d5_ft = round(float((d5_cur["passed"] == True).mean() * 100.0), 1) if not d5_cur.empty else None  # noqa: E712
    d5_2atr_ft = (
        round(float(((d5_cur["horizon_low_held"] == True) & (pd.to_numeric(d5_cur["horizon_max_ext_atr"], errors="coerce") >= 2.0 - 1e-9)).mean() * 100.0), 1)  # noqa: E712
        if not d5_cur.empty else None
    )
    d5_prev_ft = round(float((d5_prev["passed"] == True).mean() * 100.0), 1) if not d5_prev.empty else None  # noqa: E712
    d5_delta = round(d5_ft - d5_prev_ft, 1) if (d5_ft is not None and d5_prev_ft is not None) else None
    d5_lh = round(float((d5_cur["horizon_low_held"] == True).mean() * 100.0), 1) if not d5_cur.empty else None  # noqa: E712
    d5_ret_s = pd.to_numeric(d5_cur["horizon_ret_pct"], errors="coerce").dropna() if not d5_cur.empty else pd.Series(dtype=float)
    d5_ret = round(float(d5_ret_s.mean()), 2) if not d5_ret_s.empty else None
    d5_15_pctile = _pct_rank(arrs.get("d5_15"), d5_ft)
    d5_lh_pctile = _pct_rank(arrs.get("d5_lh"), d5_lh)

    d10_2 = _project_rule_view(cohort, "d10_atr_ext", 2.0)
    d10_end = pd.to_datetime(d10_2["d10_end_date"], errors="coerce")
    d10_cur = d10_2[(d10_2["has_enough_info"] == True) & (d10_end >= as_of_ts - pd.Timedelta(days=30)) & (d10_end <= as_of_ts)]  # noqa: E712
    d10_pend = int((d10_2["status"] == "pending").sum())
    d10_lh_cur = (d10_cur["horizon_low_held"] == True) if not d10_cur.empty else pd.Series(dtype=bool)  # noqa: E712
    d10_ext_cur = pd.to_numeric(d10_cur["horizon_max_ext_atr"], errors="coerce") if not d10_cur.empty else pd.Series(dtype=float)
    d10_2_ft = round(float((d10_cur["passed"] == True).mean() * 100.0), 1) if not d10_cur.empty else None  # noqa: E712
    d10_3_ft = round(float((d10_lh_cur & (d10_ext_cur >= 3.0 - 1e-9)).mean() * 100.0), 1) if not d10_cur.empty else None
    d10_5_ft = round(float((d10_lh_cur & (d10_ext_cur >= 5.0 - 1e-9)).mean() * 100.0), 1) if not d10_cur.empty else None
    d10_lh = round(float(d10_lh_cur.mean() * 100.0), 1) if not d10_cur.empty else None
    d10_ret_s = pd.to_numeric(d10_cur["horizon_ret_pct"], errors="coerce").dropna() if not d10_cur.empty else pd.Series(dtype=float)
    d10_ret = round(float(d10_ret_s.mean()), 2) if not d10_ret_s.empty else None
    d10_2_pctile = _pct_rank(arrs.get("d10_20"), d10_2_ft)
    d10_lh_pctile = _pct_rank(arrs.get("d10_lh"), d10_lh)
    d10_ret_pctile = _pct_rank(arrs.get("d10_ret"), d10_ret)

    # Unbiased Two-Layer EP Reality Engine
    ep_dt = pd.to_datetime(cohort["ep_date"], errors="coerce")
    active35 = cohort[
        (cohort["real_settled_2d"] == True)  # noqa: E712
        & (ep_dt >= as_of_ts - pd.Timedelta(days=35))
        & (ep_dt <= as_of_ts)
    ].copy()
    lb_used = 35
    if len(active35) < 15:
        active35 = cohort[
            (cohort["real_settled_2d"] == True)  # noqa: E712
            & (ep_dt >= as_of_ts - pd.Timedelta(days=45))
            & (ep_dt <= as_of_ts)
        ].copy()
        lb_used = 45

    def _agg_ep(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {"n": 0, "stocks": 0, "worked_pct": None, "broke_pct": None, "higher_pct": None, "avg_ret_pct": None, "avg_mfe_pct": None, "avg_r": None}
        rets = pd.to_numeric(sub["real_ret_pct"], errors="coerce").dropna()
        mfes = pd.to_numeric(sub["real_mfe_pct"], errors="coerce").dropna()
        rs = pd.to_numeric(sub["real_r"], errors="coerce").dropna()
        pos_intact = ((sub["real_ep_outcome"].isin(["pass", "held_short"])) & (pd.to_numeric(sub["real_ret_pct"], errors="coerce") > 0)).mean() * 100.0
        return {
            "n": int(len(sub)),
            "stocks": int(sub["symbol"].nunique()),
            "worked_pct": round(float(pos_intact), 1),
            "broke_pct": round(float((sub["real_ep_outcome"] == "violated_low").mean() * 100.0), 1),
            "higher_pct": round(float((rets > 0).mean() * 100.0), 1) if not rets.empty else None,
            "avg_ret_pct": round(float(rets.mean()), 2) if not rets.empty else None,
            "avg_mfe_pct": round(float(mfes.mean()), 2) if not mfes.empty else None,
            "avg_r": round(float(rs.mean()), 2) if not rs.empty else None,
        }

    broad_stats = _agg_ep(active35)
    r35 = float(broad_stats["avg_r"] or 0.0)
    pos_intact_pct = float(broad_stats["worked_pct"] if broad_stats["worked_pct"] is not None else 50.0)

    active35_dt = pd.to_datetime(active35["ep_date"], errors="coerce") if not active35.empty else pd.Series(dtype="datetime64[ns]")
    rec14 = active35[active35_dt >= as_of_ts - pd.Timedelta(days=14)] if not active35.empty else pd.DataFrame()
    r14 = float(pd.to_numeric(rec14["real_r"], errors="coerce").dropna().mean()) if len(rec14) >= 5 else r35

    s15 = active35[active35["fwd_bars"] >= 15] if not active35.empty else pd.DataFrame()
    if len(s15) >= 8:
        settled_15a_pct = float(((s15["hit_15atr"] <= 15) & (s15["hit_15atr"] < s15["brk_real_ep"])).mean() * 100.0)
    else:
        s10 = active35[active35["fwd_bars"] >= 10] if not active35.empty else pd.DataFrame()
        if len(s10) >= 8:
            settled_15a_pct = float(((s10["hit_15atr"] <= 10) & (s10["hit_15atr"] < s10["brk_real_ep"])).mean() * 100.0)
        else:
            settled_15a_pct = 45.0

    sc_r14 = max(0.0, min(100.0, (r14 + 1.0) / 2.0 * 100.0))
    sc_r35 = max(0.0, min(100.0, (r35 + 1.0) / 2.0 * 100.0))
    sc_pos = max(0.0, min(100.0, (pos_intact_pct - 25.0) / 50.0 * 100.0))
    sc_set = max(0.0, min(100.0, (settled_15a_pct - 25.0) / 45.0 * 100.0))
    gauge_score = round(0.35 * sc_r14 + 0.30 * sc_r35 + 0.20 * sc_pos + 0.15 * sc_set, 1)
    fast_score = round(0.55 * sc_r14 + 0.45 * sc_pos, 1)
    swing_score = round(0.55 * sc_r35 + 0.45 * sc_set, 1)

    leading_groups, watch_thin_groups, weak_groups = _summarize_ep_groups_for_briefing(active35, group_mode="all_groups")
    leading_sectors, _, weak_sectors = _summarize_ep_groups_for_briefing(active35, group_mode="spdr_sector")

    work_names = {r["name"] for r in leading_groups}
    has_all_col = "all_groups" in active35.columns

    def _in_names(sub: pd.DataFrame, names: set) -> pd.Series:
        if sub.empty or not names:
            return pd.Series(False, index=sub.index)
        if has_all_col:
            return sub["all_groups"].astype(str).map(lambda x: any(g.strip() in names for g in x.split("|")))
        return sub["eff_group"].isin(names)

    leader_sub = active35[_in_names(active35, work_names)] if work_names else pd.DataFrame()
    leader_stats = _agg_ep(leader_sub)
    leader_stats["theme_count"] = int(len(leading_groups))

    wk_cnt = len(leading_groups)
    ldr_r = float(leader_stats["avg_r"] or 0.0)
    if gauge_score >= 62.0 and r35 >= 0.35 and pos_intact_pct >= 50.0 and wk_cnt >= 3:
        landscape_tier, verdict, color = "BROAD TAILWIND", "FAVORABLE", "green"
        sizing = "Full Size (75–100% normal risk — press A+ EPs cleanly)"
    elif gauge_score >= 52.0 and r35 >= 0.15 and pos_intact_pct >= 48.0 and wk_cnt >= 3:
        landscape_tier, verdict, color = "CONSTRUCTIVE", "FAVORABLE", "green"
        sizing = "Normal Size (65–90% risk — favor Working Themes & Strong Closes ≥ 0.65)"
    elif wk_cnt >= 2 and ldr_r >= 0.50 and gauge_score >= 35.0:
        landscape_tier, verdict, color = "ROTATION / LEADERS", "SELECTIVE", "cyan"
        sizing = "Selective (50–75% strictly inside Working EP Themes; avoid lagging sectors)"
    elif gauge_score >= 40.0:
        landscape_tier, verdict, color = "SELECTIVE / CHOP", "SELECTIVE", "amber"
        sizing = "Small Size (25–50% — demand Strong Close ≥ 0.65 and RS ≥ 80 leaders)"
    else:
        landscape_tier, verdict, color = "BROAD HEADWIND", "AVOID", "red"
        sizing = "Stand Aside / Pilot Size Only (0–25% — EPs are failing broadly)"

    # By EP Subtype breakdown
    by_type: Dict[str, Dict[str, Any]] = {}
    for s_key in ("classic", "ep9m", "bigmove", "dre"):
        g_s = active35[active35["subtype"] == s_key] if not active35.empty else pd.DataFrame()
        ts = _agg_ep(g_s)
        by_type[s_key] = {
            "label": SUBTYPE_LABELS[s_key],
            "n": ts["n"],
            "stocks": ts["stocks"],
            "worked_pct": ts["worked_pct"],
            "higher_pct": ts["higher_pct"],
            "broke_pct": ts["broke_pct"],
            "avg_ret_pct": ts["avg_ret_pct"],
            "avg_mfe_pct": ts["avg_mfe_pct"],
            "avg_r": ts["avg_r"],
        }

    # EP Style Insights (35d or 60d fallback)
    style_pool = active35 if len(active35) >= 25 else cohort[
        (cohort["real_settled_2d"] == True) & (ep_dt >= as_of_ts - pd.Timedelta(days=60)) & (ep_dt <= as_of_ts)  # noqa: E712
    ]

    def _ep_style_slice(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {}
        cp_s = pd.to_numeric(sub["close_pos"], errors="coerce").fillna(0.5)
        s2_s = sub["stage2"].fillna(False).astype(bool)
        specs = [
            ("Strong / Elite Close (≥0.65)", cp_s >= 0.65),
            ("Mid / Weak Close (<0.65)", cp_s < 0.65),
            ("Stage 2 Uptrend", s2_s),
            ("Non-Stage 2 / Neglected", ~s2_s),
        ]
        out_s: Dict[str, Any] = {}
        for lbl, mask in specs:
            st_s = _agg_ep(sub[mask])
            if st_s["n"] >= 4:
                out_s[lbl] = st_s
        return out_s

    mkt_life = _ep_style_slice(style_pool)
    work_life = _ep_style_slice(style_pool[_in_names(style_pool, work_names)] if work_names else pd.DataFrame())
    style_src = work_life or mkt_life
    st_cp = style_src.get("Strong / Elite Close (≥0.65)")
    wk_cp = style_src.get("Mid / Weak Close (<0.65)")
    if st_cp and wk_cp:
        style_verdict = (
            f"Close ≥ 0.65: {st_cp['worked_pct']:.0f}% intact+pos ({st_cp['avg_r']:+.2f}R, {st_cp['avg_ret_pct']:+.1f}%) "
            f"vs < 0.65: {wk_cp['worked_pct']:.0f}% ({wk_cp['avg_r']:+.2f}R, {wk_cp['avg_ret_pct']:+.1f}%)"
        )
    elif style_src:
        best_s = max(style_src.items(), key=lambda kv: (kv[1]["avg_r"] or -9.0))
        style_verdict = f"{best_s[0]} leads at {best_s[1]['worked_pct']:.0f}% intact ({best_s[1]['avg_r']:+.2f}R, n={best_s[1]['n']})"
    else:
        style_verdict = "Insufficient recent EP style sample"

    work_txt = ", ".join(f"{r['name']} ({r['avg_r']:+.1f}R, {r['stocks']} stks)" for r in leading_groups[:4])
    weak_txt = ", ".join(f"{r['name']} ({r['avg_r']:+.1f}R, {r['broke_pct']:.0f}% broke)" for r in weak_groups[:4])
    l_pos_s = f"{leader_stats['worked_pct']:.0f}%" if leader_stats.get("worked_pct") is not None else "—"
    l_r_s = f"{leader_stats['avg_r']:+.2f}R" if leader_stats.get("avg_r") is not None else "—"

    if landscape_tier == "BROAD TAILWIND":
        headline = f"Broad EP tailwind ({pos_intact_pct:.0f}% intact+pos, {r35:+.2f}R over {lb_used}d) — {wk_cnt} Working Themes; press A+ EPs cleanly."
    elif landscape_tier == "CONSTRUCTIVE":
        headline = f"Constructive EP tape (14d {r14:+.2f}R / 35d {r35:+.2f}R, {pos_intact_pct:.0f}% intact+pos) — {wk_cnt} Working Themes ({l_pos_s} intact, {l_r_s})."
    elif landscape_tier == "ROTATION / LEADERS":
        headline = f"Rotation EP market: broad EPs mixed ({r35:+.2f}R), but {wk_cnt} Working Themes average {l_r_s} ({l_pos_s} intact+pos) — focus strictly in leaders."
    elif landscape_tier == "SELECTIVE / CHOP":
        headline = f"Selective / choppy EP tape ({pos_intact_pct:.0f}% intact+pos, {r35:+.2f}R) — stick to Strong-close EPs in top RS leaders."
    else:
        headline = f"Broad EP headwind ({pos_intact_pct:.0f}% intact+pos, {r35:+.2f}R, 14d {r14:+.2f}R) — EPs are failing follow-through; protect capital."

    take_rules = [
        f"Trade EPs in Working Themes: {work_txt}." if work_txt else "No 3+ EP Working Themes right now — monitor 2-stock emerging pockets.",
        "Anchor risk to Real EP Stop (2 closes < D1 Low or < min(D1 Low - 0.25×ATR, D1 Close - 1.5×ATR)); avoid chasing weak-close (<0.65) gaps.",
    ]
    avoid_rules = [
        f"Avoid Weak / Broken themes: {weak_txt}." if weak_txt else "Avoid sluggish / below-SMA themes lacking sponsorship.",
        style_verdict,
    ]

    theme_basis = f"8796-Eligible EPs · Real 2c<D1L/Base Stop ({lb_used}d)"
    if cpos > 0:
        theme_basis += f" · CPos ≥ {cpos:.2f}"

    ytd_peak_sc = baselines.get("ytd_peak_score")
    ytd_peak_dt = baselines.get("ytd_peak_date") or ""
    g4w = baselines.get("gauge_4w_ago")
    delta_4w = round(gauge_score - float(g4w), 1) if g4w is not None else None
    trend_4w = "Improving" if (delta_4w is not None and delta_4w >= 6.0) else ("Cooling" if (delta_4w is not None and delta_4w <= -6.0) else "Stable")

    out_payload = _sanitize_for_json({
        "setup": "ep",
        "as_of_date": as_of_str,
        "lookback_days": lb_used,
        "min_close_pos": cpos,
        "theme_basis": theme_basis,
        "verdict": verdict,
        "color": color,
        "headline": headline,
        "broad_stats": broad_stats,
        "leader_stats": leader_stats,
        "gauge": {
            "score": gauge_score,
            "fast_score": fast_score,
            "swing_score": swing_score,
            "tier": landscape_tier,
            "sizing_posture": sizing,
            "r14": round(r14, 2),
            "r35": round(r35, 2),
            "pos_intact_pct": round(pos_intact_pct, 1),
            "settled_15a_pct": round(settled_15a_pct, 1),
            "trend_4w": trend_4w,
            "delta_4w": delta_4w,
            "ytd_peak_score": ytd_peak_sc,
            "ytd_peak_date": ytd_peak_dt,
            "ytd_peak_d5_month": baselines.get("ytd_peak_d5_month") or "",
            "ytd_peak_d5_pct": baselines.get("ytd_peak_d5_pct"),
            "snapshot_count": baselines["snapshot_count"],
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
        "horizons": {
            "d1_14d": {
                "ft_pct": d1_ft,
                "delta_vs_prior": d1_delta,
                "hist_pctile": d1_pctile,
                "hist_p50": quants.get("d1", {}).get("p50"),
                "hist_p75": quants.get("d1", {}).get("p75"),
                "passed": int((d1_cur["passed"] == True).sum()) if not d1_cur.empty else 0,  # noqa: E712
                "eligible": int(len(d1_cur)),
                "pending": d1_pend,
            },
            "d5_30d": {
                "ft_pct": d5_ft,
                "ft_2atr_pct": d5_2atr_ft,
                "atr_mult_primary": 1.5,
                "delta_vs_prior": d5_delta,
                "hist_pctile": d5_15_pctile,
                "hist_p50": quants.get("d5_15", {}).get("p50"),
                "hist_p75": quants.get("d5_15", {}).get("p75"),
                "low_held_pct": d5_lh,
                "low_held_pctile": d5_lh_pctile,
                "low_held_p50": quants.get("d5_lh", {}).get("p50"),
                "avg_ret_pct": d5_ret,
                "passed": int((d5_cur["passed"] == True).sum()) if not d5_cur.empty else 0,  # noqa: E712
                "eligible": int(len(d5_cur)),
                "pending": d5_pend,
            },
            "d10_45d": {
                "ft_2atr_pct": d10_2_ft,
                "ft_3atr_pct": d10_3_ft,
                "ft_5atr_pct": d10_5_ft,
                "atr_mult_primary": 2.0,
                "hist_pctile": d10_2_pctile,
                "hist_p50": quants.get("d10_20", {}).get("p50"),
                "hist_p75": quants.get("d10_20", {}).get("p75"),
                "low_held_pct": d10_lh,
                "low_held_pctile": d10_lh_pctile,
                "low_held_p50": quants.get("d10_lh", {}).get("p50"),
                "avg_ret_pct": d10_ret,
                "ret_pctile": d10_ret_pctile,
                "eligible": int(len(d10_cur)),
                "pending": d10_pend,
            },
        },
        "leading_groups": leading_groups,
        "weak_groups": weak_groups,
        "leading_sectors": leading_sectors,
        "weak_sectors": weak_sectors,
        "leading_themes": leading_groups,
        "weak_themes": weak_groups,
        "watch_thin_groups": watch_thin_groups,
        "takeaways": [headline, style_verdict],
        "compute_ms": round((time.time() - t0) * 1000.0, 1),
    })
    with _FT_LOCK:
        if len(_STATE_BRIEFING_CACHE) >= 32:
            _STATE_BRIEFING_CACHE.clear()
        _STATE_BRIEFING_CACHE[brief_key] = out_payload
    return dict(out_payload)


def get_ep_ft_filter_context(min_close_pos: float = 0.0) -> Dict[str, Any]:
    """Extracts fast multi-theme lookup sets from the live EP Landscape Gauge."""
    st = compute_live_state_briefing(min_close_pos=min_close_pos)
    gauge = st.get("gauge") or {}
    act = st.get("action_guidance") or {}
    return {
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
        "strong_themes": {str(r["name"]).strip().lower() for r in st.get("leading_groups", []) if r.get("status") == "Strong"},
        "grinding_themes": {str(r["name"]).strip().lower() for r in st.get("leading_groups", []) if r.get("status") == "Grinding"},
        "weak_sectors": {str(r["name"]) for r in st.get("weak_sectors", [])},
        "weak_themes": {str(r["name"]).strip().lower() for r in st.get("weak_groups", [])},
        "thin_sectors": {str(r["name"]) for r in st.get("watch_thin_groups", []) if r.get("kind") == "sector"},
        "thin_themes": {str(r["name"]).strip().lower() for r in st.get("watch_thin_groups", [])},
    }


def classify_ep_item_ft(item: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, str]:
    """Classifies one EP setup against live Follow-Through multi-theme or sector health."""
    sym = str(item.get("symbol") or "").strip().upper()
    sec_raw = str(item.get("sector") or "").strip()
    if not sec_raw or sec_raw.lower() == "unknown":
        sec_raw = str(labels.sector(sym) or "")
    spdr_code = labels.spdr_of(sec_raw) if sec_raw else None
    spdr_sector = SPDR_LABELS.get(spdr_code, "Other / Unknown") if spdr_code else "Other / Unknown"

    if any(k in ctx for k in ("strong_groups", "grinding_groups", "weak_groups", "thin_groups")):
        resolve_all_groups, resolve_eff_group = _get_uc_group_resolvers()
        all_g = resolve_all_groups(sym=sym, fallback_sector=sec_raw, explicit_theme=str(item.get("theme") or ""))
        eff_g = resolve_eff_group({**item, "sector": sec_raw})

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

    theme_raw = str(item.get("theme") or "").strip()
    theme_l = theme_raw.lower()

    if theme_l and theme_l in ctx.get("weak_themes", ()):
        bucket, label, reason = "avoid", "Avoid", f"Weak/Failing Theme ({theme_raw})"
    elif theme_l and theme_l in ctx.get("strong_themes", ()):
        bucket, label, reason = "strong", "Strong", f"Strong Theme ({theme_raw})"
    elif spdr_sector in ctx.get("strong_sectors", ()):
        bucket, label, reason = "strong", "Strong", f"Strong Sector ({spdr_sector})"
    elif theme_l and theme_l in ctx.get("grinding_themes", ()):
        bucket, label, reason = "grinding", "Grinding", f"Grinding Theme ({theme_raw})"
    elif spdr_sector in ctx.get("grinding_sectors", ()):
        bucket, label, reason = "grinding", "Grinding", f"Grinding Sector ({spdr_sector})"
    elif theme_l and theme_l in ctx.get("thin_themes", ()):
        bucket, label, reason = "watch_thin", "Watch (Thin)", f"Thin-Sample Theme ({theme_raw})"
    elif spdr_sector in ctx.get("thin_sectors", ()):
        bucket, label, reason = "watch_thin", "Watch (Thin)", f"Thin-Sample Sector ({spdr_sector})"
    elif spdr_sector in ctx.get("weak_sectors", ()):
        bucket, label, reason = "avoid", "Avoid", f"Weak Sector ({spdr_sector})"
    else:
        bucket, label, reason = "neutral", "Neutral", "Neutral / Mediocre Group"

    return {
        "ft_bucket": bucket,
        "ft_label": label,
        "ft_reason": reason,
        "ft_spdr_sector": spdr_sector,
    }


def matches_ep_ft_filter(
    ft_bucket: str,
    close_pos: float,
    ft_filter: str,
    gauge_tier: str,
) -> bool:
    """Evaluates whether an EP matches the requested live Follow-Through suggestion filter."""
    f = (ft_filter or "all").strip().lower()
    if f in ("", "all"):
        return True
    cpos = 0.0 if close_pos is None else float(close_pos)
    tier = (gauge_tier or "SELECTIVE / CHOP").strip().upper()
    if f == "suggested":
        if tier in ("BROAD HEADWIND", "MEDIOCRE", "COLD"):
            return ft_bucket == "strong" and cpos >= 0.80
        if tier in ("SELECTIVE / CHOP", "SELECTIVE"):
            return ft_bucket == "strong" and cpos >= 0.65
        if tier == "ROTATION / LEADERS":
            return ft_bucket in ("strong", "grinding") and cpos >= 0.65
        if tier == "CONSTRUCTIVE":
            return ft_bucket in ("strong", "grinding") and cpos >= 0.80
        return ft_bucket != "avoid" and cpos >= 0.65
    if f == "strong":
        return ft_bucket == "strong"
    if f == "strong_grinding":
        return ft_bucket in ("strong", "grinding")
    if f == "exclude_avoid":
        return ft_bucket != "avoid"
    if f == "avoid_only":
        return ft_bucket == "avoid"
    return True
