#!/usr/bin/env python3
"""undercut_follow_through_engine.py — Causal Undercut Follow-Through Engine & Landscape Gauge.

Analyzes causal first-undercut + reclaim setups across the three Port 8796 detectors:
  - ``ma``        : Moving Average Undercut (10 EMA, 20 EMA, 50 SMA) via ``undercut_detectors``
  - ``gap``       : Drendel Gap Undercut (Support Gap, Untested Gap Up) via ``drendel_gaps``
  - ``pivot_low`` : Confirmed Pivot Low Undercut (HL, LL, EQL) via ``undercut_detectors``

Simulated trade mechanics (strictly causal):
  - Undercut detected on bar u in bullish prior context (EMA20[u-1] > SMA50[u-1] and Close[u-1] > SMA50[u-1]).
  - Entry on reclaim bar e in [u .. u+3] closing strictly back above the undercut level.
  - Protective stop at undercut trough Min(Low[u .. e]); effective R floored at max(entry - stop, 0.5 * ATR14).
  - Dual-speed Landscape Gauge (0-100): blends Fast Pulse (D+5 1.5xATR + D+5 Low Held + D+10 2.0xATR
    + D+10 Low Held) with Swing Durability (D+20 2.0xATR + Avg Realized R on 3R/20d) vs 2020+ history.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import datastore
import drendel_gaps as dg
import follow_through_engine as ep_ft
import labels
import undercut_detectors as uc
import universe

ROOT = Path(__file__).resolve().parent
RS_HIST_DIR = ROOT / "data" / "rs_history"
CACHE_PARQUET_PATH = ROOT / "data" / "cache" / "follow_through_undercuts.parquet"
CACHE_META_PATH = ROOT / "data" / "cache" / "follow_through_undercuts_meta.json"
SCHEMA_VERSION = 2

_UC_LOCK = threading.Lock()
_UC_EVENTS_CACHE: Optional[pd.DataFrame] = None
_UC_EVENTS_SIG: Optional[Dict[str, Any]] = None
_UC_BASELINES_CACHE: Dict[Tuple[str, str, float, float], Dict[str, Any]] = {}
_UC_BRIEFING_CACHE: Dict[Tuple[str, str, float, float], Dict[str, Any]] = {}

UC_TYPE_LABELS: Dict[str, str] = {
    "ma": "MA Undercut",
    "gap": "Gap Undercut",
    "pivot_low": "Pivot Low Undercut",
}

UC_SUBTYPE_LABELS: Dict[str, str] = {
    "ema10": "10 EMA",
    "ema20": "20 EMA",
    "sma50": "50 SMA",
    "support": "Support Gap",
    "untested": "Untested Gap",
    "HL": "Pivot HL",
    "LL": "Pivot LL",
    "EQL": "Pivot EQL",
}

UNDERCUT_RULES: Dict[str, Dict[str, Any]] = {
    "uc_real_ft": {
        "id": "uc_real_ft",
        "name": "Real Pullback Follow-Through (+1.5×ATR or +5%, Close Stop)",
        "short_label": "Pullback Worked (Close Stop)",
        "description": "Realistic swing check on trending stocks: reaches +1.5×ATR14 or +5% within 15 sessions before a daily close below structural undercut stop (early-settled on hit/break or ≥5 bars).",
        "min_forward_bars": 5,
        "horizon_bars": 15,
        "mode": "real_pullback",
        "has_atr_mult": False,
        "supported_setups": ["undercuts", "ma_undercut", "gap_undercut", "undercut_uptrend"],
        "outcomes": [
            {"id": "pass", "label": "Worked (+1.5×ATR / +5%)"},
            {"id": "held_short", "label": "Holding (Structure Intact)"},
            {"id": "violated_low", "label": "Broke Structure"},
        ],
    },
    "uc_d10_2atr": {
        "id": "uc_d10_2atr",
        "name": "D+10 Low Held + ≥ N×ATR Above Entry",
        "short_label": "D+10 ≥ 2×ATR / Low Held",
        "description": "Over D+1..D+10 after reclaim entry, undercut low is never violated and price reaches at least N×ATR14 above entry close (default 2.0×).",
        "min_forward_bars": 10,
        "horizon_bars": 10,
        "mode": "horizon_atr",
        "has_atr_mult": True,
        "default_atr_mult": 2.0,
        "supported_setups": ["undercuts", "ma_undercut", "gap_undercut", "undercut_uptrend"],
        "outcomes": ep_ft._HORIZON_OUTCOMES,
    },
    "uc_d5_15atr": {
        "id": "uc_d5_15atr",
        "name": "D+5 Low Held + ≥ N×ATR Above Entry (Fast Pulse)",
        "short_label": "D+5 ≥ 1.5×ATR / Low Held",
        "description": "Fast 5-day pulse: undercut low holds over D+1..D+5 and price reaches at least N×ATR14 above entry close (default 1.5×).",
        "min_forward_bars": 5,
        "horizon_bars": 5,
        "mode": "horizon_atr",
        "has_atr_mult": True,
        "default_atr_mult": 1.5,
        "supported_setups": ["undercuts", "ma_undercut", "gap_undercut", "undercut_uptrend"],
        "outcomes": ep_ft._HORIZON_OUTCOMES,
    },
    "uc_d20_2atr": {
        "id": "uc_d20_2atr",
        "name": "D+20 Low Held + ≥ N×ATR Above Entry (Swing)",
        "short_label": "D+20 ≥ 2×ATR / Low Held",
        "description": "20-day swing durability: undercut low holds over D+1..D+20 and price reaches at least N×ATR14 above entry close (default 2.0×).",
        "min_forward_bars": 20,
        "horizon_bars": 20,
        "mode": "horizon_atr",
        "has_atr_mult": True,
        "default_atr_mult": 2.0,
        "supported_setups": ["undercuts", "ma_undercut", "gap_undercut", "undercut_uptrend"],
        "outcomes": ep_ft._HORIZON_OUTCOMES,
    },
    "uc_d20_3r": {
        "id": "uc_d20_3r",
        "name": "D+20 Hit 3R Target Before Undercut Stop",
        "short_label": "D+20 3R Target / Stop",
        "description": "Path-dependent trade simulation: reaches +3.0 R (R floored at 0.5×ATR14) before breaching undercut stop within 20 trading days.",
        "min_forward_bars": 20,
        "horizon_bars": 20,
        "mode": "trade_r",
        "r_target": 3,
        "has_atr_mult": False,
        "supported_setups": ["undercuts", "ma_undercut", "gap_undercut", "undercut_uptrend"],
        "outcomes": ep_ft._HORIZON_OUTCOMES,
    },
    "uc_d20_2r": {
        "id": "uc_d20_2r",
        "name": "D+20 Hit 2R Target Before Undercut Stop",
        "short_label": "D+20 2R Target / Stop",
        "description": "Path-dependent trade simulation: reaches +2.0 R (R floored at 0.5×ATR14) before breaching undercut stop within 20 trading days.",
        "min_forward_bars": 20,
        "horizon_bars": 20,
        "mode": "trade_r",
        "r_target": 2,
        "has_atr_mult": False,
        "supported_setups": ["undercuts", "ma_undercut", "gap_undercut", "undercut_uptrend"],
        "outcomes": ep_ft._HORIZON_OUTCOMES,
    },
}

UC_GROUP_BY_DIMENSIONS: List[Dict[str, str]] = [
    {"id": "eff_group", "label": "Theme / Sub-Industry"},
    {"id": "uc_subtype", "label": "Undercut Level (10E/Gap/HL)"},
    {"id": "uc_type", "label": "Undercut Family (MA/Gap/Pivot)"},
    {"id": "stk_life", "label": "Stock Lifecycle (Stage 2 vs 52W)"},
    {"id": "thm_life", "label": "Theme Momentum Lifecycle"},
    {"id": "spdr_sector", "label": "Broad Sector (SPDR)"},
    {"id": "reclaim_timing", "label": "Reclaim Speed (Same-Day vs D+1..3)"},
    {"id": "rs_bucket", "label": "RS Rating"},
    {"id": "close_pos_bucket", "label": "Reclaim Bar Close Pos"},
    {"id": "depth_bucket", "label": "Undercut Depth (ATR)"},
    {"id": "market_regime", "label": "Market Regime (SPY 50 SMA)"},
    {"id": "month", "label": "Month (YYYY-MM)"},
    {"id": "year", "label": "Year (YYYY)"},
]

UC_GROUP_COL_MAP: Dict[str, str] = {
    "eff_group": "eff_group",
    "theme": "eff_group",
    "uc_subtype": "uc_subtype_label",
    "subtype": "uc_subtype_label",
    "uc_type": "uc_type_label",
    "stk_life": "stk_life",
    "thm_life": "thm_life",
    "spdr_sector": "spdr_sector",
    "sector": "sector",
    "reclaim_timing": "reclaim_timing",
    "rs_bucket": "rs_bucket",
    "close_pos_bucket": "close_pos_bucket",
    "depth_bucket": "depth_bucket",
    "market_regime": "market_regime",
    "month": "month",
    "year": "year",
}

UC_ORDERED_GROUPS: Dict[str, List[str]] = {
    "uc_type": ["MA Undercut", "Gap Undercut", "Pivot Low Undercut"],
    "uc_subtype": ["10 EMA", "20 EMA", "50 SMA", "Support Gap", "Untested Gap", "Pivot HL", "Pivot LL", "Pivot EQL"],
    "stk_life": [
        "Early Stage 2 (6M < 20%)",
        "Stage 2 Pullback (10–25% off)",
        "Established Near 52W (≤ 10%)",
        "Extended Leader (6M ≥ 60%)",
        "Deep Base / Below 200",
    ],
    "thm_life": [
        "Emerging Theme (1M Surge)",
        "Established Leading Theme",
        "Leading Theme Pullback",
        "Lagging / Weak Theme",
        "Other / Unclassified",
    ],
    "reclaim_timing": ["Same-Day (Lag 0)", "Delayed (Lag 1–3)"],
    "rs_bucket": ["< 70", "70 – 79", "80 – 89", "90+"],
    "close_pos_bucket": ["Weak (< 0.50)", "Mid (0.50 – 0.65)", "Strong (0.65 – 0.80)", "Elite (≥ 0.80)"],
    "depth_bucket": ["Shallow (0 – 0.25)", "Clean (0.25 – 0.75)", "Deep (0.75 – 1.50)", "Extreme (> 1.50)"],
    "market_regime": ["Bullish (SPY ≥ 50 SMA)", "Caution (SPY < 50 SMA)"],
}

SETUP_TO_UC_TYPE: Dict[str, str] = {
    "undercuts": "all",
    "ma_undercut": "ma",
    "gap_undercut": "gap",
    "undercut_uptrend": "pivot_low",
}


_UMBRELLA_THEMES = {
    "artificial intelligence",
    "data centers",
    "software",
    "ev & autonomous",
    "gaming & esports",
    "internet",
    "retail",
}


def resolve_all_groups(sym: str = "", fallback_sector: str = "", explicit_theme: str = "") -> List[str]:
    """Returns consistent working themes/industries using current labels.py (splitting Retail into sub-industries)."""
    s_u = str(sym or "").strip().upper()
    sec = str((labels.sector(s_u) if s_u else "") or fallback_sector or "").strip()
    if sec.lower() in ("unknown", "none", "nan", "general", "other"):
        sec = ""

    raw_themes: List[str] = []
    if s_u:
        raw_themes = [str(t or "").strip() for t in (labels.themes(s_u) or [])]
    if not raw_themes and explicit_theme:
        raw_themes = [str(explicit_theme).strip()]

    cleaned = [t for t in raw_themes if t and t.lower() not in ("unknown", "general", "none", "nan", "other")]
    if any(t not in ("Software - Infrastructure", "Software - Application") for t in cleaned):
        cleaned = [t for t in cleaned if t not in ("Software - Infrastructure", "Software - Application")]

    out: List[str] = []
    seen = set()
    for t in cleaned:
        item = sec if (t.lower() == "retail" and sec) else t
        if item and item.lower() not in ("retail", "general", "unknown", "none", "nan") and item not in seen:
            seen.add(item)
            out.append(item)

    if not out and sec:
        out.append(sec)
    if not out:
        out.append("General")
    return out


def resolve_eff_group(item_or_row: Dict[str, Any]) -> str:
    """Returns single primary theme/sub-industry for strict 1:1 partitioning (specific theme ahead of umbrella tags)."""
    sym = str(item_or_row.get("symbol") or "").strip().upper()
    sec_in = str(item_or_row.get("sector") or "").strip()
    sec = str((labels.sector(sym) if sym else "") or sec_in or "").strip()
    thm = str(item_or_row.get("theme") or "").strip()
    groups = resolve_all_groups(sym=sym, fallback_sector=sec_in, explicit_theme=thm)
    non_umb = [g for g in groups if g.lower() not in _UMBRELLA_THEMES and not g.startswith("Software - ")]
    if sec and sec in non_umb:
        return sec
    if non_umb:
        return non_umb[0]
    return groups[0] if groups else "General"


def _bucket_rs(val: float) -> str:
    if val < 70.0:
        return "< 70"
    if val < 80.0:
        return "70 – 79"
    if val < 90.0:
        return "80 – 89"
    return "90+"


def _bucket_cpos(val: float) -> str:
    if val < 0.50:
        return "Weak (< 0.50)"
    if val < 0.65:
        return "Mid (0.50 – 0.65)"
    if val < 0.80:
        return "Strong (0.65 – 0.80)"
    return "Elite (≥ 0.80)"


def _bucket_depth(val: float) -> str:
    if val < 0.25:
        return "Shallow (0 – 0.25)"
    if val < 0.75:
        return "Clean (0.25 – 0.75)"
    if val <= 1.50:
        return "Deep (0.75 – 1.50)"
    return "Extreme (> 1.50)"


def simulate_undercut_trade(
    entry_i: int,
    entry_px: float,
    stop_px: float,
    atr_e: float,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    n: int,
    dates: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Strictly causal forward trade simulation from reclaim entry bar ``entry_i``."""
    if (
        entry_px is None
        or stop_px is None
        or atr_e is None
        or not math.isfinite(entry_px)
        or not math.isfinite(stop_px)
        or not math.isfinite(atr_e)
        or entry_px <= 0.0
        or atr_e <= 0.0
    ):
        return None
    risk_raw = float(entry_px - stop_px)
    if risk_raw <= 0.0:
        return None
    risk_eff = max(risk_raw, 0.5 * float(atr_e))
    struct_stop_px = min(float(stop_px) - 0.25 * float(atr_e), float(entry_px) - 1.0 * float(atr_e))

    out: Dict[str, Any] = {
        "risk_raw_pct": round((risk_raw / entry_px) * 100.0, 2),
        "risk_atr": round(risk_raw / atr_e, 3),
        "risk_eff_pct": round((risk_eff / entry_px) * 100.0, 2),
        "struct_stop_px": round(struct_stop_px, 4),
    }

    # Real structural pullback evaluation: up to 15 bars, daily-close structural stop, +1.5*ATR or +5% target, early-settled
    end_15 = min(n, entry_i + 16)
    bars_fwd = (end_15 - 1) - entry_i
    if bars_fwd >= 1:
        max_h_15 = entry_px
        worked_15 = False
        broke_15 = False
        end_idx_15 = end_15 - 1
        tgt_15_px = min(entry_px + 1.5 * float(atr_e), entry_px * 1.05)
        for k in range(entry_i + 1, end_15):
            hk = float(highs[k])
            ck = float(closes[k])
            if hk > max_h_15:
                max_h_15 = hk
            if hk >= tgt_15_px:
                worked_15 = True
                end_idx_15 = k
                break
            if ck < struct_stop_px:
                broke_15 = True
                end_idx_15 = k
                break
        settled_15 = bool(worked_15 or broke_15 or bars_fwd >= 5)
        out["real_settled_15d"] = settled_15
        out["real_worked_15d"] = bool(worked_15)
        out["real_broke_15d"] = bool(broke_15)
        out["real_ret_15d"] = round(((float(closes[end_15 - 1]) / entry_px) - 1.0) * 100.0, 2)
        out["real_mfe_15d"] = round(((max_h_15 / entry_px) - 1.0) * 100.0, 2)
        out["real_max_high_15d"] = round(max_h_15, 4)
        out["real_end_date"] = dates[end_idx_15] if (dates is not None and settled_15) else None
    else:
        out["real_settled_15d"] = False
        out["real_worked_15d"] = False
        out["real_broke_15d"] = False
        out["real_ret_15d"] = None
        out["real_mfe_15d"] = None
        out["real_max_high_15d"] = None
        out["real_end_date"] = None

    for h in (5, 10, 20):
        if entry_i + h < n:
            sl_h = highs[entry_i + 1 : entry_i + h + 1]
            sl_l = lows[entry_i + 1 : entry_i + h + 1]
            min_l = float(np.nanmin(sl_l))
            max_h = float(np.nanmax(sl_h))
            out[f"d{h}_elig"] = True
            out[f"d{h}_low_held"] = bool(min_l >= stop_px)
            out[f"d{h}_max_high"] = round(max_h, 4)
            out[f"d{h}_max_ext_atr"] = round((max_h - entry_px) / atr_e, 3)
            out[f"d{h}_ret_pct"] = round(((float(closes[entry_i + h]) / entry_px) - 1.0) * 100.0, 2)
        else:
            out[f"d{h}_elig"] = False
            out[f"d{h}_low_held"] = None
            out[f"d{h}_max_high"] = None
            out[f"d{h}_max_ext_atr"] = None
            out[f"d{h}_ret_pct"] = None

    # Path-dependent conservative R-target outcomes (stop checked before target on same bar)
    for tgt_r in (2, 3):
        tgt_px = entry_px + float(tgt_r) * risk_eff
        for h in (10, 20):
            if entry_i + h >= n:
                out[f"hit_{tgt_r}r_eff_{h}d"] = None
                out[f"stop_{tgt_r}r_eff_{h}d"] = None
                if h == 20:
                    out[f"real_r_{tgt_r}r_20d"] = None
                continue
            outcome = 0  # 1=target, -1=stop, 0=alive
            for k in range(1, h + 1):
                if float(lows[entry_i + k]) <= stop_px:
                    outcome = -1
                    break
                if float(highs[entry_i + k]) >= tgt_px:
                    outcome = 1
                    break
            out[f"hit_{tgt_r}r_eff_{h}d"] = bool(outcome == 1)
            out[f"stop_{tgt_r}r_eff_{h}d"] = bool(outcome == -1)
            if h == 20:
                if outcome == 1:
                    out[f"real_r_{tgt_r}r_20d"] = float(tgt_r)
                elif outcome == -1:
                    out[f"real_r_{tgt_r}r_20d"] = -1.0
                else:
                    mtm = (float(closes[entry_i + h]) - entry_px) / risk_eff
                    out[f"real_r_{tgt_r}r_20d"] = round(max(-1.0, min(float(tgt_r), mtm)), 3)

    # Path-dependent 2.0x ATR (10d & 20d) for regime gauge stability
    tgt_2atr = entry_px + 2.0 * atr_e
    for h in (10, 20):
        if entry_i + h >= n:
            out[f"hit_20atr_{h}d"] = None
            continue
        outcome = 0
        for k in range(1, h + 1):
            if float(lows[entry_i + k]) <= stop_px:
                outcome = -1
                break
            if float(highs[entry_i + k]) >= tgt_2atr:
                outcome = 1
                break
        out[f"hit_20atr_{h}d"] = bool(outcome == 1)

    return out


def _uc_cache_signature() -> Dict[str, Any]:
    spy_p = datastore.bar_path("SPY")
    spy_mtime = round(spy_p.stat().st_mtime, 2) if spy_p.exists() else 0.0
    spy_latest = ""
    try:
        spy_df = datastore.load_bars("SPY")
        if spy_df is not None and not spy_df.empty:
            spy_latest = str(spy_df.index[-1].date())
    except Exception:
        pass
    rs_files = sorted(glob.glob(str(RS_HIST_DIR / "rs_*.parquet")))
    rs_latest_name = Path(rs_files[-1]).name if rs_files else ""
    rs_latest_mtime = round(Path(rs_files[-1]).stat().st_mtime, 2) if rs_files else 0.0
    try:
        labels_sig = str(labels.sig())
    except Exception:
        labels_sig = ""
    return {
        "spy_latest": spy_latest,
        "spy_mtime": spy_mtime,
        "rs_latest_file": rs_latest_name,
        "rs_latest_mtime": rs_latest_mtime,
        "labels_sig": labels_sig,
        "schema_version": SCHEMA_VERSION,
    }


def invalidate_cache() -> None:
    """Clears in-memory and on-disk undercut follow-through caches."""
    global _UC_EVENTS_CACHE, _UC_EVENTS_SIG
    with _UC_LOCK:
        _UC_EVENTS_CACHE = None
        _UC_EVENTS_SIG = None
        _UC_BASELINES_CACHE.clear()
        _UC_BRIEFING_CACHE.clear()
        for p in (CACHE_PARQUET_PATH, CACHE_META_PATH):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


def _load_uc_disk_cache(sig: Dict[str, Any]) -> Optional[pd.DataFrame]:
    if not CACHE_PARQUET_PATH.exists() or not CACHE_META_PATH.exists():
        return None
    try:
        meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
        if meta.get("signature") != sig:
            return None
        df = pd.read_parquet(CACHE_PARQUET_PATH)
        if not df.empty and "entry_date" in df.columns and "real_settled_15d" in df.columns and "is_trending" in df.columns:
            return df
    except Exception:
        return None
    return None


def _save_uc_disk_cache(sig: Dict[str, Any], df: pd.DataFrame) -> None:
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


def _scan_symbol_undercuts(sym: str) -> List[Dict[str, Any]]:
    df = datastore.load_bars(sym)
    if df is None or len(df) < 120:
        return []
    sub = df[df.index >= "2019-06-01"]
    if len(sub) < 100:
        return []

    n = len(sub)
    dates = [str(idx)[:10] for idx in sub.index]
    highs = pd.to_numeric(sub["high"], errors="coerce").to_numpy(dtype=np.float64)
    lows = pd.to_numeric(sub["low"], errors="coerce").to_numpy(dtype=np.float64)
    closes = pd.to_numeric(sub["close"], errors="coerce").to_numpy(dtype=np.float64)
    c_s = pd.Series(closes)
    ema20 = c_s.ewm(span=20, adjust=False).mean().to_numpy(dtype=np.float64)
    sma50 = c_s.rolling(50, min_periods=50).mean().to_numpy(dtype=np.float64)
    atr_arr = uc.sp.atr_wilder(highs, lows, closes, length=14)

    def _emit(u: int, uc_type: str, uc_subtype: str, level: float, depth_atr: float, gap_bottom: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if u < 51 or dates[u] < "2020-01-02":
            return None
        if math.isnan(sma50[u - 1]) or not (ema20[u - 1] > sma50[u - 1] and closes[u - 1] > sma50[u - 1]):
            return None
        if depth_atr < 0.0 or depth_atr > 2.0:
            return None

        e: Optional[int] = None
        for lag in range(0, 4):
            idx = u + lag
            if idx >= n:
                break
            if closes[idx] > level:
                e = idx
                break
            if gap_bottom is not None and closes[idx] <= gap_bottom:
                break
        if e is None:
            return None

        entry_px = float(closes[e])
        stop_px = float(np.nanmin(lows[u : e + 1]))
        atr_e = float(atr_arr[e])
        sim = simulate_undercut_trade(e, entry_px, stop_px, atr_e, highs, lows, closes, n, dates=dates)
        if sim is None:
            return None

        sma50_e = sma50[e]
        sma50_p10 = sma50[max(0, e - 10)]
        is_trending = bool(
            e >= 55
            and not math.isnan(sma50_e)
            and entry_px >= sma50_e
            and (ema20[e] >= sma50_e * 0.99 or (not math.isnan(sma50_p10) and sma50_e > sma50_p10))
        )

        rng_e = max(1e-9, float(highs[e]) - float(lows[e]))
        cpos_e = (entry_px - float(lows[e])) / rng_e
        entry_dt = dates[e]
        return {
            "symbol": sym,
            "uc_date": dates[u],
            "entry_date": entry_dt,
            "ep_date": entry_dt,  # Shared timeline key alias
            "uc_type": uc_type,
            "uc_type_label": UC_TYPE_LABELS[uc_type],
            "uc_subtype": uc_subtype,
            "uc_subtype_label": UC_SUBTYPE_LABELS.get(uc_subtype, uc_subtype),
            "reclaim_lag": int(e - u),
            "reclaim_timing": "Same-Day (Lag 0)" if e == u else "Delayed (Lag 1–3)",
            "is_trending": is_trending,
            "depth_atr": round(float(depth_atr), 3),
            "close_pos": round(float(cpos_e), 3),
            "reclaim_level": round(float(level), 4),
            "stop_px": round(float(stop_px), 4),
            "d1_open": round(float(sub["open"].iloc[e]), 4),
            "d1_high": round(float(highs[e]), 4),
            "d1_low": round(float(lows[e]), 4),
            "d1_close": round(entry_px, 4),
            "d1_atr14": round(atr_e, 4),
            "d5_end_date": dates[e + 5] if e + 5 < n else None,
            "d10_end_date": dates[e + 10] if e + 10 < n else None,
            "d20_end_date": dates[e + 20] if e + 20 < n else None,
            **sim,
        }

    recs: List[Dict[str, Any]] = []
    try:
        ma_res = uc.detect_ma_undercuts(sub, threshold_atr=0.0, min_bars_above=5)
        for m_name in ("ema10", "ema20", "sma50"):
            for ev in ma_res.events_by_ma.get(m_name, []):
                r = _emit(ev.bar, "ma", m_name, ev.ma_price, ev.depth_atr)
                if r is not None:
                    recs.append(r)
    except Exception:
        pass

    try:
        g_res = dg.detect_gap_undercuts(sub, threshold_atr=0.0, include_untested=True)
        by_bar: Dict[int, Tuple[Tuple[int, float], dg.GapUndercutEvent]] = {}
        for ev in g_res.events:
            key = (0 if ev.prev_gap_state == "support" else 1, -float(ev.gap_top_entering))
            cur = by_bar.get(ev.bar)
            if cur is None or key < cur[0]:
                by_bar[ev.bar] = (key, ev)
        for _, ev in by_bar.values():
            r = _emit(ev.bar, "gap", ev.prev_gap_state, ev.gap_top_entering, ev.depth_atr, gap_bottom=ev.gap_bottom)
            if r is not None:
                recs.append(r)
    except Exception:
        pass

    try:
        p_res = uc.detect_pivot_low_undercuts(sub, threshold_atr=0.0)
        for ev in p_res.events:
            r = _emit(ev.bar, "pivot_low", ev.pivot_low_tag or "HL", ev.pivot_low_price, ev.depth_atr)
            if r is not None:
                recs.append(r)
    except Exception:
        pass

    return recs


def _build_undercut_events_df() -> pd.DataFrame:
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

    # Point-in-time daily theme percentiles (themes with >=4 liquid stocks)
    liq_rs = rs_df[
        (rs_df["dvol_m"] >= 10.0)
        & rs_df["theme"].notna()
        & (~rs_df["theme"].isin(["", "Unknown", "General"]))
    ].copy()
    thm_daily = liq_rs.groupby(["date", "theme"], as_index=False).agg(
        thm_n=("symbol", "count"),
        thm_ret_1m=("ret_1m", "median"),
        thm_ret_3m=("ret_3m", "median"),
    )
    thm_daily = thm_daily[thm_daily["thm_n"] >= 4].copy()
    thm_daily["thm_1m_pctile"] = thm_daily.groupby("date")["thm_ret_1m"].rank(pct=True) * 100.0
    thm_daily["thm_3m_pctile"] = thm_daily.groupby("date")["thm_ret_3m"].rank(pct=True) * 100.0

    spy = datastore.load_bars("SPY")
    spy_above50_map: Dict[str, bool] = {}
    if spy is not None and not spy.empty:
        spy_c = spy["close"].astype(float)
        spy_sma50 = spy_c.rolling(50).mean()
        spy_above50_map = {str(d)[:10]: bool(c >= s) for d, c, s in zip(spy.index, spy_c, spy_sma50) if not math.isnan(s)}

    active = universe.active_symbols()
    liq_syms = set(rs_df.loc[rs_df["dvol_m"] >= 25.0, "symbol"].unique())
    elig_syms = sorted(liq_syms & active) if active is not None else sorted(liq_syms)
    if not elig_syms:
        return pd.DataFrame()

    all_recs: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        for chunk in ex.map(_scan_symbol_undercuts, elig_syms):
            if chunk:
                all_recs.extend(chunk)

    if not all_recs:
        return pd.DataFrame()

    ev_df = pd.DataFrame(all_recs)
    rs_key = rs_df[
        ["date", "symbol", "close", "rs_score", "ret_1m", "ret_3m", "ret_6m",
         "dist_52w_high", "adr_pct", "dvol_m", "above_50", "above_200", "stage2", "sector", "theme"]
    ].rename(columns={"date": "entry_date"})
    ev_df = ev_df.merge(rs_key, on=["symbol", "entry_date"], how="inner")
    ev_df = ev_df[(ev_df["dvol_m"] >= 25.0) & (ev_df["close"] >= 5.0)].copy()
    if ev_df.empty:
        return pd.DataFrame()

    ev_df = ev_df.merge(
        thm_daily[["date", "theme", "thm_1m_pctile", "thm_3m_pctile"]].rename(columns={"date": "entry_date"}),
        on=["entry_date", "theme"],
        how="left",
    )

    ev_df["spy_above_50"] = ev_df["entry_date"].map(spy_above50_map).fillna(True).astype(bool)
    ev_df["market_regime"] = np.where(ev_df["spy_above_50"], "Bullish (SPY ≥ 50 SMA)", "Caution (SPY < 50 SMA)")

    # Refresh sector, SPDR, primary eff_group, and multi-theme all_groups from CURRENT labels.py
    sym_meta: Dict[str, Tuple[str, str, str, str, str]] = {}
    for sym, sec in zip(ev_df["symbol"], ev_df["sector"]):
        if sym in sym_meta:
            continue
        cur_sec = str(labels.sector(sym) or (sec if pd.notna(sec) else "") or "").strip()
        sp_c = (labels.spdr_of(cur_sec) if cur_sec else None) or "OTHER"
        sp_s = ep_ft.SPDR_LABELS.get(sp_c, "Other / Unknown")
        grps = resolve_all_groups(sym=sym, fallback_sector=cur_sec)
        prim_g = resolve_eff_group({"symbol": sym, "sector": cur_sec})
        sym_meta[sym] = (cur_sec, sp_c, sp_s, prim_g, "|".join(grps))

    ev_df["sector"] = ev_df["symbol"].map(lambda s: sym_meta[s][0])
    ev_df["spdr_code"] = ev_df["symbol"].map(lambda s: sym_meta[s][1])
    ev_df["spdr_sector"] = ev_df["symbol"].map(lambda s: sym_meta[s][2])
    ev_df["eff_group"] = ev_df["symbol"].map(lambda s: sym_meta[s][3])
    ev_df["all_groups"] = ev_df["symbol"].map(lambda s: sym_meta[s][4])

    # Mark causal 11-calendar-day (~8 trading day) deduplicated pullback episodes (both all-types & per-type)
    ev_df = ev_df.sort_values(by=["symbol", "entry_date", "uc_type"], ascending=[True, True, True]).reset_index(drop=True)
    dt_ords = pd.to_datetime(ev_df["entry_date"]).to_numpy(dtype="datetime64[D]").astype(np.int64)
    syms_arr = ev_df["symbol"].to_numpy()
    types_arr = ev_df["uc_type"].to_numpy()
    prim_all = np.zeros(len(ev_df), dtype=bool)
    prim_type = np.zeros(len(ev_df), dtype=bool)
    last_all: Dict[str, int] = {}
    last_t: Dict[Tuple[str, str], int] = {}
    for idx_r in range(len(ev_df)):
        s_r = syms_arr[idx_r]
        t_r = types_arr[idx_r]
        d_r = int(dt_ords[idx_r])
        if d_r - last_all.get(s_r, -9999) >= 11:
            prim_all[idx_r] = True
            last_all[s_r] = d_r
        if d_r - last_t.get((s_r, t_r), -9999) >= 11:
            prim_type[idx_r] = True
            last_t[(s_r, t_r)] = d_r
    ev_df["is_primary_all"] = prim_all
    ev_df["is_primary_type"] = prim_type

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

    p1m = pd.to_numeric(ev_df["thm_1m_pctile"], errors="coerce")
    p3m = pd.to_numeric(ev_df["thm_3m_pctile"], errors="coerce")
    ev_df["thm_life"] = np.select(
        [
            p1m.isna() | p3m.isna(),
            (p3m >= 70.0) & (p1m >= 60.0),
            (p1m >= 70.0) & (p3m < 70.0),
            (p3m >= 70.0) & (p1m < 60.0),
        ],
        [
            "Other / Unclassified",
            "Established Leading Theme",
            "Emerging Theme (1M Surge)",
            "Leading Theme Pullback",
        ],
        default="Lagging / Weak Theme",
    )

    ev_df["year"] = ev_df["entry_date"].str[:4]
    ev_df["month"] = ev_df["entry_date"].str[:7]
    ev_df["rs_bucket"] = ev_df["rs_score"].astype(float).map(_bucket_rs)
    ev_df["close_pos_bucket"] = ev_df["close_pos"].astype(float).map(_bucket_cpos)
    ev_df["depth_bucket"] = ev_df["depth_atr"].astype(float).map(_bucket_depth)

    out = ev_df.sort_values(by=["entry_date", "symbol", "uc_type"], ascending=[False, True, True]).reset_index(drop=True)
    try:
        import gc
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
        gc.collect()
    except Exception:
        pass
    return out


def get_undercut_events_df(force_reload: bool = False) -> pd.DataFrame:
    """Returns cached causal undercut trade dataset, rebuilding automatically on bar/RS updates."""
    global _UC_EVENTS_CACHE, _UC_EVENTS_SIG
    sig = _uc_cache_signature()
    if _UC_EVENTS_CACHE is not None and not force_reload and _UC_EVENTS_SIG == sig:
        return _UC_EVENTS_CACHE

    with _UC_LOCK:
        if _UC_EVENTS_CACHE is not None and not force_reload and _UC_EVENTS_SIG == sig:
            return _UC_EVENTS_CACHE

        if not force_reload:
            disk_df = _load_uc_disk_cache(sig)
            if disk_df is not None:
                if _UC_EVENTS_SIG != sig:
                    _UC_BASELINES_CACHE.clear()
                    _UC_BRIEFING_CACHE.clear()
                _UC_EVENTS_CACHE = disk_df
                _UC_EVENTS_SIG = sig
                return _UC_EVENTS_CACHE

        df = _build_undercut_events_df()
        if _UC_EVENTS_SIG != sig:
            _UC_BASELINES_CACHE.clear()
            _UC_BRIEFING_CACHE.clear()
        _UC_EVENTS_CACHE = df
        _UC_EVENTS_SIG = sig
        if not df.empty:
            _save_uc_disk_cache(sig, df)
        return _UC_EVENTS_CACHE


def _project_uc_rule_view(df: pd.DataFrame, rule_id: str, atr_mult: float) -> pd.DataFrame:
    if df.empty:
        return df
    rule_meta = UNDERCUT_RULES[rule_id]
    out = df.copy()
    h = int(rule_meta["horizon_bars"])
    entry_px = pd.to_numeric(out["d1_close"], errors="coerce")
    atr_e = pd.to_numeric(out["d1_atr14"], errors="coerce")

    if rule_meta["mode"] == "real_pullback":
        elig = out["real_settled_15d"].fillna(False).astype(bool)
        pass_mask = elig & out["real_worked_15d"].fillna(False).astype(bool)
        broke_s = out["real_broke_15d"].fillna(False).astype(bool)
        low_held = elig & (~broke_s)
        target_px = np.minimum(entry_px + 1.5 * atr_e, entry_px * 1.05)

        detail_arr = np.full(len(out), "pending", dtype=object)
        detail_arr[elig & pass_mask] = "pass"
        detail_arr[elig & (~pass_mask) & (~broke_s)] = "held_short"
        detail_arr[elig & broke_s] = "violated_low"

        out["horizon_max_high"] = out["real_max_high_15d"]
        out["horizon_max_ext_atr"] = out["real_mfe_15d"]
        out["horizon_mfe_pct"] = out["real_mfe_15d"]
        out["target_price"] = target_px.round(4)
        end_dates = out["real_end_date"]
        ret_series = pd.to_numeric(out["real_ret_15d"], errors="coerce")
    elif rule_meta["mode"] == "horizon_atr":
        elig = out[f"d{h}_elig"].fillna(False).astype(bool)
        end_dates = out[f"d{h}_end_date"]
        max_hi = pd.to_numeric(out[f"d{h}_max_high"], errors="coerce")
        low_held = out[f"d{h}_low_held"].fillna(False).astype(bool)
        target_px = entry_px + float(atr_mult) * atr_e
        reached = elig & (max_hi >= (target_px - 1e-9))
        pass_mask = elig & low_held & reached

        detail_arr = np.full(len(out), "pending", dtype=object)
        detail_arr[elig & low_held & reached] = "pass"
        detail_arr[elig & low_held & (~reached)] = "held_short"
        detail_arr[elig & (~low_held) & reached] = "violated_hit"
        detail_arr[elig & (~low_held) & (~reached)] = "violated_low"

        out["horizon_max_high"] = out[f"d{h}_max_high"]
        out["horizon_max_ext_atr"] = out[f"d{h}_max_ext_atr"]
        out["horizon_mfe_pct"] = ((max_hi / entry_px) - 1.0) * 100.0
        out["target_price"] = target_px.round(4)
        ret_series = pd.to_numeric(out[f"d{h}_ret_pct"], errors="coerce")
    else:
        elig = out[f"d{h}_elig"].fillna(False).astype(bool)
        end_dates = out[f"d{h}_end_date"]
        r_tgt = int(rule_meta["r_target"])
        hit_s = out[f"hit_{r_tgt}r_eff_{h}d"].fillna(False).astype(bool)
        stop_s = out[f"stop_{r_tgt}r_eff_{h}d"].fillna(False).astype(bool)
        risk_raw = (entry_px - pd.to_numeric(out["stop_px"], errors="coerce")).clip(lower=0.0)
        risk_eff = np.maximum(risk_raw, 0.5 * atr_e)
        target_px = entry_px + float(r_tgt) * risk_eff
        low_held = elig & (~stop_s)
        pass_mask = elig & hit_s

        detail_arr = np.full(len(out), "pending", dtype=object)
        detail_arr[elig & hit_s] = "pass"
        detail_arr[elig & (~hit_s) & (~stop_s)] = "held_short"
        detail_arr[elig & stop_s] = "violated_low"

        max_hi = pd.to_numeric(out[f"d{h}_max_high"], errors="coerce")
        out["horizon_max_high"] = out[f"d{h}_max_high"]
        out["horizon_max_ext_atr"] = out[f"real_r_{r_tgt}r_20d"]
        out["horizon_mfe_pct"] = ((max_hi / entry_px) - 1.0) * 100.0
        out["target_price"] = target_px.round(4)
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


def _compute_uc_groups(
    df: pd.DataFrame,
    group_by: str,
    rule_meta: Dict[str, Any],
    min_group_n: int = 1,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    col = UC_GROUP_COL_MAP.get(group_by, "eff_group")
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
            "outcome_counts": out_counts,
            "held_short_count": out_counts.get("held_short", 0),
            "violated_hit_count": out_counts.get("violated_hit", 0),
            "violated_low_count": viol_n,
            "avg_horizon_ret_pct": avg_ret,
            "avg_d2_close_pct": avg_ret,
        })

    if group_by in UC_ORDERED_GROUPS:
        order_map = {name: i for i, name in enumerate(UC_ORDERED_GROUPS[group_by])}
        rows.sort(key=lambda r: (order_map.get(r["category"], 999), r["category"]))
    elif group_by in ("month", "year"):
        rows.sort(key=lambda r: r["category"], reverse=True)
    else:
        rows.sort(
            key=lambda r: (
                -(r["follow_through_pct"] if r["follow_through_pct"] is not None else -1.0),
                -(r["avg_horizon_ret_pct"] if r["avg_horizon_ret_pct"] is not None else -99.0),
                -r["eligible_count"],
                r["category"],
            )
        )

    valid_ext = [r for r in rows if r["follow_through_pct"] is not None and r["unique_stocks"] >= max(3, int(min_group_n))]
    if not valid_ext:
        valid_ext = [r for r in rows if r["follow_through_pct"] is not None and r["eligible_count"] >= max(3, int(min_group_n))]
    if not valid_ext:
        valid_ext = [r for r in rows if r["follow_through_pct"] is not None and r["eligible_count"] >= 1]
    best_group = max(valid_ext, key=lambda r: (r["follow_through_pct"], r["avg_horizon_ret_pct"] or 0.0, r["eligible_count"])) if valid_ext else None
    worst_group = min(valid_ext, key=lambda r: (r["follow_through_pct"], r["avg_horizon_ret_pct"] or 0.0, -r["eligible_count"])) if valid_ext else None
    return rows, best_group, worst_group


def analyze_undercut_follow_through(
    setup: str = "undercuts",
    rule_id: str = "uc_real_ft",
    atr_mult: Optional[float] = None,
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
    universe: str = "trending",
    force_reload: bool = False,
) -> Dict[str, Any]:
    """Computes Undercut follow-through summary, categorizations, rolling trend, and event list."""
    t0 = time.time()
    setup_clean = (setup or "undercuts").strip().lower()
    if setup_clean not in SETUP_TO_UC_TYPE:
        setup_clean = "undercuts"
    uc_type_filter = SETUP_TO_UC_TYPE[setup_clean]

    rule_id_clean = (rule_id or "uc_real_ft").strip().lower()
    if rule_id_clean not in UNDERCUT_RULES:
        rule_id_clean = "uc_real_ft"
    rule_meta = UNDERCUT_RULES[rule_id_clean]

    default_mult = float(rule_meta.get("default_atr_mult", 2.0) or 2.0)
    atr_mult_clean = ep_ft._safe_float(atr_mult, default_mult)
    if atr_mult_clean is None or atr_mult_clean < 0.0:
        atr_mult_clean = default_mult

    group_by_clean = (group_by or "eff_group").strip().lower()
    if group_by_clean not in UC_GROUP_COL_MAP:
        group_by_clean = "eff_group"

    univ_clean = (universe or "trending").strip().lower()
    if univ_clean not in ("trending", "leaders", "stage2", "all"):
        univ_clean = "trending"

    df = get_undercut_events_df(force_reload=force_reload)
    if not df.empty and uc_type_filter != "all":
        df = df[df["uc_type"] == uc_type_filter].copy()
    else:
        df = df.copy()

    if not df.empty and univ_clean != "all":
        prim_col = "is_primary_all" if uc_type_filter == "all" else "is_primary_type"
        if prim_col in df.columns:
            df = df[df[prim_col] == True]  # noqa: E712
        if univ_clean == "trending":
            df = df[(df["is_trending"] == True) & (df["rs_score"] >= 65.0) & (df["dvol_m"] >= 25.0)]  # noqa: E712
        elif univ_clean == "leaders":
            df = df[(df["is_trending"] == True) & (df["rs_score"] >= 80.0) & (df["dvol_m"] >= 25.0)]  # noqa: E712
        elif univ_clean == "stage2":
            df = df[(df["stage2"] == True) & (df["rs_score"] >= 70.0) & (df["dvol_m"] >= 25.0)]  # noqa: E712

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
                + df["uc_subtype_label"].astype(str)
            ).str.lower()
            df = df[hay.str.contains(q_clean, regex=False)]

    df = _project_uc_rule_view(df, rule_id_clean, atr_mult_clean)
    summary = ep_ft._compute_summary(df, rule_meta)
    elig_df = df[df["has_enough_info"] == True] if not df.empty else df  # noqa: E712
    summary["unique_stocks"] = int(elig_df["symbol"].nunique()) if not elig_df.empty else 0
    if not elig_df.empty:
        s_ret = pd.to_numeric(elig_df["horizon_ret_pct"], errors="coerce").dropna()
        s_mfe = pd.to_numeric(elig_df["horizon_mfe_pct"], errors="coerce").dropna() if "horizon_mfe_pct" in elig_df.columns else pd.Series(dtype=float)
        summary["higher_pct"] = round(float((s_ret > 0).mean() * 100.0), 1) if not s_ret.empty else None
        summary["avg_mfe_pct"] = round(float(s_mfe.mean()), 2) if not s_mfe.empty else None
        summary["broke_pct"] = round(float((elig_df["outcome_detail"] == "violated_low").mean() * 100.0), 1)
    else:
        summary["higher_pct"] = None
        summary["avg_mfe_pct"] = None
        summary["broke_pct"] = None

    groups, best_group, worst_group = _compute_uc_groups(df, group_by_clean, rule_meta, min_group_n=min_group_n)
    timeseries = ep_ft._compute_timeseries(df, rolling_days=rolling_days, spy_dates=spy_dates)

    ev_df = df.copy()
    drill_clean = (drill_value or "").strip()
    gcol = UC_GROUP_COL_MAP[group_by_clean]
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

    h_bars = int(rule_meta["horizon_bars"])
    if rule_meta["mode"] == "horizon_atr":
        short_lbl = f"D+{h_bars} ≥ {atr_mult_clean:g}×ATR / Low Held"
    else:
        short_lbl = rule_meta["short_label"]

    return ep_ft._sanitize_for_json({
        "setup": setup_clean,
        "universe": univ_clean,
        "rule": {
            "id": rule_meta["id"],
            "name": rule_meta["name"],
            "short_label": short_lbl,
            "description": rule_meta["description"],
            "min_forward_bars": rule_meta["min_forward_bars"],
            "horizon_bars": h_bars,
            "mode": rule_meta["mode"],
            "has_atr_mult": bool(rule_meta.get("has_atr_mult", False)),
            "outcomes": rule_meta.get("outcomes", []),
        },
        "atr_mult": atr_mult_clean,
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


def _compute_uc_baselines(
    cohort: pd.DataFrame,
    as_of_ts: pd.Timestamp,
    cache_key: Tuple[str, str, float, float],
) -> Dict[str, Any]:
    with _UC_LOCK:
        cached = _UC_BASELINES_CACHE.get(cache_key)
    if cached is not None:
        return cached

    empty_res: Dict[str, Any] = {
        "snapshot_count": 0,
        "arrays": {},
        "quantiles": {},
        "ytd_peak_score": None,
        "ytd_peak_date": "",
        "gauge_4w_ago": None,
    }
    if cohort.empty or len(cohort) < 60:
        return empty_res

    s_real = cohort[cohort["real_settled_15d"] == True].copy()  # noqa: E712
    dt_s = pd.to_datetime(s_real["real_end_date"], errors="coerce")
    valid = dt_s.notna()
    if int(valid.sum()) < 40:
        return empty_res

    dt_arr = dt_s[valid].to_numpy(dtype="datetime64[ns]")
    od = np.argsort(dt_arr)
    dt_arr = dt_arr[od]
    v_idx = np.flatnonzero(valid.to_numpy())

    worked_v = (s_real["real_worked_15d"] == True).to_numpy(dtype=np.float64)[v_idx][od]  # noqa: E712
    ret_v = pd.to_numeric(s_real["real_ret_15d"], errors="coerce").to_numpy(dtype=np.float64)[v_idx][od]
    higher_v = np.where(np.isfinite(ret_v), (ret_v > 0).astype(np.float64), np.nan)

    def _cs(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        fin = np.isfinite(arr)
        return (
            np.concatenate(([0.0], np.cumsum(np.where(fin, arr, 0.0)))),
            np.concatenate(([0], np.cumsum(fin.astype(np.int64)))),
        )

    cs_worked = _cs(worked_v)
    cs_ret = _cs(ret_v)
    cs_higher = _cs(higher_v)

    min_ep = pd.to_datetime(cohort["entry_date"], errors="coerce").min()
    start_eval = max(pd.Timestamp("2020-05-01"), min_ep + pd.Timedelta(days=25))
    if start_eval > as_of_ts:
        start_eval = as_of_ts
    eval_dates = list(pd.date_range(start_eval, as_of_ts, freq="5B"))
    if as_of_ts not in eval_dates:
        eval_dates.append(as_of_ts)

    def _q(cs_pair: Tuple[np.ndarray, np.ndarray], hi_ns: np.datetime64, lb_days: int, mult: float = 100.0) -> float:
        lo = int(np.searchsorted(dt_arr, hi_ns - np.timedelta64(lb_days, "D"), side="left"))
        hi = int(np.searchsorted(dt_arr, hi_ns, side="right"))
        s, cnt = cs_pair
        n_v = int(cnt[hi] - cnt[lo])
        return ((float(s[hi] - s[lo]) / n_v) * mult) if n_v >= 20 else math.nan

    snap_dates: List[pd.Timestamp] = []
    cols: Dict[str, List[float]] = {"worked": [], "ret": [], "higher": []}
    for dt_t in eval_dates:
        hi_ns = np.datetime64(dt_t)
        w_v = _q(cs_worked, hi_ns, 25, 100.0)
        r_v = _q(cs_ret, hi_ns, 25, 1.0)
        h_v = _q(cs_higher, hi_ns, 25, 100.0)
        if any(math.isnan(v) for v in (w_v, r_v, h_v)):
            continue
        snap_dates.append(dt_t)
        cols["worked"].append(w_v)
        cols["ret"].append(r_v)
        cols["higher"].append(h_v)

    if len(snap_dates) < 10:
        return empty_res

    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}
    quantiles = {k: ep_ft._metric_quantiles(arr) for k, arr in arrays.items()}

    def _vp(arr: np.ndarray) -> np.ndarray:
        s = np.sort(arr)
        return (np.searchsorted(s, arr, side="right") / float(len(s))) * 100.0

    g_s = 0.55 * _vp(arrays["worked"]) + 0.45 * _vp(arrays["ret"])

    ytd_idx = [i for i, d in enumerate(snap_dates) if d.year == as_of_ts.year]
    ytd_peak_score = round(float(max(g_s[i] for i in ytd_idx)), 1) if ytd_idx else None
    ytd_peak_date = snap_dates[max(ytd_idx, key=lambda i: g_s[i])].strftime("%Y-%m-%d") if ytd_idx else ""

    cutoff_4w = as_of_ts - pd.Timedelta(days=28)
    prior_idx = [i for i, d in enumerate(snap_dates) if d <= cutoff_4w]
    gauge_4w_ago = round(float(g_s[prior_idx[-1]]), 1) if prior_idx else None

    result = {
        "snapshot_count": len(snap_dates),
        "arrays": arrays,
        "quantiles": quantiles,
        "ytd_peak_score": ytd_peak_score,
        "ytd_peak_date": ytd_peak_date,
        "gauge_4w_ago": gauge_4w_ago,
    }
    with _UC_LOCK:
        if len(_UC_BASELINES_CACHE) >= 32:
            _UC_BASELINES_CACHE.clear()
        _UC_BASELINES_CACHE[cache_key] = result
    return result


def _summarize_real_groups(
    settled_df: pd.DataFrame,
    group_mode: str = "all_groups",
    min_stocks: int = 3,
    min_tradeable_stocks: int = 4,
) -> List[Dict[str, Any]]:
    if settled_df.empty:
        return []

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    if group_mode == "spdr_sector":
        for _, row in settled_df.iterrows():
            name = str(row.get("spdr_sector") or "").strip()
            if not name or name in ("Unknown", "General", "Other / Unknown"):
                continue
            buckets.setdefault(name, []).append({
                "sym": row["symbol"],
                "worked": bool(row["real_worked_15d"]),
                "broke": bool(row["real_broke_15d"]),
                "ret": row["real_ret_15d"],
                "mfe": row["real_mfe_15d"],
            })
    else:
        has_all = "all_groups" in settled_df.columns
        for _, row in settled_df.iterrows():
            raw_gs = str(row.get("all_groups") if has_all else row.get("eff_group") or "")
            for name in [g.strip() for g in raw_gs.split("|") if g.strip()]:
                if name in ("Unknown", "General", "Other / Unknown"):
                    continue
                buckets.setdefault(name, []).append({
                    "sym": row["symbol"],
                    "worked": bool(row["real_worked_15d"]),
                    "broke": bool(row["real_broke_15d"]),
                    "ret": row["real_ret_15d"],
                    "mfe": row["real_mfe_15d"],
                })

    rows: List[Dict[str, Any]] = []
    for name, recs in buckets.items():
        stocks = len({r["sym"] for r in recs})
        if stocks < min_stocks:
            continue
        eps = len(recs)
        worked_pct = round(sum(1 for r in recs if r["worked"]) / eps * 100.0, 1)
        broke_pct = round(sum(1 for r in recs if r["broke"]) / eps * 100.0, 1)
        rets = [float(r["ret"]) for r in recs if r["ret"] is not None and math.isfinite(float(r["ret"]))]
        mfes = [float(r["mfe"]) for r in recs if r["mfe"] is not None and math.isfinite(float(r["mfe"]))]
        avg_ret = round(sum(rets) / len(rets), 2) if rets else 0.0
        higher_pct = round(sum(1 for x in rets if x > 0) / len(rets) * 100.0, 1) if rets else 0.0
        avg_mfe = round(sum(mfes) / len(mfes), 2) if mfes else 0.0

        if worked_pct >= 55.0 and avg_ret >= 1.5 and higher_pct >= 55.0:
            status = "Strong"
        elif worked_pct >= 45.0 and broke_pct <= 45.0 and avg_ret >= 0.0:
            status = "Grinding"
        elif worked_pct < 38.0 and (avg_ret < -1.5 or (broke_pct >= 65.0 and avg_ret < 0.5)):
            status = "Failing"
        elif avg_ret < -2.0 or (broke_pct >= 65.0 and avg_ret < 0.0):
            status = "Weak"
        else:
            status = "Mediocre"

        raw_score = worked_pct + 2.0 * avg_ret + 0.3 * higher_pct - 0.35 * broke_pct
        shrink = min(1.0, float(stocks) / float(min_tradeable_stocks))
        health = 50.0 + shrink * (raw_score - 50.0)
        is_thin = stocks < min_tradeable_stocks
        conf = "High" if stocks >= 8 else ("Medium" if not is_thin else "Thin")

        rows.append({
            "name": name,
            "kind": "sector" if group_mode == "spdr_sector" else "eff_group",
            "status": status,
            "health_score": round(health, 1),
            "stocks": stocks,
            "episodes": eps,
            "worked_pct": worked_pct,
            "broke_pct": broke_pct,
            "higher_pct": higher_pct,
            "avg_ret_pct": avg_ret,
            "avg_mfe_pct": avg_mfe,
            "is_thin_sample": is_thin,
            "sample_confidence": conf,
            # Backward-compat aliases
            "eligible_d10": eps,
            "eligible_d5": eps,
            "d10_2atr_pct": worked_pct,
            "d5_15atr_pct": worked_pct,
            "low_held_pct": round(100.0 - broke_pct, 1),
            "avg_d10_ret_pct": avg_ret,
            "exp3r_20d": round(avg_ret / 4.0, 2),
        })

    rows.sort(key=lambda r: (r["is_thin_sample"], -r["health_score"], -r["stocks"], -r["episodes"]))
    return rows


def compute_undercut_state_briefing(
    uc_type: str = "all",
    min_close_pos: float = 0.0,
    min_rs: float = 65.0,
    force_reload: bool = False,
) -> Dict[str, Any]:
    """Computes Two-Layer Reality Landscape Gauge (Broad Trending vs Working Themes + Lifecycle)."""
    t0 = time.time()
    ut = (uc_type or "all").strip().lower()
    if ut not in ("all", "ma", "gap", "pivot_low"):
        ut = "all"
    cpos = float(ep_ft._safe_float(min_close_pos, 0.0) or 0.0)
    mrs = float(ep_ft._safe_float(min_rs, 65.0) or 65.0)
    if mrs < 65.0:
        mrs = 65.0

    base_df = get_undercut_events_df(force_reload=force_reload)
    sig_str = json.dumps(_UC_EVENTS_SIG or {}, sort_keys=True)
    bkey = (f"{sig_str}:{ut}", ut, round(cpos, 4), round(mrs, 1))
    if not force_reload:
        with _UC_LOCK:
            cached = _UC_BRIEFING_CACHE.get(bkey)
        if cached is not None:
            return dict(cached)

    spy_dates = ep_ft._get_spy_trading_dates()
    if base_df.empty:
        return ep_ft._sanitize_for_json({
            "setup": "undercuts", "uc_type": ut, "as_of_date": "", "min_close_pos": cpos,
            "verdict": "SELECTIVE", "color": "amber", "headline": "No undercut history loaded.",
            "gauge": {"score": None, "fast_score": None, "swing_score": None, "tier": "SELECTIVE"},
            "action_guidance": {"sizing": "Wait for Data", "take_rules": [], "avoid_rules": []},
            "broad_stats": {}, "leader_stats": {},
            "horizons": {}, "by_type": {}, "lifecycle_insights": {},
            "leading_groups": [], "weak_groups": [], "watch_thin_groups": [],
            "leading_sectors": [], "weak_sectors": [], "takeaways": [],
        })

    as_of_ts = spy_dates[-1] if len(spy_dates) > 0 else pd.to_datetime(base_df["entry_date"]).max()
    as_of_str = as_of_ts.strftime("%Y-%m-%d")

    prim_col = "is_primary_all" if ut == "all" else "is_primary_type"
    pool = base_df[
        (base_df["is_trending"] == True)  # noqa: E712
        & (base_df["rs_score"] >= mrs)
        & (base_df["dvol_m"] >= 25.0)
    ].copy()
    if prim_col in pool.columns:
        pool = pool[pool[prim_col] == True]  # noqa: E712
    if ut != "all":
        pool = pool[pool["uc_type"] == ut]
    cohort = pool[pool["close_pos"] >= cpos].copy() if cpos > 0 else pool.copy()
    if len(cohort) < 60:
        cohort = pool.copy()

    baselines = _compute_uc_baselines(cohort, as_of_ts, (as_of_str, ut, round(cpos, 4), round(mrs, 1)))
    arrs = baselines["arrays"]

    # Primary recent rotation window: 25 calendar days (entry or early settlement within last 25d)
    entry_dt = pd.to_datetime(cohort["entry_date"], errors="coerce")
    recent_settled = cohort[
        (cohort["real_settled_15d"] == True)  # noqa: E712
        & (entry_dt >= as_of_ts - pd.Timedelta(days=25))
        & (entry_dt <= as_of_ts)
    ].copy()
    lb_used = 25
    if len(recent_settled) < 60:
        recent_settled = cohort[
            (cohort["real_settled_15d"] == True)  # noqa: E712
            & (entry_dt >= as_of_ts - pd.Timedelta(days=35))
            & (entry_dt <= as_of_ts)
        ].copy()
        lb_used = 35

    def _agg_stats(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {"n": 0, "stocks": 0, "worked_pct": None, "broke_pct": None, "higher_pct": None, "avg_ret_pct": None, "avg_mfe_pct": None}
        rets = pd.to_numeric(sub["real_ret_15d"], errors="coerce").dropna()
        mfes = pd.to_numeric(sub["real_mfe_15d"], errors="coerce").dropna()
        return {
            "n": int(len(sub)),
            "stocks": int(sub["symbol"].nunique()),
            "worked_pct": round(float((sub["real_worked_15d"] == True).mean() * 100.0), 1),  # noqa: E712
            "broke_pct": round(float((sub["real_broke_15d"] == True).mean() * 100.0), 1),  # noqa: E712
            "higher_pct": round(float((rets > 0).mean() * 100.0), 1) if not rets.empty else None,
            "avg_ret_pct": round(float(rets.mean()), 2) if not rets.empty else None,
            "avg_mfe_pct": round(float(mfes.mean()), 2) if not mfes.empty else None,
        }

    broad_stats = _agg_stats(recent_settled)
    broad_worked = float(broad_stats["worked_pct"] or 0.0)
    broad_ret = float(broad_stats["avg_ret_pct"] or 0.0)

    # Theme & Sector Health via consistent multi-theme attribution
    grp_rows = _summarize_real_groups(recent_settled, group_mode="all_groups", min_stocks=3, min_tradeable_stocks=4)
    sec_rows = _summarize_real_groups(recent_settled, group_mode="spdr_sector", min_stocks=4, min_tradeable_stocks=6)

    leading_groups = [r for r in grp_rows if (not r["is_thin_sample"]) and r["status"] in ("Strong", "Grinding")][:8]
    strong_groups = [r for r in leading_groups if r["status"] == "Strong"]
    watch_thin_groups = [r for r in grp_rows if r["is_thin_sample"] and r["status"] in ("Strong", "Grinding")][:5]
    weak_groups = [r for r in sorted(grp_rows, key=lambda x: (x["worked_pct"], x["avg_ret_pct"])) if (not r["is_thin_sample"]) and (r["status"] in ("Failing", "Weak") or r["avg_ret_pct"] < -2.0)][:6]

    leading_sectors = [r for r in sec_rows if (not r["is_thin_sample"]) and r["status"] in ("Strong", "Grinding")][:4]
    weak_sectors = [r for r in sorted(sec_rows, key=lambda x: (x["worked_pct"], x["avg_ret_pct"])) if (not r["is_thin_sample"]) and (r["status"] in ("Failing", "Weak") or r["avg_ret_pct"] < -1.5)][:4]

    strong_names = {r["name"] for r in strong_groups}
    work_names = {r["name"] for r in leading_groups} | strong_names
    has_all_col = "all_groups" in recent_settled.columns

    def _in_names(sub: pd.DataFrame, names: set) -> pd.Series:
        if sub.empty or not names:
            return pd.Series(False, index=sub.index)
        if has_all_col:
            return sub["all_groups"].astype(str).map(lambda x: any(g in names for g in x.split("|")))
        return sub["eff_group"].isin(names)

    leader_sub = recent_settled[_in_names(recent_settled, strong_names)] if strong_names else recent_settled[_in_names(recent_settled, work_names)]
    leader_stats = _agg_stats(leader_sub)
    leader_stats["theme_count"] = int(len(strong_groups))
    leader_worked = float(leader_stats["worked_pct"] or broad_worked)
    leader_ret = float(leader_stats["avg_ret_pct"] or broad_ret)
    leader_cnt = int(len(strong_groups))

    p_bw = ep_ft._pct_rank(arrs.get("worked"), broad_stats["worked_pct"])
    p_br = ep_ft._pct_rank(arrs.get("ret"), broad_stats["avg_ret_pct"])
    broad_pct_parts = [x for x in (p_bw, p_br) if x is not None]
    fast_score = round(sum(broad_pct_parts) / len(broad_pct_parts), 1) if broad_pct_parts else round(broad_worked, 1)
    swing_score = round(max(0.0, min(100.0, (leader_worked * 0.75) + (max(-10.0, leader_ret) * 2.5) + min(15.0, leader_cnt * 2.0))), 1)

    if broad_worked >= 55.0 and leader_worked >= 65.0 and broad_ret >= 1.5:
        tier, verdict, color = "BROAD TAILWIND", "FAVORABLE", "green"
        sizing = "Full Size (100% normal risk across trending pullbacks)"
        gauge_score = round(max(72.0, min(96.0, 0.5 * fast_score + 0.5 * swing_score + 12.0)), 1)
    elif leader_cnt >= 3 and leader_worked >= 56.0 and leader_ret >= 1.5:
        tier, verdict, color = "ROTATION / LEADERS", "SELECTIVE", "cyan"
        sizing = "Normal Size (75–100%) strictly inside Working Themes"
        gauge_score = round(max(52.0, min(71.5, 52.0 + 0.35 * (leader_worked - 55.0) + min(12.0, leader_cnt * 1.5))), 1)
    elif leader_cnt >= 1 and leader_worked >= 48.0:
        tier, verdict, color = "SELECTIVE", "SELECTIVE", "amber"
        sizing = "Small / Selective (25–50% only in top Strong themes)"
        gauge_score = round(max(30.0, min(51.5, 32.0 + 0.4 * (leader_worked - 48.0) + min(10.0, leader_cnt * 2.5))), 1)
    else:
        tier, verdict, color = "BROAD HEADWIND", "AVOID", "red"
        sizing = "Stand Aside / Pilot Size Only (0–25%)"
        gauge_score = round(max(6.0, min(29.5, 0.5 * fast_score)), 1)

    g4w = baselines.get("gauge_4w_ago")
    delta_4w = round(gauge_score - float(g4w), 1) if g4w is not None else None
    trend_4w = "Improving" if (delta_4w is not None and delta_4w >= 6.0) else ("Cooling" if (delta_4w is not None and delta_4w <= -6.0) else "Stable")

    # By-Type breakdown on full trending deduplicated pool (not restricted to single uc_type)
    type_pool = base_df[(base_df["is_trending"] == True) & (base_df["rs_score"] >= mrs) & (base_df["dvol_m"] >= 25.0) & (base_df["real_settled_15d"] == True)]  # noqa: E712
    if "is_primary_type" in type_pool.columns:
        type_pool = type_pool[type_pool["is_primary_type"] == True]  # noqa: E712
    if cpos > 0:
        type_pool = type_pool[type_pool["close_pos"] >= cpos]
    tp_dt = pd.to_datetime(type_pool["entry_date"], errors="coerce")
    by_type: Dict[str, Dict[str, Any]] = {}
    for t_key in ("ma", "gap", "pivot_low"):
        g_t = type_pool[(type_pool["uc_type"] == t_key) & (tp_dt >= as_of_ts - pd.Timedelta(days=lb_used)) & (tp_dt <= as_of_ts)]
        ts = _agg_stats(g_t)
        by_type[t_key] = {
            "label": UC_TYPE_LABELS[t_key],
            "n": ts["n"],
            "stocks": ts["stocks"],
            "worked_pct": ts["worked_pct"],
            "higher_pct": ts["higher_pct"],
            "broke_pct": ts["broke_pct"],
            "avg_ret_pct": ts["avg_ret_pct"],
            "avg_mfe_pct": ts["avg_mfe_pct"],
            # Compat keys
            "n10": ts["n"],
            "d10_2atr_pct": ts["worked_pct"],
            "low_held_pct": round(100.0 - float(ts["broke_pct"] or 0.0), 1) if ts["broke_pct"] is not None else None,
            "exp3r_20d": round(float(ts["avg_ret_pct"] or 0.0) / 4.0, 2) if ts["avg_ret_pct"] is not None else None,
        }

    # Conditioned Stock Lifecycle Readout (35d window for robust sample inside Working Themes & Market-Wide)
    life_pool = cohort[(cohort["real_settled_15d"] == True) & (entry_dt >= as_of_ts - pd.Timedelta(days=35)) & (entry_dt <= as_of_ts)]  # noqa: E712

    def _life_slice(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {}
        d52 = pd.to_numeric(sub["dist_52w_high"], errors="coerce").fillna(-99.0)
        r6m = pd.to_numeric(sub["ret_6m"], errors="coerce").fillna(0.0)
        specs = [
            ("Near 52W High (≤10% off)", d52 >= -10.0),
            ("Pullback Off High (10–25% off)", (d52 < -10.0) & (d52 >= -25.0)),
            ("Early Stage 2 (6M < 25%)", r6m < 25.0),
            ("Established Trend (6M ≥ 25%)", r6m >= 25.0),
        ]
        out_l: Dict[str, Any] = {}
        for lbl, mask in specs:
            st_l = _agg_stats(sub[mask])
            if st_l["n"] >= 6:
                out_l[lbl] = st_l
        return out_l

    mkt_life = _life_slice(life_pool)
    work_life_sub = life_pool[_in_names(life_pool, work_names)] if work_names else pd.DataFrame()
    work_life = _life_slice(work_life_sub)

    n52 = work_life.get("Near 52W High (≤10% off)")
    pb10 = work_life.get("Pullback Off High (10–25% off)")
    es2 = work_life.get("Early Stage 2 (6M < 25%)")
    est = work_life.get("Established Trend (6M ≥ 25%)")
    if work_life:
        best_s = max(work_life.items(), key=lambda kv: (kv[1]["worked_pct"] or 0.0, kv[1]["avg_ret_pct"] or 0.0))
        if n52 and es2:
            style_verdict = (
                f"Inside Working Themes: Near-52W High works {n52['worked_pct']:.0f}% ({n52['avg_ret_pct']:+.1f}%, {n52['higher_pct']:.0f}% higher) "
                f"· Early Stage 2 works {es2['worked_pct']:.0f}% ({es2['avg_ret_pct']:+.1f}%, {es2['higher_pct']:.0f}% higher)"
                + (f" · Deep 10–25% pullbacks {pb10['worked_pct']:.0f}% ({pb10['avg_ret_pct']:+.1f}%)" if pb10 else "")
            )
        else:
            style_verdict = f"Inside Working Themes: {best_s[0]} leads at {best_s[1]['worked_pct']:.0f}% worked ({best_s[1]['avg_ret_pct']:+.1f}%, n={best_s[1]['n']})"
    elif mkt_life:
        best_m = max(mkt_life.items(), key=lambda kv: (kv[1]["worked_pct"] or 0.0, kv[1]["avg_ret_pct"] or 0.0))
        style_verdict = f"Broad Trending Leaders: {best_m[0]} ({best_m[1]['worked_pct']:.0f}% worked, {best_m[1]['avg_ret_pct']:+.1f}%)"
    else:
        style_verdict = "Insufficient recent settled lifecycle sample"

    ytd_peak = baselines.get("ytd_peak_score")
    ytd_date = baselines.get("ytd_peak_date") or ""
    strong_grp_txt = ", ".join(f"{r['name']} ({r['worked_pct']:.0f}% worked, {r['avg_ret_pct']:+.1f}%, {r['stocks']} stocks)" for r in strong_groups[:4])
    grind_only = [r for r in leading_groups if r["status"] == "Grinding"]
    grind_grp_txt = ", ".join(f"{r['name']} ({r['worked_pct']:.0f}% worked, {r['stocks']} stocks)" for r in grind_only[:3])
    weak_grp_txt = ", ".join(f"{r['name']} ({r['worked_pct']:.0f}% worked, {r['avg_ret_pct']:+.1f}%)" for r in weak_groups[:4])

    if tier == "BROAD TAILWIND":
        headline = f"Broad pullback tailwind ({broad_worked:.0f}% worked across {broad_stats['stocks']} trending stocks, avg {broad_ret:+.1f}%) — buy pullbacks across leading trends."
    elif tier == "ROTATION / LEADERS":
        headline = (
            f"Rotation market: broad tape is mixed ({broad_worked:.0f}% worked, {broad_ret:+.1f}%), "
            f"but pullbacks in {leader_cnt} Working Themes work {leader_worked:.0f}% (avg {leader_ret:+.1f}%, {leader_stats['higher_pct']:.0f}% higher) — trade ONLY the leaders."
        )
    elif tier == "SELECTIVE":
        headline = f"Narrow / selective market ({broad_worked:.0f}% broad worked vs {leader_worked:.0f}% in {leader_cnt} Strong theme(s)) — keep size small and stick strictly to top themes."
    else:
        headline = f"Broad headwind ({broad_worked:.0f}% worked, {broad_ret:+.1f}% avg) — trending pullbacks are failing across almost all themes; stand aside."

    take_rules = [
        f"Trade pullbacks in Strong Working Themes: {strong_grp_txt}." if strong_grp_txt else (
            f"Selective Grinding themes only: {grind_grp_txt}." if grind_grp_txt else "No Strong working themes right now — stay in cash or pilot size."
        ),
        "Stick to stocks trending above 50 SMA (RS ≥ 65), enter on reclaim closes, and manage stops on a DAILY CLOSE below structural undercut low.",
    ]
    avoid_rules = [
        f"Avoid Weak / Broken themes: {weak_grp_txt}." if weak_grp_txt else "Avoid lagging stocks below 50 SMA or extended weak-theme names.",
        style_verdict,
    ]

    # Populate compatible horizons block (using 5d / 10d / real 15d on the SAME trending cohort)
    c5 = cohort[(cohort["d5_elig"] == True) & (entry_dt >= as_of_ts - pd.Timedelta(days=25)) & (entry_dt <= as_of_ts)]  # noqa: E712
    c10 = cohort[(cohort["d10_elig"] == True) & (entry_dt >= as_of_ts - pd.Timedelta(days=35)) & (entry_dt <= as_of_ts)]  # noqa: E712
    c20 = cohort[(cohort["d20_elig"] == True) & (entry_dt >= as_of_ts - pd.Timedelta(days=45)) & (entry_dt <= as_of_ts)]  # noqa: E712

    takeaways = [
        headline,
        style_verdict,
        f"Working: {strong_grp_txt or 'None'} | Broken: {weak_grp_txt or 'None'}",
    ]

    out_payload = ep_ft._sanitize_for_json({
        "setup": {v: k for k, v in SETUP_TO_UC_TYPE.items()}.get(ut, "undercuts"),
        "uc_type": ut,
        "as_of_date": as_of_str,
        "lookback_days": lb_used,
        "min_close_pos": cpos,
        "min_rs": mrs,
        "theme_basis": f"Trending Above 50 SMA · Deduped · Close Stop ({lb_used}d)",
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
            "trend_4w": trend_4w,
            "delta_4w": delta_4w,
            "ytd_peak_score": ytd_peak,
            "ytd_peak_date": ytd_date,
            "snapshot_count": baselines["snapshot_count"],
        },
        "action_guidance": {
            "sizing": sizing,
            "take_rules": take_rules,
            "avoid_rules": avoid_rules,
        },
        "horizons": {
            "d5_15d": {
                "ft_pct": round(float(((c5["d5_low_held"] == True) & (pd.to_numeric(c5["d5_max_ext_atr"], errors="coerce") >= 1.5 - 1e-9)).mean() * 100.0), 1) if not c5.empty else None,  # noqa: E712
                "low_held_pct": round(float((c5["d5_low_held"] == True).mean() * 100.0), 1) if not c5.empty else None,  # noqa: E712
                "avg_ret_pct": round(float(pd.to_numeric(c5["d5_ret_pct"], errors="coerce").dropna().mean()), 2) if not c5.empty else None,
                "eligible": int(len(c5)),
            },
            "d10_25d": {
                "ft_pct": round(float((c10["hit_20atr_10d"] == True).mean() * 100.0), 1) if not c10.empty else None,  # noqa: E712
                "low_held_pct": round(float((c10["d10_low_held"] == True).mean() * 100.0), 1) if not c10.empty else None,  # noqa: E712
                "avg_ret_pct": round(float(pd.to_numeric(c10["d10_ret_pct"], errors="coerce").dropna().mean()), 2) if not c10.empty else None,
                "eligible": int(len(c10)),
            },
            "d20_40d": {
                "ft_2atr_pct": round(float((c20["hit_20atr_20d"] == True).mean() * 100.0), 1) if not c20.empty else None,  # noqa: E712
                "ft_3r_pct": round(float((c20["hit_3r_eff_20d"] == True).mean() * 100.0), 1) if not c20.empty else None,  # noqa: E712
                "avg_real_r": round(float(pd.to_numeric(c20["real_r_3r_20d"], errors="coerce").dropna().mean()), 2) if not c20.empty else None,
                "avg_ret_pct": round(float(pd.to_numeric(c20["d20_ret_pct"], errors="coerce").dropna().mean()), 2) if not c20.empty else None,
                "eligible": int(len(c20)),
            },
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
        "takeaways": takeaways,
        "compute_ms": round((time.time() - t0) * 1000.0, 1),
    })
    with _UC_LOCK:
        if len(_UC_BRIEFING_CACHE) >= 32:
            _UC_BRIEFING_CACHE.clear()
        _UC_BRIEFING_CACHE[bkey] = out_payload
    return dict(out_payload)


def get_uc_ft_filter_context(uc_type: str = "all", min_close_pos: float = 0.0) -> Dict[str, Any]:
    """Extracts fast lookup sets from the live Undercut Landscape Gauge for filtering Port 8796 tabs."""
    st = compute_undercut_state_briefing(uc_type=uc_type, min_close_pos=min_close_pos)
    gauge = st.get("gauge") or {}
    act = st.get("action_guidance") or {}
    return {
        "uc_type": st.get("uc_type", "all"),
        "tier": str(gauge.get("tier") or "SELECTIVE"),
        "score": gauge.get("score"),
        "fast_score": gauge.get("fast_score"),
        "swing_score": gauge.get("swing_score"),
        "verdict": str(st.get("verdict") or "SELECTIVE"),
        "color": str(st.get("color") or "amber"),
        "as_of_date": str(st.get("as_of_date") or ""),
        "sizing": str(act.get("sizing") or ""),
        "strong_groups": {str(r["name"]).strip().lower() for r in st.get("leading_groups", []) if r.get("status") == "Strong"},
        "grinding_groups": {str(r["name"]).strip().lower() for r in st.get("leading_groups", []) if r.get("status") == "Grinding"},
        "weak_groups": {str(r["name"]).strip().lower() for r in st.get("weak_groups", []) if r.get("status") in ("Failing", "Weak") or float(r.get("avg_ret_pct") or 0) < -2.0},
        "thin_groups": {str(r["name"]).strip().lower() for r in st.get("watch_thin_groups", [])},
        "strong_sectors": {str(r["name"]) for r in st.get("leading_sectors", []) if r.get("status") == "Strong"},
        "grinding_sectors": {str(r["name"]) for r in st.get("leading_sectors", []) if r.get("status") == "Grinding"},
        "weak_sectors": {str(r["name"]) for r in st.get("weak_sectors", []) if r.get("status") in ("Failing", "Weak") or float(r.get("avg_ret_pct") or 0) < -1.5},
    }


def classify_uc_item_ft(item: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, str]:
    """Classifies one structural undercut item against live multi-theme Working/Weak group health."""
    sym = str(item.get("symbol") or "").strip().upper()
    sec_raw = str(item.get("sector") or "").strip()
    if not sec_raw or sec_raw.lower() == "unknown":
        sec_raw = str(labels.sector(sym) or "")
    spdr_code = labels.spdr_of(sec_raw) if sec_raw else None
    spdr_sector = ep_ft.SPDR_LABELS.get(spdr_code, "Other / Unknown") if spdr_code else "Other / Unknown"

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
        "ft_eff_group": eff_g,
        "ft_spdr_sector": spdr_sector,
    }


def matches_uc_ft_filter(
    ft_bucket: str,
    is_reclaim: bool,
    close_pos: float,
    rs_score: float,
    ft_filter: str,
    gauge_tier: str,
) -> bool:
    """Evaluates whether an undercut setup passes the requested live FT GUIDE filter."""
    f = (ft_filter or "all").strip().lower()
    if f in ("", "all"):
        return True
    cpos = 0.0 if close_pos is None else float(close_pos)
    rs = 0.0 if rs_score is None else float(rs_score)
    tier = (gauge_tier or "SELECTIVE").strip().upper()

    if f == "suggested":
        if tier in ("BROAD HEADWIND", "COLD"):
            return ft_bucket == "strong" and (bool(is_reclaim) or cpos >= 0.50) and rs >= 70.0
        if tier in ("SELECTIVE", "MEDIOCRE"):
            return ft_bucket == "strong" and rs >= 65.0
        if tier in ("ROTATION / LEADERS", "CONSTRUCTIVE"):
            return ft_bucket in ("strong", "grinding") and rs >= 65.0
        return ft_bucket != "avoid" and rs >= 65.0
    if f == "strong":
        return ft_bucket == "strong"
    if f == "strong_grinding":
        return ft_bucket in ("strong", "grinding")
    if f == "exclude_avoid":
        return ft_bucket != "avoid"
    if f == "avoid_only":
        return ft_bucket == "avoid"
    return True


UC_UNIVERSE_OPTIONS: List[Dict[str, str]] = [
    {"id": "trending", "label": "Trending Leaders (Above 50 SMA, RS ≥ 65, Deduped)"},
    {"id": "leaders", "label": "RS ≥ 80 Leaders (Above 50 SMA, Deduped)"},
    {"id": "stage2", "label": "Strict Stage 2 (RS ≥ 70, Deduped)"},
    {"id": "all", "label": "All Raw Triggers (Unfiltered)"},
]


def get_uc_meta() -> Dict[str, Any]:
    rules = [
        {
            "id": r["id"],
            "name": r["name"],
            "short_label": r["short_label"],
            "description": r["description"],
            "min_forward_bars": r["min_forward_bars"],
            "horizon_bars": r["horizon_bars"],
            "mode": r["mode"],
            "has_atr_mult": bool(r.get("has_atr_mult", False)),
            "default_atr_mult": r.get("default_atr_mult"),
            "supported_setups": r["supported_setups"],
            "outcomes": r.get("outcomes", []),
        }
        for r in UNDERCUT_RULES.values()
    ]
    return {
        "rules": rules,
        "group_by_dimensions": UC_GROUP_BY_DIMENSIONS,
        "universes": UC_UNIVERSE_OPTIONS,
    }
