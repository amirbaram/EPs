#!/usr/bin/env python3
"""hvc_screener.py — End-of-Day High Volume Close (HVC) Long Screener (pure yfinance + local datastore).

Two-stage funnel calibrated on historical HVC studies + PANW/TENB HVQ reclaim & peer clusters:
- Stage A (Local Baselines): Loads daily bars from `data/bars/` (strictly before today's session),
  filters out ETFs, futures, buyout pins, stale symbols, low-price (< $10) and illiquid names
  (< $15M 20d median dollar volume), and computes prior structural baselines (SMA50/200, ATR14,
  50d mean/median volume, HV20/HVQ/HV1/HVE & Pocket Pivot benchmarks, prior 10d range coil,
  prior 5d vol dry-up, extension, and theme/sector labels).
- Stage B (Live yfinance Two-Pass Fetch):
  * Pass 2A: Batched 1d snapshots (`period="5d", interval="1d"`) across the qualified universe to
    compute Peer/Theme sympathy clusters and spot green-body expansion / character-change reclaim
    candidates using regime-aware projected RVOL (gap vs. breakout curves).
  * Pass 2B: Batched 5m intraday bars (`period="1d", interval="5m"`) for Pass 2A survivors only,
    computing running VWAP control, afternoon HOD leadership, and back-loaded vs. front-loaded volume.
- Stage C (Qualification & Composite 0-100 Scoring): Ranks Tier A/B/C qualified HVCs and WATCH
  developing setups with entry style (EOD Starter vs. Day+1 Delayed Breakout), peer cluster context,
  and ATR-floored stops.

No Tiingo dependencies or API calls. Supports `--offline-date YYYY-MM-DD` for local replay.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import datastore
import labels
import universe

ET_TZ = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent
BARS_DIR = ROOT / "data" / "bars"
BARS_15M_DIR = ROOT / "data" / "bars_15m"
UNIVERSE_CSV = ROOT / "data" / "universe.csv"
RS_SCORES_PATH = ROOT / "data" / "simulations" / "rs_universe_scores.parquet"
INTRADAY_PROFILES_PATH = ROOT / "data" / "simulations" / "intraday_vol_profiles.parquet"
SNAPSHOT_PARQUET = ROOT / "data" / "simulations" / "hvc_eod_snapshot.parquet"
SNAPSHOT_JSON = ROOT / "data" / "simulations" / "hvc_eod_snapshot.json"

_GENERIC_THEMES = {"", "--", "general", "other", "misc"}
_PROFILE_CHECKPOINTS: tuple[int, ...] = tuple(range(15, 391, 15))
_INTRADAY_PROFILE_CACHE: dict[str, Any] = {"path": None, "mtime": None, "data": {}}

# Empirically calibrated 50-day universe mean intraday volume curve from data/bars_15m/
_BREAKOUT_VOL_CURVE: list[tuple[float, float]] = [
    (0, 0.0), (15, 0.089), (30, 0.133), (60, 0.215), (90, 0.286), (120, 0.351),
    (150, 0.410), (180, 0.464), (210, 0.515), (240, 0.567), (270, 0.618),
    (300, 0.670), (330, 0.728), (360, 0.800), (375, 0.849), (390, 1.0),
]

_GAP_VOL_CURVE: list[tuple[float, float]] = [
    (0, 0.0), (15, 0.11), (30, 0.19), (60, 0.30), (90, 0.38), (120, 0.45),
    (150, 0.51), (180, 0.56), (210, 0.61), (240, 0.66), (270, 0.71),
    (300, 0.76), (330, 0.80), (360, 0.86), (375, 0.91), (390, 1.0),
]


def _ramp(x: float | None, lo: float, hi: float) -> float:
    """Linearly map `x` from [lo, hi] onto [0.0, 1.0]."""
    if x is None or not math.isfinite(x):
        return 0.0
    if lo == hi:
        return 1.0 if x >= lo else 0.0
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


def _to_et_naive(dt_val: dt.datetime) -> dt.datetime:
    """Convert an aware or naive datetime to ET wall-clock naive datetime."""
    if dt_val.tzinfo is not None:
        return dt_val.astimezone(ET_TZ).replace(tzinfo=None)
    return dt_val


def session_volume_fraction(
    now_et: dt.datetime,
    gap_pct: float = 0.0,
    stock_curve: list[tuple[float, float]] | None = None,
) -> float:
    """Expected fraction of full-session volume traded by `now_et` (ET).

    Uses per-stock 50-day cumulative intraday curve when provided (taking `max(stock_frac, gap_frac)`
    on `gap_pct >= 4.0%` days), otherwise falls back to the calibrated 50-day universe/gap curve.
    Returns `1.0` on weekends or at/after 16:00 ET, and clamps at `0.05` early in RTH.
    """
    t = _to_et_naive(now_et)
    if t.weekday() >= 5:
        return 1.0
    mkt_open = t.replace(hour=9, minute=30, second=0, microsecond=0)
    mins = (t - mkt_open).total_seconds() / 60.0
    if mins >= 390.0:
        return 1.0
    if mins <= 5.0:
        return 0.05

    def _interp(curve: list[tuple[float, float]]) -> float:
        for (m0, f0), (m1, f1) in zip(curve, curve[1:]):
            if mins <= m1:
                if m1 <= m0:
                    return max(0.05, min(1.0, float(f1)))
                frac = f0 + (f1 - f0) * (mins - m0) / (m1 - m0)
                return max(0.05, min(1.0, float(frac)))
        return 1.0

    if stock_curve and len(stock_curve) >= 2:
        s_frac = _interp(stock_curve)
        if gap_pct >= 4.0:
            return max(s_frac, _interp(_GAP_VOL_CURVE))
        return s_frac

    return _interp(_GAP_VOL_CURVE if gap_pct >= 4.0 else _BREAKOUT_VOL_CURVE)


def is_quad_witching(d: dt.date) -> bool:
    """True on US equity quad-witching Fridays (3rd Friday of Mar/Jun/Sep/Dec)."""
    return d.weekday() == 4 and 15 <= d.day <= 21 and d.month in (3, 6, 9, 12)


def _load_universe_meta(universe_csv: Path = UNIVERSE_CSV) -> tuple[set[str], dict[str, str], dict[str, str]]:
    """Return (excluded_etf_or_future_syms, exchange_map, yf_symbol_map)."""
    excluded: set[str] = set(s.upper() for s in universe.CURATED_ETFS) | set(
        s.upper() for s in universe.FUTURES_SYMBOLS
    )
    exch_map: dict[str, str] = {}
    yf_map: dict[str, str] = {}
    if universe_csv.exists():
        try:
            u = pd.read_csv(universe_csv, keep_default_na=False)
            for _, row in u.iterrows():
                sym = str(row.get("symbol", "")).strip().upper()
                if not sym:
                    continue
                is_etf = str(row.get("etf", "")).strip().lower() in ("true", "1", "yes")
                if is_etf or universe.is_future(sym):
                    excluded.add(sym)
                exch = str(row.get("exchange", "")).strip().upper()
                if exch:
                    exch_map[sym] = exch
                yfs = str(row.get("yf_symbol", "")).strip().upper()
                if yfs:
                    yf_map[sym] = yfs
        except Exception:
            pass
    return excluded, exch_map, yf_map


def _load_rs_scores(rs_path: Path = RS_SCORES_PATH) -> dict[str, dict[str, Any]]:
    """Load precomputed RS & contraction metadata keyed by uppercase symbol."""
    out: dict[str, dict[str, Any]] = {}
    if not rs_path.exists():
        return out
    try:
        cols = [
            "symbol", "rs_score", "contraction_score", "contraction_tier",
            "is_buyout_pin", "sector", "theme", "is_etf",
        ]
        df = pd.read_parquet(rs_path)
        keep = [c for c in cols if c in df.columns]
        for rec in df[keep].to_dict(orient="records"):
            sym = str(rec.get("symbol", "")).strip().upper()
            if sym:
                out[sym] = rec
    except Exception:
        pass
    return out


def _get_spy_context(bars_dir: Path = BARS_DIR, cutoff_date: dt.date | None = None) -> dict[str, Any]:
    """Read local SPY bars strictly prior to `cutoff_date` for staleness & regime context."""
    spy_path = bars_dir / "SPY.parquet"
    ctx: dict[str, Any] = {
        "latest_local_date": None,
        "prev_close": None,
        "sma50": None,
        "ema20": None,
        "bull_50": None,
    }
    if not spy_path.exists():
        return ctx
    try:
        df = pd.read_parquet(spy_path).sort_index()
        df.index = pd.to_datetime(df.index)
        if cutoff_date is not None:
            df = df[df.index.date < cutoff_date]
        if df.empty:
            return ctx
        c = df["close"].astype(float)
        ctx["latest_local_date"] = df.index[-1].date()
        ctx["prev_close"] = float(c.iloc[-1])
        if len(c) >= 50:
            sma50 = float(c.rolling(50).mean().iloc[-1])
            ctx["sma50"] = sma50
            ctx["bull_50"] = bool(ctx["prev_close"] > sma50)
        if len(c) >= 20:
            ctx["ema20"] = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    except Exception:
        pass
    return ctx


def compute_baseline_from_df(
    df: pd.DataFrame,
    symbol: str,
    cutoff_date: dt.date,
    latest_mkt_date: dt.date | None = None,
    min_price: float = 2.0,
    min_dvol_m: float = 15.0,
    rs_meta: dict[str, Any] | None = None,
    exch_map: dict[str, str] | None = None,
    yf_map: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Compute strictly pre-session structural baselines for `symbol` prior to `cutoff_date`."""
    if df is None or df.empty:
        return None
    df = df.sort_index()
    idx_dates = pd.to_datetime(df.index).date
    hist = df[idx_dates < cutoff_date]
    if len(hist) < 60:
        return None

    last_dt = pd.Timestamp(hist.index[-1]).date()
    if latest_mkt_date is not None and (latest_mkt_date - last_dt).days > 10:
        return None

    if rs_meta and bool(rs_meta.get("is_buyout_pin", False)):
        return None

    c = hist["close"].to_numpy(dtype=float)
    h = hist["high"].to_numpy(dtype=float)
    l = hist["low"].to_numpy(dtype=float)
    v = hist["volume"].to_numpy(dtype=float)

    last_c = float(c[-1])
    if not math.isfinite(last_c) or last_c < min_price:
        return None

    dv20 = c[-20:] * v[-20:]
    med_dvol20_m = float(np.nanmedian(dv20)) / 1_000_000.0
    if not math.isfinite(med_dvol20_m) or med_dvol20_m < min_dvol_m:
        return None

    v50_slice = v[-50:] if len(v) >= 50 else v
    vol_avg50 = float(np.nanmean(v50_slice))
    vol_med50 = float(np.nanmedian(v50_slice))
    if not math.isfinite(vol_avg50) or vol_avg50 <= 0:
        return None
    if not math.isfinite(vol_med50) or vol_med50 <= 0:
        vol_med50 = vol_avg50

    vol_max20 = float(np.nanmax(v[-20:]))
    vol_max63 = float(np.nanmax(v[-63:])) if len(v) >= 63 else float(np.nanmax(v))
    vol_max252 = float(np.nanmax(v[-252:])) if len(v) >= 252 else float(np.nanmax(v))
    vol_max_all = float(np.nanmax(v))

    # Pocket pivot benchmark: max volume among down-close bars in last 10 settled sessions
    max_down_vol10 = 0.0
    if len(c) >= 11:
        c11 = c[-11:]
        v10 = v[-10:]
        down_mask = c11[1:] < c11[:-1]
        if np.any(down_mask):
            max_down_vol10 = float(np.nanmax(v10[down_mask]))

    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr14 = float(np.nanmean(tr[-14:]))
    if not math.isfinite(atr14) or atr14 <= 0:
        return None

    adr20_pct = float(np.nanmean((h[-20:] / np.maximum(l[-20:], 1e-9) - 1.0) * 100.0))
    sma50 = float(np.nanmean(c[-50:])) if len(c) >= 50 else float(np.nanmean(c))
    sma200 = float(np.nanmean(c[-200:])) if len(c) >= 200 else float("nan")
    sma200_rising = False
    if len(c) >= 220 and math.isfinite(sma200):
        sma200_prev20 = float(np.nanmean(c[-220:-20]))
        sma200_rising = bool(math.isfinite(sma200_prev20) and sma200 > sma200_prev20)

    s_c = pd.Series(c)
    ema10 = float(s_c.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20 = float(s_c.ewm(span=20, adjust=False).mean().iloc[-1])

    hi5 = float(np.nanmax(h[-5:]))
    hi20 = float(np.nanmax(h[-20:]))
    hi60 = float(np.nanmax(h[-60:])) if len(h) >= 60 else hi20
    hi252 = float(np.nanmax(h[-252:])) if len(h) >= 252 else float(np.nanmax(h))
    ath = float(np.nanmax(h))

    prior_10d_rng_pct = float((np.nanmax(h[-10:]) - np.nanmin(l[-10:])) / last_c * 100.0)
    prior_5d_ret_pct = float((last_c / c[-6] - 1.0) * 100.0) if len(c) >= 6 and c[-6] > 0 else 0.0
    prior_5d_vol_ratio = float(np.nanmean(v[-5:]) / vol_avg50)
    prev_ext_sma50_atr = float((last_c - sma50) / atr14)
    prev_stage2 = bool(math.isfinite(sma200) and last_c > sma50 and sma50 > sma200)

    sym_u = symbol.upper()
    yf_sym = (yf_map or {}).get(sym_u) or sym_u.replace(".", "-")
    exch = (exch_map or {}).get(sym_u, "NASDAQ")

    sector = (rs_meta or {}).get("sector") or labels.sector(sym_u) or "Unassigned"
    raw_themes = labels.themes(sym_u) or []
    themes_list = [str(t).strip() for t in raw_themes if str(t).strip().lower() not in _GENERIC_THEMES]
    theme = (rs_meta or {}).get("theme")
    if not theme or str(theme).strip().lower() in _GENERIC_THEMES:
        theme = ", ".join(themes_list[:2]) if themes_list else "--"

    return {
        "symbol": sym_u,
        "yf_symbol": yf_sym,
        "exchange": exch,
        "sector": str(sector),
        "theme": str(theme),
        "themes_list": themes_list,
        "rs_score": float(rs_meta["rs_score"]) if rs_meta and pd.notna(rs_meta.get("rs_score")) else None,
        "contraction_tier": str(rs_meta.get("contraction_tier")) if rs_meta and rs_meta.get("contraction_tier") else None,
        "contraction_score": float(rs_meta["contraction_score"]) if rs_meta and pd.notna(rs_meta.get("contraction_score")) else None,
        "last_local_date": last_dt.isoformat(),
        "last_local_close": last_c,
        "vol_avg50": vol_avg50,
        "vol_med50": vol_med50,
        "vol_max20": vol_max20,
        "vol_max63": vol_max63,
        "vol_max252": vol_max252,
        "vol_max_all": vol_max_all,
        "max_down_vol10": max_down_vol10,
        "med_dvol20_m": med_dvol20_m,
        "atr14": atr14,
        "adr20_pct": adr20_pct,
        "sma50": sma50,
        "sma200": sma200,
        "sma200_rising": sma200_rising,
        "ema10": ema10,
        "ema20": ema20,
        "hi5": hi5,
        "hi20": hi20,
        "hi60": hi60,
        "hi252": hi252,
        "ath": ath,
        "prior_10d_rng_pct": prior_10d_rng_pct,
        "prior_5d_ret_pct": prior_5d_ret_pct,
        "prior_5d_vol_ratio": prior_5d_vol_ratio,
        "prev_ext_sma50_atr": prev_ext_sma50_atr,
        "prev_stage2": prev_stage2,
    }


def _compute_single_intraday_profile(p: Path, lookback_days: int = 50) -> tuple[str, list[float]] | None:
    """Compute a single symbol's 50-day cumulative intraday volume fraction profile from 15m bars."""
    try:
        df = pd.read_parquet(p)
        if df.empty:
            return None
        vol_col = "volume" if "volume" in df.columns else ("Volume" if "Volume" in df.columns else None)
        if vol_col is None:
            return None
        idx = pd.to_datetime(df.index)
        if idx.tz is not None:
            idx = idx.tz_convert(ET_TZ).tz_localize(None)
        mins = idx.hour * 60 + idx.minute
        mask = (mins >= 9 * 60 + 30) & (mins < 16 * 60)
        if not np.any(mask):
            return None
        rth_idx = idx[mask]
        rth_vols = df.loc[mask, vol_col].to_numpy(dtype=float)
        rth_dates = rth_idx.date
        m_end = (rth_idx.hour * 60 + rth_idx.minute) - (9 * 60 + 30) + 15

        cps = np.asarray(_PROFILE_CHECKPOINTS, dtype=int)
        # Group consecutive rows by trading date (index is sorted, fallback sort if needed)
        if not rth_idx.is_monotonic_increasing:
            order = np.argsort(rth_idx)
            rth_dates = rth_dates[order]
            m_end = m_end[order]
            rth_vols = rth_vols[order]

        day_starts = np.flatnonzero(np.concatenate(([True], rth_dates[1:] != rth_dates[:-1])))
        day_ends = np.append(day_starts[1:], len(rth_dates))

        complete_days: list[tuple[np.ndarray, float]] = []
        for s_i, e_i in zip(day_starts, day_ends):
            dm = m_end[s_i:e_i]
            dv = rth_vols[s_i:e_i]
            if dm.size == 0 or int(dm.max()) < 375:
                continue
            valid_v = np.where(np.isfinite(dv) & (dv >= 0.0), dv, 0.0)
            tot = float(valid_v.sum())
            if tot <= 0.0:
                continue
            csum = np.cumsum(valid_v)
            # Cumulative volume at or before each 15m checkpoint
            pos = np.searchsorted(dm, cps, side="right") - 1
            cum_at_cp = np.where(pos >= 0, csum[np.maximum(pos, 0)], 0.0)
            complete_days.append((cum_at_cp, tot))

        recent = complete_days[-lookback_days:]
        if len(recent) < 10:
            return None
        cum_mat = np.vstack([x[0] for x in recent])
        mean_tot = float(np.mean([x[1] for x in recent]))
        if mean_tot <= 0.0:
            return None
        fracs = np.maximum.accumulate(np.clip(np.mean(cum_mat, axis=0) / mean_tot, 0.0, 1.0))
        fracs[-1] = 1.0
        return p.stem.upper(), [round(float(x), 4) for x in fracs]
    except Exception:
        return None


def build_intraday_vol_profiles(
    bars_15m_dir: Path = BARS_15M_DIR,
    out_path: Path = INTRADAY_PROFILES_PATH,
    lookback_days: int = 50,
    max_workers: int = 8,
) -> dict[str, list[tuple[float, float]]]:
    """Build and persist per-symbol 50-day time-of-day volume curves from `data/bars_15m/`."""
    if not bars_15m_dir.exists():
        return {}
    files = sorted(bars_15m_dir.glob("*.parquet"))
    if not files:
        return {}

    cols = ["symbol"] + [f"m{cp:03d}" for cp in _PROFILE_CHECKPOINTS]
    records: list[dict[str, Any]] = []
    profiles: dict[str, list[tuple[float, float]]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(lambda fp: _compute_single_intraday_profile(fp, lookback_days), files):
            if res is None:
                continue
            sym, fracs = res
            profiles[sym] = [(0.0, 0.0)] + [
                (float(cp), float(val)) for cp, val in zip(_PROFILE_CHECKPOINTS, fracs)
            ]
            row = {"symbol": sym}
            for cp, val in zip(_PROFILE_CHECKPOINTS, fracs):
                row[f"m{cp:03d}"] = val
            records.append(row)

    if records:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(f".{uuid.uuid4().hex}.parquet")
        pd.DataFrame(records, columns=cols).to_parquet(tmp_path, index=False)
        os.replace(tmp_path, out_path)
        try:
            _INTRADAY_PROFILE_CACHE["path"] = str(out_path)
            _INTRADAY_PROFILE_CACHE["mtime"] = out_path.stat().st_mtime
            _INTRADAY_PROFILE_CACHE["data"] = profiles
        except Exception:
            pass
    return profiles


def _load_intraday_vol_profiles(
    profiles_path: Path | None = INTRADAY_PROFILES_PATH,
) -> dict[str, list[tuple[float, float]]]:
    """Load cached per-symbol intraday cumulative volume fraction curves."""
    if profiles_path is None or not profiles_path.exists():
        return {}
    try:
        mtime = profiles_path.stat().st_mtime
        p_str = str(profiles_path)
        if _INTRADAY_PROFILE_CACHE["path"] == p_str and _INTRADAY_PROFILE_CACHE["mtime"] == mtime:
            return _INTRADAY_PROFILE_CACHE["data"]
        df = pd.read_parquet(profiles_path)
        cp_cols = [f"m{cp:03d}" for cp in _PROFILE_CHECKPOINTS]
        if "symbol" not in df.columns or not all(c in df.columns for c in cp_cols):
            return {}
        out: dict[str, list[tuple[float, float]]] = {}
        syms = df["symbol"].astype(str).str.upper().tolist()
        vals = df[cp_cols].to_numpy(dtype=float)
        for sym, row_vals in zip(syms, vals):
            pts = [(0.0, 0.0)]
            for cp, v in zip(_PROFILE_CHECKPOINTS, row_vals):
                pts.append((float(cp), float(v)))
            out[sym] = pts
        _INTRADAY_PROFILE_CACHE["path"] = p_str
        _INTRADAY_PROFILE_CACHE["mtime"] = mtime
        _INTRADAY_PROFILE_CACHE["data"] = out
        return out
    except Exception:
        return {}


def build_local_baselines(
    cutoff_date: dt.date,
    min_price: float = 2.0,
    min_dvol_m: float = 15.0,
    bars_dir: Path = BARS_DIR,
    universe_csv: Path = UNIVERSE_CSV,
    rs_path: Path = RS_SCORES_PATH,
    profiles_path: Path | None = INTRADAY_PROFILES_PATH,
    max_workers: int = 8,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build Stage A baselines across `bars_dir` strictly prior to `cutoff_date`."""
    # Pre-load label and intraday profile caches on main thread before spawning worker threads
    labels.load()
    vol_profiles = _load_intraday_vol_profiles(profiles_path)
    excluded, exch_map, yf_map = _load_universe_meta(universe_csv)
    rs_map = _load_rs_scores(rs_path)
    spy_ctx = _get_spy_context(bars_dir, cutoff_date=cutoff_date)
    latest_mkt_date = spy_ctx.get("latest_local_date")

    files = sorted(bars_dir.glob("*.parquet"))

    def _worker(p: Path) -> dict[str, Any] | None:
        sym = p.stem.upper()
        if sym in excluded or universe.is_future(sym):
            return None
        rm = rs_map.get(sym)
        if rm and bool(rm.get("is_etf", False)):
            return None
        try:
            df = pd.read_parquet(p)
        except Exception:
            return None
        return compute_baseline_from_df(
            df=df,
            symbol=sym,
            cutoff_date=cutoff_date,
            latest_mkt_date=latest_mkt_date,
            min_price=min_price,
            min_dvol_m=min_dvol_m,
            rs_meta=rm,
            exch_map=exch_map,
            yf_map=yf_map,
        )

    baselines: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_worker, files):
            if res is not None:
                if res["symbol"] in vol_profiles:
                    res["vol_curve"] = vol_profiles[res["symbol"]]
                baselines[res["symbol"]] = res

    return baselines, spy_ctx


def compute_peer_clusters(
    baselines: dict[str, dict[str, Any]],
    all_live_bars: dict[str, dict[str, Any]],
    now_et: dt.datetime,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Compute theme & sector peer confirmation across all available daily bars.

    Returns (per_symbol_peer_ctx, hot_clusters_summary).
    """
    group_members: dict[str, set[str]] = {}
    sym_groups: dict[str, list[str]] = {}

    for sym, b in baselines.items():
        if sym not in all_live_bars:
            continue
        themes_list = b.get("themes_list") or []
        groups = list(themes_list)
        sec = str(b.get("sector") or "").strip()
        if not groups and sec and sec.lower() not in ("unassigned", "--"):
            groups = [sec]
        sym_groups[sym] = groups
        for g in groups:
            group_members.setdefault(g, set()).add(sym)

    strong_stats: dict[str, dict[str, Any]] = {}
    hvc_peers: set[str] = set()

    for sym, bar in all_live_bars.items():
        b = baselines.get(sym)
        if not b:
            continue
        o, h, l, c, v = bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]
        pc = bar.get("prev_close") or b["last_local_close"]
        if pc <= 0 or o <= 0 or h <= l or c <= o:
            continue
        chg_pct = (c / pc - 1.0) * 100.0
        body_pct = (c / o - 1.0) * 100.0
        dcr = (c - l) / (h - l)
        gap_pct = (o / pc - 1.0) * 100.0
        bar_et = bar.get("fetched_at_et") or now_et
        frac = session_volume_fraction(bar_et, gap_pct=gap_pct, stock_curve=b.get("vol_curve"))
        proj_vol = v / frac
        v50 = float(b["vol_avg50"])
        proj_rvol = proj_vol / v50 if v50 > 0 else 0.0
        proj_hv20 = proj_vol > float(b.get("vol_max20") or 1e18)
        proj_hv63 = proj_vol > float(b["vol_max63"])
        mdv10 = float(b.get("max_down_vol10") or 0.0)
        pocket_pivot = mdv10 > 0 and proj_vol > mdv10 and proj_rvol >= 1.15

        if chg_pct >= 3.0 and body_pct >= 2.0 and dcr >= 0.72 and proj_rvol >= 1.0:
            strong_stats[sym] = {"symbol": sym, "chg_pct": chg_pct, "eff_rvol": proj_rvol}
            if proj_rvol >= 1.5 or proj_hv20 or proj_hv63 or pocket_pivot:
                hvc_peers.add(sym)

    # Summarize every group
    group_summaries: dict[str, dict[str, Any]] = {}
    for g, members in group_members.items():
        total_liq = len(members)
        if total_liq < 2:
            continue
        strong_in_g = sorted(
            (strong_stats[s] for s in members if s in strong_stats),
            key=lambda x: -x["chg_pct"],
        )
        hvc_in_g = [s for s in members if s in hvc_peers]
        group_summaries[g] = {
            "group": g,
            "total_liquid": total_liq,
            "strong_count": len(strong_in_g),
            "hvc_count": len(hvc_in_g),
            "breadth_pct": round(len(strong_in_g) / total_liq * 100.0, 1),
            "strong_syms": strong_in_g,
        }

    # Attach best confirming group to each symbol (excluding self)
    per_sym_ctx: dict[str, dict[str, Any]] = {}
    for sym, groups in sym_groups.items():
        best: dict[str, Any] | None = None
        best_key = (-1, -1, -1.0)
        for g in groups:
            gs = group_summaries.get(g)
            if not gs:
                continue
            others_strong = [x for x in gs["strong_syms"] if x["symbol"] != sym]
            others_hvc = sum(1 for m in group_members[g] if m != sym and m in hvc_peers)
            n_str = len(others_strong)
            key = (n_str, others_hvc, gs["breadth_pct"])
            if key > best_key:
                best_key = key
                examples = ", ".join(f"{x['symbol']} {x['chg_pct']:+.1f}%" for x in others_strong[:3])
                best = {
                    "peer_group": g,
                    "peer_strong_count": n_str,
                    "peer_hvc_count": others_hvc,
                    "peer_breadth_pct": gs["breadth_pct"],
                    "peer_examples": examples or "--",
                }
        if best is not None:
            per_sym_ctx[sym] = best

    hot_clusters = [
        {
            "group": gs["group"],
            "strong_count": gs["strong_count"],
            "hvc_count": gs["hvc_count"],
            "total_liquid": gs["total_liquid"],
            "breadth_pct": gs["breadth_pct"],
            "top_tickers": ", ".join(f"{x['symbol']}({x['chg_pct']:+.1f}%)" for x in gs["strong_syms"][:5]),
        }
        for gs in group_summaries.values()
        if gs["strong_count"] >= 3
    ]
    hot_clusters.sort(key=lambda c: (-c["strong_count"], -c["hvc_count"], -c["breadth_pct"]))

    return per_sym_ctx, hot_clusters


def _extract_ticker_frame(data: pd.DataFrame, yf_sym: str, n_batch: int) -> pd.DataFrame | None:
    """Handle both single-ticker flat DataFrames and multi-ticker MultiIndex from `yf.download`."""
    if data is None or data.empty:
        return None
    if not isinstance(data.columns, pd.MultiIndex):
        return data if n_batch == 1 else None
    lvl0 = set(data.columns.get_level_values(0))
    if yf_sym in lvl0:
        return data[yf_sym]
    lvl1 = set(data.columns.get_level_values(1))
    if yf_sym in lvl1:
        return data.xs(yf_sym, axis=1, level=1)
    return None


def _normalize_yf_cols(sub: pd.DataFrame) -> pd.DataFrame:
    """Lowercase OHLCV column names on a sliced yfinance frame."""
    out = sub.copy()
    out.columns = [str(c).lower() for c in out.columns]
    return out


def _download_yf_batches(
    yf_syms: list[str],
    period: str,
    interval: str,
    batch_size: int,
    prepost: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Download batched yfinance bars with thread-safe caches and single retry per failed batch."""
    import yfinance as yf

    datastore.configure_yfinance_safe()
    out: dict[str, pd.DataFrame] = {}
    total_batches = max(1, math.ceil(len(yf_syms) / max(1, batch_size))) if yf_syms else 0
    for b_idx, i in enumerate(range(0, len(yf_syms), batch_size), start=1):
        batch = yf_syms[i:i + batch_size]
        data = None
        for attempt in range(2):
            try:
                data = yf.download(
                    tickers=" ".join(batch),
                    period=period,
                    interval=interval,
                    group_by="ticker",
                    auto_adjust=False,
                    threads=min(32, len(batch)),
                    progress=False,
                    prepost=prepost,
                )
                if data is not None and not data.empty:
                    break
            except Exception:
                if attempt == 0:
                    time.sleep(1.5)
        if data is not None and not data.empty:
            batch_et = _to_et_naive(dt.datetime.now(ET_TZ))
            for yfs in batch:
                sub = _extract_ticker_frame(data, yfs, len(batch))
                if sub is None or sub.empty:
                    continue
                sub = _normalize_yf_cols(sub).dropna(subset=["close"])
                if not sub.empty:
                    sub.attrs["fetched_at_et"] = batch_et
                    out[yfs] = sub
        if progress_cb is not None:
            progress_cb({"batch": b_idx, "total_batches": total_batches, "fetched": len(out)})
    return out


def compute_intraday_tape_metrics(df_5m: pd.DataFrame, session_date: dt.date) -> dict[str, Any] | None:
    """Compute running VWAP control, afternoon HOD leadership, and late-volume pace from 5m bars."""
    if df_5m is None or df_5m.empty:
        return None
    sub = _normalize_yf_cols(df_5m).sort_index()
    idx = pd.to_datetime(sub.index)
    if idx.tz is not None:
        idx = idx.tz_convert(ET_TZ).tz_localize(None)
    sub.index = idx

    mins_of_day = sub.index.hour * 60 + sub.index.minute
    mask = (sub.index.date == session_date) & (mins_of_day >= 9 * 60 + 30) & (mins_of_day < 16 * 60)
    rth = sub.loc[mask].dropna(subset=["open", "high", "low", "close", "volume"])
    if rth.empty:
        return None

    rth_open = float(rth["open"].iloc[0])
    rth_high = float(rth["high"].max())
    rth_low = float(rth["low"].min())
    rth_last = float(rth["close"].iloc[-1])
    vol = rth["volume"].to_numpy(dtype=float)
    rth_cum_vol = float(np.nansum(vol))
    if rth_cum_vol <= 0:
        return None

    tp = ((rth["high"] + rth["low"] + rth["close"]) / 3.0).to_numpy(dtype=float)
    cum_vp = np.nancumsum(tp * vol)
    cum_v = np.nancumsum(vol)
    run_vwap = np.where(cum_v > 0, cum_vp / cum_v, np.nan)
    vwap = float(run_vwap[-1]) if math.isfinite(run_vwap[-1]) else rth_last
    last_vs_vwap_pct = ((rth_last / vwap) - 1.0) * 100.0 if vwap > 0 else 0.0

    rth_mins = rth.index.hour * 60 + rth.index.minute
    ctrl_mask = rth_mins >= (10 * 60 + 30) if int(rth_mins[-1]) >= 11 * 60 else np.ones(len(rth), dtype=bool)
    c_arr = rth["close"].to_numpy(dtype=float)
    above_vwap_pct = float(np.mean(c_arr[ctrl_mask] > run_vwap[ctrl_mask])) if np.any(ctrl_mask) else 1.0

    am_mask = rth_mins < 12 * 60
    pm_mask = rth_mins >= 12 * 60
    pm_new_high: bool | None = None
    if np.any(am_mask) and np.any(pm_mask):
        am_hi = float(rth["high"].to_numpy(dtype=float)[am_mask].max())
        pm_hi = float(rth["high"].to_numpy(dtype=float)[pm_mask].max())
        pm_new_high = bool(pm_hi >= am_hi * 0.998)

    last_ts = rth.index[-1]
    cutoff_60m = last_ts - pd.Timedelta(minutes=55)
    rec_mask = rth.index >= cutoff_60m
    recent_60m_vol_share = float(np.nansum(vol[rec_mask]) / rth_cum_vol)
    recent_60m_drift_pct = (
        float((rth_last / float(rth.loc[rec_mask, "open"].iloc[0]) - 1.0) * 100.0)
        if np.any(rec_mask) and float(rth.loc[rec_mask, "open"].iloc[0]) > 0
        else 0.0
    )

    elapsed_mins = max(30.0, float(int(rth_mins[-1]) - (9 * 60 + 30) + 5))
    if elapsed_mins <= 90.0:
        late_vol_ratio = 1.0
    else:
        expected_60m_share = min(0.65, 60.0 / elapsed_mins)
        late_vol_ratio = float(recent_60m_vol_share / expected_60m_share) if expected_60m_share > 0 else 1.0
        if int(rth_mins[-1]) >= 15 * 60:
            last_hr_share = float(np.nansum(vol[rth_mins >= 15 * 60]) / rth_cum_vol)
            if last_hr_share < 0.12 and int(rth_mins[-1]) >= 15 * 60 + 25:
                late_vol_ratio = min(late_vol_ratio, 0.45)

    return {
        "rth_open": rth_open,
        "rth_high": rth_high,
        "rth_low": rth_low,
        "rth_last": rth_last,
        "rth_cum_vol": rth_cum_vol,
        "last_bar_ts": last_ts.isoformat(),
        "vwap": vwap,
        "last_vs_vwap_pct": last_vs_vwap_pct,
        "above_vwap_pct": above_vwap_pct,
        "pm_new_high": pm_new_high,
        "recent_60m_vol_share": recent_60m_vol_share,
        "recent_60m_drift_pct": recent_60m_drift_pct,
        "late_vol_ratio": late_vol_ratio,
    }


def evaluate_hvc_candidate(
    baseline: dict[str, Any],
    live_bar: dict[str, Any],
    intraday: dict[str, Any] | None,
    now_et: dt.datetime,
    spy_ctx: dict[str, Any] | None = None,
    peer_ctx: dict[str, Any] | None = None,
    min_rvol: float = 1.5,
    min_dcr: float = 0.70,
    min_chg_pct: float = 0.0,
    allow_gap_down_reversal: bool = False,
) -> dict[str, Any] | None:
    """Pure, deterministic evaluation of one HVC candidate (qualification, score, trade plan)."""
    if intraday is not None:
        open_px = float(intraday["rth_open"])
        high_px = max(float(live_bar["high"]), float(intraday["rth_high"]))
        low_px = min(float(live_bar["low"]), float(intraday["rth_low"]))
        last_px = float(intraday["rth_last"])
        cum_vol = max(float(live_bar["volume"]), float(intraday["rth_cum_vol"]))
    else:
        open_px = float(live_bar["open"])
        high_px = float(live_bar["high"])
        low_px = float(live_bar["low"])
        last_px = float(live_bar["close"])
        cum_vol = float(live_bar["volume"])

    prev_close = float(live_bar.get("prev_close") or baseline["last_local_close"])
    if prev_close <= 0 or open_px <= 0 or last_px <= 0 or high_px <= low_px:
        return None

    # Mandatory green RTH body: gap-and-fade red candles are toxic (-0.226R historically)
    if last_px <= open_px:
        return None

    chg_pct = (last_px / prev_close - 1.0) * 100.0
    gap_pct = (open_px / prev_close - 1.0) * 100.0
    body_pct = (last_px / open_px - 1.0) * 100.0
    is_gap_down_reversal = bool(
        allow_gap_down_reversal and chg_pct > 0.0 and body_pct >= min_chg_pct and chg_pct < min_chg_pct
    )
    if min_chg_pct > 0.0 and chg_pct < min_chg_pct and not is_gap_down_reversal:
        return None

    dcr = (last_px - low_px) / (high_px - low_px)
    dcr_dev_floor = max(0.60, min_dcr - 0.08)
    if dcr < dcr_dev_floor:
        return None

    bar_et = live_bar.get("fetched_at_et") or now_et
    vol_frac = session_volume_fraction(bar_et, gap_pct=gap_pct, stock_curve=baseline.get("vol_curve"))
    proj_vol = cum_vol / vol_frac
    vol_avg50 = float(baseline["vol_avg50"])
    vol_med50 = float(baseline.get("vol_med50") or vol_avg50)
    raw_rvol = cum_vol / vol_avg50 if vol_avg50 > 0 else 0.0
    proj_rvol = proj_vol / vol_avg50 if vol_avg50 > 0 else 0.0
    med_rvol = proj_vol / vol_med50 if vol_med50 > 0 else proj_rvol
    # Gate strictly on 50-day mean time-matched RVOL (matching TradingView RVOL), keep med_rvol for diagnostics
    eff_rvol = proj_rvol

    vol_max20 = float(baseline.get("vol_max20") or baseline["vol_max63"])
    max_down_vol10 = float(baseline.get("max_down_vol10") or 0.0)
    proj_hv20 = bool(proj_vol > vol_max20)
    proj_hv63 = bool(proj_vol > float(baseline["vol_max63"]))
    proj_hv252 = bool(proj_vol > float(baseline["vol_max252"]))
    proj_hve = bool(proj_vol > float(baseline["vol_max_all"]))
    pocket_pivot = bool(max_down_vol10 > 0 and proj_vol > max_down_vol10 and proj_rvol >= 1.15)

    p_ctx = peer_ctx or {}
    peer_group = str(p_ctx.get("peer_group") or "--")
    peer_strong_count = int(p_ctx.get("peer_strong_count") or 0)
    peer_hvc_count = int(p_ctx.get("peer_hvc_count") or 0)
    peer_breadth_pct = float(p_ctx.get("peer_breadth_pct") or 0.0)
    peer_examples = str(p_ctx.get("peer_examples") or "--")

    med_dvol20_m = float(baseline["med_dvol20_m"])
    rvol_req = min_rvol
    peer_cluster_ignition = (
        peer_strong_count >= 3
        and body_pct >= 4.0
        and dcr >= 0.80
        and (proj_hv20 or (pocket_pivot and proj_rvol >= max(1.25, min_rvol * 0.85)))
    )
    vol_passes_strict = (
        (proj_rvol >= rvol_req)
        or proj_hv63
        or peer_cluster_ignition
    )
    dev_rvol_floor = max(1.15, min_rvol * 0.80)
    vol_passes_dev = (
        (proj_rvol >= dev_rvol_floor)
        or proj_hv20
        or proj_hv63
    )
    if not vol_passes_dev:
        return None

    atr14 = float(baseline["atr14"])
    adr20_pct = float(baseline.get("adr20_pct") or 4.0)
    bar_rng_atr = (high_px - low_px) / atr14 if atr14 > 0 else 0.0

    flags: list[str] = []
    t_naive = _to_et_naive(bar_et)
    if t_naive.weekday() < 5 and (t_naive.hour * 60 + t_naive.minute) < (15 * 60 + 15):
        flags.append("EARLY_SESSION")
    if is_quad_witching(t_naive.date()):
        flags.append("QUAD_WITCHING")
    if spy_ctx and spy_ctx.get("bull_50") is False:
        flags.append("SPY_BELOW_50SMA")
    if peer_strong_count >= 3:
        flags.append("PEER_CLUSTER")
    if gap_pct < -0.5 and chg_pct < max(min_chg_pct, 2.0) and body_pct >= 2.0:
        flags.append("GAP_DOWN_REVERSAL")
    if bar_rng_atr < 1.1:
        flags.append("NARROW_BAR")
    elif bar_rng_atr >= 4.0:
        flags.append("WIDE_CLIMAX")

    pinned_low_range = bool(dcr >= 0.97 and bar_rng_atr < 1.3)
    if dcr >= 0.97:
        flags.append("PINNED_HOD")

    if vol_passes_strict and dcr >= min_dcr and not pinned_low_range:
        status = "QUALIFIED"
    else:
        status = "DEVELOPING"

    sma50 = float(baseline["sma50"])
    sma200 = float(baseline["sma200"])
    sma200_rising = bool(baseline.get("sma200_rising", False))
    ema10 = float(baseline["ema10"])
    stage2 = bool(math.isfinite(sma200) and last_px > sma50 and sma50 > sma200)
    above_rising_200 = bool(math.isfinite(sma200) and last_px > sma200 and sma200_rising)

    hi5 = float(baseline.get("hi5") or baseline["hi20"])
    brk_5d = bool(last_px > hi5)
    brk_20d = bool(last_px > float(baseline["hi20"]))
    brk_60d = bool(last_px > float(baseline["hi60"]))
    brk_252d = bool(last_px > float(baseline["hi252"]))
    off_hi252_pct = ((last_px / float(baseline["hi252"])) - 1.0) * 100.0 if baseline["hi252"] > 0 else 0.0

    reclaim_ema10 = bool(prev_close < ema10 and last_px > ema10)
    reclaim_sma50 = bool(prev_close < sma50 and last_px > sma50)
    is_character_change_reclaim = bool(
        ((above_rising_200 and (reclaim_ema10 or reclaim_sma50)) or (reclaim_sma50 and proj_hv63))
        and brk_5d
        and body_pct >= 3.0
        and gap_pct < 4.0
        and dcr >= 0.80
    )

    prev_ext = float(baseline["prev_ext_sma50_atr"])
    live_ext = (last_px - sma50) / atr14 if atr14 > 0 else prev_ext
    prior_10d_rng = float(baseline["prior_10d_rng_pct"])
    prior_5d_vol_ratio = float(baseline["prior_5d_vol_ratio"])
    rs_score = baseline.get("rs_score")

    if prev_ext >= 3.0:
        flags.append("EXTENDED")
    if live_ext >= 4.5:
        flags.append("LIVE_EXTENDED")
    # Normalize prior 10-day range by ADR20 across all archetypes so high-ADR leaders aren't penalized
    rng_adr_ratio = prior_10d_rng / max(adr20_pct, 1.5)
    is_loose_base = bool(rng_adr_ratio > 5.5 and prior_10d_rng > 20.0)
    if is_loose_base:
        flags.append("LOOSE_BASE")

    # Archetype classification
    if gap_pct >= 4.0 and (proj_hv252 or proj_rvol >= 3.0):
        archetype = "EP / Gap HVC"
    elif stage2 and prev_ext < 2.5 and (brk_60d or brk_252d or (brk_20d and prior_10d_rng <= 15.0)):
        archetype = "Stage2 Fresh Breakout"
    elif is_character_change_reclaim and (proj_hv63 or peer_strong_count >= 2):
        archetype = "Cluster Reclaim HVC"
    elif is_character_change_reclaim or not stage2:
        archetype = "Base Turn / Reclaim"
    else:
        archetype = "Stage2 Momentum HVC"

    # Composite 0-100 Score (6 pillars: 22 + 20 + 20 + 12 + 18 + 8 = 100)
    # 1. Volume Uniqueness (0-22)
    if proj_hv252:
        s_vol = 22.0
    elif proj_hv63:
        s_vol = 17.0
    elif proj_hv20 or pocket_pivot:
        s_vol = 12.0
    else:
        s_vol = 5.0 + 6.0 * _ramp(proj_rvol, 1.5, 4.5)
    if proj_rvol > 10.0 and med_dvol20_m < 50.0 and gap_pct < 4.0:
        s_vol -= 4.0

    # 2. Launchpad Freshness & Tightness (0-20)
    if prev_ext <= 1.5:
        s_ext = 11.0
    elif prev_ext < 2.5:
        s_ext = 7.0
    elif prev_ext < 3.0:
        s_ext = 2.0
    else:
        s_ext = -8.0 if prev_ext >= 3.5 else 0.0

    if rng_adr_ratio <= 3.5:
        s_coil = 6.0
    elif rng_adr_ratio <= 4.5:
        s_coil = 4.0
    elif rng_adr_ratio <= 5.5:
        s_coil = 2.0
    else:
        s_coil = -4.0 if is_loose_base else 0.0

    if live_ext >= 6.0:
        s_live_ext = -10.0
    elif live_ext >= 4.5:
        s_live_ext = -5.0
    else:
        s_live_ext = 0.0

    s_dry = 3.0 if prior_5d_vol_ratio <= 0.85 else (1.5 if prior_5d_vol_ratio <= 1.0 else 0.0)
    s_launch = s_ext + s_live_ext + s_coil + s_dry

    # 3. Structure / Character-Change Reclaim & RS (0-20)
    stage2_pts = (6.0 if stage2 else 0.0) + (
        7.0 if brk_252d else (5.0 if brk_60d else (3.0 if brk_20d else 0.0))
    )
    reclaim_pts = 0.0
    if is_character_change_reclaim:
        body_ratio = (last_px - open_px) / (high_px - low_px)
        if body_ratio >= 0.65:
            reclaim_pts = 13.0 if (reclaim_sma50 or body_pct >= 6.0) else 11.0
        else:
            reclaim_pts = 8.0
    s_trend = max(stage2_pts, reclaim_pts)

    if rs_score is not None:
        s_rs = 7.0 if rs_score >= 85 else (4.0 if rs_score >= 70 else (2.0 if rs_score >= 50 else 0.0))
    else:
        s_rs = 3.0 if above_rising_200 else 0.0
    s_struct = s_trend + s_rs

    # 4. Peer / Theme Confirmation (0-12)
    if peer_strong_count >= 5 or (peer_hvc_count >= 2 and peer_strong_count >= 3):
        s_peer = 12.0
    elif peer_strong_count >= 3:
        s_peer = 8.0
    elif peer_strong_count >= 2:
        s_peer = 5.0
    elif peer_strong_count == 1:
        s_peer = 2.0
    else:
        s_peer = 0.0

    # 5. Intraday Tape (0-18)
    s_dcr = 6.0 if 0.78 <= dcr <= 0.96 else (4.0 if dcr >= 0.72 else 2.0)

    vwap = None
    last_vs_vwap_pct = None
    above_vwap_pct = None
    pm_new_high = None
    late_vol_ratio = None
    if intraday is not None:
        vwap = float(intraday["vwap"])
        last_vs_vwap_pct = float(intraday["last_vs_vwap_pct"])
        above_vwap_pct = float(intraday["above_vwap_pct"])
        pm_new_high = intraday["pm_new_high"]
        late_vol_ratio = float(intraday["late_vol_ratio"])

        if last_px > vwap and above_vwap_pct >= 0.85:
            s_vwap = 5.0
        elif last_px > vwap and above_vwap_pct >= 0.70:
            s_vwap = 3.0
        elif last_px > vwap:
            s_vwap = 1.0
        else:
            s_vwap = 0.0

        if pm_new_high is True:
            s_pm = 4.0
        elif pm_new_high is None:
            s_pm = 2.0 if dcr >= 0.80 else 0.0
        else:
            s_pm = 0.0

        if late_vol_ratio >= 0.70:
            s_late = 3.0
        elif late_vol_ratio >= 0.50:
            s_late = 1.0
        else:
            s_late = -6.0
            flags.append("FRONT_LOADED")
    else:
        s_vwap = 3.0 if (dcr >= 0.80 and body_pct >= 4.0) else (2.0 if dcr >= 0.80 else 1.0)
        s_pm = 2.0 if dcr >= 0.85 else 0.0
        s_late = 2.0

    s_tape = s_dcr + s_vwap + s_pm + s_late

    # 6. Liquidity & Bar Range (0-8)
    s_liq = 4.0 if med_dvol20_m >= 100.0 else (2.0 if med_dvol20_m >= 30.0 else 1.0)
    if 1.5 <= bar_rng_atr <= 3.2:
        s_rng = 4.0
    elif 1.2 <= bar_rng_atr < 4.0:
        s_rng = 2.0
    elif bar_rng_atr >= 4.0:
        s_rng = -4.0
    else:
        s_rng = 0.0

    raw_score = s_vol + s_launch + s_struct + s_peer + s_tape + s_liq + s_rng
    score = round(float(min(100.0, max(0.0, raw_score))), 1)

    tier_a_blockers = ("EXTENDED", "LIVE_EXTENDED", "LOOSE_BASE", "WIDE_CLIMAX")
    if status == "QUALIFIED" and score >= 70.0 and not any(f in flags for f in tier_a_blockers):
        tier = "A"
    elif status == "QUALIFIED" and score >= 52.0:
        tier = "B"
    elif status == "QUALIFIED":
        tier = "C"
    else:
        tier = "WATCH"

    # Trade Plan
    stop_px = round(min(low_px, last_px - 1.25 * atr14), 2)
    risk_pct = round((last_px - stop_px) / last_px * 100.0, 2)
    if gap_pct >= 4.0 or prev_ext >= 2.5 or live_ext >= 4.5 or "LOOSE_BASE" in flags or "WIDE_CLIMAX" in flags:
        entry_style = "Day+1 Delayed BO (> HOD)"
    elif (stage2 and gap_pct < 4.0 and prev_ext < 2.5 and prior_10d_rng <= 15.0) or (
        is_character_change_reclaim and (proj_hv63 or peer_strong_count >= 2)
    ):
        entry_style = "EOD Starter (3:50-3:59 PM)"
    else:
        entry_style = "Day+1 BO / HVC Retest"

    if proj_hve:
        hv_tag = "HVE"
    elif proj_hv252:
        hv_tag = "HV1"
    elif proj_hv63:
        hv_tag = "HVQ"
    elif proj_hv20:
        hv_tag = "HV20"
    elif pocket_pivot:
        hv_tag = "PP"
    else:
        hv_tag = "--"

    return {
        "tier": tier,
        "status": status,
        "score": score,
        "symbol": baseline["symbol"],
        "yf_symbol": baseline["yf_symbol"],
        "exchange": baseline["exchange"],
        "price": round(last_px, 2),
        "open": round(open_px, 2),
        "high": round(high_px, 2),
        "low": round(low_px, 2),
        "prev_close": round(prev_close, 2),
        "chg_pct": round(chg_pct, 2),
        "gap_pct": round(gap_pct, 2),
        "body_pct": round(body_pct, 2),
        "dcr": round(dcr, 3),
        "cum_vol": int(cum_vol),
        "proj_vol": int(proj_vol),
        "vol_frac": round(vol_frac, 3),
        "vol_curve_src": "stock_50d" if baseline.get("vol_curve") else "universe_50d",
        "raw_rvol": round(raw_rvol, 2),
        "proj_rvol": round(proj_rvol, 2),
        "med_rvol": round(med_rvol, 2),
        "eff_rvol": round(proj_rvol, 2),
        "hv_tag": hv_tag,
        "proj_hv20": proj_hv20,
        "proj_hv63": proj_hv63,
        "proj_hv252": proj_hv252,
        "proj_hve": proj_hve,
        "pocket_pivot": pocket_pivot,
        "bar_rng_atr": round(bar_rng_atr, 2),
        "ext50_atr": round(live_ext, 2),
        "prev_ext50_atr": round(prev_ext, 2),
        "prior_10d_rng_pct": round(prior_10d_rng, 1),
        "prior_5d_vol_ratio": round(prior_5d_vol_ratio, 2),
        "stage2": stage2,
        "reclaim_hvc": is_character_change_reclaim,
        "brk_20d": brk_20d,
        "brk_60d": brk_60d,
        "brk_252d": brk_252d,
        "off_hi252_pct": round(off_hi252_pct, 2),
        "med_dvol20_m": round(med_dvol20_m, 1),
        "rs_score": int(rs_score) if rs_score is not None else None,
        "contraction_tier": baseline.get("contraction_tier"),
        "peer_group": peer_group,
        "peer_strong_count": peer_strong_count,
        "peer_hvc_count": peer_hvc_count,
        "peer_breadth_pct": peer_breadth_pct,
        "peer_examples": peer_examples,
        "vwap": round(vwap, 2) if vwap is not None else None,
        "last_vs_vwap_pct": round(last_vs_vwap_pct, 2) if last_vs_vwap_pct is not None else None,
        "above_vwap_pct": round(above_vwap_pct * 100.0, 1) if above_vwap_pct is not None else None,
        "pm_new_high": pm_new_high,
        "late_vol_ratio": round(late_vol_ratio, 2) if late_vol_ratio is not None else None,
        "archetype": archetype,
        "entry_style": entry_style,
        "stop_px": stop_px,
        "risk_pct": risk_pct,
        "sector": baseline["sector"],
        "theme": baseline["theme"],
        "flags": ",".join(flags) if flags else "--",
    }


def _extract_live_bar_from_1d(
    df_1d: pd.DataFrame,
    session_date: dt.date,
    fallback_prev_close: float,
) -> dict[str, Any] | None:
    """Extract today's live bar (`session_date`) and immediate prior close from a 5d/1d frame."""
    if df_1d is None or df_1d.empty:
        return None
    sub = _normalize_yf_cols(df_1d).sort_index()
    idx_dates = pd.to_datetime(sub.index).date
    today_rows = sub[idx_dates == session_date]
    if today_rows.empty:
        return None
    row = today_rows.iloc[-1]
    prior_rows = sub[idx_dates < session_date]
    prev_close = float(prior_rows["close"].iloc[-1]) if not prior_rows.empty else fallback_prev_close
    o = float(row["open"])
    h = float(row["high"])
    l = float(row["low"])
    c = float(row["close"])
    v = float(row["volume"])
    if any(not math.isfinite(x) for x in (o, h, l, c, v, prev_close)) or v <= 0:
        return None
    out: dict[str, Any] = {"open": o, "high": h, "low": l, "close": c, "volume": v, "prev_close": prev_close}
    if df_1d.attrs.get("fetched_at_et") is not None:
        out["fetched_at_et"] = df_1d.attrs["fetched_at_et"]
    return out


def _passes_pass2a_filter(
    baseline: dict[str, Any],
    bar: dict[str, Any],
    now_et: dt.datetime,
    peer_ctx: dict[str, Any] | None,
    min_chg_pct: float = 0.0,
    min_rvol: float = 1.5,
    min_dcr: float = 0.70,
    allow_gap_down_reversal: bool = False,
) -> bool:
    """Check whether a symbol survives Pass 2A and merits evaluation / optional 5m tape inspection."""
    if bar["close"] <= bar["open"]:
        return False
    pc = bar["prev_close"]
    if pc <= 0:
        return False
    chg = (bar["close"] / pc - 1.0) * 100.0
    body_pct = (bar["close"] / bar["open"] - 1.0) * 100.0
    if min_chg_pct > 0.0:
        chg_ok = (chg >= min_chg_pct) or (allow_gap_down_reversal and chg > 0.0 and body_pct >= min_chg_pct)
        if not chg_ok:
            return False
    rng = bar["high"] - bar["low"]
    dcr = (bar["close"] - bar["low"]) / rng if rng > 0 else 0.0
    if dcr < max(0.60, min_dcr - 0.08):
        return False

    gap = (bar["open"] / pc - 1.0) * 100.0
    bar_et = bar.get("fetched_at_et") or now_et
    frac = session_volume_fraction(bar_et, gap_pct=gap, stock_curve=baseline.get("vol_curve"))
    proj_vol = bar["volume"] / frac
    v50 = float(baseline["vol_avg50"])
    proj_rvol = proj_vol / v50 if v50 > 0 else 0.0
    proj_hv20 = proj_vol > float(baseline.get("vol_max20") or baseline["vol_max63"])
    proj_hv63 = proj_vol > float(baseline["vol_max63"])
    rvol_floor = max(1.15, min_rvol * 0.80)

    return bool(proj_rvol >= rvol_floor or proj_hv20 or proj_hv63)


def run_live_scan(
    min_price: float = 2.0,
    min_dvol_m: float = 15.0,
    min_rvol: float = 1.5,
    min_dcr: float = 0.70,
    min_chg_pct: float = 0.0,
    include_developing: bool = False,
    fetch_5m: bool = False,
    allow_gap_down_reversal: bool = False,
    bars_dir: Path = BARS_DIR,
    universe_csv: Path = UNIVERSE_CSV,
    rs_path: Path = RS_SCORES_PATH,
    batch_size_1d: int = 200,
    batch_size_5m: int = 80,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute Stage A -> Pass 2A (yf 1d + Peer Clusters) -> optional Pass 2B (yf 5m) -> Stage C live scan."""
    t0 = time.time()
    now_et = _to_et_naive(dt.datetime.now(ET_TZ))
    session_date = now_et.date()

    def _emit(phase: str, pct: float, message: str) -> None:
        if progress_cb is not None:
            progress_cb({"phase": phase, "pct": round(float(pct), 1), "message": message})

    _emit("baselines", 5, "Building local structural baselines...")
    if bars_dir == BARS_DIR and not INTRADAY_PROFILES_PATH.exists() and BARS_15M_DIR.exists():
        build_intraday_vol_profiles()
    spy_frames = _download_yf_batches(["SPY"], period="5d", interval="1d", batch_size=1)
    spy_1d = spy_frames.get("SPY")
    if spy_1d is not None and not spy_1d.empty:
        session_date = pd.to_datetime(spy_1d.index[-1]).date()

    baselines, spy_ctx = build_local_baselines(
        cutoff_date=session_date,
        min_price=min_price,
        min_dvol_m=min_dvol_m,
        bars_dir=bars_dir,
        universe_csv=universe_csv,
        rs_path=rs_path,
    )

    if spy_1d is not None:
        spy_bar = _extract_live_bar_from_1d(spy_1d, session_date, spy_ctx.get("prev_close") or 0.0)
        if spy_bar is not None:
            spy_ctx["live_close"] = round(spy_bar["close"], 2)
            spy_ctx["live_chg_pct"] = round((spy_bar["close"] / spy_bar["prev_close"] - 1.0) * 100.0, 2)
            if spy_ctx.get("sma50"):
                spy_ctx["bull_50"] = bool(spy_bar["close"] > float(spy_ctx["sma50"]))

    yf_to_sym = {b["yf_symbol"]: sym for sym, b in baselines.items()}
    yf_syms = sorted(yf_to_sym.keys())

    end_1d_pct = 80.0 if fetch_5m else 88.0

    def _cb_1d(info: dict[str, Any]) -> None:
        tb = max(1, info["total_batches"])
        pct = 10.0 + (end_1d_pct - 10.0) * (info["batch"] / tb)
        _emit("pass2a_1d", pct, f"Downloading live 1D snapshots (batch {info['batch']}/{tb})...")

    live_1d_frames = _download_yf_batches(
        yf_syms, period="5d", interval="1d", batch_size=batch_size_1d, progress_cb=_cb_1d
    )
    now_et = _to_et_naive(dt.datetime.now(ET_TZ))

    _emit("clusters", 82.0 if fetch_5m else 92.0, "Computing theme/sector peer clusters...")
    all_live_bars: dict[str, dict[str, Any]] = {}
    for yfs, df_1d in live_1d_frames.items():
        sym = yf_to_sym.get(yfs)
        if not sym:
            continue
        bar = _extract_live_bar_from_1d(df_1d, session_date, baselines[sym]["last_local_close"])
        if bar is not None:
            all_live_bars[sym] = bar

    peer_ctx_map, hot_clusters = compute_peer_clusters(baselines, all_live_bars, now_et)

    pass2a_bars = {
        sym: bar
        for sym, bar in all_live_bars.items()
        if _passes_pass2a_filter(
            baselines[sym],
            bar,
            now_et,
            peer_ctx_map.get(sym),
            min_chg_pct,
            min_rvol=min_rvol,
            min_dcr=min_dcr,
            allow_gap_down_reversal=allow_gap_down_reversal,
        )
    }

    live_5m_frames: dict[str, pd.DataFrame] = {}
    if fetch_5m:
        pass2a_yf = [baselines[s]["yf_symbol"] for s in pass2a_bars]

        def _cb_5m(info: dict[str, Any]) -> None:
            tb = max(1, info["total_batches"])
            pct = 85.0 + 11.0 * (info["batch"] / tb)
            _emit("pass2b_5m", pct, f"Fetching 5m intraday tape for {len(pass2a_yf)} candidates (batch {info['batch']}/{tb})...")

        if pass2a_yf:
            _emit("pass2b_5m", 85, f"Fetching 5m intraday tape for {len(pass2a_yf)} candidates...")
        live_5m_frames = _download_yf_batches(
            pass2a_yf, period="1d", interval="5m", batch_size=batch_size_5m, prepost=False, progress_cb=_cb_5m
        )

    _emit("scoring", 98.0 if fetch_5m else 96.0, "Scoring & ranking HVC setups...")
    results: list[dict[str, Any]] = []
    for sym, bar in pass2a_bars.items():
        b = baselines[sym]
        df_5m = live_5m_frames.get(b["yf_symbol"])
        intraday = compute_intraday_tape_metrics(df_5m, session_date) if df_5m is not None else None
        hit = evaluate_hvc_candidate(
            baseline=b,
            live_bar=bar,
            intraday=intraday,
            now_et=now_et,
            spy_ctx=spy_ctx,
            peer_ctx=peer_ctx_map.get(sym),
            min_rvol=min_rvol,
            min_dcr=min_dcr,
            min_chg_pct=min_chg_pct,
            allow_gap_down_reversal=allow_gap_down_reversal,
        )
        if hit is None:
            continue
        if hit["status"] == "QUALIFIED" or include_developing:
            results.append(hit)

    results.sort(key=lambda r: (0 if r["status"] == "QUALIFIED" else 1, -r["score"], -r["eff_rvol"]))
    qualified_cnt = sum(1 for r in results if r["status"] == "QUALIFIED")
    dev_cnt = sum(1 for r in results if r["status"] != "QUALIFIED")
    _emit("done", 100, "Completed live scan.")

    return {
        "mode": "live",
        "fetch_5m": bool(fetch_5m),
        "now_et": now_et.strftime("%Y-%m-%d %H:%M:%S ET"),
        "session_date": session_date.isoformat(),
        "elapsed_vol_frac_breakout": round(session_volume_fraction(now_et, gap_pct=0.0), 3),
        "elapsed_vol_frac_gap": round(session_volume_fraction(now_et, gap_pct=5.0), 3),
        "spy": spy_ctx,
        "hot_clusters": hot_clusters,
        "funnel": {
            "local_liquid": len(baselines),
            "yf_1d_received": len(live_1d_frames),
            "pass2a_candidates": len(pass2a_bars),
            "pass2b_5m_received": len(live_5m_frames),
            "qualified": qualified_cnt,
            "developing": dev_cnt,
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "hits": results,
    }


def run_offline_scan(
    target_date: dt.date,
    min_price: float = 2.0,
    min_dvol_m: float = 15.0,
    min_rvol: float = 1.5,
    min_dcr: float = 0.70,
    min_chg_pct: float = 0.0,
    include_developing: bool = False,
    allow_gap_down_reversal: bool = False,
    bars_dir: Path = BARS_DIR,
    universe_csv: Path = UNIVERSE_CSV,
    rs_path: Path = RS_SCORES_PATH,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Evaluate HVC setups purely from local `bars_dir` on historical `target_date` (zero network)."""
    t0 = time.time()
    if progress_cb is not None:
        progress_cb({"phase": "baselines", "pct": 20, "message": f"Building offline baselines for {target_date}..."})
    baselines, spy_ctx = build_local_baselines(
        cutoff_date=target_date,
        min_price=min_price,
        min_dvol_m=min_dvol_m,
        bars_dir=bars_dir,
        universe_csv=universe_csv,
        rs_path=rs_path,
    )
    eval_et = dt.datetime.combine(target_date, dt.time(16, 0))

    def _read_target_bar(sym: str) -> tuple[str, dict[str, Any] | None]:
        p = bars_dir / f"{sym}.parquet"
        if not p.exists():
            return sym, None
        try:
            df = pd.read_parquet(p).sort_index()
        except Exception:
            return sym, None
        return sym, _extract_live_bar_from_1d(df, target_date, baselines[sym]["last_local_close"])

    if progress_cb is not None:
        progress_cb({"phase": "pass2a_1d", "pct": 55, "message": f"Reading {target_date} bars & peer clusters..."})
    all_live_bars: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for sym, bar in ex.map(_read_target_bar, list(baselines.keys())):
            if bar is not None:
                all_live_bars[sym] = bar

    peer_ctx_map, hot_clusters = compute_peer_clusters(baselines, all_live_bars, eval_et)

    if progress_cb is not None:
        progress_cb({"phase": "scoring", "pct": 85, "message": "Scoring & ranking offline HVC setups..."})
    results: list[dict[str, Any]] = []
    for sym, bar in all_live_bars.items():
        hit = evaluate_hvc_candidate(
            baseline=baselines[sym],
            live_bar=bar,
            intraday=None,
            now_et=eval_et,
            spy_ctx=spy_ctx,
            peer_ctx=peer_ctx_map.get(sym),
            min_rvol=min_rvol,
            min_dcr=min_dcr,
            min_chg_pct=min_chg_pct,
            allow_gap_down_reversal=allow_gap_down_reversal,
        )
        if hit is None:
            continue
        if hit["status"] == "QUALIFIED" or include_developing:
            results.append(hit)

    results.sort(key=lambda r: (0 if r["status"] == "QUALIFIED" else 1, -r["score"], -r["eff_rvol"]))
    if progress_cb is not None:
        progress_cb({"phase": "done", "pct": 100, "message": f"Completed offline replay for {target_date}."})
    return {
        "mode": "offline",
        "now_et": eval_et.strftime("%Y-%m-%d %H:%M:%S ET"),
        "session_date": target_date.isoformat(),
        "elapsed_vol_frac_breakout": 1.0,
        "elapsed_vol_frac_gap": 1.0,
        "spy": spy_ctx,
        "hot_clusters": hot_clusters,
        "funnel": {
            "local_liquid": len(baselines),
            "yf_1d_received": len(all_live_bars),
            "pass2a_candidates": len(all_live_bars),
            "pass2b_5m_received": 0,
            "qualified": sum(1 for r in results if r["status"] == "QUALIFIED"),
            "developing": sum(1 for r in results if r["status"] != "QUALIFIED"),
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "hits": results,
    }


def load_latest_snapshot(snapshot_json: Path = SNAPSHOT_JSON) -> dict[str, Any] | None:
    """Load the latest saved HVC snapshot JSON from disk if available."""
    if not snapshot_json.exists():
        return None
    try:
        data = json.loads(snapshot_json.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def push_snapshot(
    report: dict[str, Any],
    push_url: str,
    upload_token: str,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Push an HVC snapshot JSON payload to a remote viewer instance (e.g. Render)."""
    import urllib.request

    url = f"{push_url.rstrip('/')}/api/snapshot/upload"
    body = json.dumps(report, default=str).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {upload_token}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw else {"ok": True}


def save_snapshot(report: dict[str, Any]) -> None:
    """Atomically write snapshot JSON and Parquet files under `data/simulations/`."""
    SNAPSHOT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = SNAPSHOT_JSON.with_name(f"{SNAPSHOT_JSON.stem}.{uuid.uuid4().hex[:8]}.tmp.json")
    try:
        tmp_json.write_text(json.dumps(report, indent=2, default=str))
        os.replace(tmp_json, SNAPSHOT_JSON)
    finally:
        tmp_json.unlink(missing_ok=True)

    df = pd.DataFrame(report.get("hits", []))
    tmp_pq = SNAPSHOT_PARQUET.with_name(f"{SNAPSHOT_PARQUET.stem}.{uuid.uuid4().hex[:8]}.tmp.parquet")
    try:
        df.to_parquet(tmp_pq, index=False)
        os.replace(tmp_pq, SNAPSHOT_PARQUET)
    finally:
        tmp_pq.unlink(missing_ok=True)


def _format_table(report: dict[str, Any], top: int = 25) -> str:
    spy = report.get("spy", {})
    fn = report.get("funnel", {})
    spy_px = spy.get("live_close") or spy.get("prev_close") or "--"
    spy_chg = f"{spy['live_chg_pct']:+.2f}%" if spy.get("live_chg_pct") is not None else "--"
    spy_50 = ">50SMA" if spy.get("bull_50") else ("<50SMA" if spy.get("bull_50") is False else "--")
    lines = [
        f"=== EOD HVC Long Screener ({report['mode'].upper()}) | {report['now_et']} | Session {report['session_date']} ===",
        f"SPY: {spy_px} ({spy_chg}, {spy_50}) | Vol Curve: BO={report['elapsed_vol_frac_breakout']:.1%}, Gap={report['elapsed_vol_frac_gap']:.1%} | Elapsed: {report['elapsed_sec']}s",
        f"Funnel: Liquid={fn.get('local_liquid', 0)} -> 1D={fn.get('yf_1d_received', 0)} -> Pass2A={fn.get('pass2a_candidates', 0)} -> 5m={fn.get('pass2b_5m_received', 0)} -> Qualified={fn.get('qualified', 0)} | Developing={fn.get('developing', 0)}",
    ]
    clusters = report.get("hot_clusters", [])
    if clusters:
        lines.append("")
        lines.append("Hot Theme / Sector Peer Clusters Today (>= 3 strong closes):")
        for c in clusters[:8]:
            lines.append(
                f"  - {c['group']}: {c['strong_count']}/{c['total_liquid']} strong ({c['breadth_pct']:.1f}%), "
                f"{c['hvc_count']} HVC/PP | {c['top_tickers']}"
            )
    lines.append("")

    hits = report.get("hits", [])[:top]
    if not hits:
        lines.append("No HVC candidates matched current thresholds.")
        return "\n".join(lines)

    hdr = (
        f"{'Tier':<5} {'Scr':>5} {'Sym':<6} {'Price':>7} {'Chg%':>6} {'Gap%':>6} "
        f"{'DCR':>5} {'ProjRV':>6} {'HV':<4} {'Rng/A':>5} {'Ext50':>5} {'10dR':>5} "
        f"{'RS':>3} {'VWAP%':>6} {'Peers':<14} {'Archetype':<21} {'Entry':<24} {'Stop':>7} {'Risk%':>5} {'Flags'}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for r in hits:
        rs_s = f"{r['rs_score']:>3d}" if r.get("rs_score") is not None else " --"
        vw_s = f"{r['last_vs_vwap_pct']:>+5.2f}%" if r.get("last_vs_vwap_pct") is not None else "    --"
        pg = str(r.get("peer_group") or "--")[:9]
        p_str = f"{pg}({r.get('peer_strong_count', 0)})" if r.get("peer_strong_count", 0) > 0 else "--"
        lines.append(
            f"{r['tier']:<5} {r['score']:>5.1f} {r['symbol']:<6} {r['price']:>7.2f} "
            f"{r['chg_pct']:>+5.1f}% {r['gap_pct']:>+5.1f}% {r['dcr']:>5.2f} {r['proj_rvol']:>5.1f}x "
            f"{r['hv_tag']:<4} {r['bar_rng_atr']:>5.2f} {r['ext50_atr']:>+5.2f} {r['prior_10d_rng_pct']:>4.1f}% "
            f"{rs_s} {vw_s} {p_str:<14} {r['archetype']:<21} {r['entry_style']:<24} "
            f"{r['stop_px']:>7.2f} {r['risk_pct']:>4.1f}% {r['flags']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pure-yfinance End-of-Day High Volume Close (HVC) Long Screener")
    ap.add_argument("--min-price", type=float, default=2.0)
    ap.add_argument("--min-dvol", type=float, default=15.0, help="Minimum 20d median dollar volume ($M)")
    ap.add_argument("--min-rvol", type=float, default=1.5, help="Minimum projected RVOL (mean or median)")
    ap.add_argument("--min-dcr", type=float, default=0.70, help="Minimum daily closing range (0-1)")
    ap.add_argument("--min-chg", type=float, default=0.0, help="Minimum daily %% change (0 = any green candle)")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--include-developing", action="store_true", help="Include WATCH/developing candidates")
    ap.add_argument("--with-5m", action="store_true", help="Also download 5m intraday tape during live scan (slower)")
    ap.add_argument("--gap-down-reversals", action="store_true", help="Allow gap-down green reversals where body >= min_chg")
    ap.add_argument("--offline-date", type=str, default=None, help="Replay YYYY-MM-DD purely from local bars")
    ap.add_argument("--save-snapshot", action="store_true", help="Save snapshot to data/simulations/")
    ap.add_argument("--push-url", type=str, default=os.environ.get("HVC_PUSH_URL"), help="Remote HVC viewer URL to push snapshot to")
    ap.add_argument("--upload-token", type=str, default=os.environ.get("HVC_UPLOAD_TOKEN"), help="Bearer upload token for --push-url")
    ap.add_argument("--push-only", action="store_true", help="Push the latest saved local snapshot without running a scan")
    ap.add_argument("--json", action="store_true", help="Output raw JSON")
    args = ap.parse_args(argv)

    if args.push_only:
        snap = load_latest_snapshot()
        if snap is None:
            print("Error: no local snapshot found to push.", file=sys.stderr)
            return 1
        if not args.push_url or not args.upload_token:
            print("Error: --push-url (or HVC_PUSH_URL) and --upload-token (or HVC_UPLOAD_TOKEN) are required.", file=sys.stderr)
            return 1
        res = push_snapshot(snap, args.push_url, args.upload_token)
        print(f"Pushed snapshot ({snap.get('session_date')}, {len(snap.get('hits', []))} hits) -> {args.push_url}: {res}")
        return 0

    if args.offline_date:
        target_d = dt.date.fromisoformat(args.offline_date)
        report = run_offline_scan(
            target_date=target_d,
            min_price=args.min_price,
            min_dvol_m=args.min_dvol,
            min_rvol=args.min_rvol,
            min_dcr=args.min_dcr,
            min_chg_pct=args.min_chg,
            include_developing=args.include_developing,
            allow_gap_down_reversal=args.gap_down_reversals,
        )
    else:
        report = run_live_scan(
            min_price=args.min_price,
            min_dvol_m=args.min_dvol,
            min_rvol=args.min_rvol,
            min_dcr=args.min_dcr,
            min_chg_pct=args.min_chg,
            include_developing=args.include_developing,
            fetch_5m=args.with_5m,
            allow_gap_down_reversal=args.gap_down_reversals,
        )

    if args.save_snapshot:
        save_snapshot(report)

    if args.push_url and args.upload_token:
        res = push_snapshot(report, args.push_url, args.upload_token)
        print(f"[*] Pushed snapshot -> {args.push_url}: {res}", file=sys.stderr)

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(_format_table(report, top=args.top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
