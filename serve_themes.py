#!/usr/bin/env python3
"""serve_themes.py — Leading Sectors, Themes, Leading Stocks & Peer TradingView Studio (Port 8794).

Unified horizontal-split workspace (Top 50%: Interactive List | Bottom 50%: 8786-style RS Chart):
1. Leading Sectors & Themes Board: Live ranked leaderboards for 54 Curated Themes, Granular
   Industries, and 11 SPDR Sectors with IBD 3M-1Y RS Rank, regime-aware Health badges, and proxy ETFs.
2. Leading Stocks Screener (like Port 8786): IBD 1-99 RS leaders with configurable Min RS,
   Min Liquidity ($Vol, default >$100M), Min ADR% (default >3%), and 8786 Trend Postures.
3. Peer List & TradingView Exporter: Stock peer lookup with live Peer Health Cards, Strict Peers
   toggle, automatic Proxy ETF inclusion, 1-click comma-separated Copy for TV & sectioned .txt download.
4. Full keyboard navigation (↑/↓, j/k, Space, Home/End) across all 3 lists with Y-axis auto-fit
   and X-axis pan/right-margin preservation in the bottom chart.

Run: .venv/bin/python serve_themes.py --port 8794
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request
from flask.json.provider import DefaultJSONProvider

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import contraction_engine
import custom_scanner_engine as cse
import datastore
import labels
import undercut_detectors
import universe

PORT = int(os.environ.get("PORT", 8794))

app = Flask(__name__)


class SafeJSONProvider(DefaultJSONProvider):
    """Sanitizes NaN / Inf / numpy scalars so browser JSON.parse never fails."""
    def dumps(self, obj, **kwargs):
        def sanitize(o):
            if isinstance(o, float):
                return None if (math.isnan(o) or math.isinf(o)) else o
            if isinstance(o, dict):
                return {k: sanitize(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [sanitize(v) for v in o]
            if isinstance(o, np.generic):
                val = o.item()
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    return None
                return val
            return o
        return super().dumps(sanitize(obj), **kwargs)


app.json = SafeJSONProvider(app)

SPDR_SECTOR_NAMES: Dict[str, str] = {
    "XLK": "Technology",
    "XLC": "Communication Services",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLU": "Utilities",
}

NASDAQ_ETFS: set[str] = {
    "AIQ", "BBH", "BOTZ", "BUG", "CIBR", "CLOU", "DRIV", "DTCR", "ESPO",
    "IBB", "PPH", "QQQ", "QTUM", "SMH", "SOCL", "WGMI",
}

_META_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_ACTIVE_SET: Optional[set[str]] = None
_BAR_METRICS_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_LEADERS_CACHE: Tuple[Optional[float], Optional[Dict[str, Any]]] = (None, None)
_STOCKS_UNIVERSE_CACHE: Tuple[Optional[float], Optional[List[Dict[str, Any]]]] = (None, None)
_CONTRACTION_MAP_CACHE: Tuple[Optional[float], Optional[float], Optional[Dict[str, Dict[str, Any]]]] = (None, None, None)
_STOCK_RS_MAP: Dict[str, int] = {}
_SORTED_IBD_RAW: List[float] = []


def _get_contraction_map() -> Dict[str, Dict[str, Any]]:
    """Fast cached lookup of latest contraction/accumulation metrics per symbol."""
    global _CONTRACTION_MAP_CACHE
    spy_p = datastore.bar_path("SPY")
    spy_mtime = spy_p.stat().st_mtime if spy_p.exists() else None
    snap_p = contraction_engine.SNAPSHOT_PATH
    snap_mtime = snap_p.stat().st_mtime if snap_p.exists() else None

    if (
        _CONTRACTION_MAP_CACHE[2] is not None
        and _CONTRACTION_MAP_CACHE[0] == spy_mtime
        and _CONTRACTION_MAP_CACHE[1] == snap_mtime
    ):
        return _CONTRACTION_MAP_CACHE[2]

    cmap: Dict[str, Dict[str, Any]] = {}
    try:
        snap = contraction_engine.build_contraction_snapshot(force_refresh=False)
        snap_mtime = snap_p.stat().st_mtime if snap_p.exists() else snap_mtime
        if snap is not None and not snap.empty:
            for row in snap.itertuples(index=False):
                sym = str(getattr(row, "symbol", "")).upper()
                if not sym:
                    continue
                cs = getattr(row, "contraction_score", None)
                acc = getattr(row, "accum_score", None)
                sqz = getattr(row, "squeeze_bars", 0)
                cmap[sym] = {
                    "contraction_score": (round(float(cs), 1) if cs is not None and pd.notna(cs) else None),
                    "contraction_tier": str(getattr(row, "contraction_tier", "Loose") or "Loose"),
                    "squeeze_bars": int(sqz) if sqz is not None and pd.notna(sqz) else 0,
                    "accum_score": (round(float(acc), 1) if acc is not None and pd.notna(acc) else None),
                    "is_buyout_pin": bool(getattr(row, "is_buyout_pin", False)),
                }
    except Exception:
        pass

    _CONTRACTION_MAP_CACHE = (spy_mtime, snap_mtime, cmap)
    return cmap


def _attach_contraction_fields(row: Dict[str, Any], sym: str, cmap: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    meta = cmap.get(sym)
    if meta:
        row.update(meta)
    else:
        row.setdefault("contraction_score", None)
        row.setdefault("contraction_tier", "Loose")
        row.setdefault("squeeze_bars", 0)
        row.setdefault("accum_score", None)
        row.setdefault("is_buyout_pin", False)
    return row


def _passes_contraction_filters(
    row: Dict[str, Any],
    min_coil: Optional[float] = None,
    coil_tier: str = "all",
    min_accum: Optional[float] = None,
) -> bool:
    cs = row.get("contraction_score")
    acc = row.get("accum_score")
    tier_val = row.get("contraction_tier") or "Loose"
    is_pin = bool(row.get("is_buyout_pin", False)) or (tier_val == "Pinned")

    if min_coil is not None and min_coil > 0:
        if cs is None or float(cs) < float(min_coil):
            return False

    ct = (coil_tier or "all").strip().lower()
    if ct == "coil_a_plus":
        if is_pin or cs is None or float(cs) < 80.0:
            return False
    elif ct == "coiling_plus":
        if is_pin or cs is None or float(cs) < 65.0:
            return False
    elif ct == "tightening_plus":
        if is_pin or cs is None or float(cs) < 50.0:
            return False
    elif ct == "in_squeeze":
        if int(row.get("squeeze_bars") or 0) <= 0:
            return False
    elif ct == "exclude_pinned":
        if is_pin:
            return False

    if min_accum is not None and min_accum > 0:
        if acc is None or float(acc) < float(min_accum):
            return False
    return True


def _passes_undercut_filter(
    row: Dict[str, Any],
    undercut_low_only: bool = False,
    undercut_threshold_atr: float = 0.0,
) -> bool:
    if not undercut_low_only:
        return True
    return undercut_detectors.is_first_undercut_at_threshold(
        row.get("uc_cur_depth_atr"),
        row.get("uc_prev_max_depth_atr"),
        threshold_atr=undercut_threshold_atr,
        has_pivot_low=bool(row.get("uc_has_pivot_low", False)),
    )


def _clean_exchange(val: Any, sym: Any = "") -> str:
    if isinstance(sym, str) and sym and labels.is_etf(sym):
        return "NASDAQ" if sym.upper() in NASDAQ_ETFS else "AMEX"
    if val is None:
        return "NASDAQ"
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return "NASDAQ"
    s = str(val).strip().upper()
    if not s or s in ("NAN", "NONE", "NULL"):
        return "NASDAQ"
    if s in ("NYSEARCA", "ARCA", "BATS", "NYSE ARCA"):
        return "AMEX"
    return s


def _get_active_set() -> set[str]:
    global _ACTIVE_SET
    if _ACTIVE_SET is None:
        try:
            labels.load()
            _ACTIVE_SET = {s for s in universe.active_symbols() if not labels.is_etf(s) and "=" not in s}
        except Exception:
            _ACTIVE_SET = set()
    return _ACTIVE_SET


def _load_ticker_meta() -> Dict[str, Dict[str, Any]]:
    """Loads ticker names and clean exchanges (lazy cached, ETFs excluded from peer catalog)."""
    global _META_CACHE
    if _META_CACHE is not None:
        return _META_CACHE

    labels.load()
    meta: Dict[str, Dict[str, Any]] = {}
    raw_exch = cse.get_exchange_map()
    exch_map = {
        str(k).strip().upper(): _clean_exchange(v, str(k).strip().upper())
        for k, v in raw_exch.items()
        if isinstance(k, str) and k.strip()
    }

    ind_csv = ROOT / "data" / "industries.csv"
    if ind_csv.exists():
        try:
            with ind_csv.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    sym = labels._key(row.get("ticker", ""))
                    if not sym or labels.is_etf(sym) or "=" in sym:
                        continue
                    meta[sym] = {
                        "symbol": sym,
                        "name": (row.get("name") or "").strip(),
                        "exchange": exch_map.get(sym, "NASDAQ"),
                    }
        except Exception:
            pass

    prof_path = ROOT / "data" / "profiles.json"
    if prof_path.exists():
        try:
            with prof_path.open(encoding="utf-8", errors="replace") as f:
                profs = json.load(f)
            for raw_sym, p in profs.items():
                if not p:
                    continue
                sym = labels._key(raw_sym)
                if not sym or labels.is_etf(sym) or "=" in sym:
                    continue
                entry = meta.setdefault(sym, {"symbol": sym, "name": "", "exchange": exch_map.get(sym, "NASDAQ")})
                if not entry["name"]:
                    entry["name"] = (p.get("name") or p.get("shortName") or p.get("longName") or "").strip()
        except Exception:
            pass

    for sym in list((labels._SECTOR or {}).keys()) + list((labels._THEMES_BY_SYM or {}).keys()):
        if not sym or labels.is_etf(sym) or "=" in sym or (len(sym) == 5 and sym.endswith("XXX")):
            continue
        if sym not in meta:
            meta[sym] = {"symbol": sym, "name": "", "exchange": exch_map.get(sym, "NASDAQ")}

    _META_CACHE = meta
    return meta


def _get_live_bar_metrics(sym: str) -> Dict[str, Any]:
    """Computes fresh 1D-1Y returns, IBD raw RS, 20D ADR%, % off 52W high, MA posture,
    Stage 2 stack, and 20D $Vol directly from the ticker's daily parquet bar file."""
    key = labels._key(sym)
    p = datastore.bar_path(key)
    if not p.exists():
        return {}
    try:
        mtime = p.stat().st_mtime
    except Exception:
        return {}

    cached = _BAR_METRICS_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]

    metrics: Dict[str, Any] = {}
    try:
        df = datastore.load_bars(key)
        if df is not None and len(df) >= 2:
            c = df["close"].astype(float)
            h = df["high"].astype(float)
            lo = df["low"].astype(float)
            v = df["volume"].astype(float)
            last_c = float(c.iloc[-1])
            prev_c = float(c.iloc[-2])

            ret_1d = ((last_c - prev_c) / prev_c * 100.0) if prev_c > 0 else None
            ret_1w = ((last_c - float(c.iloc[-6])) / float(c.iloc[-6]) * 100.0) if len(c) >= 6 and float(c.iloc[-6]) > 0 else None
            ret_1m = ((last_c - float(c.iloc[-22])) / float(c.iloc[-22]) * 100.0) if len(c) >= 22 and float(c.iloc[-22]) > 0 else None
            ret_3m = ((last_c - float(c.iloc[-64])) / float(c.iloc[-64]) * 100.0) if len(c) >= 64 and float(c.iloc[-64]) > 0 else None
            ret_6m = ((last_c - float(c.iloc[-127])) / float(c.iloc[-127]) * 100.0) if len(c) >= 127 and float(c.iloc[-127]) > 0 else None
            ret_9m = ((last_c - float(c.iloc[-190])) / float(c.iloc[-190]) * 100.0) if len(c) >= 190 and float(c.iloc[-190]) > 0 else None
            ret_1y = ((last_c - float(c.iloc[-253])) / float(c.iloc[-253]) * 100.0) if len(c) >= 253 and float(c.iloc[-253]) > 0 else None

            ibd_raw = None
            if ret_3m is not None:
                r6 = ret_6m if ret_6m is not None else ret_3m
                r9 = ret_9m if ret_9m is not None else r6
                r1y = ret_1y if ret_1y is not None else r9
                ibd_raw = 0.40 * ret_3m + 0.20 * r6 + 0.20 * r9 + 0.20 * r1y

            high_52w = float(h.tail(min(len(h), 252)).max())
            dist_52w = max(0.0, (high_52w - last_c) / high_52w * 100.0) if high_52w > 0 else None

            ema10 = float(c.ewm(span=10, adjust=False).mean().iloc[-1]) if len(c) >= 10 else None
            ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1]) if len(c) >= 10 else None
            sma50 = float(c.rolling(50, min_periods=20).mean().iloc[-1]) if len(c) >= 20 else None
            sma200 = float(c.rolling(200, min_periods=50).mean().iloc[-1]) if len(c) >= 50 else None

            above_ema10 = bool(last_c > ema10) if ema10 is not None else None
            above_ema20 = bool(last_c > ema20) if ema20 is not None else None
            above_sma50 = bool(last_c > sma50) if sma50 is not None else None
            above_sma200 = bool(last_c > sma200) if sma200 is not None else None
            stage2 = bool(
                ema10 is not None and ema20 is not None and sma50 is not None and sma200 is not None
                and last_c >= ema10 >= ema20 >= sma50 >= sma200
            )

            # 20-day ADR % matching serve_rs.py (8786)
            valid_lo = lo.tail(20).replace(0, np.nan)
            adr_pct_val = float(((h.tail(20) / valid_lo) - 1.0).mean() * 100.0) if len(h) >= 5 else None
            if adr_pct_val is not None and (math.isnan(adr_pct_val) or math.isinf(adr_pct_val)):
                adr_pct_val = None

            dvol_m = float((c * v).tail(20).mean()) / 1e6
            uc_state = undercut_detectors.compute_latest_pivot_low_undercut_state(df)

            metrics = {
                "close": round(last_c, 2),
                "pct_change": round(ret_1d, 2) if ret_1d is not None else None,
                "ret_1w": round(ret_1w, 2) if ret_1w is not None else None,
                "ret_1m": round(ret_1m, 2) if ret_1m is not None else None,
                "ret_3m": round(ret_3m, 2) if ret_3m is not None else None,
                "ret_6m": round(ret_6m, 2) if ret_6m is not None else None,
                "ret_1y": round(ret_1y, 2) if ret_1y is not None else None,
                "ibd_raw": round(ibd_raw, 2) if ibd_raw is not None else None,
                "dist_52w": round(dist_52w, 2) if dist_52w is not None else None,
                "adr_pct": round(adr_pct_val, 2) if adr_pct_val is not None else None,
                "above_ema10": above_ema10,
                "above_ema20": above_ema20,
                "above_sma50": above_sma50,
                "above_sma200": above_sma200,
                "stage2": stage2,
                "dollar_vol_m": round(dvol_m, 1),
                "as_of": pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d"),
                **uc_state,
            }
    except Exception:
        metrics = {}

    _BAR_METRICS_CACHE[key] = (mtime, metrics)
    return metrics


def _compute_leading_stocks_universe() -> List[Dict[str, Any]]:
    """Computes live IBD 1-99 RS scores, ADR%, Liquidity, and Trend Postures for all active stocks
    (cached by SPY.parquet mtime)."""
    global _STOCKS_UNIVERSE_CACHE, _STOCK_RS_MAP
    spy_p = datastore.bar_path("SPY")
    spy_mtime = spy_p.stat().st_mtime if spy_p.exists() else None
    if _STOCKS_UNIVERSE_CACHE[1] is not None and _STOCKS_UNIVERSE_CACHE[0] == spy_mtime:
        return _STOCKS_UNIVERSE_CACHE[1]

    labels.load()
    active_syms = sorted(_get_active_set())
    meta = _load_ticker_meta()
    cmap = _get_contraction_map()

    def _worker(sym: str) -> Optional[Dict[str, Any]]:
        live = _get_live_bar_metrics(sym)
        if not live or live.get("close") is None:
            return None
        m = meta.get(sym, {"symbol": sym, "name": "", "exchange": "NASDAQ"})
        exch = _clean_exchange(m.get("exchange"), sym)
        row = {
            "symbol": sym,
            "exchange": exch,
            "full_symbol": f"{exch}:{sym}",
            "name": m.get("name", ""),
            "industry": labels.sector(sym) or "",
            "themes": labels.themes(sym),
            "rs_score": None,
            **live,
        }
        return _attach_contraction_fields(row, sym, cmap)

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        rows = [r for r in pool.map(_worker, active_syms) if r is not None]

    # Cross-sectional 1-99 IBD RS percentile across the active universe
    global _SORTED_IBD_RAW
    valid = [(i, r["ibd_raw"]) for i, r in enumerate(rows) if r.get("ibd_raw") is not None]
    valid.sort(key=lambda x: x[1])
    n = len(valid)
    rs_map: Dict[str, int] = {}
    for pos, (idx, _val) in enumerate(valid):
        score = 99 if n == 1 else int(round(1 + 98.0 * pos / (n - 1)))
        rows[idx]["rs_score"] = score
        rs_map[rows[idx]["symbol"]] = score

    rows.sort(key=lambda r: (-(r.get("rs_score") or -1), -(r.get("dollar_vol_m") or 0.0), r["symbol"]))
    _STOCK_RS_MAP = rs_map
    _SORTED_IBD_RAW = [v for _, v in valid]
    _STOCKS_UNIVERSE_CACHE = (spy_mtime, rows)
    return rows


def _get_rs_score(sym: str, live: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """Returns IBD 1-99 RS score for any stock or ETF (auto-warms universe cache if needed)."""
    if not _STOCK_RS_MAP:
        _compute_leading_stocks_universe()
    key = labels._key(sym)
    if key in _STOCK_RS_MAP:
        return _STOCK_RS_MAP[key]
    m = live if live is not None else _get_live_bar_metrics(key)
    raw = m.get("ibd_raw") if m else None
    if raw is not None and _SORTED_IBD_RAW:
        pos = bisect.bisect_left(_SORTED_IBD_RAW, raw)
        n = len(_SORTED_IBD_RAW)
        return max(1, min(99, int(round(1 + 98.0 * pos / max(1, n - 1)))))
    return None


def _classify_health(
    pct_20: Optional[float],
    pct_50: Optional[float],
    med_1w: Optional[float],
    med_1m: Optional[float],
    rs_rank: Optional[int] = None,
) -> str:
    """Regime-aware health classification separating true structural laggards from
    strong 3M-1Y leaders pulling back or reclaiming their 20 EMA."""
    if pct_20 is None or pct_50 is None:
        return "Mixed"
    if pct_20 >= 60 and pct_50 >= 60 and ((med_1m or 0) > 0 or (rs_rank is not None and rs_rank >= 65)):
        return "Leading"
    if rs_rank is not None and rs_rank >= 65:
        if pct_20 >= 45 or (med_1w or 0) >= 2.0:
            return "Reclaiming"
        return "Pullback"
    if pct_50 >= 50 and (med_1w or 0) >= 0:
        return "Confirming"
    if rs_rank is not None:
        if rs_rank < 40 and pct_50 < 45:
            return "Lagging"
        return "Mixed"
    if pct_50 < 40 and (med_1m or 0) < 0:
        return "Lagging"
    return "Mixed"


def _compute_group_health(syms: List[str], include_top_leaders: bool = False) -> Dict[str, Any]:
    """Computes live peer-group breadth, 1D-1Y momentum, trend confirmation, and composite score."""
    d1s, w1s, m1s, m3s, m6s, y1s, rs_raws = [], [], [], [], [], [], []
    green, red = 0, 0
    abv20, tot20 = 0, 0
    abv50, tot50 = 0, 0
    leader_candidates: List[Tuple[float, str, float]] = []

    for s in syms:
        m = _get_live_bar_metrics(s)
        if not m:
            continue
        r1 = m.get("pct_change")
        if r1 is not None:
            d1s.append(r1)
            if r1 >= 0:
                green += 1
            else:
                red += 1
        if m.get("ret_1w") is not None:
            w1s.append(m["ret_1w"])
        r1m = m.get("ret_1m")
        if r1m is not None:
            m1s.append(r1m)
            if include_top_leaders:
                leader_candidates.append((r1m, s, r1 or 0.0))
        if m.get("ret_3m") is not None:
            m3s.append(m["ret_3m"])
        if m.get("ret_6m") is not None:
            m6s.append(m["ret_6m"])
        if m.get("ret_1y") is not None:
            y1s.append(m["ret_1y"])
        if m.get("ibd_raw") is not None:
            rs_raws.append(m["ibd_raw"])
        if m.get("above_ema20") is not None:
            tot20 += 1
            if m["above_ema20"]:
                abv20 += 1
        if m.get("above_sma50") is not None:
            tot50 += 1
            if m["above_sma50"]:
                abv50 += 1

    n_priced = len(d1s)
    pct_green = round(green / n_priced * 100.0, 0) if n_priced else None
    avg_1d = round(float(np.mean(d1s)), 2) if d1s else None
    med_1w = round(float(np.median(w1s)), 2) if w1s else None
    med_1m = round(float(np.median(m1s)), 2) if m1s else None
    med_3m = round(float(np.median(m3s)), 2) if m3s else None
    med_6m = round(float(np.median(m6s)), 2) if m6s else None
    med_1y = round(float(np.median(y1s)), 2) if y1s else None
    raw_rs = round(float(np.median(rs_raws)), 2) if rs_raws else None
    pct_20 = round(abv20 / tot20 * 100.0, 0) if tot20 else None
    pct_50 = round(abv50 / tot50 * 100.0, 0) if tot50 else None

    health = _classify_health(pct_20, pct_50, med_1w, med_1m, rs_rank=None)

    short_score = None
    if pct_20 is not None and pct_50 is not None:
        m1_norm = max(0.0, min(100.0, 50.0 + (med_1m or 0.0) * 2.5))
        w1_norm = max(0.0, min(100.0, 50.0 + (med_1w or 0.0) * 5.0))
        d1_norm = max(0.0, min(100.0, 50.0 + (avg_1d or 0.0) * 10.0))
        short_score = round(0.30 * m1_norm + 0.25 * pct_50 + 0.20 * pct_20 + 0.15 * w1_norm + 0.10 * d1_norm, 1)

    res: Dict[str, Any] = {
        "count": len(syms),
        "priced_count": n_priced,
        "green_today": green,
        "red_today": red,
        "pct_green": pct_green,
        "avg_1d": avg_1d,
        "med_1w": med_1w,
        "med_1m": med_1m,
        "med_3m": med_3m,
        "med_6m": med_6m,
        "med_1y": med_1y,
        "raw_rs": raw_rs,
        "rs_rank": None,
        "pct_above_ema20": pct_20,
        "pct_above_sma50": pct_50,
        "health": health,
        "short_score": short_score,
        "score": short_score,
    }
    if include_top_leaders:
        leader_candidates.sort(key=lambda x: -x[0])
        res["top_leaders"] = [
            {"symbol": sym, "ret_1m": round(m1, 1), "pct_change": round(d1, 1)}
            for m1, sym, d1 in leader_candidates[:3]
        ]
    return res


def _apply_relative_ranks(items: List[Dict[str, Any]]) -> None:
    """Computes cross-sectional 1-99 RS Rank (3M-1Y IBD formula) across peer groups,
    blends 45% Relative RS Rank + 55% Short-Term Posture into composite Score, and
    assigns regime-aware Health badges."""
    valid = [(i, it["raw_rs"]) for i, it in enumerate(items) if it.get("raw_rs") is not None]
    if not valid:
        return
    valid.sort(key=lambda x: x[1])
    n = len(valid)
    for pos, (idx, _val) in enumerate(valid):
        pct = 99 if n == 1 else int(round(1 + 98.0 * pos / (n - 1)))
        it = items[idx]
        it["rs_rank"] = pct
        short_sc = it.get("short_score")
        it["score"] = round(0.45 * pct + 0.55 * short_sc, 1) if short_sc is not None else float(pct)
        it["health"] = _classify_health(
            it.get("pct_above_ema20"),
            it.get("pct_above_sma50"),
            it.get("med_1w"),
            it.get("med_1m"),
            rs_rank=pct,
        )


def _get_proxy_etf(kind: str, grp_name: str) -> Optional[str]:
    if kind == "theme":
        return labels.theme_etf(grp_name)
    if kind == "industry":
        return labels.spdr_of(grp_name)
    if kind == "spdr":
        return grp_name if grp_name in SPDR_SECTOR_NAMES else None
    return None


def _build_etf_row(etf_sym: str, grp_name: str, kind: str) -> Dict[str, Any]:
    key = etf_sym.strip().upper()
    exch = _clean_exchange(None, key)
    live = _get_live_bar_metrics(key)
    cmap = _get_contraction_map()
    row = {
        "symbol": key,
        "exchange": exch,
        "full_symbol": f"{exch}:{key}",
        "name": f"{grp_name} Proxy ETF",
        "close": live.get("close"),
        "pct_change": live.get("pct_change"),
        "ret_1w": live.get("ret_1w"),
        "ret_1m": live.get("ret_1m"),
        "ret_3m": live.get("ret_3m"),
        "ret_6m": live.get("ret_6m"),
        "dist_52w": live.get("dist_52w"),
        "adr_pct": live.get("adr_pct"),
        "above_ema20": live.get("above_ema20"),
        "above_sma50": live.get("above_sma50"),
        "stage2": live.get("stage2"),
        "dollar_vol_m": live.get("dollar_vol_m"),
        "rs_score": _get_rs_score(key, live),
        "industry": "Proxy ETF",
        "themes": [grp_name] if kind == "theme" else [],
        "group_name": grp_name,
        "group_kind": kind,
        "is_target": False,
        "is_etf": True,
        "uc_is_undercut": False,
    }
    for col in undercut_detectors.UNDERCUT_LOW_COLS:
        row[col] = live.get(col)
    return _attach_contraction_fields(row, key, cmap)


def _compute_leaders_board() -> Dict[str, Any]:
    """Computes live ranked leaderboards for Themes, Industries, and 11 SPDR Sectors (SPY mtime cached)."""
    global _LEADERS_CACHE
    spy_p = datastore.bar_path("SPY")
    spy_mtime = spy_p.stat().st_mtime if spy_p.exists() else None
    if _LEADERS_CACHE[1] is not None and _LEADERS_CACHE[0] == spy_mtime:
        return _LEADERS_CACHE[1]

    labels.load()
    active_set = _get_active_set()

    themes_board: List[Dict[str, Any]] = []
    for name in labels.all_themes():
        all_syms = {s for s in labels.tickers_in_theme(name) if not labels.is_etf(s)}
        if len(all_syms) < 2:
            continue
        act_syms = sorted(all_syms & active_set) if active_set else sorted(all_syms)
        eval_syms = act_syms if act_syms else sorted(all_syms)
        health = _compute_group_health(eval_syms, include_top_leaders=True)
        etf = labels.theme_etf(name) or ""
        etf_m = _get_live_bar_metrics(etf) if etf else {}
        themes_board.append({
            "name": name,
            "kind": "theme",
            "etf": etf,
            "etf_1m": etf_m.get("ret_1m"),
            "active_count": len(act_syms),
            "total_count": len(all_syms),
            **health,
        })
    _apply_relative_ranks(themes_board)
    themes_board.sort(key=lambda x: (-(x.get("score") or -1.0), -(x.get("rs_rank") or -1), x["name"]))

    ind_all_map: Dict[str, List[str]] = {}
    ind_act_map: Dict[str, List[str]] = {}
    for sym, ind in (labels._SECTOR or {}).items():
        if not ind or labels.is_etf(sym) or "=" in sym:
            continue
        ind_all_map.setdefault(ind, []).append(sym)
        if not active_set or sym in active_set:
            ind_act_map.setdefault(ind, []).append(sym)

    industries_board: List[Dict[str, Any]] = []
    for name, all_syms in ind_all_map.items():
        if len(all_syms) < 2:
            continue
        act_syms = ind_act_map.get(name, [])
        eval_syms = act_syms if act_syms else all_syms
        health = _compute_group_health(eval_syms, include_top_leaders=True)
        etf = labels.spdr_of(name) or ""
        industries_board.append({
            "name": name,
            "kind": "industry",
            "etf": etf,
            "active_count": len(act_syms),
            "total_count": len(all_syms),
            **health,
        })
    _apply_relative_ranks(industries_board)
    industries_board.sort(key=lambda x: (-(x.get("score") or -1.0), -(x.get("rs_rank") or -1), x["name"]))

    spdr_board: List[Dict[str, Any]] = []
    for etf, sec_name in SPDR_SECTOR_NAMES.items():
        act_syms = sorted(labels.spdr_members(etf, active_set)) if active_set else []
        health = _compute_group_health(act_syms, include_top_leaders=True)
        etf_m = _get_live_bar_metrics(etf)
        spdr_board.append({
            "name": sec_name,
            "spdr_etf": etf,
            "etf": etf,
            "kind": "spdr",
            "etf_close": etf_m.get("close"),
            "etf_1d": etf_m.get("pct_change"),
            "etf_1w": etf_m.get("ret_1w"),
            "etf_1m": etf_m.get("ret_1m"),
            "active_count": len(act_syms),
            "total_count": len(act_syms),
            **health,
        })
    _apply_relative_ranks(spdr_board)
    spdr_board.sort(key=lambda x: (-(x.get("score") or -1.0), -(x.get("rs_rank") or -1), x["name"]))

    spy_m = _get_live_bar_metrics("SPY")
    board = {
        "as_of": spy_m.get("as_of", ""),
        "themes": themes_board,
        "industries": industries_board,
        "sectors": spdr_board,
        "active_universe_count": len(active_set),
    }
    _LEADERS_CACHE = (spy_mtime, board)
    return board


def _enrich_symbol(sym: str) -> Dict[str, Any]:
    labels.load()
    key = labels._key(sym)
    meta = _load_ticker_meta()
    active_set = _get_active_set()

    info = dict(meta.get(key, {"symbol": key, "name": "", "exchange": "NASDAQ"}))
    info["symbol"] = key
    exch = _clean_exchange(info.get("exchange"), key)
    info["exchange"] = exch
    info["full_symbol"] = f"{exch}:{key}"
    info["industry"] = labels.sector(key) or ""
    info["themes"] = labels.themes(key)
    info["is_active"] = key in active_set
    live_info = _get_live_bar_metrics(key)
    info.update(live_info)
    info["rs_score"] = _get_rs_score(key, live_info)

    board = _compute_leaders_board()
    theme_board_map = {x["name"]: x for x in board.get("themes", [])}
    ind_board_map = {x["name"]: x for x in board.get("industries", [])}

    peer_groups: List[Dict[str, Any]] = []
    for th in info["themes"]:
        if th in theme_board_map:
            b = theme_board_map[th]
            raw_syms = [s for s in labels.tickers_in_theme(th) if not labels.is_etf(s)]
            act_syms = [s for s in raw_syms if not active_set or s in active_set] or raw_syms
            strict_cnt = sum(1 for s in act_syms if info["industry"] and labels.sector(s) == info["industry"])
            peer_groups.append({**b, "strict_count": strict_cnt})
        else:
            raw_syms = [s for s in labels.tickers_in_theme(th) if not labels.is_etf(s)]
            act_syms = [s for s in raw_syms if not active_set or s in active_set] or raw_syms
            health = _compute_group_health(act_syms)
            strict_cnt = sum(1 for s in act_syms if info["industry"] and labels.sector(s) == info["industry"])
            peer_groups.append({
                "kind": "theme",
                "name": th,
                "etf": labels.theme_etf(th) or "",
                "strict_count": strict_cnt,
                **health,
            })

    if info["industry"]:
        ind_name = info["industry"]
        if ind_name in ind_board_map:
            b = ind_board_map[ind_name]
            peer_groups.append({**b, "strict_count": b.get("active_count", b.get("count", 0))})
        else:
            raw_ind = [s for s in labels.tickers_in_sector(ind_name) if not labels.is_etf(s) and labels.sector(s) == ind_name]
            act_ind = [s for s in raw_ind if not active_set or s in active_set] or raw_ind
            health = _compute_group_health(act_ind)
            peer_groups.append({
                "kind": "industry",
                "name": ind_name,
                "etf": labels.spdr_of(ind_name) or "",
                "strict_count": len(act_ind),
                **health,
            })

    info["peer_groups"] = peer_groups
    return info


def _build_export_payload(
    sel_themes: List[str],
    sel_industries: List[str],
    sel_sectors: Optional[List[str]] = None,
    scope: str = "active",
    min_price: float = 0.0,
    min_dvol_m: float = 0.0,
    min_coil: Optional[float] = None,
    coil_tier: str = "all",
    min_accum: Optional[float] = None,
    undercut_low_only: bool = False,
    undercut_threshold_atr: float = 0.0,
    sort_by: str = "ret_1m",
    sort_dir: str = "",
    fmt: str = "sections",
    target_symbol: str = "",
    strict_industry: bool = False,
    pin_target: bool = True,
    include_etf: bool = True,
) -> Dict[str, Any]:
    labels.load()
    active_set = _get_active_set()
    meta = _load_ticker_meta()
    cmap = _get_contraction_map()
    target_key = labels._key(target_symbol) if target_symbol else ""
    target_ind = labels.sector(target_key) if target_key else None

    groups_order: List[Tuple[str, str, set[str], Optional[str]]] = []
    for th in sel_themes:
        th_clean = th.strip()
        if th_clean:
            syms = {s for s in labels.tickers_in_theme(th_clean) if not labels.is_etf(s)}
            if strict_industry and target_ind:
                syms = {s for s in syms if labels.sector(s) == target_ind or s == target_key}
            groups_order.append(("theme", th_clean, syms, _get_proxy_etf("theme", th_clean)))
    for ind in sel_industries:
        ind_clean = ind.strip()
        if ind_clean:
            syms = {
                s for s in labels.tickers_in_sector(ind_clean)
                if not labels.is_etf(s) and (labels.sector(s) == ind_clean or not labels.sector(s))
            }
            groups_order.append(("industry", ind_clean, syms, _get_proxy_etf("industry", ind_clean)))
    for spdr in (sel_sectors or []):
        etf = spdr.strip().upper()
        if etf in SPDR_SECTOR_NAMES:
            pool = active_set if (scope == "active" and active_set) else set((labels._SECTOR or {}).keys())
            syms = {s for s in labels.spdr_members(etf, pool) if not labels.is_etf(s)}
            groups_order.append(("spdr", f"{SPDR_SECTOR_NAMES[etf]} ({etf})", syms, etf))

    def build_row(sym: str, grp_name: str, kind: str) -> Optional[Dict[str, Any]]:
        if labels.is_etf(sym) or "=" in sym or (len(sym) == 5 and sym.endswith("XXX")):
            return None
        if scope == "active" and active_set and sym not in active_set and sym != target_key:
            return None
        m = meta.get(sym, {"symbol": sym, "name": "", "exchange": "NASDAQ"})
        live = _get_live_bar_metrics(sym)
        px = live.get("close")
        dv = live.get("dollar_vol_m")
        if sym != target_key:
            if min_price > 0 and (px is None or px < min_price):
                return None
            if min_dvol_m > 0 and (dv is None or dv < min_dvol_m):
                return None
        exch = _clean_exchange(m.get("exchange"), sym)
        row = {
            "symbol": sym,
            "exchange": exch,
            "full_symbol": f"{exch}:{sym}",
            "name": m.get("name", ""),
            "close": px,
            "pct_change": live.get("pct_change"),
            "ret_1w": live.get("ret_1w"),
            "ret_1m": live.get("ret_1m"),
            "ret_3m": live.get("ret_3m"),
            "ret_6m": live.get("ret_6m"),
            "dist_52w": live.get("dist_52w"),
            "adr_pct": live.get("adr_pct"),
            "above_ema20": live.get("above_ema20"),
            "above_sma50": live.get("above_sma50"),
            "stage2": live.get("stage2"),
            "dollar_vol_m": dv,
            "rs_score": _get_rs_score(sym, live),
            "industry": labels.sector(sym) or "",
            "themes": labels.themes(sym),
            "group_name": grp_name,
            "group_kind": kind,
            "is_target": bool(target_key and sym == target_key),
            "is_etf": False,
        }
        for col in undercut_detectors.UNDERCUT_LOW_COLS:
            row[col] = live.get(col)
        row["uc_is_undercut"] = undercut_detectors.is_first_undercut_at_threshold(
            row.get("uc_cur_depth_atr"),
            row.get("uc_prev_max_depth_atr"),
            threshold_atr=undercut_threshold_atr,
            has_pivot_low=bool(row.get("uc_has_pivot_low", False)),
        )
        _attach_contraction_fields(row, sym, cmap)
        if sym != target_key and not _passes_contraction_filters(row, min_coil=min_coil, coil_tier=coil_tier, min_accum=min_accum):
            return None
        if sym != target_key and undercut_low_only and not row["uc_is_undercut"]:
            return None
        return row

    effective_dir = (sort_dir or "").strip().lower()
    if effective_dir not in ("asc", "desc"):
        effective_dir = "asc" if sort_by in ("symbol", "dist_52w") else "desc"

    def sort_key(row: Dict[str, Any]):
        if pin_target and row.get("is_target"):
            tier = 0
        elif row.get("is_etf"):
            tier = 1
        else:
            tier = 2
        if sort_by == "symbol":
            sym = row["symbol"]
            if effective_dir == "desc":
                rev_sym = tuple(-ord(ch) for ch in sym) + (1,)
                return (tier, 0, rev_sym)
            return (tier, 0, sym)
        if sort_by == "coil_accum":
            is_pin = bool(row.get("is_buyout_pin", False)) or (row.get("contraction_tier") == "Pinned")
            cs, acc = row.get("contraction_score"), row.get("accum_score")
            val = None if (is_pin or cs is None or acc is None) else (0.5 * float(cs) + 0.5 * float(acc))
        else:
            val = row.get(sort_by)
        if val is None:
            return (tier, 1, 0.0, row["symbol"])
        num_val = float(val)
        return (tier, 0, num_val if effective_dir == "asc" else -num_val, row["symbol"])

    sections: List[Dict[str, Any]] = []
    all_rows_map: Dict[str, Dict[str, Any]] = {}
    stock_syms_for_breadth: List[str] = []
    seen_breadth: set[str] = set()
    tv_lines: List[str] = []
    seen_in_comma: set[str] = set()
    comma_syms: List[str] = []

    for kind, grp_name, raw_syms, proxy_etf in groups_order:
        rows: List[Dict[str, Any]] = []
        for sym in raw_syms:
            row = build_row(sym, grp_name, kind)
            if row is None:
                continue
            rows.append(row)
            if sym not in all_rows_map:
                all_rows_map[sym] = row
            if sym not in seen_breadth:
                seen_breadth.add(sym)
                stock_syms_for_breadth.append(sym)

        if include_etf and proxy_etf:
            etf_row = _build_etf_row(proxy_etf, grp_name, kind)
            etf_row["uc_is_undercut"] = undercut_detectors.is_first_undercut_at_threshold(
                etf_row.get("uc_cur_depth_atr"),
                etf_row.get("uc_prev_max_depth_atr"),
                threshold_atr=undercut_threshold_atr,
                has_pivot_low=bool(etf_row.get("uc_has_pivot_low", False)),
            )
            rows.append(etf_row)
            if proxy_etf not in all_rows_map:
                all_rows_map[proxy_etf] = etf_row

        rows.sort(key=sort_key)
        hdr_label = f"{grp_name} ({target_ind})" if (strict_industry and kind == "theme" and target_ind) else grp_name
        sections.append({"kind": kind, "name": hdr_label, "etf": proxy_etf or "", "count": len(rows), "rows": rows})
        if rows:
            tv_lines.append(f"### {hdr_label}")
            for r in rows:
                tv_lines.append(r["full_symbol"])
                if r["full_symbol"] not in seen_in_comma:
                    seen_in_comma.add(r["full_symbol"])
                    comma_syms.append(r["full_symbol"])

    all_rows = sorted(all_rows_map.values(), key=sort_key)
    copy_text = ", ".join(comma_syms)
    export_text = copy_text if fmt == "comma" else "\n".join(tv_lines)
    breadth = _compute_group_health(stock_syms_for_breadth)

    return {
        "sections": sections,
        "rows": all_rows,
        "unique_count": len(all_rows),
        "stock_count": len(stock_syms_for_breadth),
        "group_count": len(groups_order),
        "export_text": export_text,
        "copy_text": copy_text,
        "format": fmt,
        "breadth": breadth,
        "strict_industry": bool(strict_industry and target_ind),
        "target_industry": target_ind or "",
        "include_etf": include_etf,
    }


@app.route("/api/leaders")
def api_leaders():
    return jsonify(_compute_leaders_board())


@app.route("/api/groups")
def api_groups():
    board = _compute_leaders_board()
    return jsonify({
        "as_of": board["as_of"],
        "themes": board["themes"],
        "industries": board["industries"],
        "sectors": board["sectors"],
        "active_universe_count": board["active_universe_count"],
    })


@app.route("/api/leading_stocks")
def api_leading_stocks():
    """IBD 1-99 Leading Stocks screener matching Port 8786 filters (Min RS, Min $Vol, Min ADR%, Trend Postures)."""
    min_rs = request.args.get("min_rs", default=80, type=int)
    min_dvol_m = request.args.get("min_dvol_m", default=100.0, type=float)
    min_adr_pct = request.args.get("min_adr_pct", default=3.0, type=float)
    trend = (request.args.get("trend", "all") or "all").strip().lower()
    theme_f = (request.args.get("theme", "all") or "all").strip()
    ind_f = (request.args.get("industry", "all") or "all").strip()
    min_coil = request.args.get("min_coil", default=None, type=float)
    coil_tier = (request.args.get("coil_tier", "all") or "all").strip().lower()
    min_accum = request.args.get("min_accum", default=None, type=float)
    undercut_low_only = (request.args.get("undercut_low_only", "false") or "false").strip().lower() in ("true", "1")
    uc_thr_raw = request.args.get("undercut_threshold_atr", default=None, type=float)
    undercut_threshold_atr = 0.0 if uc_thr_raw is None else uc_thr_raw
    sort_by = (request.args.get("sort_by", "rs_score") or "rs_score").strip()
    sort_dir = (request.args.get("sort_dir", "desc") or "desc").strip().lower()
    download = request.args.get("download", "0") == "1"

    rows = _compute_leading_stocks_universe()
    out: List[Dict[str, Any]] = []
    for r in rows:
        rs = r.get("rs_score")
        dv = r.get("dollar_vol_m")
        adr = r.get("adr_pct")
        if min_rs and (rs is None or rs < min_rs):
            continue
        if min_dvol_m and (dv is None or dv < min_dvol_m):
            continue
        if min_adr_pct and (adr is None or adr < min_adr_pct):
            continue
        if trend == "stage2" and not r.get("stage2"):
            continue
        elif trend == "above_50" and not r.get("above_sma50"):
            continue
        elif trend == "above_200" and not r.get("above_sma200"):
            continue
        elif trend == "near_high" and (r.get("dist_52w") is None or r["dist_52w"] > 15.0):
            continue
        if theme_f and theme_f.lower() != "all" and theme_f not in (r.get("themes") or []):
            continue
        if ind_f and ind_f.lower() != "all" and r.get("industry") != ind_f:
            continue
        if not _passes_contraction_filters(r, min_coil=min_coil, coil_tier=coil_tier, min_accum=min_accum):
            continue
        is_uc = undercut_detectors.is_first_undercut_at_threshold(
            r.get("uc_cur_depth_atr"),
            r.get("uc_prev_max_depth_atr"),
            threshold_atr=undercut_threshold_atr,
            has_pivot_low=bool(r.get("uc_has_pivot_low", False)),
        )
        if undercut_low_only and not is_uc:
            continue
        out.append({**r, "uc_is_undercut": is_uc})

    rev = (sort_dir != "asc")
    if sort_by == "symbol":
        out.sort(key=lambda r: r["symbol"], reverse=rev)
    elif sort_by == "dist_52w":
        out.sort(key=lambda r: (1 if r.get("dist_52w") is None else 0, r.get("dist_52w") if r.get("dist_52w") is not None else 1e9))
    else:
        out.sort(key=lambda r: (1 if r.get(sort_by) is None else 0, -(r[sort_by] if r.get(sort_by) is not None else -1e9) if rev else (r[sort_by] if r.get(sort_by) is not None else 1e9), r["symbol"]))

    copy_text = ", ".join(r["full_symbol"] for r in out)

    # Grouped .txt export by primary theme (fallback industry)
    grp_buckets: Dict[str, List[str]] = {}
    for r in out:
        thms = r.get("themes") or []
        key = thms[0] if thms else (r.get("industry") or "Other")
        grp_buckets.setdefault(key, []).append(r["full_symbol"])
    tv_lines: List[str] = []
    for k in sorted(grp_buckets.keys(), key=lambda g: (-len(grp_buckets[g]), g)):
        tv_lines.append(f"### {k}")
        tv_lines.extend(grp_buckets[k])
    export_text = "\n".join(tv_lines)

    if download:
        today = dt.date.today().isoformat()
        fname = f"tv_leading_stocks_rs{min_rs}_{today}.txt"
        return Response(
            export_text,
            mimetype="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    as_of = out[0].get("as_of", "") if out else (_get_live_bar_metrics("SPY").get("as_of", ""))
    return jsonify({
        "count": len(out),
        "rows": out[:300],
        "copy_text": copy_text,
        "export_text": export_text,
        "as_of": as_of,
    })


@app.route("/api/chart/<symbol>")
def api_chart(symbol: str):
    """Returns 8786-style OHLCV, EMA10/20, SMA50/200, Vol MA20, and RS vs SPY (+ 21 EMA) chart series."""
    req_sym = labels._key(symbol.split(":")[-1])
    fallback_sym = labels._key(request.args.get("fallback", "").split(":")[-1]) if request.args.get("fallback") else ""

    sym = req_sym
    fallback_from = ""
    df = datastore.load_bars(sym)
    if (df is None or len(df) < 2) and fallback_sym:
        df = datastore.load_bars(fallback_sym)
        if df is not None and len(df) >= 2:
            fallback_from = req_sym
            sym = fallback_sym

    if df is None or len(df) < 2:
        return jsonify({"error": f"No bar data for {req_sym}"}), 404

    df_full = df.copy()
    c_full = df_full["close"].astype(float)
    v_full = df_full["volume"].astype(float)
    ema10_full = c_full.ewm(span=10, adjust=False).mean()
    ema20_full = c_full.ewm(span=20, adjust=False).mean()
    sma50_full = c_full.rolling(50, min_periods=10).mean()
    sma200_full = c_full.rolling(200, min_periods=40).mean()
    vol_ma20_full = v_full.rolling(20, min_periods=5).mean()

    df_w = df_full.tail(260)
    idx_w = df_w.index

    # RS vs SPY line + 21 EMA (matching serve_rs.py 8786)
    rs_line = []
    spy = datastore.load_bars("SPY")
    if spy is not None and len(spy) >= 20:
        spy_c = spy["close"].astype(float).reindex(df_full.index).ffill()
        ratio = (c_full / spy_c.replace(0, np.nan)).dropna()
        ratio_w = ratio.reindex(idx_w).dropna()
        if len(ratio_w) >= 2 and float(ratio_w.iloc[0]) > 0:
            norm = (ratio_w / float(ratio_w.iloc[0])) * 100.0
            norm_ma = norm.ewm(span=21, adjust=False).mean()
            for t_idx in norm.index:
                t_str = pd.Timestamp(t_idx).strftime("%Y-%m-%d")
                rs_line.append({
                    "time": t_str,
                    "value": round(float(norm.loc[t_idx]), 2),
                    "ma": round(float(norm_ma.loc[t_idx]), 2),
                })

    bars, volume, vol_ma20, ema10, ema20, sma50, sma200 = [], [], [], [], [], [], []
    for t_idx, row in df_w.iterrows():
        t_str = pd.Timestamp(t_idx).strftime("%Y-%m-%d")
        o_v, h_v, l_v, c_v, vol_v = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]), float(row["volume"])
        bars.append({"time": t_str, "open": round(o_v, 3), "high": round(h_v, 3), "low": round(l_v, 3), "close": round(c_v, 3)})
        volume.append({"time": t_str, "value": vol_v, "color": "rgba(16,185,129,0.45)" if c_v >= o_v else "rgba(239,68,68,0.45)"})
        if pd.notna(vol_ma20_full.loc[t_idx]):
            vol_ma20.append({"time": t_str, "value": round(float(vol_ma20_full.loc[t_idx]), 1)})
        if pd.notna(ema10_full.loc[t_idx]):
            ema10.append({"time": t_str, "value": round(float(ema10_full.loc[t_idx]), 2)})
        if pd.notna(ema20_full.loc[t_idx]):
            ema20.append({"time": t_str, "value": round(float(ema20_full.loc[t_idx]), 2)})
        if pd.notna(sma50_full.loc[t_idx]):
            sma50.append({"time": t_str, "value": round(float(sma50_full.loc[t_idx]), 2)})
        if pd.notna(sma200_full.loc[t_idx]):
            sma200.append({"time": t_str, "value": round(float(sma200_full.loc[t_idx]), 2)})

    live = _get_live_bar_metrics(sym)
    meta = _load_ticker_meta().get(sym, {})
    exch = _clean_exchange(meta.get("exchange"), sym)
    contraction_payload = contraction_engine.compute_latest_contraction(df_full)
    overlays_payload = contraction_engine.compute_chart_overlays(df_full, window=len(bars))
    undercut_payload = undercut_detectors.compute_latest_pivot_low_undercut_state(df_full)

    return jsonify({
        "symbol": sym,
        "exchange": exch,
        "full_symbol": f"{exch}:{sym}",
        "name": meta.get("name", "") or (f"{sym} ETF" if labels.is_etf(sym) else ""),
        "fallback_from": fallback_from,
        "is_etf": labels.is_etf(sym),
        "industry": labels.sector(sym) or ("Proxy ETF" if labels.is_etf(sym) else ""),
        "themes": labels.themes(sym),
        "rs_score": _get_rs_score(sym, live),
        "close": live.get("close"),
        "pct_change": live.get("pct_change"),
        "adr_pct": live.get("adr_pct"),
        "dollar_vol_m": live.get("dollar_vol_m"),
        "dist_52w": live.get("dist_52w"),
        "bars": bars,
        "volume": volume,
        "vol_ma20": vol_ma20,
        "ema10": ema10,
        "ema20": ema20,
        "sma50": sma50,
        "sma200": sma200,
        "rs_line": rs_line,
        "contraction": contraction_payload,
        "overlays": overlays_payload,
        "undercut": undercut_payload,
    })


@app.route("/api/lookup/<symbol>")
def api_lookup(symbol: str):
    return jsonify(_enrich_symbol(symbol))


@app.route("/api/search")
def api_search():
    q = (request.args.get("q") or "").strip().upper()
    if not q:
        return jsonify({"tickers": [], "themes": [], "industries": []})

    labels.load()
    meta = _load_ticker_meta()
    active_set = _get_active_set()

    exact, prefix, substr = [], [], []
    for sym, m in meta.items():
        nm = (m.get("name") or "").upper()
        if sym == q:
            exact.append(m)
        elif sym.startswith(q):
            prefix.append(m)
        elif q in sym or (len(q) >= 2 and q in nm):
            substr.append(m)

    def rank_item(m):
        sym = m["symbol"]
        return (0 if sym in active_set else 1, 0 if labels.themes(sym) else 1, sym)

    prefix.sort(key=rank_item)
    substr.sort(key=rank_item)
    matches = (exact + prefix + substr)[:12]
    tickers_out = [
        {
            "symbol": m["symbol"],
            "name": m.get("name", ""),
            "industry": labels.sector(m["symbol"]) or "",
            "themes": labels.themes(m["symbol"]),
            "is_active": m["symbol"] in active_set,
        }
        for m in matches
    ]

    ql = q.lower()
    matched_themes = [t for t in labels.all_themes() if ql in t.lower()][:8]
    all_inds = sorted({ind for sym, ind in (labels._SECTOR or {}).items() if ind and not labels.is_etf(sym)})
    matched_inds = [i for i in all_inds if ql in i.lower()][:8]

    return jsonify({"tickers": tickers_out, "themes": matched_themes, "industries": matched_inds})


@app.route("/api/export")
def api_export():
    raw_themes = request.args.get("themes", "")
    raw_inds = request.args.get("industries", "")
    raw_secs = request.args.get("sectors", "")
    sel_themes = [x.strip() for x in raw_themes.split("||") if x.strip()] if "||" in raw_themes else [x.strip() for x in raw_themes.split(",") if x.strip()]
    sel_inds = [x.strip() for x in raw_inds.split("||") if x.strip()] if "||" in raw_inds else [x.strip() for x in raw_inds.split(",") if x.strip()]
    sel_secs = [x.strip() for x in raw_secs.split("||") if x.strip()] if "||" in raw_secs else [x.strip() for x in raw_secs.split(",") if x.strip()]
    scope = request.args.get("scope", "active")
    min_price = request.args.get("min_price", default=0.0, type=float) or 0.0
    min_dvol_m = request.args.get("min_dvol_m", default=0.0, type=float) or 0.0
    min_coil = request.args.get("min_coil", default=None, type=float)
    coil_tier = (request.args.get("coil_tier", "all") or "all").strip().lower()
    min_accum = request.args.get("min_accum", default=None, type=float)
    undercut_low_only = (request.args.get("undercut_low_only", "false") or "false").strip().lower() in ("true", "1")
    uc_thr_raw = request.args.get("undercut_threshold_atr", default=None, type=float)
    undercut_threshold_atr = 0.0 if uc_thr_raw is None else uc_thr_raw
    sort_by = request.args.get("sort_by", "ret_1m")
    sort_dir = request.args.get("sort_dir", "")
    fmt = request.args.get("format", "sections")
    target_symbol = request.args.get("target", "").strip().upper()
    strict_industry = request.args.get("strict_industry", "0") == "1"
    pin_target = request.args.get("pin_target", "1") != "0"
    include_etf = request.args.get("include_etf", "1") != "0"
    download = request.args.get("download", "0") == "1"

    payload = _build_export_payload(
        sel_themes=sel_themes,
        sel_industries=sel_inds,
        sel_sectors=sel_secs,
        scope=scope,
        min_price=min_price,
        min_dvol_m=min_dvol_m,
        min_coil=min_coil,
        coil_tier=coil_tier,
        min_accum=min_accum,
        undercut_low_only=undercut_low_only,
        undercut_threshold_atr=undercut_threshold_atr,
        sort_by=sort_by,
        sort_dir=sort_dir,
        fmt=fmt,
        target_symbol=target_symbol,
        strict_industry=strict_industry,
        pin_target=pin_target,
        include_etf=include_etf,
    )

    if download:
        today = dt.date.today().isoformat()
        slug_parts = ([target_symbol] if target_symbol else []) + (sel_themes + sel_inds + sel_secs)[:2]
        slug = "_".join(p.lower().replace(" ", "_").replace("&", "and").replace("/", "_") for p in slug_parts) or "peers"
        fname = f"tv_{slug}_{today}.txt"
        return Response(
            payload["export_text"],
            mimetype="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
    return jsonify(payload)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Leading Sectors, Themes & Leading Stocks Studio</title>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {
    --bg: #080c14; --panel: #0f1624; --panel2: #141d2f; --border: #1f2b42;
    --text: #e2e8f0; --muted: #94a3b8; --dim: #64748b;
    --accent: #38bdf8; --green: #10b981; --red: #ef4444; --amber: #f59e0b; --purple: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    font-size: 12.5px; height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  .topbar {
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 8px 14px; display: flex; align-items: center; gap: 11px; flex-wrap: wrap;
  }
  .brand { font-weight: 800; font-size: 14px; display: flex; align-items: center; gap: 7px; white-space: nowrap; }
  .brand-badge {
    background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.35);
    font-size: 10px; padding: 2px 7px; border-radius: 99px; font-weight: 700;
  }
  .mode-switch { display: inline-flex; background: var(--bg); border: 1px solid var(--border); border-radius: 7px; padding: 2px; gap: 2px; }
  .mode-btn {
    border: none; background: transparent; color: var(--muted); padding: 5px 10px; border-radius: 5px;
    font-size: 11.5px; font-weight: 700; cursor: pointer; white-space: nowrap;
  }
  .mode-btn.active { background: #0284c7; color: #fff; }
  .search-wrap { position: relative; flex: 1; max-width: 390px; min-width: 210px; }
  .search-input {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 11px; font-size: 12px; outline: none;
  }
  .search-input:focus { border-color: var(--accent); }
  .search-dd {
    position: absolute; top: 100%; left: 0; right: 0; margin-top: 4px;
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
    max-height: 360px; overflow-y: auto; z-index: 60; display: none;
    box-shadow: 0 12px 32px rgba(0,0,0,0.55);
  }
  .search-dd.open { display: block; }
  .dd-section { padding: 6px 10px 3px; font-size: 10px; font-weight: 700; color: var(--dim); text-transform: uppercase; letter-spacing: 0.5px; }
  .dd-item {
    padding: 7px 12px; cursor: pointer; display: flex; align-items: center; justify-content: space-between; gap: 10px;
    border-bottom: 1px solid rgba(255,255,255,0.03);
  }
  .dd-item:hover { background: rgba(56,189,248,0.12); }
  .dd-sym { font-weight: 700; color: #fff; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .dd-sub { color: var(--muted); font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

  .peer-strip {
    background: linear-gradient(90deg, #0c1424, #10192b);
    border-bottom: 1px solid var(--border); padding: 7px 14px;
    display: none; flex-direction: column; gap: 6px;
  }
  .peer-strip.visible { display: flex; }
  .peer-strip-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .sb-sym { font-size: 14px; font-weight: 800; color: #fff; font-family: ui-monospace, monospace; }
  .sb-name { color: var(--muted); font-size: 11.5px; }
  .sb-stat { font-size: 11px; font-family: ui-monospace, monospace; padding: 2px 7px; border-radius: 5px; background: rgba(255,255,255,0.05); }
  .health-cards { display: flex; gap: 7px; overflow-x: auto; padding-bottom: 2px; }
  .health-card {
    min-width: 220px; background: var(--panel); border: 1px solid var(--border); border-radius: 7px;
    padding: 6px 10px; cursor: pointer; transition: all 0.12s; flex-shrink: 0;
  }
  .health-card:hover { border-color: var(--accent); background: #131e33; }
  .health-card.active { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); background: rgba(56,189,248,0.10); }
  .hc-hdr { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 4px; }
  .hc-title { font-weight: 700; font-size: 11.5px; color: #fff; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .hc-kind { font-size: 9.5px; font-weight: 700; text-transform: uppercase; padding: 1px 5px; border-radius: 4px; }
  .hc-kind-theme { background: rgba(56,189,248,0.16); color: #7dd3fc; }
  .hc-kind-ind { background: rgba(167,139,250,0.16); color: #c4b5fd; }
  .hc-badge { font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 99px; }
  .hb-Leading { background: rgba(16,185,129,0.22); color: #34d399; }
  .hb-Reclaiming { background: rgba(6,182,212,0.22); color: #22d3ee; }
  .hb-Confirming { background: rgba(56,189,248,0.20); color: #7dd3fc; }
  .hb-Pullback { background: rgba(245,158,11,0.22); color: #fbbf24; }
  .hb-Mixed { background: rgba(148,163,184,0.18); color: #cbd5e1; }
  .hb-Lagging { background: rgba(239,68,68,0.20); color: #f87171; }
  .rs-pill { display: inline-block; min-width: 26px; text-align: center; font-family: ui-monospace, monospace; font-size: 11px; font-weight: 800; padding: 1px 5px; border-radius: 5px; }
  .rs-hi { background: rgba(16,185,129,0.22); color: #34d399; }
  .rs-midhi { background: rgba(56,189,248,0.20); color: #7dd3fc; }
  .rs-mid { background: rgba(245,158,11,0.18); color: #fbbf24; }
  .rs-lo { background: rgba(239,68,68,0.20); color: #f87171; }
  .hc-metrics { display: flex; gap: 7px; flex-wrap: wrap; font-size: 10.5px; font-family: ui-monospace, monospace; color: var(--muted); }

  .workspace { flex: 1; display: flex; min-height: 0; }
  .sidebar {
    width: 300px; flex-shrink: 0; background: var(--panel); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; min-height: 0;
  }
  .sb-tabs { display: flex; border-bottom: 1px solid var(--border); }
  .sb-tab {
    flex: 1; padding: 8px 6px; text-align: center; cursor: pointer; font-weight: 700; font-size: 11px;
    color: var(--muted); background: transparent; border: none; border-bottom: 2px solid transparent;
  }
  .sb-tab.active { color: var(--accent); border-bottom-color: var(--accent); background: rgba(56,189,248,0.06); }
  .sb-filter { padding: 7px 8px; border-bottom: 1px solid var(--border); display: flex; gap: 5px; align-items: center; }
  .sb-filter input {
    flex: 1; min-width: 0; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 8px; font-size: 11.5px; outline: none;
  }
  .sb-filter select {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 5px; padding: 4px 5px; font-size: 11px;
  }
  .group-list { flex: 1; overflow-y: auto; padding: 3px 0; }
  .group-row {
    padding: 6px 9px; display: flex; align-items: center; gap: 6px; cursor: pointer;
    border-bottom: 1px solid rgba(255,255,255,0.025); transition: background 0.1s;
  }
  .group-row:hover { background: rgba(255,255,255,0.04); }
  .group-row.selected { background: rgba(56,189,248,0.14); }
  .group-row input[type=checkbox] { accent-color: var(--accent); cursor: pointer; }
  .dot-h { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
  .dot-Leading { background: var(--green); }
  .dot-Reclaiming { background: #22d3ee; }
  .dot-Confirming { background: var(--accent); }
  .dot-Pullback { background: var(--amber); }
  .dot-Mixed { background: #94a3b8; }
  .dot-Lagging { background: var(--red); }
  .grp-name { flex: 1; font-size: 11.5px; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .grp-m1 { font-size: 10.5px; font-family: ui-monospace, monospace; font-weight: 700; min-width: 44px; text-align: right; }
  .grp-cnt {
    font-size: 10px; font-family: ui-monospace, monospace; color: var(--muted);
    background: rgba(255,255,255,0.06); padding: 1px 5px; border-radius: 99px;
  }
  .grp-etf { font-size: 9.5px; font-family: ui-monospace, monospace; color: var(--amber); font-weight: 700; }

  /* Right Main Panel: Horizontal 50/50 Split (Top: List, Bottom: Chart) */
  .main { flex: 1; display: flex; flex-direction: column; min-width: 0; min-height: 0; }
  .top-list-pane {
    flex: 1 1 50%; min-height: 160px; display: flex; flex-direction: column; overflow: hidden;
    border-bottom: 2px solid var(--border);
  }
  .bottom-chart-pane {
    flex: 1 1 50%; min-height: 200px; display: flex; flex-direction: column; background: #0c0f16; position: relative;
  }
  .chart-hdr {
    background: var(--panel); border-bottom: 1px solid var(--border); padding: 6px 12px;
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap; flex-shrink: 0;
  }
  .chart-sym { font-size: 14px; font-weight: 800; color: #fff; font-family: ui-monospace, monospace; }
  .chart-meta { font-size: 11.5px; color: var(--muted); }
  .chart-legend { margin-left: auto; display: flex; align-items: center; gap: 10px; font-size: 10.5px; color: var(--muted); }
  .leg-dot { display: inline-block; width: 8px; height: 2px; vertical-align: middle; margin-right: 3px; }
  .chart-stage { flex: 1; position: relative; min-height: 0; width: 100%; }
  #chart_tv { width: 100%; height: 100%; }
  #chart_hud {
    position: absolute; top: 6px; left: 10px; z-index: 10; pointer-events: none;
    background: rgba(12,15,22,0.85); border: 1px solid rgba(31,43,66,0.9); border-radius: 5px;
    padding: 3px 8px; font-size: 11px; font-family: ui-monospace, monospace; color: #cbd5e1;
    display: none; gap: 9px; flex-wrap: wrap;
  }

  .controls {
    background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 7px 12px; display: flex; align-items: center; gap: 9px; flex-wrap: wrap; flex-shrink: 0;
  }
  .ctrl-grp { display: flex; align-items: center; gap: 5px; font-size: 11px; color: var(--muted); }
  .ctrl-grp select, .ctrl-grp input[type=number] {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 5px; padding: 3px 6px; font-size: 11.5px;
  }
  .ctrl-grp input[type=number] { width: 58px; font-family: ui-monospace, monospace; }
  .ctrl-check { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; color: #cbd5e1; cursor: pointer; }
  .ctrl-check input { accent-color: var(--accent); cursor: pointer; }
  .spacer { flex: 1; }
  .btn {
    padding: 4px 10px; border-radius: 6px; font-size: 11.5px; font-weight: 700; cursor: pointer;
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    display: inline-flex; align-items: center; gap: 5px; transition: all 0.12s; white-space: nowrap;
  }
  .btn:hover { border-color: var(--accent); color: #fff; }
  .btn-primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  .btn-primary:hover { background: #0369a1; }
  .btn-green { background: rgba(16,185,129,0.16); border-color: rgba(16,185,129,0.45); color: #34d399; }
  .btn-green:hover { background: rgba(16,185,129,0.28); color: #fff; }
  .rs-chip {
    padding: 3px 7px; border-radius: 5px; font-size: 11px; font-weight: 700; cursor: pointer;
    border: 1px solid var(--border); background: var(--bg); color: var(--muted);
  }
  .rs-chip.active { background: rgba(56,189,248,0.2); border-color: var(--accent); color: #fff; }

  .selected-bar {
    padding: 5px 12px; background: #0b111e; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 7px; flex-wrap: wrap; min-height: 32px; flex-shrink: 0;
  }
  .pill {
    display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 99px;
    font-size: 11px; font-weight: 700; cursor: pointer; border: 1px solid transparent;
  }
  .pill-theme { background: var(--accent); color: #04101a; }
  .pill-ind { background: var(--purple); color: #120826; }
  .pill-spdr { background: var(--amber); color: #1a1002; }
  .breadth-strip {
    margin-left: auto; display: flex; align-items: center; gap: 9px; flex-wrap: wrap;
    font-size: 11px; font-family: ui-monospace, monospace; color: var(--muted);
  }

  .table-pane { flex: 1; overflow-y: auto; min-width: 0; min-height: 0; }
  table { width: 100%; border-collapse: collapse; }
  th {
    position: sticky; top: 0; background: var(--panel); border-bottom: 1px solid var(--border);
    text-align: left; padding: 6px 8px; font-size: 10.5px; color: var(--muted); font-weight: 700; white-space: nowrap; z-index: 2;
  }
  th.sortable { cursor: pointer; }
  th.sortable:hover { color: #fff; }
  td { padding: 5px 8px; border-bottom: 1px solid rgba(255,255,255,0.03); font-size: 11.5px; white-space: nowrap; }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: rgba(56,189,248,0.08); }
  tbody tr.active-row { background: rgba(56,189,248,0.18) !important; box-shadow: inset 3px 0 0 var(--accent); }
  tbody tr.target-row { background: rgba(245,158,11,0.12); box-shadow: inset 3px 0 0 var(--amber); }
  tbody tr.etf-row { background: rgba(56,189,248,0.06); }
  .etf-badge {
    display: inline-block; font-size: 9.5px; font-weight: 800; padding: 1px 5px; border-radius: 4px;
    background: rgba(245,158,11,0.22); color: #fbbf24; border: 1px solid rgba(245,158,11,0.45); margin-right: 4px;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .pos { color: var(--green); }
  .neg { color: var(--red); }
  .trend-pill { font-size: 9.5px; font-weight: 700; padding: 1px 5px; border-radius: 4px; margin-right: 3px; }
  .tp-ok { background: rgba(16,185,129,0.16); color: #34d399; }
  .tp-no { background: rgba(239,68,68,0.16); color: #f87171; }
  .tp-stg2 { background: rgba(56,189,248,0.18); color: #7dd3fc; }
  .coil-pill {
    display: inline-block; font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; border: 1px solid transparent;
  }
  .coil-aplus { background: rgba(234,179,8,0.16); color: #fbbf24; border-color: rgba(234,179,8,0.45); }
  .coil-coiling { background: rgba(6,182,212,0.16); color: #22d3ee; border-color: rgba(6,182,212,0.4); }
  .coil-tight { background: rgba(148,163,184,0.14); color: #cbd5e1; border-color: rgba(148,163,184,0.3); }
  .coil-pinned { background: rgba(100,116,139,0.14); color: #64748b; border-color: rgba(100,116,139,0.25); }
  .coil-loose { color: #64748b; }
  .uc-hit { background: rgba(244,63,94,0.16); color: #fb7185; border-color: rgba(244,63,94,0.4); }
  .tag-mini {
    display: inline-block; padding: 1px 5px; margin: 1px 3px 1px 0; border-radius: 4px;
    font-size: 10px; background: rgba(56,189,248,0.12); color: #7dd3fc; cursor: pointer;
  }
  .tag-mini:hover { background: var(--accent); color: #04101a; }
  .leader-chip {
    display: inline-block; padding: 1px 5px; margin-right: 3px; border-radius: 4px;
    font-size: 10px; font-family: ui-monospace, monospace; background: rgba(16,185,129,0.12); color: #6ee7b7;
  }
  .leader-chip:hover { background: var(--green); color: #04150e; }
  .empty-state {
    padding: 36px 20px; text-align: center; color: var(--muted); font-size: 12.5px; line-height: 1.6; white-space: normal;
  }

  .view-panel { flex: 1; display: none; flex-direction: column; min-height: 0; }
  .view-panel.active { display: flex; }
  .lb-tab {
    padding: 4px 10px; border-radius: 6px; font-size: 11.5px; font-weight: 700; cursor: pointer;
    border: 1px solid var(--border); background: var(--bg); color: var(--muted);
  }
  .lb-tab.active { background: rgba(56,189,248,0.16); border-color: var(--accent); color: #fff; }
  .score-bar {
    display: inline-block; width: 40px; height: 5px; background: rgba(255,255,255,0.08);
    border-radius: 3px; overflow: hidden; vertical-align: middle; margin-left: 4px;
  }
  .score-fill { height: 100%; border-radius: 3px; }
  .toast {
    position: fixed; bottom: 16px; right: 16px; background: #065f46; color: #ecfdf5;
    border: 1px solid #10b981; padding: 8px 14px; border-radius: 8px; font-weight: 700;
    font-size: 12px; display: none; z-index: 100; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand">⚡ Themes, Sectors &amp; Leaders <span class="brand-badge">PORT 8794</span></div>
    <div class="mode-switch">
      <button id="btn-mode-leaders" class="mode-btn active" onclick="setMainView('leaders')">🏆 Leading Sectors &amp; Themes</button>
      <button id="btn-mode-stocks" class="mode-btn" onclick="setMainView('stocks')">📈 Leading Stocks</button>
      <button id="btn-mode-peers" class="mode-btn" onclick="setMainView('peers')">📋 Peer List &amp; TV Export</button>
    </div>
    <div class="search-wrap">
      <input id="global-search" class="search-input" type="text" placeholder="🔍 Check a stock's peers (e.g. VRT, CRDO, MU, RKLB, COIN)..." autocomplete="off">
      <div id="search-dd" class="search-dd"></div>
    </div>
    <span id="status-summary" style="color:var(--muted); font-size:11px;"></span>
  </div>

  <!-- Target Stock & Peer Group Health Cards -->
  <div id="peer-strip" class="peer-strip">
    <div class="peer-strip-top">
      <span id="sb-sym" class="sb-sym"></span>
      <span id="sb-name" class="sb-name"></span>
      <span id="sb-stats" style="display:inline-flex; gap:6px; flex-wrap:wrap;"></span>
      <button class="btn" style="margin-left:auto; padding:3px 9px; font-size:11px;" onclick="closePeerStrip()">✕ Clear Target</button>
    </div>
    <div id="health-cards" class="health-cards"></div>
  </div>

  <div class="workspace">
    <div class="sidebar">
      <div class="sb-tabs">
        <button id="tab-themes" class="sb-tab active" onclick="switchTab('theme')">Themes (<span id="cnt-themes">0</span>)</button>
        <button id="tab-industries" class="sb-tab" onclick="switchTab('industry')">Industries (<span id="cnt-inds">0</span>)</button>
        <button id="tab-sectors" class="sb-tab" onclick="switchTab('spdr')">Sectors (11)</button>
      </div>
      <div class="sb-filter">
        <input id="group-filter" type="text" placeholder="Filter..." oninput="renderGroupList()">
        <select id="sb-sort" onchange="renderGroupList()" title="Sort sidebar list">
          <option value="score" selected>🏆 Leaders</option>
          <option value="rs_rank">⚡ RS (3M-1Y)</option>
          <option value="med_3m">3M %</option>
          <option value="med_1m">1M %</option>
          <option value="med_1w">1W %</option>
          <option value="avg_1d">1D %</option>
          <option value="active_count">Count</option>
        </select>
        <button class="btn" style="padding:3px 6px; font-size:10.5px;" onclick="clearSelection()" title="Clear selected">Clear</button>
      </div>
      <div id="group-list" class="group-list"></div>
    </div>

    <div class="main">
      <!-- TOP 50%: ACTIVE LIST VIEW -->
      <div class="top-list-pane">
        <!-- VIEW 1: LEADING SECTORS & THEMES BOARD -->
        <div id="leaders-view" class="view-panel active">
          <div class="controls">
            <button id="lb-tab-themes" class="lb-tab active" onclick="switchLeadersTab('themes')">🔥 Leading Themes</button>
            <button id="lb-tab-sectors" class="lb-tab" onclick="switchLeadersTab('sectors')">🏛️ 11 SPDR Sectors</button>
            <button id="lb-tab-industries" class="lb-tab" onclick="switchLeadersTab('industries')">🏭 Leading Industries</button>
            <div class="ctrl-grp" style="margin-left:6px;">
              <span>Min Stocks:</span>
              <input id="lb-min-cnt" type="number" value="3" min="1" step="1" onchange="renderLeadersTable()" style="width:46px;">
            </div>
            <div class="spacer"></div>
            <span style="color:var(--dim); font-size:10.5px;">↑/↓ browse charts · Enter/button opens peers</span>
            <button class="btn btn-primary" onclick="exportTopLeadingThemes(5)">📋 Export Top 5 Themes</button>
          </div>
          <div class="table-pane">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th class="sortable" onclick="sortLeaders('name')">Group</th>
                  <th>Proxy ETF</th>
                  <th class="sortable" onclick="sortLeaders('score')" title="45% Relative RS Rank (3M-1Y) + 55% Short-Term Momentum & MA Posture">Score ▾</th>
                  <th class="sortable" onclick="sortLeaders('rs_rank')" title="1-99 Relative Percentile across groups using IBD 3M/6M/9M/1Y formula">RS (3M-1Y)</th>
                  <th>Health</th>
                  <th class="sortable" onclick="sortLeaders('active_count')">Stocks</th>
                  <th class="sortable" onclick="sortLeaders('pct_green')">Green</th>
                  <th class="sortable" onclick="sortLeaders('avg_1d')">1D %</th>
                  <th class="sortable" onclick="sortLeaders('med_1w')">1W %</th>
                  <th class="sortable" onclick="sortLeaders('med_1m')">1M %</th>
                  <th class="sortable" onclick="sortLeaders('med_3m')">3M %</th>
                  <th class="sortable" onclick="sortLeaders('med_6m')">6M %</th>
                  <th class="sortable" onclick="sortLeaders('pct_above_ema20')">&gt;20E</th>
                  <th class="sortable" onclick="sortLeaders('pct_above_sma50')">&gt;50S</th>
                  <th>Top 3 Leaders (1M)</th>
                  <th></th>
                </tr>
              </thead>
              <tbody id="leaders-tbody">
                <tr><td colspan="17" class="empty-state">Loading live sector &amp; theme leadership...</td></tr>
              </tbody>
            </table>
          </div>
        </div>

        <!-- VIEW 2: LEADING STOCKS (8786 STYLE) -->
        <div id="stocks-view" class="view-panel">
          <div class="controls">
            <div class="ctrl-grp">
              <span>Min RS:</span>
              <button class="rs-chip" data-rs="0" onclick="setMinRs(0)">All</button>
              <button class="rs-chip" data-rs="70" onclick="setMinRs(70)">70+</button>
              <button class="rs-chip active" data-rs="80" onclick="setMinRs(80)">80+</button>
              <button class="rs-chip" data-rs="85" onclick="setMinRs(85)">85+</button>
              <button class="rs-chip" data-rs="90" onclick="setMinRs(90)">90+</button>
              <button class="rs-chip" data-rs="95" onclick="setMinRs(95)">95+</button>
            </div>
            <div class="ctrl-grp">
              <span>Min $Vol(M):</span>
              <input id="ls-min-dvol" type="number" value="100" min="0" step="25" onchange="loadLeadingStocks()">
            </div>
            <div class="ctrl-grp">
              <span>Min ADR%:</span>
              <input id="ls-min-adr" type="number" value="3.0" min="0" step="0.5" onchange="loadLeadingStocks()">
            </div>
            <div class="ctrl-grp">
              <span>Trend:</span>
              <select id="ls-trend" onchange="loadLeadingStocks()">
                <option value="all" selected>All Postures</option>
                <option value="stage2">Stage 2 Bullish Stack</option>
                <option value="above_50">Above 50 SMA</option>
                <option value="above_200">Above 200 SMA</option>
                <option value="near_high">Within 15% 52W High</option>
              </select>
            </div>
            <div class="ctrl-grp">
              <span>Theme:</span>
              <select id="ls-theme" onchange="loadLeadingStocks()" style="max-width:135px;">
                <option value="all" selected>All Themes</option>
              </select>
            </div>
            <div class="ctrl-grp">
              <span>Coil:</span>
              <select id="ls-coil-tier" onchange="loadLeadingStocks()">
                <option value="all" selected>All Coils</option>
                <option value="coil_a_plus">Coil A+ (≥80)</option>
                <option value="coiling_plus">Coiling (≥65)</option>
                <option value="tightening_plus">Tightening (≥50)</option>
                <option value="in_squeeze">TTM Squeeze</option>
                <option value="exclude_pinned">Exclude Pinned</option>
              </select>
              <input id="ls-min-coil" type="number" min="0" max="100" step="5" placeholder="Min" title="Min Contraction Score (0-100)" onchange="loadLeadingStocks()">
            </div>
            <div class="ctrl-grp">
              <span>Min Acc:</span>
              <input id="ls-min-accum" type="number" min="0" max="100" step="5" placeholder="0" title="Min Accumulation Score (0-100)" onchange="loadLeadingStocks()">
            </div>
            <label class="ctrl-check" title="First undercut of recent confirmed SwingPivots daily low. Positive = below pivot low; 0 = touches/breaches; negative = approaching from above. Resets only on a new confirmed pivot low.">
              <input id="ls-undercut-low" type="checkbox" onchange="loadLeadingStocks()"> Undercut Low
            </label>
            <div class="ctrl-grp">
              <span title="ATR-fraction threshold: >0 below pivot low, 0 exact touch, <0 approaching from above">UC Thr:</span>
              <input id="ls-undercut-thr" type="number" value="0.0" step="0.05" style="width:58px;" onchange="loadLeadingStocks()">
            </div>
            <span id="ls-count-badge" class="mono" style="color:var(--accent); font-weight:700; font-size:11.5px;">0 stocks</span>
            <div class="spacer"></div>
            <button class="btn btn-primary" onclick="copyLeadingStocks()">📋 Copy for TV</button>
            <button class="btn btn-green" onclick="downloadLeadingStocks()">⬇ Download .txt</button>
          </div>
          <div class="table-pane">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th class="sortable" onclick="sortLeadingStocks('symbol')">Symbol</th>
                  <th class="sortable" onclick="sortLeadingStocks('rs_score')">RS ▾</th>
                  <th class="sortable" onclick="sortLeadingStocks('contraction_score')" title="Long-Horizon Contraction Score (0-100)">Coil</th>
                  <th class="sortable" onclick="sortLeadingStocks('accum_score')" title="Institutional Accumulation Score (0-100)">Accum</th>
                  <th class="sortable" onclick="sortLeadingStocks('uc_cur_depth_atr')" title="Current bar undercut depth vs recent confirmed SwingPivots low (in ATRs)">UC Low</th>
                  <th>Price</th>
                  <th class="sortable" onclick="sortLeadingStocks('pct_change')">1D %</th>
                  <th class="sortable" onclick="sortLeadingStocks('ret_1w')">1W %</th>
                  <th class="sortable" onclick="sortLeadingStocks('ret_1m')">1M %</th>
                  <th class="sortable" onclick="sortLeadingStocks('ret_3m')">3M %</th>
                  <th class="sortable" onclick="sortLeadingStocks('dist_52w')">% off 52W</th>
                  <th class="sortable" onclick="sortLeadingStocks('adr_pct')">ADR %</th>
                  <th class="sortable" onclick="sortLeadingStocks('dollar_vol_m')">$Vol</th>
                  <th>Posture</th>
                  <th>Industry</th>
                  <th>Themes</th>
                </tr>
              </thead>
              <tbody id="leading-stocks-tbody">
                <tr><td colspan="17" class="empty-state">Loading IBD 1-99 leading stocks...</td></tr>
              </tbody>
            </table>
          </div>
        </div>

        <!-- VIEW 3: PEER LIST & TRADINGVIEW EXPORT (NO PREVIEW TEXTAREA) -->
        <div id="peers-view" class="view-panel">
          <div class="controls">
            <div class="ctrl-grp">
              <span>Universe:</span>
              <select id="sel-scope" onchange="refreshExport()">
                <option value="active" selected>Active Liquid</option>
                <option value="all">All Tracked</option>
              </select>
            </div>
            <div class="ctrl-grp">
              <span>Min $</span>
              <input id="inp-min-price" type="number" value="0" min="0" step="1" onchange="refreshExport()">
            </div>
            <div class="ctrl-grp">
              <span>Min $Vol(M)</span>
              <input id="inp-min-dvol" type="number" value="0" min="0" step="10" onchange="refreshExport()">
            </div>
            <div class="ctrl-grp">
              <span>Sort:</span>
              <select id="sel-sort" onchange="onPeerSortDropdownChange()">
                <option value="rs_score">RS Score</option>
                <option value="contraction_score">Coil Score</option>
                <option value="accum_score">Accum Score</option>
                <option value="coil_accum">Coil + Accum</option>
                <option value="uc_cur_depth_atr">UC Low (ATR)</option>
                <option value="ret_1m" selected>1M %</option>
                <option value="ret_3m">3M %</option>
                <option value="ret_1w">1W %</option>
                <option value="pct_change">1D %</option>
                <option value="dist_52w">% off 52W</option>
                <option value="close">Price</option>
                <option value="adr_pct">ADR %</option>
                <option value="dollar_vol_m">$Vol (20D)</option>
                <option value="symbol">Symbol (A-Z)</option>
              </select>
            </div>
            <label class="ctrl-check" title="Include the group's proxy ETF at the top of the list and TradingView export">
              <input id="chk-etf" type="checkbox" checked onchange="refreshExport()"> Include Proxy ETF
            </label>
            <label class="ctrl-check" title="First undercut of recent confirmed SwingPivots daily low. Positive = below pivot low; 0 = touches/breaches; negative = approaching from above. Resets only on a new confirmed pivot low.">
              <input id="chk-peer-undercut-low" type="checkbox" onchange="refreshExport()"> Undercut Low
            </label>
            <div class="ctrl-grp">
              <span title="ATR-fraction threshold: >0 below pivot low, 0 exact touch, <0 approaching from above">UC Thr:</span>
              <input id="inp-peer-undercut-thr" type="number" value="0.0" step="0.05" style="width:56px;" onchange="refreshExport()">
            </div>
            <label id="lbl-strict" class="ctrl-check" style="display:none;" title="Restrict selected theme to peers in the exact same Industry as your searched stock">
              <input id="chk-strict" type="checkbox" onchange="refreshExport()"> Strict Peers
            </label>
            <label id="lbl-pin" class="ctrl-check" style="display:none;" title="Keep your searched stock pinned at the top">
              <input id="chk-pin" type="checkbox" checked onchange="refreshExport()"> Pin Target
            </label>
            <span id="export-count" class="mono" style="color:var(--accent); font-weight:700; font-size:11.5px;">0 symbols</span>
            <div class="spacer"></div>
            <button class="btn btn-primary" onclick="copyExport()">📋 Copy for TV</button>
            <button class="btn btn-green" onclick="downloadExport()">⬇ Download .txt</button>
          </div>

          <div id="selected-bar" class="selected-bar">
            <span style="color:var(--dim); font-size:11px;">Click any theme, industry, or sector on the left (or from the Leaders Board) to inspect peers &amp; export to TradingView.</span>
          </div>

          <div class="table-pane">
            <table>
              <thead>
                <tr>
                  <th class="sortable" onclick="sortPeers('symbol')">Symbol</th>
                  <th class="sortable" onclick="sortPeers('rs_score')">RS</th>
                  <th class="sortable" onclick="sortPeers('contraction_score')" title="Long-Horizon Contraction Score (0-100)">Coil</th>
                  <th class="sortable" onclick="sortPeers('accum_score')" title="Institutional Accumulation Score (0-100)">Accum</th>
                  <th class="sortable" onclick="sortPeers('uc_cur_depth_atr')" title="Current bar undercut depth vs recent confirmed SwingPivots low (in ATRs)">UC Low</th>
                  <th class="sortable" onclick="sortPeers('close')">Price</th>
                  <th class="sortable" onclick="sortPeers('pct_change')">1D %</th>
                  <th class="sortable" onclick="sortPeers('ret_1w')">1W %</th>
                  <th class="sortable" onclick="sortPeers('ret_1m')">1M %</th>
                  <th class="sortable" onclick="sortPeers('ret_3m')">3M %</th>
                  <th class="sortable" onclick="sortPeers('dist_52w')">% off 52W</th>
                  <th class="sortable" onclick="sortPeers('adr_pct')">ADR %</th>
                  <th>Trend</th>
                  <th class="sortable" onclick="sortPeers('dollar_vol_m')">$Vol</th>
                  <th>Industry</th>
                  <th>Themes</th>
                </tr>
              </thead>
              <tbody id="stocks-tbody">
                <tr><td colspan="16" class="empty-state">Select a group from the left sidebar or from the <b>🏆 Leading Sectors &amp; Themes</b> board.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- BOTTOM 50%: PERSISTENT 8786-STYLE INTERACTIVE CHART -->
      <div class="bottom-chart-pane">
        <div class="chart-hdr">
          <span id="ch-sym" class="chart-sym">--</span>
          <span id="ch-meta" class="chart-meta">Select any row or use ↑/↓ keys to inspect its chart</span>
          <div class="chart-legend">
            <span><span class="leg-dot" style="background:#38bdf8;"></span>EMA10</span>
            <span><span class="leg-dot" style="background:#eab308;"></span>EMA20</span>
            <span><span class="leg-dot" style="background:#ef4444;"></span>SMA50</span>
            <span><span class="leg-dot" style="background:#64748b;"></span>SMA200</span>
            <span><span class="leg-dot" style="background:#a855f7;"></span>RS vs SPY</span>
            <span><span class="leg-dot" style="background:#fbbf24;"></span>RS 21E</span>
            <label class="ctrl-check" style="font-size:10.5px;" title="Overlay BB(20,2σ) & KC(20,1.5 ATR20)"><input type="checkbox" id="ch-ov-sqz" onchange="toggleChartOverlays()"> BB/KC Squeeze</label>
            <label class="ctrl-check" style="font-size:10.5px;" title="Overlay causal 35-bar TrendLab OLS envelope"><input type="checkbox" id="ch-ov-ols" onchange="toggleChartOverlays()"> OLS Envelope</label>
            <button class="btn" style="padding:2px 7px; font-size:10.5px;" onclick="resetChartZoom()">Reset Zoom</button>
          </div>
        </div>
        <div class="chart-stage">
          <div id="chart_hud"></div>
          <div id="chart_tv"></div>
        </div>
      </div>
    </div>
  </div>

  <div id="toast" class="toast"></div>

<script>
let allThemes = [];
let allIndustries = [];
let allSectors = [];
let activeTab = 'theme';
let mainView = 'leaders';
let leadersTab = 'themes';
let leadersSort = 'score';
let leadersAsc = false;

let selectedThemes = new Set();
let selectedIndustries = new Set();
let selectedSectors = new Set();
let targetStock = null;
let lastCopyText = '';
let searchTimer = null;

// Leading Stocks state
let lsMinRs = 80;
let lsSortBy = 'rs_score';
let lsSortDir = 'desc';
let lsRows = [];
let lsCopyText = '';
let lsLoadedOnce = false;

// Active row tracking per view (for keyboard navigation)
let displayedLeadersRows = [];
let displayedPeerRows = [];
let activeLeaderIdx = -1;
let activeStockIdx = -1;
let activePeerIdx = -1;
let peerSortBy = 'ret_1m';
let peerSortDir = 'desc';

// 8786-style LightweightCharts state
let chart = null;
let candleSeries = null;
let volumeSeries = null;
let volMa20Series = null;
let ema10Series = null;
let ema20Series = null;
let sma50Series = null;
let sma200Series = null;
let bbUpperSeries = null;
let bbLowerSeries = null;
let kcUpperSeries = null;
let kcLowerSeries = null;
let olsUpperSeries = null;
let olsLowerSeries = null;
let rsLineSeries = null;
let rsMaSeries = null;
let pivotLowLine = null;
let lastChartUndercut = null;
let hasLoadedChart = false;
let prevChartBarCount = 0;
let chartLoadSeq = 0;
const CHART_MIN_RIGHT_OFFSET = 14;

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = 'none'; }, 2400);
}

function fmtPct(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return '--';
  return `${v > 0 ? '+' : ''}${Number(v).toFixed(2)}%`;
}

function pctCls(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return '';
  return v >= 0 ? 'pos' : 'neg';
}

function rsPillHtml(rs) {
  if (rs === null || rs === undefined) return '<span style="color:var(--dim);">--</span>';
  const cls = rs >= 80 ? 'rs-hi' : (rs >= 65 ? 'rs-midhi' : (rs >= 40 ? 'rs-mid' : 'rs-lo'));
  return `<span class="rs-pill ${cls}">${rs}</span>`;
}

function coilPillHtml(r) {
  if (!r) return '<span class="coil-loose">--</span>';
  if (r.contraction_tier === 'Pinned' || r.is_buyout_pin) {
    return '<span class="coil-pill coil-pinned" title="Buyout / deal pin vetoed">Pinned</span>';
  }
  if (r.contraction_score === null || r.contraction_score === undefined) {
    return '<span class="coil-loose">--</span>';
  }
  const sc = Math.round(Number(r.contraction_score));
  const sqz = (r.squeeze_bars && r.squeeze_bars > 0) ? `·${r.squeeze_bars}b` : '';
  const cls = sc >= 80 ? 'coil-pill coil-aplus' : (sc >= 65 ? 'coil-pill coil-coiling' : (sc >= 50 ? 'coil-pill coil-tight' : 'coil-loose mono'));
  return `<span class="${cls}" title="${r.contraction_tier || ''}">${sc}${sqz}</span>`;
}

function accumCellHtml(val) {
  if (val === null || val === undefined) return '<span class="mono" style="color:var(--dim);">--</span>';
  const acc = Math.round(Number(val));
  const cls = acc >= 65 ? 'pos' : (acc < 40 ? 'neg' : '');
  const wt = acc >= 65 ? 'font-weight:700;' : '';
  const col = cls ? '' : 'color:var(--muted);';
  return `<span class="mono ${cls}" style="${wt}${col}">${acc}</span>`;
}

function ucCellHtml(r) {
  if (!r || !r.uc_has_pivot_low || r.uc_cur_depth_atr === null || r.uc_cur_depth_atr === undefined) {
    return '<span class="mono" style="color:var(--dim);">--</span>';
  }
  const depth = Number(r.uc_cur_depth_atr);
  const sign = depth > 0 ? '+' : '';
  const pPrice = r.uc_pivot_low_price != null ? `$${Number(r.uc_pivot_low_price).toFixed(2)}` : '--';
  const tip = `Pivot Low ${pPrice} (${r.uc_pivot_low_date || '--'}, ${r.uc_pivot_low_tag || '--'})`;
  if (r.uc_is_undercut) {
    return `<span class="coil-pill uc-hit" title="${tip}">${sign}${depth.toFixed(2)} ATR</span>`;
  }
  return `<span class="mono" style="color:var(--muted);" title="${tip}">${sign}${depth.toFixed(2)}</span>`;
}

function updatePivotLowLine() {
  if (!candleSeries) return;
  if (pivotLowLine) {
    candleSeries.removePriceLine(pivotLowLine);
    pivotLowLine = null;
  }
  const ucOn = (mainView === 'stocks' && Boolean(document.getElementById('ls-undercut-low')?.checked))
    || (mainView === 'peers' && Boolean(document.getElementById('chk-peer-undercut-low')?.checked));
  if (ucOn && lastChartUndercut && lastChartUndercut.uc_has_pivot_low && lastChartUndercut.uc_pivot_low_price > 0) {
    const pPrice = Number(lastChartUndercut.uc_pivot_low_price);
    const pDate = lastChartUndercut.uc_pivot_low_date || '';
    pivotLowLine = candleSeries.createPriceLine({
      price: pPrice,
      color: '#f43f5e',
      lineWidth: 1.5,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: `Pivot Low $${pPrice.toFixed(2)}${pDate ? ' (' + pDate + ')' : ''}`,
    });
  }
}

// ============================================================================
// 8786-STYLE INTERACTIVE CHART (Y-axis auto-fit + X-axis pan & right offset)
// ============================================================================
function initChart() {
  if (chart) return;
  const container = document.getElementById('chart_tv');
  if (!container) return;
  chart = LightweightCharts.createChart(container, {
    width: container.clientWidth,
    height: container.clientHeight,
    layout: {
      background: { color: '#0c0f16' },
      textColor: '#94a3b8',
      fontSize: 11,
      fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
    },
    grid: {
      vertLines: { color: '#161d2b' },
      horzLines: { color: '#161d2b' },
    },
    crosshair: {
      mode: LightweightCharts.CrosshairMode.Normal,
      vertLine: { color: '#475569', width: 1, style: 3 },
      horzLine: { color: '#475569', width: 1, style: 3 },
    },
    rightPriceScale: {
      borderColor: '#232936',
      autoScale: true,
      scaleMargins: { top: 0.08, bottom: 0.28 },
    },
    timeScale: {
      borderColor: '#232936',
      timeVisible: true,
      secondsVisible: false,
      rightOffset: CHART_MIN_RIGHT_OFFSET,
    },
  });

  volumeSeries = chart.addHistogramSeries({
    priceFormat: { type: 'volume' },
    priceScaleId: 'volume',
    priceLineVisible: false,
    lastValueVisible: false,
  });
  volMa20Series = chart.addLineSeries({
    color: '#38bdf8',
    lineWidth: 1,
    priceScaleId: 'volume',
    priceLineVisible: false,
    lastValueVisible: false,
  });
  chart.priceScale('volume').applyOptions({ scaleMargins: { top: 0.82, bottom: 0.0 } });

  rsLineSeries = chart.addLineSeries({
    color: '#a855f7',
    lineWidth: 1.5,
    title: 'RS vs SPY',
    priceScaleId: 'rs_scale',
    priceLineVisible: false,
    lastValueVisible: true,
  });
  rsMaSeries = chart.addLineSeries({
    color: '#fbbf24',
    lineWidth: 1,
    priceScaleId: 'rs_scale',
    priceLineVisible: false,
    lastValueVisible: false,
  });
  chart.priceScale('rs_scale').applyOptions({ scaleMargins: { top: 0.70, bottom: 0.16 } });

  candleSeries = chart.addCandlestickSeries({
    upColor: '#10b981', downColor: '#ef4444', borderVisible: false,
    wickUpColor: '#10b981', wickDownColor: '#ef4444',
  });

  ema10Series = chart.addLineSeries({ color: '#38bdf8', lineWidth: 1.5, title: 'EMA10' });
  ema20Series = chart.addLineSeries({ color: '#eab308', lineWidth: 1.5, title: 'EMA20' });
  sma50Series = chart.addLineSeries({ color: '#ef4444', lineWidth: 1.5, title: 'SMA50' });
  sma200Series = chart.addLineSeries({ color: '#64748b', lineWidth: 1.5, title: 'SMA200' });

  bbUpperSeries = chart.addLineSeries({
    color: '#22d3ee', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed,
    visible: false, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false
  });
  bbLowerSeries = chart.addLineSeries({
    color: '#22d3ee', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed,
    visible: false, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false
  });
  kcUpperSeries = chart.addLineSeries({
    color: '#fb923c', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted,
    visible: false, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false
  });
  kcLowerSeries = chart.addLineSeries({
    color: '#fb923c', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted,
    visible: false, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false
  });
  olsUpperSeries = chart.addLineSeries({
    color: '#a855f7', lineWidth: 1.5, lineStyle: LightweightCharts.LineStyle.Solid,
    visible: false, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false
  });
  olsLowerSeries = chart.addLineSeries({
    color: '#a855f7', lineWidth: 1.5, lineStyle: LightweightCharts.LineStyle.Solid,
    visible: false, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false
  });

  chart.subscribeCrosshairMove(param => {
    const hud = document.getElementById('chart_hud');
    if (!param || !param.time || !param.seriesData || !param.seriesData.get(candleSeries)) {
      hud.style.display = 'none';
      return;
    }
    const ohlc = param.seriesData.get(candleSeries);
    const vol = param.seriesData.get(volumeSeries);
    const e10 = param.seriesData.get(ema10Series);
    const e20 = param.seriesData.get(ema20Series);
    const s50 = param.seriesData.get(sma50Series);
    const rsV = param.seriesData.get(rsLineSeries);
    hud.style.display = 'flex';
    hud.innerHTML = `
      <span><b>${param.time}</b></span>
      <span>O:${ohlc.open.toFixed(2)}</span>
      <span>H:${ohlc.high.toFixed(2)}</span>
      <span>L:${ohlc.low.toFixed(2)}</span>
      <span>C:<b class="${ohlc.close >= ohlc.open ? 'pos' : 'neg'}">${ohlc.close.toFixed(2)}</b></span>
      ${vol ? `<span>Vol:${(vol.value / 1e6).toFixed(2)}M</span>` : ''}
      ${e10 ? `<span style="color:#38bdf8;">E10:${e10.value.toFixed(2)}</span>` : ''}
      ${e20 ? `<span style="color:#eab308;">E20:${e20.value.toFixed(2)}</span>` : ''}
      ${s50 ? `<span style="color:#ef4444;">S50:${s50.value.toFixed(2)}</span>` : ''}
      ${rsV ? `<span style="color:#a855f7;">RS:${rsV.value.toFixed(1)}</span>` : ''}
    `;
  });

  const ro = new ResizeObserver(() => {
    if (chart && container) {
      chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
    }
  });
  ro.observe(container);
}

function toggleChartOverlays() {
  if (!chart) return;
  const showSqz = Boolean(document.getElementById('ch-ov-sqz')?.checked);
  const showOls = Boolean(document.getElementById('ch-ov-ols')?.checked);
  if (bbUpperSeries) bbUpperSeries.applyOptions({ visible: showSqz });
  if (bbLowerSeries) bbLowerSeries.applyOptions({ visible: showSqz });
  if (kcUpperSeries) kcUpperSeries.applyOptions({ visible: showSqz });
  if (kcLowerSeries) kcLowerSeries.applyOptions({ visible: showSqz });
  if (olsUpperSeries) olsUpperSeries.applyOptions({ visible: showOls });
  if (olsLowerSeries) olsLowerSeries.applyOptions({ visible: showOls });
}

function resetChartZoom() {
  if (!chart || prevChartBarCount <= 0) return;
  chart.timeScale().setVisibleLogicalRange({ from: 0, to: prevChartBarCount - 1 + CHART_MIN_RIGHT_OFFSET });
  chart.priceScale('right').applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.28 } });
}

async function loadChartForSymbol(sym, contextLabel = '', fallbackSym = '') {
  if (!sym && !fallbackSym) return;
  initChart();
  const seq = ++chartLoadSeq;
  const primary = sym || fallbackSym;
  const qs = fallbackSym && fallbackSym !== primary ? `?fallback=${encodeURIComponent(fallbackSym)}` : '';
  try {
    const res = await fetch(`/api/chart/${encodeURIComponent(primary)}${qs}`);
    if (seq !== chartLoadSeq) return;
    if (!res.ok) {
      document.getElementById('ch-sym').textContent = primary;
      document.getElementById('ch-meta').textContent = `No local daily bar data for ${primary}`;
      return;
    }
    const data = await res.json();
    if (seq !== chartLoadSeq) return;
    if (!data || !data.bars || !data.bars.length) return;

    // Preserve X-axis pan/zoom across ticker switches (exact 8786 rules!)
    const savedLR = hasLoadedChart ? chart.timeScale().getVisibleLogicalRange() : null;
    const oldCount = prevChartBarCount;

    candleSeries.setData(data.bars);
    volumeSeries.setData(data.volume || []);
    volMa20Series.setData(data.vol_ma20 || []);
    ema10Series.setData(data.ema10 || []);
    ema20Series.setData(data.ema20 || []);
    sma50Series.setData(data.sma50 || []);
    sma200Series.setData(data.sma200 || []);

    const ov = data.overlays || {};
    if (bbUpperSeries) bbUpperSeries.setData(ov.bb_upper || []);
    if (bbLowerSeries) bbLowerSeries.setData(ov.bb_lower || []);
    if (kcUpperSeries) kcUpperSeries.setData(ov.kc_upper || []);
    if (kcLowerSeries) kcLowerSeries.setData(ov.kc_lower || []);
    if (olsUpperSeries) olsUpperSeries.setData(ov.ols_upper || []);
    if (olsLowerSeries) olsLowerSeries.setData(ov.ols_lower || []);
    toggleChartOverlays();

    if (data.rs_line && data.rs_line.length) {
      rsLineSeries.setData(data.rs_line.map(x => ({ time: x.time, value: x.value })));
      rsMaSeries.setData(data.rs_line.map(x => ({ time: x.time, value: x.ma })));
    } else {
      rsLineSeries.setData([]);
      rsMaSeries.setData([]);
    }

    // Always auto-fit Y-axis to the new ticker's price scale
    chart.priceScale('right').applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.28 } });
    chart.priceScale('volume').applyOptions({ autoScale: true, scaleMargins: { top: 0.82, bottom: 0.0 } });
    chart.priceScale('rs_scale').applyOptions({ autoScale: true, scaleMargins: { top: 0.70, bottom: 0.16 } });

    lastChartUndercut = data.undercut || null;
    updatePivotLowLine();

    const n = data.bars.length;
    prevChartBarCount = n;
    if (!hasLoadedChart || !savedLR) {
      chart.timeScale().setVisibleLogicalRange({ from: Math.max(0, n - 140), to: n - 1 + CHART_MIN_RIGHT_OFFSET });
      hasLoadedChart = true;
    } else {
      const span = Math.max(15, savedLR.to - savedLR.from);
      const refLast = oldCount > 0 ? (oldCount - 1) : (n - 1);
      let rightMargin = savedLR.to - refLast;
      if (rightMargin >= -2) rightMargin = Math.max(rightMargin, CHART_MIN_RIGHT_OFFSET);
      const newTo = (n - 1) + rightMargin;
      chart.timeScale().setVisibleLogicalRange({ from: newTo - span, to: newTo });
    }

    const fbNote = data.fallback_from ? ` (Proxy ${data.fallback_from} has no local bars → showing #1 Leader)` : '';
    const ctxNote = contextLabel ? `${contextLabel} · ` : '';
    const rsTxt = data.rs_score != null ? ` · RS ${data.rs_score}` : '';
    const adrTxt = data.adr_pct != null ? ` · ADR ${data.adr_pct.toFixed(1)}%` : '';
    const dvTxt = data.dollar_vol_m != null ? ` · $Vol $${data.dollar_vol_m.toFixed(1)}M` : '';
    const co = data.contraction || {};
    let coilTxt = '';
    if (co.contraction_tier === 'Pinned') coilTxt = ' · Coil Pinned';
    else if (co.contraction_score != null) {
      const sqz = co.squeeze_bars > 0 ? `/${co.squeeze_bars}b` : '';
      const acc = co.accum_score != null ? ` · Acc ${Math.round(co.accum_score)}` : '';
      coilTxt = ` · Coil ${Math.round(co.contraction_score)}${sqz}${acc}`;
    }
    const pxTxt = data.close != null ? `$${data.close.toFixed(2)} (${fmtPct(data.pct_change)})` : '';
    document.getElementById('ch-sym').textContent = data.full_symbol || data.symbol;
    document.getElementById('ch-meta').innerHTML = `${ctxNote}<b>${data.name || ''}</b> ${pxTxt}${rsTxt}${coilTxt}${adrTxt}${dvTxt}${fbNote}`;
  } catch (err) {
    console.error('Chart load error:', err);
  }
}

// ============================================================================
// MAIN VIEW SWITCHER
// ============================================================================
function setMainView(view) {
  mainView = view;
  document.getElementById('btn-mode-leaders').classList.toggle('active', view === 'leaders');
  document.getElementById('btn-mode-stocks').classList.toggle('active', view === 'stocks');
  document.getElementById('btn-mode-peers').classList.toggle('active', view === 'peers');
  document.getElementById('leaders-view').classList.toggle('active', view === 'leaders');
  document.getElementById('stocks-view').classList.toggle('active', view === 'stocks');
  document.getElementById('peers-view').classList.toggle('active', view === 'peers');
  if (view === 'stocks' && !lsLoadedOnce) {
    loadLeadingStocks();
  }
  updatePivotLowLine();
}

async function init() {
  initChart();
  const res = await fetch('/api/leaders');
  const data = await res.json();
  allThemes = data.themes || [];
  allIndustries = data.industries || [];
  allSectors = data.sectors || [];
  document.getElementById('cnt-themes').textContent = allThemes.length;
  document.getElementById('cnt-inds').textContent = allIndustries.length;
  document.getElementById('status-summary').textContent = `${allThemes.length} Themes · ${allIndustries.length} Industries · As of ${data.as_of || '--'}`;

  // Populate theme dropdown on Leading Stocks view
  const selTh = document.getElementById('ls-theme');
  if (selTh) {
    allThemes.slice().sort((a, b) => a.name.localeCompare(b.name)).forEach(t => {
      const opt = document.createElement('option');
      opt.value = t.name;
      opt.textContent = t.name;
      selTh.appendChild(opt);
    });
  }

  renderGroupList();
  renderLeadersTable();
  if (displayedLeadersRows.length > 0) {
    selectLeaderRow(0, false);
  }
}

// ============================================================================
// VIEW 1: LEADING SECTORS & THEMES BOARD
// ============================================================================
function switchLeadersTab(tab) {
  leadersTab = tab;
  document.getElementById('lb-tab-themes').classList.toggle('active', tab === 'themes');
  document.getElementById('lb-tab-sectors').classList.toggle('active', tab === 'sectors');
  document.getElementById('lb-tab-industries').classList.toggle('active', tab === 'industries');
  activeLeaderIdx = -1;
  renderLeadersTable();
  if (displayedLeadersRows.length > 0) selectLeaderRow(0, false);
}

function sortLeaders(col) {
  if (leadersSort === col) leadersAsc = !leadersAsc;
  else {
    leadersSort = col;
    leadersAsc = (col === 'name');
  }
  renderLeadersTable();
}

function selectLeaderRow(idx, shouldScroll = true) {
  if (idx < 0 || idx >= displayedLeadersRows.length) return;
  activeLeaderIdx = idx;
  const rows = document.querySelectorAll('#leaders-tbody tr');
  rows.forEach((tr, i) => tr.classList.toggle('active-row', i === idx));
  if (shouldScroll && rows[idx]) rows[idx].scrollIntoView({ block: 'nearest' });

  const g = displayedLeadersRows[idx];
  const topSym = (g.top_leaders && g.top_leaders.length) ? g.top_leaders[0].symbol : '';
  const chartSym = g.etf || topSym;
  const lbl = `${g.name} (${g.health}, RS ${g.rs_rank ?? '--'})`;
  if (chartSym) loadChartForSymbol(chartSym, lbl, topSym);
}

function renderLeadersTable() {
  const minCnt = parseInt(document.getElementById('lb-min-cnt')?.value || '1', 10) || 1;
  const src = leadersTab === 'themes' ? allThemes : (leadersTab === 'sectors' ? allSectors : allIndustries);
  let rows = src.filter(r => leadersTab === 'sectors' || (r.active_count || r.count || 0) >= minCnt);
  rows = rows.slice().sort((a, b) => {
    let va = a[leadersSort], vb = b[leadersSort];
    if (leadersSort === 'name') {
      return leadersAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
    }
    va = (va == null) ? -1e9 : Number(va);
    vb = (vb == null) ? -1e9 : Number(vb);
    return leadersAsc ? (va - vb) : (vb - va);
  });
  displayedLeadersRows = rows;

  const tbody = document.getElementById('leaders-tbody');
  tbody.innerHTML = '';
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="17" class="empty-state">No groups match filter.</td></tr>';
    return;
  }

  rows.forEach((g, idx) => {
    const tr = document.createElement('tr');
    if (idx === activeLeaderIdx) tr.classList.add('active-row');
    const sc = g.score != null ? g.score : 0;
    const scCol = sc >= 65 ? '#10b981' : (sc >= 50 ? '#38bdf8' : (sc >= 38 ? '#f59e0b' : '#ef4444'));
    const grnTxt = g.priced_count ? `${g.green_today}/${g.priced_count}` : '--';
    const topHtml = (g.top_leaders || []).map(l =>
      `<span class="leader-chip" data-sym="${l.symbol}" title="${l.symbol}: 1M ${fmtPct(l.ret_1m)}, 1D ${fmtPct(l.pct_change)}">${l.symbol} ${l.ret_1m > 0 ? '+' : ''}${l.ret_1m}%</span>`
    ).join('');
    const keyVal = g.kind === 'spdr' ? g.spdr_etf : g.name;
    tr.innerHTML = `
      <td class="mono" style="color:var(--dim);">${idx + 1}</td>
      <td style="font-weight:700; color:#fff;">${g.name}</td>
      <td>${g.etf ? `<span class="etf-badge">${g.etf}</span>` : '<span style="color:var(--dim);">--</span>'}</td>
      <td class="mono" style="font-weight:700; color:${scCol};">${g.score != null ? g.score.toFixed(1) : '--'}<span class="score-bar"><span class="score-fill" style="width:${Math.min(100, Math.max(0, sc))}%; background:${scCol};"></span></span></td>
      <td>${rsPillHtml(g.rs_rank)}</td>
      <td><span class="hc-badge hb-${g.health}">${g.health}</span></td>
      <td class="mono">${g.active_count || g.count || 0}</td>
      <td class="mono ${g.pct_green >= 50 ? 'pos' : 'neg'}">${grnTxt}</td>
      <td class="mono ${pctCls(g.avg_1d)}">${fmtPct(g.avg_1d)}</td>
      <td class="mono ${pctCls(g.med_1w)}">${fmtPct(g.med_1w)}</td>
      <td class="mono ${pctCls(g.med_1m)}">${fmtPct(g.med_1m)}</td>
      <td class="mono ${pctCls(g.med_3m)}" style="font-weight:700;">${fmtPct(g.med_3m)}</td>
      <td class="mono ${pctCls(g.med_6m)}">${fmtPct(g.med_6m)}</td>
      <td class="mono">${g.pct_above_ema20 != null ? g.pct_above_ema20 + '%' : '--'}</td>
      <td class="mono">${g.pct_above_sma50 != null ? g.pct_above_sma50 + '%' : '--'}</td>
      <td>${topHtml || '--'}</td>
      <td><button class="btn btn-peers-open" style="padding:2px 7px; font-size:10.5px;">Peers →</button></td>
    `;
    tr.onclick = () => selectLeaderRow(idx, false);
    tr.ondblclick = () => { switchTab(g.kind); selectSingleGroup(g.kind, keyVal); setMainView('peers'); };
    tr.querySelector('.btn-peers-open').onclick = (e) => {
      e.stopPropagation();
      switchTab(g.kind);
      selectSingleGroup(g.kind, keyVal);
      setMainView('peers');
    };
    tr.querySelectorAll('.leader-chip').forEach(el => {
      el.onclick = (e) => {
        e.stopPropagation();
        inspectTicker(el.dataset.sym);
      };
    });
    tbody.appendChild(tr);
  });
}

function exportTopLeadingThemes(n) {
  const minCnt = parseInt(document.getElementById('lb-min-cnt')?.value || '3', 10) || 3;
  const top = allThemes.filter(t => (t.active_count || 0) >= minCnt).slice(0, n);
  if (!top.length) return;
  selectedThemes.clear();
  selectedIndustries.clear();
  selectedSectors.clear();
  top.forEach(t => selectedThemes.add(t.name));
  switchTab('theme');
  setMainView('peers');
  refreshExport();
  showToast(`Loaded Top ${top.length} Leading Themes (+ ETFs)`);
}

// ============================================================================
// VIEW 2: LEADING STOCKS SCREENER (8786 STYLE)
// ============================================================================
function setMinRs(val) {
  lsMinRs = val;
  document.querySelectorAll('.rs-chip').forEach(b => b.classList.toggle('active', parseInt(b.dataset.rs, 10) === val));
  loadLeadingStocks();
}

function sortLeadingStocks(col) {
  if (lsSortBy === col) lsSortDir = (lsSortDir === 'desc') ? 'asc' : 'desc';
  else {
    lsSortBy = col;
    lsSortDir = (col === 'symbol' || col === 'dist_52w') ? 'asc' : 'desc';
  }
  loadLeadingStocks();
}

function buildLeadingStocksParams() {
  const p = new URLSearchParams();
  p.set('min_rs', String(lsMinRs));
  p.set('min_dvol_m', document.getElementById('ls-min-dvol').value || '0');
  p.set('min_adr_pct', document.getElementById('ls-min-adr').value || '0');
  p.set('trend', document.getElementById('ls-trend').value || 'all');
  p.set('theme', document.getElementById('ls-theme').value || 'all');
  p.set('coil_tier', document.getElementById('ls-coil-tier')?.value || 'all');
  const minCoilVal = document.getElementById('ls-min-coil')?.value || '';
  if (minCoilVal) p.set('min_coil', minCoilVal);
  const minAccVal = document.getElementById('ls-min-accum')?.value || '';
  if (minAccVal) p.set('min_accum', minAccVal);
  p.set('undercut_low_only', document.getElementById('ls-undercut-low')?.checked ? 'true' : 'false');
  p.set('undercut_threshold_atr', document.getElementById('ls-undercut-thr')?.value || '0.0');
  p.set('sort_by', lsSortBy);
  p.set('sort_dir', lsSortDir);
  return p;
}

async function loadLeadingStocks() {
  lsLoadedOnce = true;
  const tbody = document.getElementById('leading-stocks-tbody');
  tbody.innerHTML = '<tr><td colspan="17" class="empty-state">Scanning active universe for IBD RS leaders...</td></tr>';
  try {
    const p = buildLeadingStocksParams();
    const res = await fetch('/api/leading_stocks?' + p.toString());
    const data = await res.json();
    lsRows = data.rows || [];
    lsCopyText = data.copy_text || '';
    document.getElementById('ls-count-badge').textContent = `${data.count || 0} stocks`;
    activeStockIdx = -1;
    renderLeadingStocksTable();
    if (lsRows.length > 0 && mainView === 'stocks') {
      selectLeadingStockRow(0, false);
    } else {
      updatePivotLowLine();
    }
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="17" class="empty-state">Error: ${err.message}</td></tr>`;
  }
}

function selectLeadingStockRow(idx, shouldScroll = true) {
  if (idx < 0 || idx >= lsRows.length) return;
  activeStockIdx = idx;
  const rows = document.querySelectorAll('#leading-stocks-tbody tr');
  rows.forEach((tr, i) => tr.classList.toggle('active-row', i === idx));
  if (shouldScroll && rows[idx]) rows[idx].scrollIntoView({ block: 'nearest' });
  const r = lsRows[idx];
  loadChartForSymbol(r.symbol, `Leading Stock #${idx + 1}`);
}

function renderLeadingStocksTable() {
  const tbody = document.getElementById('leading-stocks-tbody');
  tbody.innerHTML = '';
  if (!lsRows.length) {
    tbody.innerHTML = '<tr><td colspan="17" class="empty-state">No stocks match the current RS / Liquidity / ADR / Trend / Coil / Undercut filters.</td></tr>';
    return;
  }
  lsRows.forEach((r, idx) => {
    const tr = document.createElement('tr');
    if (idx === activeStockIdx) tr.classList.add('active-row');
    const px = r.close != null ? `$${r.close.toFixed(2)}` : '--';
    const dist = r.dist_52w != null ? `-${r.dist_52w.toFixed(1)}%` : '--';
    const adr = r.adr_pct != null ? `${r.adr_pct.toFixed(1)}%` : '--';
    const dvol = r.dollar_vol_m != null ? `$${r.dollar_vol_m.toFixed(1)}M` : '--';
    let posture = '';
    if (r.stage2) posture += '<span class="trend-pill tp-stg2">Stg2</span>';
    else {
      posture += r.above_sma50 ? '<span class="trend-pill tp-ok">&gt;50S</span>' : '<span class="trend-pill tp-no">&lt;50S</span>';
    }
    const thHtml = (r.themes || []).map(t => `<span class="tag-mini" data-theme="${t.replace(/"/g,'&quot;')}">${t}</span>`).join('');
    tr.innerHTML = `
      <td class="mono" style="color:var(--dim);">${idx + 1}</td>
      <td class="mono" style="font-weight:700; color:#fff;">${r.symbol} <span style="font-size:10px; color:var(--dim); font-weight:400;">${r.exchange}</span></td>
      <td>${rsPillHtml(r.rs_score)}</td>
      <td>${coilPillHtml(r)}</td>
      <td>${accumCellHtml(r.accum_score)}</td>
      <td>${ucCellHtml(r)}</td>
      <td class="mono">${px}</td>
      <td class="mono ${pctCls(r.pct_change)}">${fmtPct(r.pct_change)}</td>
      <td class="mono ${pctCls(r.ret_1w)}">${fmtPct(r.ret_1w)}</td>
      <td class="mono ${pctCls(r.ret_1m)}">${fmtPct(r.ret_1m)}</td>
      <td class="mono ${pctCls(r.ret_3m)}" style="font-weight:700;">${fmtPct(r.ret_3m)}</td>
      <td class="mono" style="color:${r.dist_52w != null && r.dist_52w <= 10 ? 'var(--amber)' : 'var(--muted)'};">${dist}</td>
      <td class="mono">${adr}</td>
      <td class="mono">${dvol}</td>
      <td>${posture}</td>
      <td style="color:var(--muted);">${r.industry || '--'}</td>
      <td style="white-space:normal;">${thHtml || '<span style="color:var(--dim);">--</span>'}</td>
    `;
    tr.onclick = () => selectLeadingStockRow(idx, false);
    tr.ondblclick = () => inspectTicker(r.symbol);
    tr.querySelectorAll('.tag-mini').forEach(el => {
      el.onclick = (e) => {
        e.stopPropagation();
        switchTab('theme');
        selectSingleGroup('theme', el.dataset.theme);
        setMainView('peers');
      };
    });
    tbody.appendChild(tr);
  });
}

function copyLeadingStocks() {
  if (!lsCopyText) { showToast('No stocks to copy'); return; }
  navigator.clipboard.writeText(lsCopyText).then(() => {
    showToast(`Copied ${lsRows.length} leading stocks (comma-separated) for TradingView!`);
  });
}

function downloadLeadingStocks() {
  const p = buildLeadingStocksParams();
  p.set('download', '1');
  window.open('/api/leading_stocks?' + p.toString(), '_blank');
}

// ============================================================================
// SIDEBAR & VIEW 3: PEER LIST & TRADINGVIEW EXPORT
// ============================================================================
function switchTab(tab) {
  activeTab = tab;
  document.getElementById('tab-themes').classList.toggle('active', tab === 'theme');
  document.getElementById('tab-industries').classList.toggle('active', tab === 'industry');
  document.getElementById('tab-sectors').classList.toggle('active', tab === 'spdr');
  renderGroupList();
}

function renderGroupList() {
  const q = (document.getElementById('group-filter').value || '').trim().toLowerCase();
  const sortKey = document.getElementById('sb-sort').value || 'score';
  const scope = document.getElementById('sel-scope')?.value || 'active';
  const src = activeTab === 'theme' ? allThemes : (activeTab === 'spdr' ? allSectors : allIndustries);
  const selSet = activeTab === 'theme' ? selectedThemes : (activeTab === 'spdr' ? selectedSectors : selectedIndustries);

  let filtered = src.filter(g => !q || g.name.toLowerCase().includes(q) || (g.etf && g.etf.toLowerCase().includes(q)));
  filtered = filtered.slice().sort((a, b) => {
    const va = a[sortKey] == null ? -1e9 : Number(a[sortKey]);
    const vb = b[sortKey] == null ? -1e9 : Number(b[sortKey]);
    if (vb !== va) return vb - va;
    return String(a.name).localeCompare(String(b.name));
  });

  const box = document.getElementById('group-list');
  box.innerHTML = '';
  filtered.forEach(g => {
    const keyVal = g.kind === 'spdr' ? g.spdr_etf : g.name;
    const isSel = selSet.has(keyVal);
    const cnt = scope === 'active' ? g.active_count : g.total_count;
    const m1 = g.med_1m;
    const m1Txt = m1 != null ? `${m1 > 0 ? '+' : ''}${m1.toFixed(1)}%` : '--';
    const row = document.createElement('div');
    row.className = 'group-row' + (isSel ? ' selected' : '');
    row.innerHTML = `
      <input type="checkbox" ${isSel ? 'checked' : ''}>
      <span class="dot-h dot-${g.health || 'Mixed'}" title="${g.health || 'Mixed'} (RS ${g.rs_rank ?? '--'})"></span>
      <span class="grp-name" title="${g.name}">${g.name}</span>
      ${g.etf ? `<span class="grp-etf" title="Proxy ETF">${g.etf}</span>` : ''}
      <span class="grp-m1 ${pctCls(m1)}" title="Median 1M %">${m1Txt}</span>
      <span class="grp-cnt">${cnt}</span>
    `;
    const cb = row.querySelector('input');
    cb.onclick = (e) => { e.stopPropagation(); toggleGroup(g.kind, keyVal); };
    row.onclick = () => { selectSingleGroup(g.kind, keyVal); setMainView('peers'); };
    box.appendChild(row);
  });
}

function selectSingleGroup(kind, name) {
  selectedThemes.clear();
  selectedIndustries.clear();
  selectedSectors.clear();
  if (kind === 'theme') selectedThemes.add(name);
  else if (kind === 'spdr') selectedSectors.add(name);
  else selectedIndustries.add(name);
  highlightHealthCards();
  renderGroupList();
  refreshExport();
}

function toggleGroup(kind, name) {
  const set = kind === 'theme' ? selectedThemes : (kind === 'spdr' ? selectedSectors : selectedIndustries);
  if (set.has(name)) set.delete(name);
  else set.add(name);
  highlightHealthCards();
  renderGroupList();
  setMainView('peers');
  refreshExport();
}

function clearSelection() {
  selectedThemes.clear();
  selectedIndustries.clear();
  selectedSectors.clear();
  highlightHealthCards();
  renderGroupList();
  refreshExport();
}

function highlightHealthCards() {
  document.querySelectorAll('.health-card').forEach(el => {
    const k = el.dataset.kind, n = el.dataset.name;
    const active = (k === 'theme' && selectedThemes.has(n)) || (k === 'industry' && selectedIndustries.has(n));
    el.classList.toggle('active', active);
  });
}

function renderSelectedBar(breadth) {
  const bar = document.getElementById('selected-bar');
  bar.innerHTML = '';
  if (selectedThemes.size === 0 && selectedIndustries.size === 0 && selectedSectors.size === 0) {
    bar.innerHTML = '<span style="color:var(--dim); font-size:11px;">Click any theme, industry, or sector on the left (or from the Leaders Board) to inspect peers &amp; export.</span>';
    return;
  }
  selectedThemes.forEach(t => {
    const sp = document.createElement('span');
    sp.className = 'pill pill-theme';
    sp.textContent = `${t} ✕`;
    sp.onclick = () => toggleGroup('theme', t);
    bar.appendChild(sp);
  });
  selectedIndustries.forEach(ind => {
    const sp = document.createElement('span');
    sp.className = 'pill pill-ind';
    sp.textContent = `${ind} ✕`;
    sp.onclick = () => toggleGroup('industry', ind);
    bar.appendChild(sp);
  });
  selectedSectors.forEach(s => {
    const sp = document.createElement('span');
    sp.className = 'pill pill-spdr';
    sp.textContent = `${s} ✕`;
    sp.onclick = () => toggleGroup('spdr', s);
    bar.appendChild(sp);
  });
  if (breadth && breadth.priced_count > 0) {
    const strip = document.createElement('div');
    strip.className = 'breadth-strip';
    strip.innerHTML = `
      <span class="hc-badge hb-${breadth.health}">${breadth.health}</span>
      <span>Green: <b class="${breadth.pct_green >= 50 ? 'pos' : 'neg'}">${breadth.green_today}/${breadth.priced_count} (${breadth.pct_green}%)</b></span>
      <span>1D: <b class="${pctCls(breadth.avg_1d)}">${fmtPct(breadth.avg_1d)}</b></span>
      <span>1W: <b class="${pctCls(breadth.med_1w)}">${fmtPct(breadth.med_1w)}</b></span>
      <span>1M: <b class="${pctCls(breadth.med_1m)}">${fmtPct(breadth.med_1m)}</b></span>
      <span>&gt;20E: <b>${breadth.pct_above_ema20 != null ? breadth.pct_above_ema20 + '%' : '--'}</b></span>
      <span>&gt;50S: <b>${breadth.pct_above_sma50 != null ? breadth.pct_above_sma50 + '%' : '--'}</b></span>
    `;
    bar.appendChild(strip);
  }
}

function sortPeers(col) {
  if (peerSortBy === col) {
    peerSortDir = (peerSortDir === 'desc') ? 'asc' : 'desc';
  } else {
    peerSortBy = col;
    peerSortDir = (col === 'symbol' || col === 'dist_52w') ? 'asc' : 'desc';
  }
  const sel = document.getElementById('sel-sort');
  if (sel) {
    const hasOpt = Array.from(sel.options).some(o => o.value === col);
    if (hasOpt) sel.value = col;
  }
  refreshExport();
}

function onPeerSortDropdownChange() {
  const sel = document.getElementById('sel-sort');
  peerSortBy = sel ? sel.value : 'ret_1m';
  peerSortDir = (peerSortBy === 'symbol' || peerSortBy === 'dist_52w') ? 'asc' : 'desc';
  refreshExport();
}

function buildQueryParams() {
  const p = new URLSearchParams();
  if (selectedThemes.size) p.set('themes', Array.from(selectedThemes).join('||'));
  if (selectedIndustries.size) p.set('industries', Array.from(selectedIndustries).join('||'));
  if (selectedSectors.size) p.set('sectors', Array.from(selectedSectors).join('||'));
  p.set('scope', document.getElementById('sel-scope').value);
  p.set('min_price', document.getElementById('inp-min-price').value || '0');
  p.set('min_dvol_m', document.getElementById('inp-min-dvol').value || '0');
  p.set('sort_by', peerSortBy);
  p.set('sort_dir', peerSortDir);
  p.set('format', 'sections');
  p.set('include_etf', document.getElementById('chk-etf').checked ? '1' : '0');
  p.set('undercut_low_only', document.getElementById('chk-peer-undercut-low')?.checked ? 'true' : 'false');
  p.set('undercut_threshold_atr', document.getElementById('inp-peer-undercut-thr')?.value || '0.0');
  if (targetStock && targetStock.symbol) {
    p.set('target', targetStock.symbol);
    p.set('strict_industry', document.getElementById('chk-strict').checked ? '1' : '0');
    p.set('pin_target', document.getElementById('chk-pin').checked ? '1' : '0');
  }
  return p;
}

function selectPeerRow(idx, shouldScroll = true) {
  if (idx < 0 || idx >= displayedPeerRows.length) return;
  activePeerIdx = idx;
  const rows = document.querySelectorAll('#stocks-tbody tr');
  rows.forEach((tr, i) => tr.classList.toggle('active-row', i === idx));
  if (shouldScroll && rows[idx]) rows[idx].scrollIntoView({ block: 'nearest' });
  const r = displayedPeerRows[idx];
  const fallback = r.is_etf ? (displayedPeerRows.find(x => !x.is_etf)?.symbol || '') : '';
  loadChartForSymbol(r.symbol, r.group_name || '', fallback);
}

async function refreshExport() {
  renderGroupList();
  if (selectedThemes.size === 0 && selectedIndustries.size === 0 && selectedSectors.size === 0) {
    renderSelectedBar(null);
    lastCopyText = '';
    displayedPeerRows = [];
    activePeerIdx = -1;
    document.getElementById('export-count').textContent = '0 symbols';
    document.getElementById('stocks-tbody').innerHTML = '<tr><td colspan="16" class="empty-state">Pick any Theme, Industry, or Sector on the left, or use the Leaders Board.</td></tr>';
    return;
  }
  try {
    const p = buildQueryParams();
    const res = await fetch('/api/export?' + p.toString());
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderSelectedBar(data.breadth);
    lastCopyText = data.copy_text || '';
    displayedPeerRows = data.rows || [];
    activePeerIdx = -1;
    document.getElementById('export-count').textContent = `${data.unique_count} symbols`;

    const tbody = document.getElementById('stocks-tbody');
    tbody.innerHTML = '';
    if (!displayedPeerRows.length) {
      tbody.innerHTML = '<tr><td colspan="16" class="empty-state">No peers match the current filters.</td></tr>';
      updatePivotLowLine();
      return;
    }
    displayedPeerRows.forEach((r, idx) => {
      const tr = document.createElement('tr');
      if (r.is_target) tr.classList.add('target-row');
      else if (r.is_etf) tr.classList.add('etf-row');
      const px = r.close != null ? `$${r.close.toFixed(2)}` : '--';
      const dist = r.dist_52w != null ? `-${r.dist_52w.toFixed(1)}%` : '--';
      const adr = r.adr_pct != null ? `${r.adr_pct.toFixed(1)}%` : '--';
      const dvol = r.dollar_vol_m != null ? `$${r.dollar_vol_m.toFixed(1)}M` : '--';
      const t20 = r.above_ema20 === true ? '<span class="trend-pill tp-ok">&gt;20E</span>' : (r.above_ema20 === false ? '<span class="trend-pill tp-no">&lt;20E</span>' : '');
      const t50 = r.above_sma50 === true ? '<span class="trend-pill tp-ok">&gt;50S</span>' : (r.above_sma50 === false ? '<span class="trend-pill tp-no">&lt;50S</span>' : '');
      const thHtml = (r.themes || []).map(t => `<span class="tag-mini" data-theme="${t.replace(/"/g,'&quot;')}">${t}</span>`).join('');
      const prefix = r.is_target ? '<span style="color:var(--amber); margin-right:4px;">★</span>' : (r.is_etf ? '<span class="etf-badge">ETF</span>' : '');
      tr.innerHTML = `
        <td class="mono" style="font-weight:700; color:#fff;">${prefix}${r.symbol} <span style="font-size:10px; color:var(--dim); font-weight:400;">${r.exchange}</span></td>
        <td>${rsPillHtml(r.rs_score)}</td>
        <td>${coilPillHtml(r)}</td>
        <td>${accumCellHtml(r.accum_score)}</td>
        <td>${ucCellHtml(r)}</td>
        <td class="mono">${px}</td>
        <td class="mono ${pctCls(r.pct_change)}">${fmtPct(r.pct_change)}</td>
        <td class="mono ${pctCls(r.ret_1w)}">${fmtPct(r.ret_1w)}</td>
        <td class="mono ${pctCls(r.ret_1m)}">${fmtPct(r.ret_1m)}</td>
        <td class="mono ${pctCls(r.ret_3m)}">${fmtPct(r.ret_3m)}</td>
        <td class="mono" style="color:${r.dist_52w != null && r.dist_52w <= 5 ? 'var(--amber)' : 'var(--muted)'};">${dist}</td>
        <td class="mono">${adr}</td>
        <td>${t20}${t50}</td>
        <td class="mono">${dvol}</td>
        <td style="color:var(--muted);">${r.industry || '--'}</td>
        <td style="white-space:normal;">${thHtml || '<span style="color:var(--dim);">--</span>'}</td>
      `;
      tr.onclick = () => selectPeerRow(idx, false);
      if (!r.is_etf) tr.ondblclick = () => inspectTicker(r.symbol);
      tr.querySelectorAll('.tag-mini').forEach(el => {
        el.onclick = (e) => {
          e.stopPropagation();
          selectSingleGroup('theme', el.dataset.theme);
        };
      });
      tbody.appendChild(tr);
    });

    if (displayedPeerRows.length > 0 && mainView === 'peers') {
      selectPeerRow(0, false);
    } else {
      updatePivotLowLine();
    }
  } catch (err) {
    console.error('Export fetch error:', err);
    showToast('Error loading group: ' + err.message);
  }
}

function copyExport() {
  const txt = (lastCopyText || '').trim();
  if (!txt) { showToast('Select a theme, industry, or sector first'); return; }
  navigator.clipboard.writeText(txt).then(() => {
    showToast(`Copied ${document.getElementById('export-count').textContent} (comma-separated) for TradingView!`);
  });
}

function downloadExport() {
  if (selectedThemes.size === 0 && selectedIndustries.size === 0 && selectedSectors.size === 0) {
    showToast('Select a theme, industry, or sector first');
    return;
  }
  const p = buildQueryParams();
  p.set('download', '1');
  window.open('/api/export?' + p.toString(), '_blank');
}

async function inspectTicker(sym) {
  document.getElementById('search-dd').classList.remove('open');
  const res = await fetch('/api/lookup/' + encodeURIComponent(sym));
  const d = await res.json();
  targetStock = d;

  document.getElementById('sb-sym').textContent = d.full_symbol || d.symbol;
  document.getElementById('sb-name').textContent = d.name || '';
  document.getElementById('sb-stats').innerHTML = `
    <span class="sb-stat">${d.close != null ? '$' + d.close.toFixed(2) : '--'}</span>
    <span class="sb-stat ${pctCls(d.pct_change)}">1D ${fmtPct(d.pct_change)}</span>
    <span class="sb-stat ${pctCls(d.ret_1w)}">1W ${fmtPct(d.ret_1w)}</span>
    <span class="sb-stat ${pctCls(d.ret_1m)}">1M ${fmtPct(d.ret_1m)}</span>
    <span class="sb-stat">${d.dist_52w != null ? '-' + d.dist_52w.toFixed(1) + '% off 52W' : '--'}</span>
  `;

  document.getElementById('lbl-strict').style.display = d.industry ? 'inline-flex' : 'none';
  document.getElementById('lbl-pin').style.display = 'inline-flex';
  document.getElementById('chk-strict').checked = false;

  const cards = document.getElementById('health-cards');
  cards.innerHTML = '';
  (d.peer_groups || []).forEach(pg => {
    const card = document.createElement('div');
    card.className = 'health-card';
    card.dataset.kind = pg.kind;
    card.dataset.name = pg.name;
    const kindCls = pg.kind === 'theme' ? 'hc-kind-theme' : 'hc-kind-ind';
    card.innerHTML = `
      <div class="hc-hdr">
        <span class="hc-title" title="${pg.name}">${pg.name} <span style="color:var(--dim); font-weight:400;">(${pg.count})</span></span>
        <span style="display:inline-flex; gap:4px; align-items:center;">
          ${pg.rs_rank != null ? rsPillHtml(pg.rs_rank) : ''}
          <span class="hc-badge hb-${pg.health}">${pg.health}</span>
        </span>
      </div>
      <div class="hc-metrics">
        <span class="hc-kind ${kindCls}">${pg.etf ? pg.etf : (pg.kind === 'theme' ? 'Theme' : 'Industry')}</span>
        <span class="${pg.pct_green >= 50 ? 'pos' : 'neg'}">${pg.green_today}/${pg.priced_count} grn</span>
        <span class="${pctCls(pg.med_1m)}">1M ${fmtPct(pg.med_1m)}</span>
        <span class="${pctCls(pg.med_3m)}">3M ${fmtPct(pg.med_3m)}</span>
        <span>&gt;50S ${pg.pct_above_sma50 != null ? pg.pct_above_sma50 + '%' : '--'}</span>
      </div>
    `;
    card.onclick = () => {
      switchTab(pg.kind);
      selectSingleGroup(pg.kind, pg.name);
      setMainView('peers');
    };
    cards.appendChild(card);
  });

  document.getElementById('peer-strip').classList.add('visible');
  loadChartForSymbol(d.symbol, d.industry || '');

  if (d.peer_groups && d.peer_groups.length > 0) {
    const first = d.peer_groups[0];
    switchTab(first.kind);
    selectSingleGroup(first.kind, first.name);
    setMainView('peers');
  }
}

function closePeerStrip() {
  targetStock = null;
  document.getElementById('peer-strip').classList.remove('visible');
  document.getElementById('lbl-strict').style.display = 'none';
  document.getElementById('lbl-pin').style.display = 'none';
  document.getElementById('chk-strict').checked = false;
  refreshExport();
}

// ============================================================================
// KEYBOARD NAVIGATION ACROSS ALL 3 LIST VIEWS (↑/↓, j/k, Space, Home/End, Enter)
// ============================================================================
document.addEventListener('keydown', (e) => {
  const tag = (document.activeElement && document.activeElement.tagName) || '';
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(tag) || e.metaKey || e.ctrlKey || e.altKey) return;

  const isDown = (e.key === 'ArrowDown' || e.key === 'j' || e.key === ' ');
  const isUp = (e.key === 'ArrowUp' || e.key === 'k');
  const isHome = (e.key === 'Home');
  const isEnd = (e.key === 'End');

  if (mainView === 'leaders') {
    const len = displayedLeadersRows.length;
    if (!len) return;
    if (e.key === 'Enter' && activeLeaderIdx >= 0 && activeLeaderIdx < len) {
      e.preventDefault();
      const g = displayedLeadersRows[activeLeaderIdx];
      const keyVal = g.kind === 'spdr' ? g.spdr_etf : g.name;
      switchTab(g.kind);
      selectSingleGroup(g.kind, keyVal);
      setMainView('peers');
      return;
    }
    let next = null;
    if (isDown) next = activeLeaderIdx < 0 ? 0 : Math.min(activeLeaderIdx + 1, len - 1);
    else if (isUp) next = activeLeaderIdx < 0 ? 0 : Math.max(activeLeaderIdx - 1, 0);
    else if (isHome) next = 0;
    else if (isEnd) next = len - 1;
    if (next !== null) {
      e.preventDefault();
      if (next !== activeLeaderIdx) selectLeaderRow(next, true);
    }
  } else if (mainView === 'stocks') {
    const len = lsRows.length;
    if (!len) return;
    let next = null;
    if (isDown) next = activeStockIdx < 0 ? 0 : Math.min(activeStockIdx + 1, len - 1);
    else if (isUp) next = activeStockIdx < 0 ? 0 : Math.max(activeStockIdx - 1, 0);
    else if (isHome) next = 0;
    else if (isEnd) next = len - 1;
    if (next !== null) {
      e.preventDefault();
      if (next !== activeStockIdx) selectLeadingStockRow(next, true);
    }
  } else if (mainView === 'peers') {
    const len = displayedPeerRows.length;
    if (!len) return;
    let next = null;
    if (isDown) next = activePeerIdx < 0 ? 0 : Math.min(activePeerIdx + 1, len - 1);
    else if (isUp) next = activePeerIdx < 0 ? 0 : Math.max(activePeerIdx - 1, 0);
    else if (isHome) next = 0;
    else if (isEnd) next = len - 1;
    if (next !== null) {
      e.preventDefault();
      if (next !== activePeerIdx) selectPeerRow(next, true);
    }
  }
});

// Global Search
const searchInput = document.getElementById('global-search');
const searchDD = document.getElementById('search-dd');
searchInput.addEventListener('input', () => {
  clearTimeout(searchTimer);
  const q = searchInput.value.trim();
  if (!q) { searchDD.classList.remove('open'); return; }
  searchTimer = setTimeout(async () => {
    const res = await fetch('/api/search?q=' + encodeURIComponent(q));
    const d = await res.json();
    let html = '';
    if (d.tickers && d.tickers.length) {
      html += '<div class="dd-section">Stocks (click to inspect peer health)</div>';
      d.tickers.forEach(t => {
        const ths = (t.themes || []).slice(0, 3).join(', ') || t.industry || '';
        html += `<div class="dd-item" data-kind="ticker" data-val="${t.symbol}">
          <div><span class="dd-sym">${t.symbol}</span> <span class="dd-sub">${t.name}</span></div>
          <span class="dd-sub" style="color:var(--accent);">${ths}</span>
        </div>`;
      });
    }
    if (d.themes && d.themes.length) {
      html += '<div class="dd-section">Themes</div>';
      d.themes.forEach(t => {
        html += `<div class="dd-item" data-kind="theme" data-val="${t.replace(/"/g,'&quot;')}">
          <span style="color:#7dd3fc; font-weight:600;">${t}</span>
          <span class="dd-sub">Theme</span>
        </div>`;
      });
    }
    if (d.industries && d.industries.length) {
      html += '<div class="dd-section">Industries</div>';
      d.industries.forEach(i => {
        html += `<div class="dd-item" data-kind="industry" data-val="${i.replace(/"/g,'&quot;')}">
          <span style="color:#c4b5fd; font-weight:600;">${i}</span>
          <span class="dd-sub">Industry</span>
        </div>`;
      });
    }
    if (!html) html = '<div style="padding:12px; color:var(--dim);">No matching stocks, themes, or industries.</div>';
    searchDD.innerHTML = html;
    searchDD.classList.add('open');
    searchDD.querySelectorAll('.dd-item').forEach(el => {
      el.onclick = () => {
        searchDD.classList.remove('open');
        const k = el.dataset.kind, v = el.dataset.val;
        if (k === 'ticker') inspectTicker(v);
        else { switchTab(k); selectSingleGroup(k, v); setMainView('peers'); }
      };
    });
  }, 120);
});

searchInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    const first = searchDD.querySelector('.dd-item');
    if (first) first.click();
    else if (searchInput.value.trim()) inspectTicker(searchInput.value.trim());
  } else if (e.key === 'Escape') {
    searchDD.classList.remove('open');
  }
});

document.addEventListener('click', (e) => {
  if (!e.target.closest('.search-wrap')) searchDD.classList.remove('open');
});

window.addEventListener('DOMContentLoaded', init);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


def main():
    parser = argparse.ArgumentParser(description="Leading Sectors, Themes & Leading Stocks Studio (Port 8794)")
    parser.add_argument("--port", type=int, default=PORT, help="Port to listen on (default 8794)")
    args = parser.parse_args()
    print(f"[*] Starting Leading Sectors, Themes & Leading Stocks Studio on http://127.0.0.1:{args.port}...")
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
